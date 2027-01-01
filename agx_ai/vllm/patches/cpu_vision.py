# SPDX-License-Identifier: Apache-2.0
"""The vision tower of Qwen4Exp (Qwen3.8-Flash-Next) on the CPU (agx-ai, see ../vllm/README.md).

On a small GPU, every MiB of VRAM is needed for the language model and its KV cache: the vision tower would need
0.84 GiB for its weights and ~1 GiB of activations for a 1280x960 image. Here it runs with transformers' Qwen3-VL
vision model (the same architecture and weight names) in FP32 on the CPU, outside vLLM's memory accounting, CUDA graphs
and torch.compile. Selected with QWEN38_VISION_DEVICE=cpu, with QWEN38_VISION_THREADS threads (default: PyTorch's).
The model sets mm_encoder_inputs_on_cpu, so that the encoder runner leaves the pixel values on the CPU, and only the
embeddings (2560 values per token in BF16) are copied to the GPU. Zen 2 has no fast BF16, so FP32 is 3.5 times as fast
as BF16 there. With mm_device_do_normalize (the default since vLLM v0.33), the processor sends raw uint8 pixels,
and the model's input normalization (input_norm) is applied here on the CPU too. The same module is used by the
qwen38-flash-next-3090 runtime image of ../vllm-rtx3090-flash-next.

QWEN38_VISION_GPU_ATTENTION=1 (default 0): the tower's attention on the GPU (PyTorch's SDPA in FP32, the queries, keys
and values copied over PCIe), the rest on the CPU. On the ThinkPad T480 (4 cores, MX150; 2026-12-21) the attention took
42 % of the tower's 29 s for a 1-megapixel image on the CPU; with it on the GPU, 23 s, with 72 MiB of VRAM at most
and outputs within 3e-6 of the CPU's (../vllm-t480/changelog.md#the-default-with-images-and-video-2026-12-21).

QWEN38_VISION_DEVICE=stream: the whole tower on the GPU in FP32, its weights in pinned RAM (StreamedTower below),
with the CPU tower as the fallback if the GPU has no memory for it
(../vllm-t480/changelog.md#the-streamed-vision-tower-2026-12-21). The weights stay in the checkpoint's BF16 (0.85
instead of 1.7 GB of RAM for Qwen4's), and the GEMMs and the attention run on the kernels of cc_gemm.cu
(cc_gemm_bf16w: FP32 activations and sums, BF16 weights; cc_attn_fp32) instead of cuBLAS's and PyTorch's
(../vllm-t480/changelog.md#the-streamed-towers-kernels-2026-12-22). On the T480, a 1-megapixel image in 8.2 s with at
most 118 MiB of VRAM, outputs within 2e-5 of the CPU's (29 s).

QWEN38_VISION_DEVICE=rvii: the normalized pixels go to the vision service on the Radeon VII (qwen4_exp/rvii_vision.py,
../../../vllm-rtx3090/qwen4.md), and the CPU computes only if the service fails or does not run.
"""

from collections.abc import Iterable
import ctypes
from itertools import pairwise
import logging
import os
import sys
from typing import Any

# The module runs in the vLLM image, which has these packages; the development environment does not have them.
import torch  # pyrefly: ignore[missing-import]
from torch import nn  # pyrefly: ignore[missing-import]
from transformers.models.qwen3_vl.configuration_qwen3_vl import (  # pyrefly: ignore[missing-import]
    Qwen3VLVisionConfig,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel  # pyrefly: ignore[missing-import]

DEVICE_ENV = "QWEN38_VISION_DEVICE"
THREADS_ENV = "QWEN38_VISION_THREADS"
GPU_ATTENTION_ENV = "QWEN38_VISION_GPU_ATTENTION"
#: The name of the attention implementation below in transformers' registry
GPU_ATTENTION = "agx_gpu_sdpa"
logger: logging.Logger = logging.getLogger(__name__)


def _device() -> str:
    return os.environ.get(DEVICE_ENV, "gpu").strip().lower()


def cpu_vision_enabled() -> bool:
    """Whether this module replaces vLLM's vision tower (QWEN38_VISION_DEVICE=cpu, rvii or stream)."""
    return _device() in ("cpu", "rvii", "stream")


def _register_gpu_attention() -> None:
    """Register transformers' SDPA attention on the GPU for CPU tensors as GPU_ATTENTION."""
    from transformers import AttentionInterface  # noqa: PLC0415  # pyrefly: ignore[missing-import]
    from transformers.integrations.sdpa_attention import (  # noqa: PLC0415  # pyrefly: ignore[missing-import]
        sdpa_attention_forward,
    )

    def gpu_sdpa(
        module: nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
        attention_mask: torch.Tensor | None, **kwargs: Any,
    ) -> tuple[torch.Tensor, Any]:
        device = torch.device("cuda", torch.cuda.current_device())
        mask = None if attention_mask is None else attention_mask.to(device)
        out, weights = sdpa_attention_forward(
            module, query.to(device), key.to(device), value.to(device), mask, **kwargs
        )
        return out.to("cpu"), weights

    AttentionInterface.register(GPU_ATTENTION, gpu_sdpa)


#: The patches that the streamed tower computes at once (frames of videos and images in batches; 4096: 1 megapixel)
STREAM_PATCHES: int = int(os.environ.get("QWEN38_VISION_PATCHES", "4096"))
#: The rows of the streamed tower's MLPs and position embeddings that are computed at once
STREAM_SLICE = 512
#: The heads of the streamed tower's attention that are computed at once
STREAM_HEADS = 4
#: The GPU buffers of the streamed weights (a block's MLP needs two at once, the third takes the next copy)
STREAM_BUFFERS = 3
#: The head size of cc_attn_fp32
KERNEL_HEAD_DIM = 72


def frame_batches(grid: list[list[int]], max_patches: int) -> list[tuple[int, int, list[list[int]]]]:
    """Split the frames of grid_thw (t, h, w per image or video) into batches of up to max_patches patches.

    Returns the first and the last row (exclusive) of pixel_values and the grid_thw of each batch; a batch has at least
    one frame. The tower attends only within a frame, so the batches give the same embeddings as one call.
    """
    batches: list[tuple[int, int, list[list[int]]]] = []
    start = row = 0
    current: list[list[int]] = []
    for t, h, w in grid:
        frames = h * w
        in_item = False
        for _ in range(t):
            if current and row + frames - start > max_patches:
                batches.append((start, row, current))
                start, current, in_item = row, [], False
            if in_item:
                current[-1][0] += 1
            else:
                current.append([1, h, w])
                in_item = True
            row += frames
    if current:
        batches.append((start, row, current))
    return batches


def _load_kernels() -> Any:
    """The module cc_tower.py with cc_gemm_bf16w and cc_attn_fp32 (compiled here on the first start), or None."""
    try:
        from vllm.model_executor.models import (  # noqa: PLC0415  # pyrefly: ignore[missing-import]
            cc_tower,
        )

        ext = cc_tower._load_ext()  # noqa: SLF001
    except (ImportError, RuntimeError) as error:
        logger.warning("No CUDA-core kernels for the streamed vision tower (%s); using PyTorch's", error)
        return None
    return cc_tower if hasattr(ext, "cc_gemm_bf16w") else None


def _upcast_in_forward(module: nn.Module) -> None:
    """Give the module FP32 copies of its parameters (BF16 in RAM) for the time of each forward."""
    saved: list[tuple[nn.Parameter, torch.Tensor]] = []

    def pre_hook(mod: nn.Module, args: object) -> None:
        for p in mod.parameters():
            saved.append((p, p.data))
            p.data = p.data.float()

    def post_hook(mod: nn.Module, args: object, output: object) -> None:
        for p, data in saved:
            p.data = data
        saved.clear()

    module.register_forward_pre_hook(pre_hook)
    module.register_forward_hook(post_hook, always_call=True)


class _Pieces:
    """Weights in pinned RAM, copied to the GPU piece by piece into a ring of buffers ahead of their use."""

    def __init__(self, pieces: list[list[torch.Tensor]], device: torch.device, buffers: int) -> None:
        self.pieces: list[list[torch.Tensor]] = pieces
        self.sizes: list[int] = [sum(t.numel() for t in piece) for piece in pieces]
        self.device: torch.device = device
        self.n: int = buffers
        size = max(self.sizes)
        arena = torch.empty(buffers * size, dtype=pieces[0][0].dtype, device=device)
        self.buffers: list[torch.Tensor] = [arena[i * size:(i + 1) * size] for i in range(buffers)]
        self.stream: Any = torch.cuda.Stream(device)
        self.ready: list[Any] = [None] * len(pieces)
        for j in range(min(buffers, len(pieces))):
            self._copy(j)

    def _copy(self, j: int) -> None:
        # After the work queued so far on the compute stream, which used the buffer
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        buffer = self.buffers[j % self.n]
        offset = 0
        with torch.cuda.stream(self.stream):
            for t in self.pieces[j]:
                buffer[offset:offset + t.numel()].copy_(t.reshape(-1), non_blocking=True)
                offset += t.numel()
        self.ready[j] = self.stream.record_event()

    def get(self, j: int) -> torch.Tensor:
        """Piece j on the GPU (its tensors concatenated, flat), for the compute stream once its copy is done."""
        torch.cuda.current_stream(self.device).wait_event(self.ready[j])
        return self.buffers[j % self.n][:self.sizes[j]]

    def release(self, j: int) -> None:
        """After the last use of piece j was queued: its buffer takes piece j + buffers."""
        if j + self.n < len(self.pieces):
            self._copy(j + self.n)

    def close(self) -> None:
        """Wait for the copies (before the buffers are given back)."""
        self.stream.synchronize()


class StreamedTower:
    """Transformers' Qwen3-VL vision tower computed on the GPU in FP32, its weights streamed from pinned RAM.

    QWEN38_VISION_DEVICE=stream. The model's parameters move into one pinned buffer in RAM in BF16, the format of the
    checkpoints' towers. (The CPU tower uses the same memory: hooks give each block FP32 copies while it computes.) Per
    frame batch, the small parameters (norms, biases, the patch and position embeddings) are copied to the GPU, and the
    large matrices piece by piece through STREAM_BUFFERS buffers of a block's MLP matrix each (10 MB for Qwen4): the
    next pieces are copied while the current ones compute. The attention computes STREAM_HEADS heads at a time (their
    rows of the qkv matrix are one piece), the MLPs and the position embeddings STREAM_SLICE rows at a time, and the
    merger's matrices in slices of output rows. The arithmetic is that of transformers' model in FP32.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model: Any = model
        params = list(model.parameters())
        total = sum((p.numel() + 63) // 64 * 64 for p in params)
        # (vLLM builds the model under a CUDA default device)
        self.host: torch.Tensor = torch.empty(total, dtype=torch.bfloat16, device="cpu", pin_memory=True)
        offset = 0
        for p in params:
            view = self.host[offset:offset + p.numel()].view(p.shape)
            view.copy_(p.data)
            p.data = view
            offset += (p.numel() + 63) // 64 * 64
        # The parameters' first copies (FP32, 1.7 GB for Qwen4) are free now, but glibc keeps the blocks below its mmap
        # threshold (32 MiB in ../vllm-t480) in its heaps; malloc_trim returns their pages.
        if sys.platform.startswith("linux"):
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        for module in (model.patch_embed, model.pos_embed, *model.blocks, model.merger):
            _upcast_in_forward(module)
        self.kernels: Any = _load_kernels()
        cfg = model.config
        self.dim: int = cfg.hidden_size
        self.heads: int = cfg.num_heads
        self.head_dim: int = self.dim // self.heads
        self.group: int = STREAM_HEADS if self.heads % STREAM_HEADS == 0 else 1
        streamed: set[int] = set()
        self.pieces: list[list[torch.Tensor]] = []
        largest = max(b.mlp.linear_fc1.weight.numel() for b in model.blocks)
        c, hd, g = self.dim, self.head_dim, self.group
        for block in model.blocks:
            w = block.attn.qkv.weight
            for h in range(0, self.heads, g):
                r0, r1 = h * hd, (h + g) * hd
                self.pieces.append([w[r0:r1], w[c + r0:c + r1], w[2 * c + r0:2 * c + r1]])
            for lin in (block.attn.proj, block.mlp.linear_fc1, block.mlp.linear_fc2):
                self.pieces.append([lin.weight])
            streamed.update(id(lin.weight) for lin in (block.attn.qkv, block.attn.proj, block.mlp.linear_fc1,
                                                       block.mlp.linear_fc2))
        self.merger_rows: list[list[int]] = []
        for lin in (model.merger.linear_fc1, model.merger.linear_fc2):
            rows = max(1, largest // lin.weight.shape[1])
            starts = list(range(0, lin.weight.shape[0], rows))
            self.merger_rows.append([*starts, lin.weight.shape[0]])
            self.pieces.extend([lin.weight[r:r + rows]] for r in starts)
            streamed.add(id(lin.weight))
        self.small: list[tuple[str, torch.Tensor]] = [
            (name, p.data) for name, p in model.named_parameters() if id(p) not in streamed]

    def _linear(self, x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """F.linear for FP32 x [M, K] and bias and BF16 w [N, K]."""
        if self.kernels is not None and w.shape[1] % 8 == 0:
            return self.kernels.cc_gemm_bf16w(x, w, bias)
        return nn.functional.linear(x, w.float(), bias)

    def _attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, out: torch.Tensor) -> None:
        """The attention of the heads of one frame, all [patches, heads, head size] in FP32, into out."""
        if self.kernels is not None and self.head_dim == KERNEL_HEAD_DIM:
            self.kernels.cc_attn_fp32(q, k, v, out, scale)
            return
        out.copy_(nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0),
            scale=scale)[0].transpose(0, 1))

    def __call__(self, pixels: torch.Tensor, grid: torch.Tensor, device: torch.device) -> torch.Tensor:
        """The embeddings (merged patches) in FP32 on the GPU for normalized FP32 pixel patches on the CPU."""
        out = [self._run(pixels[start:stop], torch.tensor(part, device="cpu"), device)
               for start, stop, part in frame_batches(grid.tolist(), STREAM_PATCHES)]
        return out[0] if len(out) == 1 else torch.cat(out)

    def _run(self, pixels: torch.Tensor, grid: torch.Tensor, device: torch.device) -> torch.Tensor:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (  # noqa: PLC0415  # pyrefly: ignore[missing-import]
            apply_rotary_pos_emb_vision,
            get_vision_attention_seqlens,
            get_vision_interpolation_indices_and_weights,
            get_vision_position_ids,
        )

        f = nn.functional
        m = self.model
        cfg = m.config
        c, hd, g, heads = self.dim, self.head_dim, self.group, self.heads
        small = {name: t.to(device, non_blocking=True).float() for name, t in self.small}
        weights = _Pieces(self.pieces, device, STREAM_BUFFERS)
        try:
            indices, interp = get_vision_interpolation_indices_and_weights(
                grid, num_grid_per_side=m.num_grid_per_side, mode=m.interpolation_mode,
                align_corners=m.interpolation_align_corners, spatial_merge_size=cfg.spatial_merge_size, kwargs={})
            position_ids = get_vision_position_ids(grid, m.spatial_merge_size, kwargs={})
            cu_seqlens, _ = get_vision_attention_seqlens(grid, cfg, kwargs={})
            bounds = [int(v) for v in cu_seqlens.tolist()]
            frames = list(pairwise(bounds))
            # The patch embedding: a Conv3d whose kernel equals its stride, i.e. a linear layer over each patch
            proj = small.pop("patch_embed.proj.weight")
            x = f.linear(pixels.to(device, torch.float32), proj.reshape(c, -1), small.pop("patch_embed.proj.bias"))
            n = x.shape[0]
            del proj
            table = small.pop("pos_embed.weight")
            indices, interp = indices.to(device), interp.to(device)
            for s in range(0, n, STREAM_SLICE):
                part = slice(s, s + STREAM_SLICE)
                x[part] += (table[indices[part]] * interp[part, :, None]).sum(1).to(x.dtype)
            del table, indices, interp
            # (rotary_pos_emb in transformers 5.25.1, i.e. in the images with vLLM v0.35.0)
            rotary = m.rotary_emb if hasattr(m, "rotary_emb") else m.rotary_pos_emb
            cos, sin = rotary(x, position_ids.to(device))
            j = 0
            for i, block in enumerate(m.blocks):
                p = f"blocks.{i}."
                xn = f.layer_norm(x, (c,), small[p + "norm1.weight"], small[p + "norm1.bias"], block.norm1.eps)
                att = torch.empty_like(x)
                att_heads = att.view(n, heads, hd)
                qkv_bias = small[p + "attn.qkv.bias"].view(3, heads, hd)
                for h in range(0, heads, g):
                    w = weights.get(j).view(3 * g * hd, c)
                    qkv = self._linear(xn, w, qkv_bias[:, h:h + g].reshape(-1)).view(n, 3, g, hd)
                    weights.release(j)
                    j += 1
                    q, k, v = qkv.unbind(1)
                    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
                    for a, b in frames:
                        self._attention(q[a:b], k[a:b], v[a:b], block.attn.scaling, att_heads[a:b, h:h + g])
                    del qkv, q, k, v
                del xn
                x += self._linear(att, weights.get(j).view(c, c), small[p + "attn.proj.bias"])
                weights.release(j)
                del att, att_heads
                fc1 = weights.get(j + 1).view(-1, c)
                fc2 = weights.get(j + 2).view(c, -1)
                for s in range(0, n, STREAM_SLICE):
                    part = slice(s, s + STREAM_SLICE)
                    x[part] += self._linear(block.mlp.act_fn(self._linear(
                        f.layer_norm(x[part], (c,), small[p + "norm2.weight"], small[p + "norm2.bias"],
                                     block.norm2.eps),
                        fc1, small[p + "mlp.linear_fc1.bias"])), fc2, small[p + "mlp.linear_fc2.bias"])
                weights.release(j + 1)
                weights.release(j + 2)
                j += 3
            merger = m.merger
            x = f.layer_norm(x, (c,), small["merger.norm.weight"], small["merger.norm.bias"], merger.norm.eps)
            x = x.view(-1, merger.hidden_size)
            for lin, rows, name in zip((merger.linear_fc1, merger.linear_fc2), self.merger_rows, ("fc1", "fc2"),
                                       strict=True):
                y = torch.empty(x.shape[0], lin.weight.shape[0], dtype=torch.float32, device=device)
                bias = small[f"merger.linear_{name}.bias"]
                for r0, r1 in pairwise(rows):
                    y[:, r0:r1] = self._linear(x, weights.get(j).view(r1 - r0, -1), bias[r0:r1])
                    weights.release(j)
                    j += 1
                x = merger.act_fn(y) if name == "fc1" else y
                del y
            return x
        finally:
            weights.close()


class CpuVisionTower(nn.Module):
    """Drop-in replacement for vLLM's Qwen3_VisionTransformer that computes on the CPU, or streamed on the GPU."""

    input_norm: nn.Module | None
    _streamed: StreamedTower | None

    def __init__(self, vision_config: Any, input_norm: nn.Module | None = None) -> None:
        super().__init__()
        cfg_dict = vision_config.to_dict() if hasattr(vision_config, "to_dict") else dict(vision_config)
        cfg_dict.pop("model_type", None)
        attention = "sdpa"
        if os.environ.get(GPU_ATTENTION_ENV, "0") == "1" and torch.cuda.is_available():
            _register_gpu_attention()
            attention = GPU_ATTENTION
        cfg = Qwen3VLVisionConfig(**cfg_dict, attn_implementation=attention)
        if cfg.deepstack_visual_indexes:
            raise ValueError("The CPU vision tower does not implement deepstack features")
        # vLLM builds the model under a CUDA default device and a BF16 default dtype.
        with torch.device("cpu"):
            model = Qwen3VLVisionModel(cfg).to(dtype=torch.float32).eval()
        # Not a registered submodule: vLLM must neither see these parameters nor move them.
        object.__setattr__(self, "_hf", model)
        # vLLM's pixel normalization with CPU buffers (build_mm_input_norm under torch.device("cpu")), or None. Not
        # registered either, so that it stays on the CPU.
        object.__setattr__(self, "input_norm", input_norm)
        self.spatial_merge_size: int = cfg.spatial_merge_size
        self.out_hidden_size: int = cfg.out_hidden_size
        self.threads: int | None = int(os.environ.get(THREADS_ENV, "0")) or None
        # QWEN38_VISION_DEVICE=stream: on the GPU, with the CPU as the fallback (the same BF16 weights in pinned RAM)
        streamed = StreamedTower(model) if _device() == "stream" and torch.cuda.is_available() else None
        object.__setattr__(self, "_streamed", streamed)

    @property
    def dtype(self) -> torch.dtype:
        """The dtype that the caller casts the pixel values to."""
        return torch.float32

    @property
    def device(self) -> torch.device:
        """Where the tower takes its inputs (the pixel values stay on the CPU, also for the streamed tower)."""
        return torch.device("cpu")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the checkpoint's visual.* weights (names relative to the tower) in FP32."""
        params = dict(self._hf.named_parameters())
        loaded = set()
        for name, tensor in weights:
            param = params.get(name)
            if param is None:
                raise KeyError(f"unexpected vision tower weight {name!r}")
            with torch.no_grad():
                param.copy_(tensor.to(device="cpu", dtype=param.dtype))
            loaded.add(name)
        missing = set(params) - loaded
        if missing:
            raise KeyError(f"vision tower weights missing from the checkpoint: {sorted(missing)[:5]}")
        return loaded

    @staticmethod
    def _run_streamed(streamed: StreamedTower, pixels: torch.Tensor, grid: torch.Tensor,
                      device: torch.device) -> torch.Tensor | None:
        """The streamed tower's embeddings in BF16 on the CPU, or None if the GPU had no memory for it.

        The tower allocates only from a pool of its own, which is given back to the driver afterwards, and its
        output comes back to the GPU as the CPU tower's does. In PyTorch's main pool, its freed tensors left pages
        partly in use (the expandable segments map 20 MiB pages on the MX150): after a 20-s video, 92-108 MiB were
        cached but a 52 MiB allocation of the next prefill chunk failed and stopped the engine, also with the cache
        emptied after the tower.
        """
        torch.cuda.empty_cache()  # the pieces that the prompts left may be too small for the tower
        pool = torch.cuda.MemPool()
        try:
            with torch.cuda.use_mem_pool(pool):
                return streamed(pixels, grid, device).to(device="cpu", dtype=torch.bfloat16)
        except torch.cuda.OutOfMemoryError:
            logger.warning("The vision tower ran out of GPU memory; computing it on the CPU instead")
            return None
        finally:
            del pool
            torch.cuda.empty_cache()

    def forward(self, pixel_values: torch.Tensor, grid_thw: Any = None, **kwargs: Any) -> torch.Tensor:
        """Image or video embeddings (merged patches) in BF16 on the GPU."""
        if grid_thw is None:
            raise ValueError("the CPU vision tower needs grid_thw")
        target = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else pixel_values.device
        grid = torch.as_tensor(grid_thw).to("cpu")
        previous = torch.get_num_threads()
        if self.threads:
            torch.set_num_threads(self.threads)
        try:
            with torch.inference_mode():
                pixel_values = pixel_values.to("cpu")
                if hasattr(self.input_norm, "forward_native"):
                    pixel_values = self.input_norm.forward_native(pixel_values, torch.float32)
                pixel_values = pixel_values.to(torch.float32)
                if _device() == "rvii":
                    # Not in the images that have only this module
                    from .rvii_vision import remote_embeddings, socket_path  # noqa: PLC0415  # pyrefly: ignore

                    try:
                        return remote_embeddings(socket_path(), pixel_values, grid).to(device=target)
                    except Exception as exc:  # noqa: BLE001 - the service is down or failed: use the CPU
                        logger.warning("Radeon VII vision service failed (%r); computing on the CPU", exc)
                if self._streamed is not None:
                    embeds = self._run_streamed(self._streamed, pixel_values, grid, target)
                    if embeds is not None:
                        return embeds.to(device=target, non_blocking=False)
                out = self._hf(pixel_values, grid_thw=grid)
        finally:
            torch.set_num_threads(previous)
        embeds = out.pooler_output if hasattr(out, "pooler_output") else out
        # BF16 on the CPU first: half the bytes over PCIe and no FP32 copy on the GPU.
        return embeds.to(dtype=torch.bfloat16).to(device=target, non_blocking=False)
