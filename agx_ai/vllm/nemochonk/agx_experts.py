"""The routed experts of Mistral 5 Nano (NemoChonk) outside the VRAM: the loading, and a reference in PyTorch.

Mistral's vLLM fork keeps all routed experts (44.6 GiB in MXFP4) on the GPU. Here ``OffloadedExperts`` replaces the MoE
module of each block (``moe.py``, nemochonk.patch): it routes as the fork does (``sigmoid_bias_routing``) and computes

    out[t] = sum_k w[t, k] * w2[e] @ relu(16 * tanh(w1[e] @ x[t] / 16))**2        with e = ids[t, k]

with the kernels of ``agx_offload.py``, or with the reference: experts read from the checkpoint's memory-mapped MXFP4
tensors, copied to the GPU in groups and dequantized there, which is slow but exact.

Environment:
- ``NEMOCHONK_OFFLOAD=0``: the fork's own experts, all on the GPU.
- ``NEMOCHONK_REFERENCE=1``: the reference.
- ``NEMOCHONK_OVERLAP=0``: the experts after the block's mixer, instead of the cold ones started before it.
- ``NEMOCHONK_RANKINGS=file``: the experts of each block, the most used first (JSON; default: rankings.json of the
  image).
- ``NEMOCHONK_CHECKPOINT``: the directory of the checkpoint (default: the model path).
- ``NEMOCHONK_ACT_QUANT=1``: the activations quantized to MXFP8 as in training (default: BF16).
- ``NEMOCHONK_USAGE=file``: write the number of tokens per expert (int64 ``[layers, 512]``) and the share of nonzero
  activations to this .npz file after every step.
"""

from collections.abc import Callable
import functools
import json
import logging
import mmap
import os
from pathlib import Path
import re
import struct
from typing import Any

import numpy as np
import torch
from torch import nn

NUM_EXPERTS: int = 512
LATENT: int = 768
HIDDEN: int = 4096
CLAMP: float = 16.0
#: Experts per copy to the GPU (3.2 MiB each, 24 MiB each in BF16 after dequantization)
GROUP: int = 32
#: E2M1 values by 4-bit code, the sign in the high bit
E2M1: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
#: The tensors of an expert: name, shape
PARTS: tuple[tuple[str, tuple[int, int]], ...] = (
    ("w1.weight", (HIDDEN, LATENT // 2)), ("w1.weight_scale", (HIDDEN, LATENT // 32)),
    ("w2.weight", (LATENT, HIDDEN // 2)), ("w2.weight_scale", (LATENT, HIDDEN // 32)),
)


class Checkpoint:
    """The tensors of a consolidated checkpoint as NumPy views of its memory-mapped shards."""

    def __init__(self, root: str | Path) -> None:
        self.root: Path = Path(root)
        index = json.loads((self.root / "consolidated.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = index["weight_map"]
        self._files: dict[str, tuple[np.ndarray, int, dict[str, Any]]] = {}

    def tensor(self, name: str) -> np.ndarray:
        """The bytes of a uint8 tensor in its shape."""
        shard = self.weight_map[name]
        if shard not in self._files:
            with (self.root / shard).open("rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(size))
                data = np.frombuffer(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), dtype=np.uint8)
            self._files[shard] = (data, 8 + size, header)
        data, start, header = self._files[shard]
        info = header[name]
        if info["dtype"] != "U8":
            raise ValueError(f"{name} is {info['dtype']}, expected packed MXFP4 (U8)")
        begin, end = info["data_offsets"]
        return data[start + begin:start + end].reshape(info["shape"])


#: The sublayer of each MoE block in the checkpoint -> its number among the MoE blocks (0..27), filled by make_experts
MOE_LAYERS: dict[int, int] = {}


def sublayers_of_block(pattern: str, block: int) -> list[int]:
    """The checkpoint's layer numbers of a decoder block.

    The checkpoint counts mixers (M, *) and feed-forwards (-, E)
    separately, and vLLM a mixer and the feed-forward after it as one block.
    """
    current = -1
    out = []
    for i, kind in enumerate(pattern):
        current += kind in "M*"
        if current == block:
            out.append(i)
    return out


def dequantize(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """MXFP4 ``[..., K/2]`` (the even element in the low nibble) with E8M0 scales ``[..., K/32]`` to ``[..., K]``."""
    lut = torch.tensor(E2M1, dtype=torch.float32, device=weight.device)
    values = torch.stack((lut[(weight & 0xF).int()], lut[(weight >> 4).int()]), dim=-1)
    values = values.view(*scale.shape, 32) * torch.exp2(scale.float() - 127.0).unsqueeze(-1)
    return values.view(*weight.shape[:-1], -1).to(dtype)


def quantize_mxfp8(x: torch.Tensor) -> torch.Tensor:
    """Quantize and dequantize activations to FP8 (E4M3) with a power-of-two scale per 32 values, as in training."""
    blocks = x.float().view(*x.shape[:-1], -1, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).view_as(x)


class Usage:
    """Counts of the tokens per expert and of the nonzero activations."""

    def __init__(self, path: str) -> None:
        self.path: str = path
        self.tokens: np.ndarray = np.zeros((64, NUM_EXPERTS), dtype=np.int64)
        self.nonzero: np.ndarray = np.zeros((64, 2), dtype=np.float64)
        self.calls: int = 0

    def add(self, layer: int, ids: np.ndarray, nonzero: float, total: int) -> None:
        """Count a call of a block's experts."""
        self.tokens[layer] += np.bincount(ids[ids >= 0].ravel(), minlength=NUM_EXPERTS)
        self.nonzero[layer] += (nonzero, total)
        self.calls += 1
        if self.calls % 28 == 0:
            self.save()

    def save(self) -> None:
        """Write the counts."""
        tmp = self.path + ".tmp.npz"
        np.savez(tmp, tokens=self.tokens, nonzero=self.nonzero)
        Path(tmp).replace(self.path)


#: Whether the experts are computed by the reference
REFERENCE: bool = os.environ.get("NEMOCHONK_REFERENCE", "0") == "1"


@functools.cache
def checkpoint(root: str) -> Checkpoint:
    """The opened checkpoint in a directory."""
    return Checkpoint(os.environ.get("NEMOCHONK_CHECKPOINT") or root)


@functools.cache
def usage_log() -> Usage | None:
    """The reference's counts, if they are wanted."""
    path = os.environ.get("NEMOCHONK_USAGE")
    return Usage(path) if REFERENCE and path else None


#: The model's token embedding (VocabParallelEmbedding), set by the patched model, moved to RAM at the first step
EMBEDDING: Any = None
#: The models (the target and the MTP drafter) whose dense layers are converted to int8 at the first step (agx_int8.py)
MODELS: list[Any] = []
#: The experts' modules by block number
LAYERS: dict[int, OffloadedExperts] = {}


@functools.cache
def offload() -> Any:
    """The fast kernels, set up for all blocks at the first call (after all models are built)."""
    from vllm.distributed import get_tp_group  # noqa: PLC0415
    from vllm.models.mistral.mistral_large5.nvidia import agx_ampere, agx_int8, agx_offload, agx_push  # noqa: PLC0415  # pyrefly: ignore[missing-import]
    if agx_push.install(get_tp_group().device_communicator) is not None:
        logging.getLogger("vllm.nemochonk").warning("Decode steps write their all-reduces into the other GPU's memory")
    path = Path(os.environ.get("NEMOCHONK_RANKINGS") or agx_ampere.DIRECTORY / "rankings.json")
    rankings = {int(b): experts for b, experts in json.loads(path.read_text()).items()} if path.exists() else {}
    if EMBEDDING is not None:
        agx_ampere.embedding_to_ram(EMBEDDING)
    if agx_int8.enabled():
        for model in MODELS:
            layers, saved = agx_int8.convert(model)
            logging.getLogger("vllm.nemochonk").warning("int8 weights: %d layers of %s, %.2f GiB less VRAM", layers,
                                                        type(model).__name__, saved / 2**30)
    return agx_offload.Offload(
        {b: [[m.ckpt.tensor(f"{m.prefix}.{e}.{name}") for name, _ in PARTS] for e in range(NUM_EXPERTS)]
         for b, m in LAYERS.items()},
        {b: rankings.get(b, list(range(NUM_EXPERTS))) for b in LAYERS},
        {m.experts.layer: (m.gate, m.router_biases) for model in MODELS for m in model.modules()
         if isinstance(getattr(m, "experts", None), OffloadedExperts) and m.experts.layer < len(MOE_LAYERS)})


def step() -> None:
    """Called by the patched model after each step (compute_logits, outside the CUDA graphs)."""
    if offload.cache_info().currsize and not torch.cuda.is_current_stream_capturing():
        offload().after_step()


class OffloadedExperts(nn.Module):
    """The routed experts of one MoE block, with their weights outside the VRAM."""

    def __init__(self, *, root: str, prefix: str, layer: int, router: Callable[..., tuple[torch.Tensor, torch.Tensor]],
                 top_k: int) -> None:
        super().__init__()
        self.layer: int = layer
        self.top_k: int = top_k
        self.router: Callable[..., tuple[torch.Tensor, torch.Tensor]] = router
        self.prefix: str = prefix
        self.ckpt: Checkpoint = checkpoint(root)
        self.act_quant: bool = os.environ.get("NEMOCHONK_ACT_QUANT", "0") == "1"
        LAYERS[layer] = self

    def load(self, experts: list[int], device: torch.device) -> list[torch.Tensor]:
        """The four tensors of PARTS of some experts, stacked, on the GPU."""
        out = []
        for name, shape in PARTS:
            host = torch.empty((len(experts), *shape), dtype=torch.uint8, pin_memory=True)
            view = host.numpy()
            for i, e in enumerate(experts):
                view[i] = self.ckpt.tensor(f"{self.prefix}.{e}.{name}")
            out.append(host.to(device))
        return out

    def begin(self, hidden_states: torch.Tensor, router_logits: torch.Tensor,
              router_input: torch.Tensor | None = None,
              epilogue: Callable[[torch.Tensor], torch.Tensor | None] | None = None) -> Any:
        """Route the tokens, and start the cold experts: the CPU's and the Radeon VII's, the copies of a prompt chunk.

        The routed experts of a block read the block's input (the latent MoE's shortcut), so they can start before this
        GPU computes the block's mixer and shared experts. finish() returns the sum. The
        next block's experts are predicted from router_input, the router's input (agx_offload.py). epilogue: what the
        block does with the sum, for finished().
        """
        weights, ids = self.router(hidden_states, router_logits, self.top_k, True)
        if REFERENCE:
            return hidden_states, weights, ids
        sent = offload().begin(self.layer, hidden_states, weights, ids, epilogue)
        if router_input is not None:
            offload().predict(self.layer, router_input)
        return sent

    def advance(self, sent: Any) -> Any:
        """Compute some of a prompt chunk's experts now (agx_offload.py), instead of all in finish()."""
        return sent if REFERENCE else offload().advance(sent)

    def finished(self, sent: Any) -> torch.Tensor | None:
        """The epilogue of the sum, if it has been computed next to the mixer (agx_offload.py). Else: finish()."""
        return None if REFERENCE else offload().finished(sent)

    def finish(self, sent: Any) -> torch.Tensor:
        """The weighted sum of the routed experts of each token, from what begin() returned."""
        return self.compute(*sent) if REFERENCE else offload().finish(sent)

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        """The weighted sum of the routed experts of each token."""
        weights, ids = self.router(hidden_states, router_logits, self.top_k, True)
        return self.compute(hidden_states, weights, ids)

    def compute(self, hidden_states: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """The weighted sum of the experts ids of each token."""
        if not REFERENCE:
            return offload().forward(self.layer, hidden_states, weights, ids)
        x = hidden_states.float()
        if self.act_quant:
            x = quantize_mxfp8(x)
        out = torch.zeros_like(x)
        host_ids = ids.cpu().numpy()
        used = np.unique(host_ids[host_ids >= 0]).tolist()
        usage, nonzero, total = usage_log(), 0.0, 0
        for start in range(0, len(used), GROUP):
            group = used[start:start + GROUP]
            w1, s1, w2, s2 = self.load(group, x.device)
            for i, e in enumerate(group):
                token, k = torch.nonzero(ids == e, as_tuple=True)
                h = x[token] @ dequantize(w1[i], s1[i], torch.float32).T
                # The rounding to BF16 before the square is the fork's (clamped_relu2).
                h = torch.relu((CLAMP * torch.tanh(h / CLAMP)).to(torch.bfloat16)).square().float()
                if usage is not None:
                    nonzero += float((h != 0).sum())
                    total += h.numel()
                if self.act_quant:
                    h = quantize_mxfp8(h)
                y = h @ dequantize(w2[i], s2[i], torch.float32).T
                out.index_add_(0, token, y * weights[token, k].unsqueeze(1))
        if usage is not None:
            usage.add(self.layer, host_ids, nonzero, total)
        return out.to(hidden_states.dtype)


_EXPERT_TENSOR: re.Pattern[str] = re.compile(r"(?:^|\.)(?:mtp_)?layers\.\d+\.experts\.\d+\.w[12]\.")


def enabled() -> bool:
    """Whether the routed experts are kept outside the VRAM (``NEMOCHONK_OFFLOAD``, on by default)."""
    return os.environ.get("NEMOCHONK_OFFLOAD", "1") == "1"


def overlap() -> bool:
    """Whether the cold experts are started before the block's mixer (``NEMOCHONK_OVERLAP``, on by default)."""
    return enabled() and os.environ.get("NEMOCHONK_OVERLAP", "1") == "1"


def skips(name: str) -> bool:
    """Whether vLLM's weight loader leaves out a tensor of the checkpoint, as it is a routed expert's."""
    return enabled() and _EXPERT_TENSOR.search(name) is not None


def make_experts(*, vllm_config: Any, config: Any, prefix: str, is_mtp: bool,
                 router: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None) -> OffloadedExperts | None:
    """The experts of the MoE block with this module prefix, or None if they are not offloaded."""
    if not enabled():
        return None
    if router is None:
        raise ValueError("The offloaded experts need the sigmoid router")
    if config.n_routed_experts != NUM_EXPERTS or config.moe_latent_size != LATENT \
            or config.moe_intermediate_size != HIDDEN or config.activation_tanh_clamp_scale != CLAMP:
        raise ValueError("The offloaded experts support only Mistral 5 Nano")
    from vllm.models.mistral.mistral_large5.nvidia import agx_offload  # noqa: PLC0415  # pyrefly: ignore[missing-import]

    agx_offload.PROMPT_INTERVAL = vllm_config.scheduler_config.prefill_schedule_interval
    root = vllm_config.model_config.model_weights or vllm_config.model_config.model
    if is_mtp:
        layer, name = len(MOE_LAYERS), "mtp_layers.0.experts"
    else:
        match = re.search(r"layers\.(\d+)\.mlp$", prefix)
        if match is None:
            raise ValueError(f"No layer number in {prefix}")
        # The experts are stored with the number of the block's mixer or of its feed-forward.
        sublayer = next(i for i in sublayers_of_block(config.hybrid_layer_pattern, int(match[1]))
                        if f"layers.{i}.experts.0.w1.weight" in checkpoint(root).weight_map)
        layer = MOE_LAYERS.setdefault(sublayer, len(MOE_LAYERS))
        name = f"layers.{sublayer}.experts"
    return OffloadedExperts(root=root, prefix=name, layer=layer, router=router, top_k=config.num_experts_per_tok)
