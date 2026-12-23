# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415, PLW0603  (runs inside vLLM: a lazy import of the JIT loader, module state)
"""agx-ai patch: W4A8 linear layers with dp4a for NVIDIA GPUs without usable tensor cores (e.g. the T550, TU117).

Opt-in with VLLM_DP4A_W4A8=1. Symmetric int4 weights with a group size of 32 (e.g. Google's Gemma 4 QAT checkpoints
in compressed-tensors format) are repacked into llama.cpp's q4_0 block layout, and the activations are quantized per
row and block of 32 values to int8 (like llama.cpp's q8_1), so that the products are int8 dot products (dp4a, four
multiply-adds per instruction at the FP32 rate). The CUDA kernels (dp4a_w4a8.cu next to this file) are compiled on
first use with torch's JIT extension loader (cached in TORCH_EXTENSIONS_DIR), as they are only built for the GPUs
that use them.

The same kernels serve the int4 MoE experts (dp4a_w4a8_moe, used by the DP4A backend of
model_executor/layers/fused_moe/oracle/int_wna16.py): one GEMV/GEMM per expert block of vLLM's moe_align_block_size(),
reading each expert's weights once. With the experts in pinned host memory (UVA offloading), prefill copies them to
the GPU in groups with the copy engines (see dp4a_w4a8.cu), and decode either copies the selected experts or, with
VLLM_DP4A_CPU_MOE=1, computes them on the CPU (dp4a_w4a8_cpu.cpp).
"""

import logging
import os
from pathlib import Path
import threading

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import MPLinearKernel, MPLinearLayerConfig
from vllm.model_executor.parameter import BasevLLMParameter, permute_param_layout_
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

logger: logging.Logger = init_logger(__name__)

_ENABLED = os.environ.get("VLLM_DP4A_W4A8", "0") == "1"
# Decode steps of MoE experts in pinned host memory on the CPU instead of copying them to the GPU, and prefills split
# between the CPU and the GPU (VLLM_DP4A_CPU_MOE_SPLIT, default 1; batches of up to VLLM_DP4A_CPU_MOE_MAX_TOKENS, see
# dp4a_w4a8_cpu.cpp); threads: VLLM_DP4A_CPU_MOE_THREADS (default 4) or VLLM_DP4A_CPU_MOE_CPUS (a list to pin to).
CPU_MOE = os.environ.get("VLLM_DP4A_CPU_MOE", "0") == "1"
_cpu_moe_max_tokens: int | None = None


def cpu_moe_max_tokens() -> int:
    """The largest batch with a CPU share (VLLM_DP4A_CPU_MOE_MAX_TOKENS, read by the extension)."""
    global _cpu_moe_max_tokens
    if _cpu_moe_max_tokens is None:
        _cpu_moe_max_tokens = int(_load_ext().cpu_moe_max_tokens())
    return _cpu_moe_max_tokens


def cpu_moe_split(num_tokens: int, num_experts: int, w13: torch.Tensor) -> int:
    """The GPU's share of a batch, experts [0, n_g), the CPU's being the rest (0: all on the CPU, E: all on the GPU).

    Balanced by the extension from the measured speeds of both and the recent load of the layer's experts (w13 is the
    layer's gate/up weights, dp4a_w4a8_cpu.cpp).
    """
    return int(_load_ext().cpu_moe_split(num_tokens, num_experts, w13.data_ptr()))


# The QSA decode attention of Qwen4Exp on the CPU for a KV cache in pinned host memory (kv_cache_host), through the
# mailbox of the CPU MoE (dp4a_w4a8_cpu.cpp; models/qwen4_exp/nvidia/qsa.py of v0.34.patch). VLLM_QSA_CPU_DECODE=0 keeps
# it on the GPU.
QSA_CPU_DECODE = os.environ.get("VLLM_QSA_CPU_DECODE", "1") == "1"


def qsa_decode_cpu(
    qi: torch.Tensor,
    ckc: torch.Tensor,
    ctab: torch.Tensor,
    visible: torch.Tensor,
    pos: torch.Tensor,
    q: torch.Tensor,
    gate: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    mtab: torch.Tensor,
    out: torch.Tensor,
    score_scale: float,
    output_scale: float,
    topk_blocks: int,
    ratio: int,
) -> None:
    """One query row's QSA attention on the CPU into out [1, H, D], asynchronously on the current stream.

    qi [1, IH, ID]: the indexer's query; ckc: its compressed key cache [blocks, page, 1, ID] (pinned host memory), FP16
    or FP8 E4M3 as uint8 (indexer_kv_dtype "fp8");
    ctab: its block table (row 0); visible: the complete compressed blocks visible to the row; pos: the row's
    position; q, gate [1, H, D] fp16; kc, vc: the FP8 K/V caches [blocks, page, KVH, D] as uint8 (pinned host memory),
    or NVFP4 ones [blocks, page, KVH, D / 2 + D / 16] (Qwen4's QAT format, decoded exactly);
    mtab: their block table (row 0). score_scale: the softmax scale x log2(e) x the K scale x 256 (FP8 bytes decoded
    x 2^-8; NVFP4: the softmax scale x log2(e)); output_scale: the V scale x 256 (NVFP4: 1).
    topk_blocks: the compressed blocks to attend to (2048 tokens / ratio).
    """
    _load_ext().qsa_decode_cpu(
        qi, ckc, ctab, visible, pos, q, gate, kc, vc, mtab, out, score_scale, output_scale, topk_blocks, ratio
    )


_ext = None
_ext_lock = threading.Lock()


def _load_ext():
    """The compiled CUDA and CPU kernels (compiled on the first call)."""
    global _ext
    with _ext_lock:
        if _ext is None:
            from torch.utils.cpp_extension import load

            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}"
            here = Path(__file__).resolve().parent
            logger.info("Compiling the dp4a W4A8 kernels for sm_%s (cached in TORCH_EXTENSIONS_DIR)", arch)
            # The CPU MoE kernels (dp4a_w4a8_cpu.cpp) for this machine's CPU (AVX2 / AVX-VNNI), as they run where
            # they are compiled.
            _ext = load(
                name=f"agx_dp4a_w4a8_sm{arch}",
                sources=[str(here / "dp4a_w4a8.cu"), str(here / "dp4a_w4a8_cpu.cpp")],
                extra_cflags=["-O3", "-march=native"],
                extra_cuda_cflags=["-O3", "--use_fast_math", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
            )
    return _ext


_compiled_early = False


def compile_kernels_early() -> None:
    """Compile the JIT kernels that the model will use, before its weights fill the RAM (once per process).

    With the experts in pinned host memory, nvcc can otherwise run out of memory, or thrash for hours (e.g. after an
    update of the image, whose newer sources invalidate the cache in TORCH_EXTENSIONS_DIR).
    """
    global _compiled_early
    if _compiled_early:
        return
    _compiled_early = True
    _load_ext()
    if os.environ.get("VLLM_CUDA_CORE_ATTN", "0") == "1":
        from vllm.v1.attention.ops import attn_i8  # pyrefly: ignore[missing-import]

        attn_i8._load()  # noqa: SLF001
    config = get_current_vllm_config_or_none()
    if config is None or config.model_config is None:
        return
    text = config.model_config.hf_text_config
    model_types = tuple(getattr(c, "model_type", "") for c in (text, config.model_config.hf_config))
    from vllm.model_executor.models import cc_tower  # pyrefly: ignore[missing-import]

    if cc_tower.enabled() or cc_tower.linear_enabled(model_types):
        cc_tower._load_ext()  # noqa: SLF001
    if "linear_attention" in (getattr(text, "layer_types", None) or ()):
        from vllm.model_executor.layers.mamba.ops import gdn_rec  # pyrefly: ignore[missing-import]

        if gdn_rec.ENABLED:
            gdn_rec._load()  # noqa: SLF001
    if any(t.startswith("qwen4_exp") for t in model_types):
        from vllm.models.qwen4_exp.nvidia import ple_rows  # pyrefly: ignore[missing-import]
        from vllm.v1.attention.ops import qsa_cc  # pyrefly: ignore[missing-import]

        if ple_rows.ENABLED:
            ple_rows._load()  # noqa: SLF001
        if (qsa_cc.ENABLED or qsa_cc.INDEX_ENABLED) and qsa_cc.cuda_cores_only(torch.cuda.current_device()):
            qsa_cc._load()  # noqa: SLF001


@torch.library.custom_op("agx::dp4a_w4a8_linear", mutates_args=())
def dp4a_w4a8_linear(x: torch.Tensor, wq: torch.Tensor, wd: torch.Tensor) -> torch.Tensor:
    """The activations x [M, K] fp16 times the q4_0 weights [N, K / 32, 4] and scales [N, K / 32]: [M, N] fp16."""
    return _load_ext().w4a8_linear(x, wq, wd)


@dp4a_w4a8_linear.register_fake
def _(x, wq, wd):
    return x.new_empty((x.shape[0], wq.shape[0]))


@torch.library.custom_op("agx::dp4a_hc_up_mix", mutates_args=())
def dp4a_hc_up_mix(lowrank: torch.Tensor, xn: torch.Tensor, wq: torch.Tensor, wd: torch.Tensor) -> torch.Tensor:
    """Qwen4Exp's hyper-connection mix of one token: hc_gate_mix(xn, up(hc_silu(lowrank))) in one kernel.

    lowrank [1, >= 256] fp16 (the low-rank part of the down projection's output, before hc_silu), xn [1, N] fp16, the
    up projection's q4_0 weights [N, 8, 4] and scales [N, 8]: [1, N / 4] fp16, with 4 streams.
    """
    return _load_ext().w4a8_hc_up_mix(lowrank, xn, wq, wd)


@dp4a_hc_up_mix.register_fake
def _(lowrank, xn, wq, wd):
    return xn.new_empty((1, wq.shape[0] // 4))


@torch.library.custom_op("agx::dp4a_w4a8_moe", mutates_args=("y",))
def dp4a_w4a8_moe(
    x: torch.Tensor,
    wq: torch.Tensor,
    wd: torch.Tensor,
    y: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_post: torch.Tensor,
    tw: torch.Tensor | None,
    a_div: int,
    block_size: int,
    out_div: int = 0,
    e_hi: int = -1,
    silu_mul: bool = False,
) -> None:
    """The int4 experts of the blocks of moe_align_block_size() into y (GEMV or GEMM by block_size).

    With out_div > 0, y is float32 [numel / out_div, N], zeroed, and each slot's row is added to its row id / out_div.
    With e_hi >= 0 (GEMM only), only the experts below e_hi.
    With silu_mul (GEMM only, the gate and up projections [gate; up] of N = 2 I rows), y is [numel, I] fp16 with
    silu(gate) * up, as vLLM's silu_and_mul of the [numel, N] output, without that buffer.
    """
    _load_ext().w4a8_moe(x, wq, wd, y, sorted_ids, expert_ids, num_post, tw, a_div, block_size, out_div, e_hi,
                         silu_mul)


@dp4a_w4a8_moe.register_fake
def _(x, wq, wd, y, sorted_ids, expert_ids, num_post, tw, a_div, block_size, out_div=0, e_hi=-1, silu_mul=False):
    return None


@torch.library.custom_op("agx::dp4a_w4a8_moe_cpu", mutates_args=("out",))
def dp4a_w4a8_moe_cpu(
    x: torch.Tensor,
    w13q: torch.Tensor,
    w13d: torch.Tensor,
    w2q: torch.Tensor,
    w2d: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    act: int,
) -> None:
    """Both layers of the selected experts on the CPU, from pinned host memory, into out."""
    _load_ext().w4a8_moe_cpu(x, w13q, w13d, w2q, w2d, topk_ids, topk_weights, out, act)


@dp4a_w4a8_moe_cpu.register_fake
def _(x, w13q, w13d, w2q, w2d, topk_ids, topk_weights, out, act):
    return None


def dp4a_w4a8_moe_cpu_routed(
    x: torch.Tensor,
    router: torch.Tensor,
    w13q: torch.Tensor,
    w13d: torch.Tensor,
    w2q: torch.Tensor,
    w2d: torch.Tensor,
    out: torch.Tensor,
    top_k: int,
    renormalize: bool,
    act: int,
) -> None:
    """One decode token's routing (router [E, K] fp16: GEMV, softmax, top-k) and its experts on the CPU, into out."""
    _load_ext().w4a8_moe_cpu_routed(x, router, w13q, w13d, w2q, w2d, out, top_k, renormalize, act)


def dp4a_w4a8_moe_cpu_post(
    x: torch.Tensor,
    w13q: torch.Tensor,
    w13d: torch.Tensor,
    w2q: torch.Tensor,
    w2d: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    act: int,
    slot_lo: int,
) -> None:
    """Start the CPU's share of a decode step, the slots k >= slot_lo of each token (capturable, current stream)."""
    _load_ext().w4a8_moe_cpu_post(x, w13q, w13d, w2q, w2d, topk_ids, topk_weights, act, slot_lo)


def dp4a_w4a8_moe_cpu_wait(out: torch.Tensor) -> None:
    """The CPU's share of the decode step of dp4a_w4a8_moe_cpu_post into out [M, K] fp16 (current stream)."""
    _load_ext().w4a8_moe_cpu_wait(out)


def dp4a_w4a8_moe_cpu_split_post(
    x: torch.Tensor,
    w13q: torch.Tensor,
    w13d: torch.Tensor,
    w2q: torch.Tensor,
    w2d: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    act: int,
    e_lo: int,
) -> None:
    """Start the CPU's share of a split batch, the experts from e_lo on (eager only, on the current stream)."""
    _load_ext().w4a8_moe_cpu_split_post(x, w13q, w13d, w2q, w2d, topk_ids, topk_weights, act, e_lo)


def dp4a_w4a8_moe_cpu_split_wait(out: torch.Tensor) -> None:
    """The CPU's share of the split batch into out [M, K] fp16, once ready (on the current stream)."""
    _load_ext().w4a8_moe_cpu_split_wait(out)


@torch.library.custom_op("agx::dp4a_w4a8_moe_dma", mutates_args=("out",))
def dp4a_w4a8_moe_dma(
    x: torch.Tensor,
    w13q: torch.Tensor,
    w13d: torch.Tensor,
    w2q: torch.Tensor,
    w2d: torch.Tensor,
    out: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_post: torch.Tensor,
    tw: torch.Tensor,
    top_k: int,
    block_size: int,
    act: int,
) -> None:
    """Both layers of the selected experts, copied from host memory to the GPU by the copy engines, into out."""
    _load_ext().w4a8_moe_dma(x, w13q, w13d, w2q, w2d, out, sorted_ids, expert_ids, num_post, tw, top_k, block_size, act)


@dp4a_w4a8_moe_dma.register_fake
def _(x, w13q, w13d, w2q, w2d, out, sorted_ids, expert_ids, num_post, tw, top_k, block_size, act):
    return None


def is_host_memory(t: torch.Tensor) -> bool:
    """Whether a CUDA tensor is a UVA view of pinned host memory (UVA weight offloading)."""
    return bool(_load_ext().is_host_memory(t))


def moe_block_size(num_tokens: int, top_k: int, num_experts: int) -> int:
    """Rows per block of dp4a_w4a8_moe: the GEMV for decode (up to 16 tokens), else the GEMM with 64 or 128 rows.

    Pascal takes 64 rows up to 256 rows per expert: there, the 128-row tiles ran at ~0.85 TOPS of padded work and the
    64-row tiles at ~1.17 (MX150, Qwen3.6-35B-A3B, whose 256 experts get only ~68 rows each from a 2176-token chunk),
    and each expert pads half a tile on average.
    """
    if num_tokens <= 4:
        return 1 << (num_tokens - 1).bit_length() if num_tokens > 1 else 1
    if num_tokens <= 16:
        return 8
    rows_64 = 256 if _pascal() else 48
    return 64 if num_tokens * top_k <= rows_64 * num_experts else 128


_is_pascal: bool | None = None


def _pascal() -> bool:
    """Whether the current GPU is older than Volta (compute capability < 7.0)."""
    global _is_pascal
    if _is_pascal is None:
        _is_pascal = torch.cuda.is_available() and torch.cuda.get_device_capability() < (7, 0)
    return _is_pascal


# Weight matrices larger than this are repacked in host memory (Dp4aW4A8LinearKernel.process_weights_after_loading).
_REPACK_ON_GPU_MAX_BYTES = 64 << 20


def repack_q4_0(packed: torch.Tensor, rows_per_chunk: int = 8192, out: torch.Tensor | None = None) -> torch.Tensor:
    """Repack compressed-tensors int4 weights into llama.cpp's q4_0 blocks.

    compressed-tensors int4 [N, K / 8] int32 (value + 8, eight per word along K) -> [N, K / 32, 4] int32 blocks of
    32 values like llama.cpp's q4_0 (byte j: value j in the low nibble, value j + 16 in the high nibble). In chunks of
    rows, as the unpacked values take several bytes per weight (a 262144 x 2560 lm_head would need GiBs at once).
    Into out if given (e.g. a UVA view of pinned host memory), else into a new tensor on packed's device.
    """
    n, k8 = packed.shape
    if out is None:
        out = torch.empty((n, k8 // 4, 4), dtype=torch.int32, device=packed.device)
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    for a in range(0, n, rows_per_chunk):
        p = packed[a : a + rows_per_chunk]
        vals = ((p.unsqueeze(-1) >> shifts) & 15).to(torch.uint8).reshape(p.shape[0], k8 // 4, 2, 16)
        out[a : a + rows_per_chunk] = (vals[:, :, 0] | (vals[:, :, 1] << 4)).contiguous().view(torch.int32)
    return out


class Dp4aW4A8LinearKernel(MPLinearKernel):
    """Linear layers with symmetric int4 weights (group size 32) on the dp4a kernels (VLLM_DP4A_W4A8=1)."""

    @classmethod
    def get_min_capability(cls) -> int:
        """dp4a needs sm_61."""
        return 61  # dp4a

    @classmethod
    def can_implement(cls, config: MPLinearLayerConfig) -> tuple[bool, str | None]:  # noqa: PLR0911
        """Whether the layer is supported, and why not."""
        c = config
        if not _ENABLED:
            return False, "opt-in with VLLM_DP4A_W4A8=1"
        if not current_platform.is_cuda():
            return False, "CUDA only"
        if c.weight_type != scalar_types.uint4b8 or c.zero_points:
            return False, "only symmetric int4 weights (uint4b8)"
        if c.group_size != 32:
            return False, "only a group size of 32"
        if c.act_type != torch.float16:
            return False, "only float16 activations"
        k, n = c.partition_weight_shape
        if k % 64 != 0 or n % 64 != 0:
            return False, "the input and output features must be multiples of 64"
        return True, None

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Compile the JIT kernels already when the model is created (compile_kernels_early)."""
        super().__init__(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]
        compile_kernels_early()

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Repack the weights into q4_0 blocks and the scales to fp16."""
        def transform_w_q(x):
            assert isinstance(x, BasevLLMParameter)
            permute_param_layout_(x, input_dim=1, output_dim=0, packed_dim=1)
            w = x.data
            if not w.is_cuda or w.numel() * w.element_size() <= _REPACK_ON_GPU_MAX_BYTES:
                return repack_q4_0(w.contiguous())
            # A large matrix (e.g. an lm_head with 262144 rows) is repacked in host memory after its GPU copy is
            # freed: on the GPU, both layouts would have to fit at once (2 x 0.35 GiB for Gemma 4 26B-A4B's int4
            # lm_head, more than the 2 GB MX150 of ../vllm-t480 had left).
            device = w.device
            host = w.cpu().contiguous()
            del w
            # x is a shallow copy of the layer's parameter: free the storage of both.
            for param in (x, getattr(layer, self.w_q_name)):
                param.data = param.data.new_empty(0)
            return repack_q4_0(host).to(device)

        def transform_w_s(x):
            assert isinstance(x, BasevLLMParameter)
            permute_param_layout_(x, input_dim=1, output_dim=0)
            return x.data.to(torch.float16).contiguous()

        self._transform_param(layer, self.w_q_name, transform_w_q)
        self._transform_param(layer, self.w_s_name, transform_w_s)
        _load_ext()

    def apply_weights(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        """The layer's output for x."""
        w_q, w_s, _ = self._get_weight_params(layer)
        x_2d = x.reshape(-1, x.shape[-1])
        out = dp4a_w4a8_linear(x_2d, w_q, w_s)
        if bias is not None:
            out.add_(bias)
        return out.reshape((*x.shape[:-1], w_q.shape[0]))
