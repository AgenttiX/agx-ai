# SPDX-License-Identifier: Apache-2.0
"""agx-ai: W4A8 linear layers with DP4A for Intel GPUs without XMX (w4a8.cl), the XPU counterpart of dp4a_w4a8.py.

vLLM's XPU kernel for int4 weights (oneDNN's int4_gemm_w4a16) reads the weights at 14-51 GB/s for one token and at
3-5 GB/s for 3 tokens on Meteor Lake's iGPU, and multiplies prompts in FP16 at ~2 TFLOPS. These kernels use the same
q4_0 weight blocks and q8_1 activations as dp4a_w4a8.py, with int8 dot products (DP4A). Selected for symmetric int4
weights with a group size of 32, 64 or 128 on XPU with VLLM_XPU_W4A8=1 (the default in this image).
"""

import os
from typing import cast

import torch
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearKernel,
    MPLinearLayerConfig,
    _shallow_copy,  # pyrefly: ignore[missing-module-attribute]
)
from vllm.model_executor.parameter import BasevLLMParameter, permute_param_layout_
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

from . import ocl

ENABLED = os.environ.get("VLLM_XPU_W4A8", "1") == "1"
# Output rows per subgroup of the GEMV.
GEMV_ROWS = int(os.environ.get("VLLM_XPU_W4A8_GEMV_ROWS", "2"))
GEMV_LWS = int(os.environ.get("VLLM_XPU_W4A8_GEMV_LWS", "64"))
GEMV_MAX_M = 8
# The fewest rows of a prefill step (ocl.prefill, for its periodic waits). Not GEMV_MAX_M: Qwen4-35B-A3B's PLE layer
# multiplies 16 rows per token (one per n-gram head) in decoding, and the waits of ocl.launch cost it 13 % of the time.
PREFILL_MIN_M = 128
# Tile of a GEMM work-item (16 subgroups: 16 * TM rows x 16 * TN columns per work-group).
GEMM_TM = int(os.environ.get("VLLM_XPU_W4A8_TM", "8"))
GEMM_TN = int(os.environ.get("VLLM_XPU_W4A8_TN", "2"))


def quantize_q8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize x [M, K] fp16 or bf16 (rows may be strided) to int8 [M, K] and (d, d * sum) float32 [M, K / 32, 2]."""
    m, k = x.shape
    qa = torch.empty((m, k), dtype=torch.int8, device=x.device)
    ds = torch.empty((m, k // 32, 2), dtype=torch.float32, device=x.device)
    k_id = ocl.kernel("w4a8.cl", "quantize_q8", ocl.dtype_opt(x))
    ocl.launch(k_id, [k // 2, m], [16, 1], [x, x.stride(0), qa, ds, k])
    return qa, ds


def linear_impl(x: torch.Tensor, wq: torch.Tensor, wd: torch.Tensor) -> torch.Tensor:
    """Multiply x [M, K] fp16 or bf16 by the q4_0 weights [N, K / 32, 4] int32 with scales [N, K / G] fp16.

    G is the group size (32, 64 or 128). Returns [M, N] in x's dtype.
    """
    m, k = x.shape
    n = wq.shape[0]
    ocl.prefill = m >= PREFILL_MIN_M
    if 0 < m <= GEMV_MAX_M:
        return gemv(x, m, wq, wd)
    if x.stride(1) != 1:
        x = x.contiguous()
    qa, ds = quantize_q8(x)
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    tm, tn = GEMM_TM, GEMM_TN
    k_id = ocl.kernel("w4a8.cl", "gemm", f"-DTM={tm} -DTN={tn} {_group_opts(k // 32 // wd.shape[1], x)}")
    bm, bn = 16 * tm, 16 * tn
    ocl.launch(k_id, [(n + bn - 1) // bn * 256, (m + bm - 1) // bm], [256, 1], [wq, wd, qa, ds, y, n, m, n, k])
    return y


def _group_opts(gr: int, x: torch.Tensor) -> str:
    """Build options: the blocks of 32 per scale (1 for a group size of 32, 4 for 128) and the activations' dtype."""
    return f"-DGR={gr} {ocl.dtype_opt(x)}"


# The kernels of gemv() by rows, blocks per scale and dtype.
_gemv_kernels: dict[tuple[int, int, torch.dtype], tuple[int, int]] = {}


def gemv(x: torch.Tensor, m: int, wq: torch.Tensor, wd: torch.Tensor) -> torch.Tensor:
    """linear_impl for x [..., K] of up to GEMV_MAX_M rows in all (m): [..., N], in one call of ocl.cpp.

    Decoding is limited by the host's time per launch, and Python's part was the larger one.
    """
    key = (m, x.shape[-1] // 32 // wd.shape[1], x.dtype)
    kernels = _gemv_kernels.get(key)
    if kernels is None:
        opts = f"-DMR={1 << (m - 1).bit_length()} -DR={GEMV_ROWS} {_group_opts(key[1], x)}"
        kernels = (ocl.kernel("w4a8.cl", "quantize_q8", ocl.dtype_opt(x)), ocl.kernel("w4a8.cl", "gemv", opts))
        _gemv_kernels[key] = kernels
    return ocl.ext().linear_w4a8(*kernels, x, wq, wd, GEMV_ROWS, GEMV_LWS)


@torch.library.custom_op("agx::xpu_w4a8_linear", mutates_args=())
def xpu_w4a8_linear(x: torch.Tensor, wq: torch.Tensor, wd: torch.Tensor) -> torch.Tensor:
    """Multiply x [M, K] (fp16 or bf16) by the q4_0 weights [N, K / 32, 4], scales [N, K / G]: [M, N], x's dtype."""
    return linear_impl(x, wq, wd)


@xpu_w4a8_linear.register_fake
def _(x, wq, wd):
    return x.new_empty((x.shape[0], wq.shape[0]))


def repack_q4_0(packed: torch.Tensor, rows_per_chunk: int = 8192) -> torch.Tensor:
    """compressed-tensors int4 [N, K / 8] int32 -> q4_0 blocks [N, K / 32, 4] int32 (see dp4a_w4a8.py)."""
    n, k8 = packed.shape
    out = torch.empty((n, k8 // 4, 4), dtype=torch.int32, device=packed.device)
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    for a in range(0, n, rows_per_chunk):
        p = packed[a : a + rows_per_chunk]
        vals = ((p.unsqueeze(-1) >> shifts) & 15).to(torch.uint8).reshape(p.shape[0], k8 // 4, 2, 16)
        out[a : a + rows_per_chunk] = (vals[:, :, 0] | (vals[:, :, 1] << 4)).contiguous().view(torch.int32)
    if out.device.type == "xpu":
        # Without this, the last chunk of the 262144-row lm_head of Gemma 4 26B-A4B (8192 rows) was missing from out
        # with Level Zero's batched command lists (UR_L0_USE_IMMEDIATE_COMMANDLISTS=0), every time: those tokens got
        # high logits. torch.xpu.synchronize() was not enough; reading a value of the result back is.
        out[-1, -1, -1].item()
    return out


class XpuW4A8LinearKernel(MPLinearKernel):
    """Linear layers with symmetric int4 weights (group size 32, 64 or 128) on the DP4A kernels of w4a8.cl (XPU)."""

    @classmethod
    def get_min_capability(cls) -> int:
        """No compute capability on XPU."""
        return -1

    @classmethod
    def can_implement(cls, config: MPLinearLayerConfig) -> tuple[bool, str | None]:
        """Whether the layer is supported, and why not."""
        c = config
        k, n = c.partition_weight_shape
        checks = [
            (ENABLED, "disabled with VLLM_XPU_W4A8=0"),
            (current_platform.is_xpu(), "XPU only"),
            (c.weight_type == scalar_types.uint4b8 and not c.zero_points, "only symmetric int4 weights (uint4b8)"),
            (c.group_size in (32, 64, 128), "only a group size of 32, 64 or 128"),
            (c.act_type in (torch.float16, torch.bfloat16), "only float16 or bfloat16 activations"),
            (k % 64 == 0 and n % 16 == 0, "the input features must be a multiple of 64 and the output features of 16"),
        ]
        for ok, reason in checks:
            if not ok:
                return False, reason
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Repack the weights into q4_0 blocks and the scales to fp16."""

        def transform_w_q(x: BasevLLMParameter) -> torch.Tensor:
            permute_param_layout_(x, input_dim=1, output_dim=0, packed_dim=1)
            return repack_q4_0(x.data.contiguous())

        def transform_w_s(x: BasevLLMParameter) -> torch.Tensor:
            permute_param_layout_(x, input_dim=1, output_dim=0)
            return x.data.to(torch.float16).contiguous()

        # New parameters instead of _transform_param(): its replace_parameter() copies the repacked weights back into
        # the loaded storage (_in_own_storage), which with the 262144-row lm_head of Gemma 4 E2B on Meteor Lake's
        # iGPU corrupted the host heap ("corrupted double-linked list", segfaults in Level Zero's executeCommandList)
        # and left wrong lm_head weights (garbage text) in most runs. The cause was not isolated: the same copy in a
        # standalone script was fine. The parameters keep their weight loader.
        for name, transform in ((self.w_q_name, transform_w_q), (self.w_s_name, transform_w_s)):
            old = getattr(layer, name)
            # _shallow_copy() is typed as returning a Tensor, but it keeps the class of the parameter.
            new = torch.nn.Parameter(transform(cast(BasevLLMParameter, _shallow_copy(old))).data, requires_grad=False)
            if hasattr(old, "weight_loader"):
                new.weight_loader = old.weight_loader  # type: ignore[attr-defined]
            setattr(layer, name, new)

    def apply_weights(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        """The layer's output for x."""
        w_q, w_s, _ = self._get_weight_params(layer)
        rows = x.numel() // x.shape[-1]
        compiling = torch.compiler.is_compiling()
        if 0 < rows <= GEMV_MAX_M and not compiling:
            ocl.prefill = False
            out = gemv(x, rows, w_q, w_s)
        else:
            # The custom op is for torch.compile: its dispatch costs more host time than a launch.
            linear = xpu_w4a8_linear if compiling else linear_impl
            out = linear(x.reshape(-1, x.shape[-1]), w_q, w_s).reshape((*x.shape[:-1], w_q.shape[0]))
        if bias is not None:
            out.add_(bias)
        return out
