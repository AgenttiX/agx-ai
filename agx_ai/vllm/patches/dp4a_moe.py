# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: ARG002, PT018  (vLLM's interface of the experts; kept close to vLLM's style)
"""agx-ai patch: int4 MoE experts with dp4a for NVIDIA GPUs without usable tensor cores (e.g. the T550, TU117).

Opt-in with VLLM_DP4A_W4A8=1, like the dense dp4a kernel (model_executor/kernels/linear/mixed_precision/dp4a_w4a8.py,
which has the CUDA kernels). Symmetric int4 experts with a group size of 32 (e.g. Gemma 4 26B-A4B QAT in
compressed-tensors format), repacked into llama.cpp's q4_0 block layout by the DP4A backend of
fused_moe/oracle/int_wna16.py; the activations are quantized to int8 per block of 32 values. Marlin and Triton
use tensor-core instructions (mma.sync), which run at ~0.4 TFLOPS on the TU117; dp4a runs at ~11 TOPS.
"""

from typing import ClassVar

import torch
from vllm.model_executor.kernels.linear.mixed_precision.dp4a_w4a8 import (
    _ENABLED,
    CPU_MOE,
    _load_ext,
    cpu_moe_max_tokens,
    dp4a_w4a8_moe,
    dp4a_w4a8_moe_cpu,
    dp4a_w4a8_moe_dma,
    is_host_memory,
    moe_block_size,
    repack_q4_0,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonWNA16Experts
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey, kInt4Static32
from vllm.platforms import current_platform

_ACT = {MoEActivation.SILU: 0, MoEActivation.GELU: 1, MoEActivation.GELU_TANH: 2}


class Dp4aWNA16Experts(TritonWNA16Experts):
    """W4A16 experts (computed as W4A8) on the dp4a kernels.

    The weights are [E, N, K / 8] int32 in q4_0 blocks, the scales [E, N, K / 32] fp16 (the shapes of the
    compressed-tensors checkpoint).

    With the experts in host memory (UVA offloading), decode steps of up to 4 tokens copy the selected experts to the
    GPU with the copy engines (dp4a_w4a8_moe_dma), which reads the expert ids back to the host once per layer: such
    steps cannot be captured in CUDA graphs (cudagraph_mode NONE); during a capture, the zero-copy GEMV is used.
    With VLLM_DP4A_CPU_MOE=1, such steps compute the selected experts on the CPU instead (dp4a_w4a8_moe_cpu), straight
    from the pinned host memory, which the CPU reads faster than PCIe carries it on e.g. a laptop's x4 link. That op
    is asynchronous (a CUDA host function between two copies), so it needs no host sync and can be captured in CUDA
    graphs. So are small prefills of up to VLLM_DP4A_CPU_MOE_MAX_TOKENS tokens (default 96), e.g. a chat's next turn,
    for which the GPU path would copy all experts over PCIe.
    """

    _host_experts: ClassVar[dict[int, bool]] = {}

    def _experts_in_host_memory(self, w: torch.Tensor) -> bool:
        ptr = w.data_ptr()
        if ptr not in self._host_experts:
            self._host_experts[ptr] = is_host_memory(w)
        return self._host_experts[ptr]

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        """Smaller than TritonExperts' [M, topk, max(N, K)] each (2 x 92 MB for 2048 tokens of Gemma 4 26B-A4B).

        workspace13 holds only the activation output, workspace2 the first GEMM's output and then the FP32 sum of the
        second, or for the copy-engine decode path (up to 4 tokens) its [M * topk, K] output.
        """
        act_n = self.adjust_N_for_activation(N, activation)
        ws2 = topk * max(N, K) if M <= 4 else max(topk * N, 2 * K)
        return (M, topk, act_n), (M, ws2), (M, K)

    @staticmethod
    def _supports_current_device() -> bool:
        if not _ENABLED or not current_platform.is_cuda():
            return False
        return current_platform.has_device_capability(61)  # dp4a

    @staticmethod
    def _supports_quant_scheme(weight_key: QuantKey | None, activation_key: QuantKey | None) -> bool:
        return activation_key is None and weight_key == kInt4Static32

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in (MoEActivation.SILU, MoEActivation.GELU, MoEActivation.GELU_TANH)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """The experts' output for hidden_states into output (CPU, copy-engine or GPU path, see the class)."""
        assert hidden_states.dtype == torch.float16 and hidden_states.dim() == 2
        E, M, N, K, top_k = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        if global_num_experts == -1:
            global_num_experts = E
        host = self._experts_in_host_memory(w1)
        if (
            CPU_MOE
            and host
            and cpu_moe_max_tokens() >= M
            and activation in _ACT
            and expert_map is None
            and not apply_router_weight_on_input
        ):
            dp4a_w4a8_moe_cpu(hidden_states.contiguous(), w1, self.w1_scale, w2, self.w2_scale,
                              topk_ids.to(torch.int32), topk_weights.float().contiguous(), output, _ACT[activation])
            return

        block_size = moe_block_size(M, top_k, E)
        num_align_experts = E if expert_map is None else global_num_experts
        sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, block_size, num_align_experts, expert_map)

        if (
            block_size <= 4
            and activation in _ACT
            and not apply_router_weight_on_input
            and host
            and not torch.cuda.is_current_stream_capturing()
        ):
            cache3 = _resize_cache(workspace2, (M * top_k, K))
            tw = topk_weights.reshape(-1).float().contiguous()
            dp4a_w4a8_moe_dma(hidden_states, w1, self.w1_scale, w2, self.w2_scale, cache3, sorted_ids, expert_ids,
                              num_post, tw, top_k, block_size, _ACT[activation])
            self.moe_sum(cache3.view(M, top_k, K), output)
            return

        # The second GEMM adds the top_k slots of each token to acc in FP32 (no [M * top_k, K] buffer for moe_sum).
        # cache1 and acc share workspace2, cache1 is consumed by the activation first.
        cache1 = _resize_cache(workspace2, (M * top_k, N))
        act_n = self.adjust_N_for_activation(N, activation)
        cache2 = _resize_cache(workspace13, (M * top_k, act_n))

        dp4a_w4a8_moe(hidden_states, w1, self.w1_scale, cache1, sorted_ids, expert_ids, num_post, None, top_k,
                      block_size)
        self.activation(activation, cache2, cache1)
        acc = workspace2.view(-1)[: 2 * M * K].view(torch.float32).view(M, K).zero_()
        tw = None if apply_router_weight_on_input else topk_weights.reshape(-1).float().contiguous()
        dp4a_w4a8_moe(cache2, w2, self.w2_scale, acc, sorted_ids, expert_ids, num_post, tw, 1, block_size, top_k)
        output.copy_(acc)


def process_weights_dp4a(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    None,
    None,
    None,
    None,
]:
    """The weights of the DP4A backend of fused_moe/oracle/int_wna16.py.

    The N-first compressed-tensors int4 weights [E, N, K / 8] int32 repacked into llama.cpp's q4_0 blocks (same shape),
    the group scales [E, N, K / 32] in fp16. With UVA offloading the inputs are in host memory and the results new GPU
    tensors, which the loader offloads again (model_loader/utils.py).
    """
    def repack(w: torch.Tensor) -> torch.Tensor:
        e, n, k8 = w.shape
        return repack_q4_0(w.reshape(e * n, k8)).view(e, n, k8)

    _load_ext()
    return (
        repack(w13),
        repack(w2),
        w13_scale.to(torch.float16).contiguous(),
        w2_scale.to(torch.float16).contiguous(),
        None,
        None,
        None,
        None,
    )
