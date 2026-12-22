# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: ARG002, PT018  (vLLM's interface of the experts; kept close to vLLM's style)
"""agx-ai patch: int4 MoE experts with dp4a for NVIDIA GPUs without usable tensor cores (e.g. the T550, TU117).

Opt-in with VLLM_DP4A_W4A8=1, like the dense dp4a kernel (model_executor/kernels/linear/mixed_precision/dp4a_w4a8.py,
which has the CUDA kernels). Symmetric int4 experts with a group size of 32 (e.g. Gemma 4 26B-A4B QAT in
compressed-tensors format), repacked into llama.cpp's q4_0 block layout by the DP4A backend of
fused_moe/oracle/int_wna16.py; the activations are quantized to int8 per block of 32 values. Marlin and Triton
use tensor-core instructions (mma.sync), which run at ~0.4 TFLOPS on the TU117; dp4a runs at ~11 TOPS.
"""

import os
from typing import Any, ClassVar

import torch
from vllm.model_executor.kernels.linear.mixed_precision.dp4a_w4a8 import (
    _ENABLED,
    CPU_MOE,
    _load_ext,
    cpu_moe_max_tokens,
    cpu_moe_split,
    dp4a_w4a8_moe,
    dp4a_w4a8_moe_cpu,
    dp4a_w4a8_moe_cpu_post,
    dp4a_w4a8_moe_cpu_routed,
    dp4a_w4a8_moe_cpu_split_post,
    dp4a_w4a8_moe_cpu_split_wait,
    dp4a_w4a8_moe_cpu_wait,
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
from vllm.utils.torch_utils import empty_pinned, get_accelerator_view_from_cpu_tensor

_ACT = {MoEActivation.SILU: 0, MoEActivation.GELU: 1, MoEActivation.GELU_TANH: 2}
# Experts in pageable host memory (past VLLM_UVA_PIN_MAX_GB): batches of more tokens than this are computed on the GPU,
# the experts copied over in groups of _PAGEABLE_GROUP; smaller ones on the CPU.
_PAGEABLE_GPU_MIN_TOKENS = int(os.environ.get("VLLM_DP4A_PAGEABLE_GPU_MIN_TOKENS", "256"))
_PAGEABLE_GROUP = 32
# Copy the next group of pageable experts while the current one is computed (_apply_pageable_gpu).
_PAGEABLE_OVERLAP = os.environ.get("VLLM_DP4A_PAGEABLE_OVERLAP", "1") == "1"
# Decode steps of experts in pinned host memory: the GPU computes the first this many of each token's selected experts
# (zero-copy over PCIe) while the CPU computes the others (_apply_slot_split; 0: all on the CPU).
_GPU_SLOTS = int(os.environ.get("VLLM_DP4A_CPU_MOE_GPU_SLOTS", "0"))
# A decode token with its experts on the CPU: the router's GEMV, the top-k and the post to the CPU in one kernel
# (Dp4aWNA16Experts.routed_decode).
_ROUTE = os.environ.get("VLLM_DP4A_CPU_MOE_ROUTE", "1") == "1"
# The GEMM of a prefill chunk computes silu(gate) * up in its epilogue (dp4a_w4a8_moe's silu_mul): no [M * top_k, N]
# FP16 buffer for the gate and up outputs (51 MiB for 3264 tokens of Qwen4-35B-A3B) and no activation kernel.
_SILU_MUL = os.environ.get("VLLM_DP4A_MOE_SILU_MUL", "1") == "1"


def _silu_mul_gemm(M: int, top_k: int, E: int, N: int, activation: MoEActivation) -> bool:
    """Whether a batch of M tokens takes the GEMM path with the fused activation (Dp4aWNA16Experts.apply).

    Only batches that cannot have a CPU share (cpu_moe_max_tokens), so that workspace_shapes and apply agree.
    """
    return (
        _SILU_MUL
        and activation == MoEActivation.SILU
        and N % 128 == 0
        and not (CPU_MOE and cpu_moe_max_tokens() >= M)
        and moe_block_size(M, top_k, E) >= 64
    )


class Dp4aWNA16Experts(TritonWNA16Experts):
    """W4A16 experts (computed as W4A8) on the dp4a kernels.

    The weights are [E, N, K / 8] int32 in q4_0 blocks, the scales [E, N, K / 32] fp16 (the shapes of the
    compressed-tensors checkpoint).

    With the experts in host memory (UVA offloading), decode steps of up to 4 tokens copy the selected experts to the
    GPU with the copy engines (dp4a_w4a8_moe_dma), which reads the expert ids back to the host once per layer: such
    steps cannot be captured in CUDA graphs (cudagraph_mode NONE); during a capture, the zero-copy GEMV is used.
    With VLLM_DP4A_CPU_MOE=1, such steps compute the selected experts on the CPU instead (dp4a_w4a8_moe_cpu), straight
    from the pinned host memory, which the CPU reads faster than PCIe carries it on e.g. a laptop's x4 link. That op
    is asynchronous (a mailbox hand-off between two kernels), so it needs no host sync and can be captured in CUDA
    graphs. Prefills (up to VLLM_DP4A_CPU_MOE_MAX_TOKENS tokens) are split by expert: the CPU computes some experts
    while the GPU copies and computes the others, balanced by the extension (cpu_moe_split), instead of the GPU copying
    all experts over PCIe.
    """

    _host_experts: ClassVar[dict[int, bool]] = {}

    def _experts_in_host_memory(self, w: torch.Tensor) -> bool:
        if w.device.type == "cpu":  # pageable host memory (VLLM_UVA_PIN_MAX_GB, offloader/uva.py)
            return True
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
        if _silu_mul_gemm(M, topk, local_num_experts, N, activation):
            return (M, topk, act_n), (M, 2 * K), (M, K)  # workspace2 holds only the FP32 sum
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
        if w1.device.type == "cpu":
            if M > _PAGEABLE_GPU_MIN_TOKENS and not torch.cuda.is_current_stream_capturing():
                self._apply_pageable_gpu(output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                                         workspace13, workspace2, apply_router_weight_on_input, expert_map)
            else:
                self._apply_pageable(output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                                     apply_router_weight_on_input, expert_map)
            return
        if (
            CPU_MOE
            and host
            and cpu_moe_max_tokens() >= M
            and activation in _ACT
            and expert_map is None
            and not apply_router_weight_on_input
        ):
            n_gpu = 0 if torch.cuda.is_current_stream_capturing() else cpu_moe_split(M, E, w1)
            if n_gpu <= 0 and 0 < _GPU_SLOTS < top_k and M <= 4:
                self._apply_slot_split(output, hidden_states, w1, w2, topk_weights, topk_ids, activation, workspace13,
                                       workspace2)
                return
            if n_gpu <= 0:
                dp4a_w4a8_moe_cpu(hidden_states.contiguous(), w1, self.w1_scale, w2, self.w2_scale,
                                  topk_ids.to(torch.int32), topk_weights.float().contiguous(), output, _ACT[activation])
                return
            if n_gpu < E:
                self._apply_split(output, hidden_states, w1, w2, topk_weights, topk_ids, activation, workspace13,
                                  workspace2, n_gpu)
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
        act_n = self.adjust_N_for_activation(N, activation)
        cache2 = _resize_cache(workspace13, (M * top_k, act_n))
        if _silu_mul_gemm(M, top_k, E, N, activation):
            dp4a_w4a8_moe(hidden_states, w1, self.w1_scale, cache2, sorted_ids, expert_ids, num_post, None, top_k,
                          block_size, 0, -1, True)
        else:
            cache1 = _resize_cache(workspace2, (M * top_k, N))
            dp4a_w4a8_moe(hidden_states, w1, self.w1_scale, cache1, sorted_ids, expert_ids, num_post, None, top_k,
                          block_size)
            self.activation(activation, cache2, cache1)
        acc = workspace2.view(-1)[: 2 * M * K].view(torch.float32).view(M, K).zero_()
        tw = None if apply_router_weight_on_input else topk_weights.reshape(-1).float().contiguous()
        dp4a_w4a8_moe(cache2, w2, self.w2_scale, acc, sorted_ids, expert_ids, num_post, tw, 1, block_size, top_k)
        output.copy_(acc)

    _routed_decode: bool | None = None

    def routed_decode(self, runner: Any, x: torch.Tensor) -> torch.Tensor | None:
        """The output of one decode token x [1, K] with the routing in the kernel that posts it to the CPU, or None.

        Called by moe_runner.py (v0.35-offload.patch) before the router. None where the plain path has to be taken:
        only for an unquantized FP16 router of up to 256 experts, vLLM's softmax top-k router without EPLB, and experts
        in pinned host memory. The logits are FP32 sums rounded to FP16 as cuBLAS's; its sums are in another order.
        """
        if self._routed_decode is None:
            self._routed_decode = self._supports_routed_decode(runner)
        if not self._routed_decode or runner.router.capture_fn is not None or x.dtype != torch.float16:
            return None
        layer = runner.routed_experts
        out = torch.empty_like(x)
        dp4a_w4a8_moe_cpu_routed(x.contiguous(), runner.gate.weight, layer.w13_weight, self.w1_scale, layer.w2_weight,
                                 self.w2_scale, out, runner.router.top_k, runner.router.renormalize,
                                 _ACT[layer.activation])
        return out

    def _supports_routed_decode(self, runner: Any) -> bool:
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter  # noqa: PLC0415
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod  # noqa: PLC0415

        router, layer, config = runner.router, runner.routed_experts, runner.moe_config
        if not (_ROUTE and CPU_MOE and _GPU_SLOTS == 0 and type(router) is FusedTopKRouter
                and type(runner.gate.quant_method) is UnquantizedLinearMethod):
            return False
        w, experts = runner.gate.weight, layer.w13_weight
        return bool(
            router.scoring_func == "softmax"
            and router.top_k <= 32
            and w.is_cuda and w.dtype == torch.float16 and w.is_contiguous() and w.data_ptr() % 16 == 0
            and w.shape[0] == experts.shape[0] <= 256 and w.shape[1] % 256 == 0
            and getattr(runner.gate, "bias", None) is None
            and layer.activation in _ACT
            and layer.expert_map is None
            and not layer.apply_router_weight_on_input
            and not layer.moe_config.moe_parallel_config.enable_eplb
            and config.dp_size == 1 and not config.is_sequence_parallel and config.pcp_size == 1
            and runner.routed_input_transform is None
            and self._experts_in_host_memory(experts) and experts.device.type != "cpu"
        )

    def _apply_pageable(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        apply_router_weight_on_input: bool,
        expert_map: torch.Tensor | None,
    ) -> None:
        """Experts in pageable host memory (past VLLM_UVA_PIN_MAX_GB), which the GPU cannot read: all on the CPU.

        Prefills in slices of at most VLLM_DP4A_CPU_MOE_MAX_TOKENS tokens, the extension's buffers.
        """
        assert CPU_MOE, "experts in pageable host memory (VLLM_UVA_PIN_MAX_GB) need VLLM_DP4A_CPU_MOE=1"
        assert activation in _ACT and expert_map is None and not apply_router_weight_on_input
        assert self.w1_scale is not None and self.w2_scale is not None
        assert all(t.device.type == "cpu" for t in (w2, self.w1_scale, self.w2_scale)), "a layer partly pinned"
        ids = topk_ids.to(torch.int32)
        tw = topk_weights.float()
        step = cpu_moe_max_tokens()
        for a in range(0, hidden_states.shape[0], step):
            dp4a_w4a8_moe_cpu(hidden_states[a : a + step].contiguous(), w1, self.w1_scale, w2, self.w2_scale,
                              ids[a : a + step].contiguous(), tw[a : a + step].contiguous(), output[a : a + step],
                              _ACT[activation])

    _pageable_bufs: ClassVar[dict[tuple, list[list[torch.Tensor]]]] = {}

    def _apply_pageable_gpu(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        apply_router_weight_on_input: bool,
        expert_map: torch.Tensor | None,
    ) -> None:
        """A prefill with the experts in pageable host memory: the GPU computes them in groups of _PAGEABLE_GROUP.

        Each group is copied into one of two GPU buffers shared by all such layers (pageable copies, staged by the
        driver), the expert ids shifted into the group and the other groups' slots past e_hi, which the GEMM skips.
        The copies run on a stream of their own, so that the next group is copied while the GEMMs of the current
        one run (VLLM_DP4A_PAGEABLE_OVERLAP=0: on the compute stream). A copy from pageable memory first waits for
        its stream, then returns once the driver has staged it, so each group's GEMMs are queued before the copy
        of the next group.
        """
        assert expert_map is None and not apply_router_weight_on_input
        E, M, N, K, top_k = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        G = min(_PAGEABLE_GROUP, E)
        dev = hidden_states.device
        assert self.w1_scale is not None and self.w2_scale is not None
        srcs = (w1, self.w1_scale, w2, self.w2_scale)
        key = (*((tuple(t.shape[1:]), t.dtype) for t in srcs), G)
        if key not in self._pageable_bufs:
            self._pageable_bufs[key] = [
                [torch.empty((G, *t.shape[1:]), dtype=t.dtype, device=dev) for t in srcs] for _ in range(2)
            ]
        bufs = self._pageable_bufs[key]
        block_size = max(64, moe_block_size(M, top_k, G))  # the GEMM, which skips the experts from e_hi on
        # As in apply: with the activation in the GEMM's epilogue, workspace_shapes has no room for cache1.
        silu_mul = _silu_mul_gemm(M, top_k, E, N, activation)
        cache1 = None if silu_mul else _resize_cache(workspace2, (M * top_k, N))
        cache2 = _resize_cache(workspace13, (M * top_k, self.adjust_N_for_activation(N, activation)))
        acc = torch.zeros((M, K), dtype=torch.float32, device=dev)
        tw = topk_weights.reshape(-1).float().contiguous()
        main = torch.cuda.current_stream()
        copy_stream = self._pageable_copy_stream() if _PAGEABLE_OVERLAP else main
        copy_stream.wait_stream(main)  # the previous layer's GEMMs read the buffers
        freed: list[torch.cuda.Event | None] = [None, None]  # the GEMMs of the group last in each buffer

        def copy_group(lo: int) -> torch.cuda.Event:
            n = min(G, E - lo)
            b = bufs[(lo // G) % 2]
            with torch.cuda.stream(copy_stream):
                ev = freed[(lo // G) % 2]
                if ev is not None:
                    copy_stream.wait_event(ev)
                for dst, src in zip(b, srcs, strict=True):
                    dst[:n].copy_(src[lo : lo + n], non_blocking=True)
                copied = torch.cuda.Event()
                copied.record(copy_stream)
            return copied

        copied = copy_group(0)
        for g, lo in enumerate(range(0, E, G)):
            n = min(G, E - lo)
            b = bufs[g % 2]
            main.wait_event(copied)
            ids = topk_ids - lo
            ids = torch.where((ids >= 0) & (ids < n), ids, G)
            sorted_ids, expert_ids, num_post = moe_align_block_size(ids, block_size, G + 1, None)
            if cache1 is None:
                dp4a_w4a8_moe(hidden_states, b[0], b[1], cache2, sorted_ids, expert_ids, num_post, None, top_k,
                              block_size, 0, n, True)
            else:
                dp4a_w4a8_moe(hidden_states, b[0], b[1], cache1, sorted_ids, expert_ids, num_post, None, top_k,
                              block_size, 0, n)
                self.activation(activation, cache2, cache1)
            dp4a_w4a8_moe(cache2, b[2], b[3], acc, sorted_ids, expert_ids, num_post, tw, 1, block_size, top_k, n)
            if lo + G < E:
                ev = torch.cuda.Event()
                ev.record(main)
                freed[g % 2] = ev
                copied = copy_group(lo + G)
        main.wait_stream(copy_stream)
        output.copy_(acc)

    _copy_stream: ClassVar[torch.cuda.Stream | None] = None

    @classmethod
    def _pageable_copy_stream(cls) -> torch.cuda.Stream:
        if cls._copy_stream is None:
            cls._copy_stream = torch.cuda.Stream()
        return cls._copy_stream

    def _apply_slot_split(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
    ) -> None:
        """A decode step: the first _GPU_SLOTS selected experts of each token on the GPU, the others on the CPU.

        The GPU's GEMVs read their experts from the pinned RAM over PCIe (zero-copy, ~5.4 GB/s on the T550: 0.33 ms per
        expert of Qwen4-35B-A3B) while the CPU computes the rest; capturable, as the CPU's share is a mailbox hand-off.
        """
        M, K = hidden_states.shape
        g = _GPU_SLOTS
        x = hidden_states.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.float().contiguous()
        dp4a_w4a8_moe_cpu_post(x, w1, self.w1_scale, w2, self.w2_scale, ids, tw, _ACT[activation], g)
        ids_g = ids[:, :g].contiguous()
        sorted_ids, expert_ids, num_post = moe_align_block_size(ids_g, 1, w1.shape[0], None)
        N = w1.shape[1]
        cache1 = _resize_cache(workspace2, (M * g, N))
        cache2 = _resize_cache(workspace13, (M * g, self.adjust_N_for_activation(N, activation)))
        dp4a_w4a8_moe(x, w1, self.w1_scale, cache1, sorted_ids, expert_ids, num_post, None, g, 1)
        self.activation(activation, cache2, cache1)
        acc = workspace2.view(-1)[: 2 * M * K].view(torch.float32).view(M, K).zero_()
        dp4a_w4a8_moe(cache2, w2, self.w2_scale, acc, sorted_ids, expert_ids, num_post,
                      tw[:, :g].contiguous().view(-1), 1, 1, g)
        dp4a_w4a8_moe_cpu_wait(output)
        output.add_(acc)

    def _apply_split(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        n_gpu: int,
    ) -> None:
        """Experts [n_gpu, E) on the CPU while the GPU copies and computes experts [0, n_gpu) (the staged GEMM)."""
        E, M, N, K, top_k = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        tw = topk_weights.float().contiguous()
        dp4a_w4a8_moe_cpu_split_post(hidden_states.contiguous(), w1, self.w1_scale, w2, self.w2_scale,
                                     topk_ids.to(torch.int32), tw, _ACT[activation], n_gpu)
        block_size = max(64, moe_block_size(M, top_k, E))  # the GEMM, which can skip experts
        sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, block_size, E, None)
        cache1 = _resize_cache(workspace2, (M * top_k, N))
        cache2 = _resize_cache(workspace13, (M * top_k, self.adjust_N_for_activation(N, activation)))
        dp4a_w4a8_moe(hidden_states, w1, self.w1_scale, cache1, sorted_ids, expert_ids, num_post, None, top_k,
                      block_size, 0, n_gpu)
        self.activation(activation, cache2, cache1)  # also of the CPU's slots (not read)
        acc = workspace2.view(-1)[: 2 * M * K].view(torch.float32).view(M, K).zero_()
        dp4a_w4a8_moe(cache2, w2, self.w2_scale, acc, sorted_ids, expert_ids, num_post, tw.reshape(-1), 1, block_size,
                      top_k, n_gpu)
        dp4a_w4a8_moe_cpu_split_wait(output)
        output.add_(acc)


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
    the group scales [E, N, K / 32] in fp16. With UVA offloading the inputs are in host memory, and so are the results
    (pinned, viewed from the GPU), so that a layer's experts never have to fit on the GPU (the MTP drafter of
    Qwen4-35B-A3B loads after the main model on a 2 GB GPU); the loader moves them into exactly sized pinned buffers
    (model_loader/utils.py).
    """
    def repack(w: torch.Tensor) -> torch.Tensor:
        e, n, k8 = w.shape
        out = None
        if is_host_memory(w):
            out = get_accelerator_view_from_cpu_tensor(empty_pinned((e * n, k8 // 4, 4), torch.int32))
        return repack_q4_0(w.reshape(e * n, k8), out=out).view(e, n, k8)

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
