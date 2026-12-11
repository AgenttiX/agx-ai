# SPDX-License-Identifier: Apache-2.0
"""agx-ai: the short convolution of Qwen4's PLE layer on Intel GPUs (ple_conv.cl).

Replaces the two Triton kernels of ple_conv() of models/qwen4_exp/common/ops/ple.py (vllm-intel-qwen4.patch), as
Triton's Intel backend miscompiled their masked loads: prompts got one of the four taps from the wrong place from
the 7th token on, sometimes as NaN (vllm-l14/README.md).
"""

import torch

from . import ocl


def _int32(t: torch.Tensor | None) -> torch.Tensor | None:
    """The tensor as int32 with a stride of 1 (None stays None)."""
    return None if t is None else t.to(torch.int32).contiguous()


def ple_conv(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    mode: str,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Write the activated convolution into residual and update the states, with the arguments of vLLM's function."""
    channels, taps = conv_weights.shape
    tensors = [inputs, residual, conv_state, conv_weights, *([outer_residual] if outer_residual is not None else [])]
    if any(t.dtype != torch.bfloat16 for t in tensors):
        raise NotImplementedError("the PLE convolution on XPU needs BF16")
    if not all(t.is_contiguous() for t in (inputs, residual, conv_weights)) or (
        outer_residual is not None and not outer_residual.is_contiguous()
    ):
        raise ValueError("the PLE convolution needs contiguous inputs, residuals and weights")
    if inputs.shape[1] != channels:
        raise ValueError(f"{inputs.shape[1]} input channels for {channels} of the PLE convolution")
    spec = mode == "spec"
    if mode == "decode":
        query_start_loc = None
    elif query_start_loc is None or (num_accepted_tokens if spec else has_initial_states) is None:
        raise ValueError(f"missing metadata for the PLE convolution's mode {mode}")
    tokens = inputs.shape[0] if token_indices is None else token_indices.numel()
    requests = tokens if mode == "decode" else state_indices.numel()
    if not tokens or not requests:
        return
    spec_len = spec_query_len if spec else 1
    if conv_state.shape[2] < (taps - 1) * dilation + spec_len - 1:
        raise ValueError(f"a PLE state of {conv_state.shape[2]} tokens is too small")
    state_slot, state_channel, state_token = conv_state.stride()
    slots = state_indices.to(torch.int32)
    start, mapped = _int32(query_start_loc), _int32(token_indices)
    accepted = _int32(num_accepted_tokens if spec else None)
    init = None if spec or has_initial_states is None else has_initial_states.to(torch.uint8).contiguous()
    options = f"-DK={taps} -DDIL={dilation}"
    width = -(-channels // 64) * 64
    strides = [state_slot, state_token, state_channel, spec_len, channels]
    ocl.launch(
        ocl.kernel("ple_conv.cl", "ple_conv", options), [width, tokens], [64, 1],
        [inputs, conv_state, conv_weights, residual, outer_residual, slots, start, accepted, init, mapped,
         requests, slots.stride(0), *strides],
    )
    ocl.launch(
        ocl.kernel("ple_conv.cl", "ple_state", options), [width, requests], [64, 1],
        [inputs, conv_state, slots, start, accepted, init, mapped, slots.stride(0), *strides],
    )
