"""Checks that vLLM's spec-decode GDN ops on XPU do not depend on the order of a request's state slots.

Qwen4's MTP gave garbage on XPU for the requests whose state slots were assigned in descending order
(../README.md#the-qwen4-tag); these two ops are not the cause (2026-12-07). Run in the vllm-intel:qwen4 image with
the GPU: python test_spec_order.py

The same request (3 tokens: the last accepted one and 2 drafts) with its state slots ascending [3, 4, 5] or
descending [5, 4, 3]: the initial state is read from slot[num_accepted - 1], the state after token t is written to
slot[t]. The outputs and the written states must be the same up to the relabeling of the slots.
"""

import torch
from vllm.agx_intel import triton_bf16
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.third_party.flash_linear_attention.ops import fused_sigmoid_gating_delta_rule_update

# The bfloat16 rewrite of Triton's SPIR-V for GPUs without the extension, as in the server.
triton_bf16.install()
torch.manual_seed(0)
dev = "xpu"
H, HV, K, V, T, NSLOT = 16, 32, 128, 128, 3, 8


def gdn(order: list[int], accepted: int, state_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """The output and the states written to the slots of order, for a request of T tokens."""
    g = torch.Generator(device="cpu").manual_seed(1)
    q = torch.randn(1, T, H, K, generator=g).to(dev, torch.bfloat16)
    k = torch.randn(1, T, H, K, generator=g).to(dev, torch.bfloat16)
    v = torch.randn(1, T, HV, V, generator=g).to(dev, torch.bfloat16)
    a = torch.randn(T, HV, generator=g).to(dev, torch.bfloat16)
    b = torch.randn(T, HV, generator=g).to(dev, torch.bfloat16)
    A_log = torch.randn(HV, generator=g).to(dev, torch.float32)
    dt_bias = torch.randn(HV, generator=g).to(dev, torch.float32)
    init = torch.randn(HV, V, K, generator=g).to(dev, state_dtype)
    slots = torch.tensor([order], dtype=torch.int32, device=dev)
    state = torch.zeros(NSLOT, HV, V, K, dtype=state_dtype, device=dev)
    state[order[accepted - 1]] = init
    o, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=state, inplace_final_state=True,
        cu_seqlens=torch.tensor([0, T], dtype=torch.int32, device=dev), ssm_state_indices=slots,
        num_accepted_tokens=torch.tensor([accepted], dtype=torch.int32, device=dev), use_qk_l2norm_in_kernel=True)
    torch.xpu.synchronize()
    return o.float().cpu(), torch.stack([state[s] for s in order]).float().cpu()


def conv(order: list[int], accepted: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The output and the conv state of the request (its first slot), for a request of T tokens."""
    g = torch.Generator(device="cpu").manual_seed(2)
    dim, width = 256, 4
    x = torch.randn(T, dim, generator=g).to(dev, torch.bfloat16)
    w = torch.randn(dim, width, generator=g).to(dev, torch.bfloat16)
    st = torch.zeros(NSLOT, dim, width - 1 + T - 1, dtype=torch.bfloat16, device=dev)
    init = torch.randn(dim, width - 1 + T - 1, generator=g).to(dev, torch.bfloat16)
    st[order[0]] = init
    out = causal_conv1d_update(x.clone(), st, w, None, "silu",
                               conv_state_indices=torch.tensor([order[0]], dtype=torch.int32, device=dev),
                               num_accepted_tokens=torch.tensor([accepted], dtype=torch.int32, device=dev),
                               query_start_loc=torch.tensor([0, T], dtype=torch.int32, device=dev), max_query_len=T)
    torch.xpu.synchronize()
    return out.float().cpu(), st[order[0]].float().cpu()


def main() -> None:
    """Compare ascending and descending slots for each number of accepted tokens."""
    for dtype in (torch.float32, torch.bfloat16):
        for acc in (1, 2, 3):
            oa, sa = gdn([3, 4, 5], acc, dtype)
            ob, sb = gdn([5, 4, 3], acc, dtype)
            print(f"GDN state {dtype}, accepted {acc}: output diff {(oa - ob).abs().max():.3g}, "
                  f"states diff {(sa - sb).abs().max():.3g}")
            assert torch.equal(oa, ob)
            assert torch.equal(sa, sb)
    for acc in (1, 2, 3):
        oa, sa = conv([3, 4, 5], acc)
        ob, sb = conv([5, 4, 3], acc)
        print(f"conv1d, accepted {acc}: output diff {(oa - ob).abs().max():.3g}, "
              f"state diff {(sa - sb).abs().max():.3g}")
        assert torch.equal(oa, ob)
        assert torch.equal(sa, sb)
    print("OK")


if __name__ == "__main__":
    main()
