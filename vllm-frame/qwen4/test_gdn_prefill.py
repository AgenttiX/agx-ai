"""Check gdn_prefill of qwen4_ops.cpp against the PyTorch version of gdn.py and time it.

Qwen4-35B-A3B's shapes (16 key heads, 32 value heads, 128 dims): one sequence of 1152 tokens, several sequences with
partial chunks, without the l2 norm, and with float32 states. Run it in the image (README.md):
python3 test_gdn_prefill.py /path/to/_C_frame_qwen4.abi3.so
"""

import sys
import time

import torch  # pyrefly: ignore[missing-import]
from vllm.models.qwen4_exp.cpu import gdn  # pyrefly: ignore[missing-import]

HK, HV, D = 16, 32, 128


def reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
              cu: list[int], states: torch.Tensor, l2norm: bool) -> torch.Tensor:
    """gdn.chunk_gated_delta_rule_torch without the op.

    q, k [T, HK, D], v [T, HV, D]; states [n, HV, D, D] float32, updated in place.
    """
    q, k = q.float(), k.float()
    if l2norm:
        q, k = gdn._l2norm(q, 1e-6), gdn._l2norm(k, 1e-6)  # noqa: SLF001
    q = (q * D**-0.5).repeat_interleave(HV // HK, dim=1)
    k = k.repeat_interleave(HV // HK, dim=1)
    out = torch.empty(v.shape, dtype=v.dtype)
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        o, s = gdn._chunk_one(q[a:b].transpose(0, 1), k[a:b].transpose(0, 1), v[a:b].float().transpose(0, 1),  # noqa: SLF001
                              g[a:b].transpose(0, 1), beta[a:b].transpose(0, 1), states[i])
        out[a:b] = o.transpose(0, 1).to(out.dtype)
        states[i] = s
    return out


def main() -> None:
    """Compare on random data, then time one layer of a 1152-token chunk."""
    torch.ops.load_library(sys.argv[1])
    torch.manual_seed(0)
    for lens, l2norm in (([1152], True), ([100, 37, 64], True), ([5], False), ([200, 1], True)):
        t = sum(lens)
        q, k = torch.randn(t, HK, D).bfloat16(), torch.randn(t, HK, D).bfloat16()
        v = torch.randn(t, HV, D).bfloat16()
        g, beta = -torch.rand(t, HV) * 0.3, torch.rand(t, HV).bfloat16().float()
        cu = [0, *torch.tensor(lens).cumsum(0).tolist()]
        s0 = torch.randn(len(lens), HV, D, D) * 0.05
        s1, s2 = s0.clone(), s0.clone()
        ref = reference(q, k, v, g, beta, cu, s1, l2norm)
        out = torch.ops.frame_qwen4.gdn_prefill(q, k, v, g, beta, torch.tensor(cu), s2, l2norm)
        eo = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        es = ((s2 - s1).norm() / s1.norm()).item()
        print(f"sequences {lens}, l2 norm {l2norm}: relative difference of the output {eo:.1e}, of the states {es:.1e}")
    # q, k and v as views of one [T, (2 HK + HV) D] tensor (gdn.py's rearrange_mixed_qkv): the same bytes as contiguous
    t = 300
    mixed = torch.randn(t, (2 * HK + HV) * D).bfloat16()
    q, k, v = (x.view(t, -1, D) for x in mixed.split([HK * D, HK * D, HV * D], dim=-1))
    g, beta, cu = -torch.rand(t, HV) * 0.3, torch.rand(t, HV), torch.tensor([0, 120, t])
    s0 = torch.randn(2, HV, D, D) * 0.05
    s1, s2 = s0.clone(), s0.clone()
    a = torch.ops.frame_qwen4.gdn_prefill(q, k, v, g, beta, cu, s1, True)
    b = torch.ops.frame_qwen4.gdn_prefill(q.contiguous(), k.contiguous(), v.contiguous(), g, beta, cu, s2, True)
    assert torch.equal(a, b), "views of the token rows: the output differs from contiguous q, k, v"
    assert torch.equal(s1, s2), "views of the token rows: the states differ from contiguous q, k, v"
    print("views of the token rows: identical to contiguous q, k, v")
    t = 1152
    q, k = torch.randn(t, HK, D).bfloat16(), torch.randn(t, HK, D).bfloat16()
    v, g, beta = torch.randn(t, HV, D).bfloat16(), -torch.rand(t, HV) * 0.3, torch.rand(t, HV)
    states, cu = torch.zeros(1, HV, D, D), torch.tensor([0, t])
    torch.ops.frame_qwen4.gdn_prefill(q, k, v, g, beta, cu, states, True)
    start = time.time()
    for _ in range(10):
        torch.ops.frame_qwen4.gdn_prefill(q, k, v, g, beta, cu, states, True)
    print(f"1152 tokens: {(time.time() - start) / 10 * 1e3:.1f} ms per layer")


if __name__ == "__main__":
    main()
