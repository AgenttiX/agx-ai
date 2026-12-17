"""Check gdn_prefill of qwen4_ops.cpp against the PyTorch version of gdn.py and float64, and time it.

Qwen4-35B-A3B's shapes (16 key heads, 32 value heads, 128 dims): one sequence of 1152 tokens, several sequences with
partial chunks, without the l2 norm, and with float32 states; then the error of each FRAME_QWEN4_GDN_BF16 level
against a float64 recurrence token by token over 4096 tokens in two calls. Run it in the image (README.md):
python3 test_gdn_prefill.py /path/to/_C_frame_qwen4.abi3.so
"""

import os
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


def recurrence64(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
                 beta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The gated delta rule token by token in float64 from a zero state: the output [T, HV, D] and the final state."""
    q = torch.nn.functional.normalize(q.double(), dim=-1, eps=0).repeat_interleave(HV // HK, 1) * D**-0.5
    k = torch.nn.functional.normalize(k.double(), dim=-1, eps=0).repeat_interleave(HV // HK, 1)
    v, g, beta = v.double(), g.double(), beta.double()
    s = torch.zeros(HV, D, D, dtype=torch.float64)
    out = torch.empty(v.shape, dtype=torch.float64)
    for t in range(v.size(0)):
        s *= g[t].exp()[:, None, None]
        new = (v[t] - torch.einsum("hk,hkv->hv", k[t], s)) * beta[t][:, None]
        s += k[t][:, :, None] * new[:, None, :]
        out[t] = torch.einsum("hk,hkv->hv", q[t], s)
    return out, s


def check_precision() -> None:
    """Relative errors of each FRAME_QWEN4_GDN_BF16 level against float64, with the state carried over two calls."""
    t, half = 4096, 2048
    q, k = torch.randn(t, HK, D).bfloat16(), torch.randn(t, HK, D).bfloat16()
    v, g, beta = torch.randn(t, HV, D).bfloat16(), -torch.rand(t, HV) * 0.3, torch.rand(t, HV)
    ref, s_ref = recurrence64(q, k, v, g, beta)
    rounding = ((ref.bfloat16().double() - ref).norm() / ref.norm()).item()
    limits = {"0": 2e-3, "1": 4e-3, "2": 5e-3}  # the output; float32: the bf16 rounding of the exact output (1.7e-3)
    for level, limit in limits.items():
        os.environ["FRAME_QWEN4_GDN_BF16"] = level
        state = torch.zeros(1, HV, D, D)
        out = torch.cat([torch.ops.frame_qwen4.gdn_prefill(q[a:a + half], k[a:a + half], v[a:a + half], g[a:a + half],
                                                           beta[a:a + half], torch.tensor([0, half]), state, True)
                         for a in (0, half)]).double()
        eo = ((out - ref).norm() / ref.norm()).item()
        es = ((state[0].double() - s_ref).norm() / s_ref.norm()).item()
        print(f"FRAME_QWEN4_GDN_BF16={level}: relative error of the output {eo:.1e} (the bf16 rounding of the exact "
              f"output {rounding:.1e}), of the final state {es:.1e}")
        assert eo < limit, f"FRAME_QWEN4_GDN_BF16={level}: output error {eo:.1e} over {limit:.0e}"
    del os.environ["FRAME_QWEN4_GDN_BF16"]
    # Up to 8 tokens (verification steps): the float32 products at every level
    t = 8
    q, k, v = torch.randn(t, HK, D).bfloat16(), torch.randn(t, HK, D).bfloat16(), torch.randn(t, HV, D).bfloat16()
    g, beta, cu = -torch.rand(t, HV) * 0.3, torch.rand(t, HV), torch.tensor([0, t])
    s0 = torch.randn(1, HV, D, D) * 0.05
    outs = []
    for level in ("0", "1"):
        os.environ["FRAME_QWEN4_GDN_BF16"] = level
        st = s0.clone()
        outs.append((torch.ops.frame_qwen4.gdn_prefill(q, k, v, g, beta, cu, st, True), st))
    del os.environ["FRAME_QWEN4_GDN_BF16"]
    assert torch.equal(outs[0][0], outs[1][0]), "8 tokens: the output with BF16"
    assert torch.equal(outs[0][1], outs[1][1]), "8 tokens: the state with BF16"
    print("8 tokens: the float32 products at level 1 too")


def gated_norm(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float, sigmoid: bool) -> torch.Tensor:
    """The RMSNormGated of vLLM (norm_before_gate, the weight as given) in float32, bf16 out."""
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    act = torch.sigmoid(z.float()) if sigmoid else torch.nn.functional.silu(z.float())
    return (x * act).bfloat16()


def check_norm() -> None:
    """gdn_prefill_norm (the gated RMSNorm on the float32 rows, into a view) against gdn_prefill and the norm.

    The same up to the rounding of the output to bf16 before the norm (the separate norm's input).
    """
    t = 300
    mixed = torch.randn(t, (2 * HK + 2 * HV) * D).bfloat16()
    q, k, v, z = (x.view(t, -1, D) for x in mixed.split([HK * D, HK * D, HV * D, HV * D], dim=-1))
    g, beta, cu = -torch.rand(t, HV) * 0.3, torch.rand(t, HV), torch.tensor([0, 120, t])
    weight = (1 + 0.1 * torch.randn(D)).bfloat16()
    s0 = torch.randn(2, HV, D, D) * 0.05
    for sigmoid in (True, False):
        s1, s2 = s0.clone(), s0.clone()
        ref = gated_norm(torch.ops.frame_qwen4.gdn_prefill(q, k, v, g, beta, cu, s1, True), z, weight, 1e-6, sigmoid)
        buf = torch.full((t + 5, HV, D), float("nan"), dtype=torch.bfloat16)
        torch.ops.frame_qwen4.gdn_prefill_norm(q, k, v, g, beta, cu, s2, True, z, weight, 1e-6, sigmoid, buf[2:t + 2])
        out = buf[2:t + 2]
        err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        print(f"gated norm (sigmoid {sigmoid}): relative difference {err:.1e}")
        assert err < 3e-3, "gdn_prefill_norm differs from gdn_prefill and the norm by more than the rounding"
        assert torch.equal(s1, s2), "gdn_prefill_norm: the states differ from gdn_prefill's"
        assert buf[:2].isnan().all(), "gdn_prefill_norm wrote before its rows"
        assert buf[t + 2:].isnan().all(), "gdn_prefill_norm wrote after its rows"
    # Against float64 (the recurrence and the norm): the fused norm skips the rounding of its input, so its error is
    # the bf16 rounding of the exact result with the float32 products (separate: 2.3e-3) and 2.8e-3 at level 1 (3.2e-3)
    t = 512
    q, k = torch.randn(t, HK, D).bfloat16(), torch.randn(t, HK, D).bfloat16()
    v, g, beta = torch.randn(t, HV, D).bfloat16(), -torch.rand(t, HV) * 0.3, torch.rand(t, HV)
    z, cu = torch.randn(t, HV, D).bfloat16() * 2, torch.tensor([0, t])
    ref, _ = recurrence64(q, k, v, g, beta)
    exact = ref * torch.rsqrt(ref.pow(2).mean(-1, keepdim=True) + 1e-6) * weight.double() * torch.sigmoid(z.double())
    floor = ((exact.bfloat16().double() - exact).norm() / exact.norm()).item()
    for level in ("0", "1"):
        os.environ["FRAME_QWEN4_GDN_BF16"] = level
        plain = torch.ops.frame_qwen4.gdn_prefill(q, k, v, g, beta, cu, torch.zeros(1, HV, D, D), True)
        separate = gated_norm(plain, z, weight, 1e-6, True)
        fused = torch.empty(t, HV, D, dtype=torch.bfloat16)
        torch.ops.frame_qwen4.gdn_prefill_norm(q, k, v, g, beta, cu, torch.zeros(1, HV, D, D), True, z, weight, 1e-6,
                                               True, fused)
        es, ef = (((x.double() - exact).norm() / exact.norm()).item() for x in (separate, fused))
        print(f"FRAME_QWEN4_GDN_BF16={level}, against float64: the separate norm {es:.2e}, the fused norm {ef:.2e} "
              f"(the bf16 rounding of the exact result {floor:.2e})")
        assert ef < es, "the fused norm is less accurate than the separate one"
        if level == "0":
            assert ef < 1.05 * floor, "the fused norm with the float32 products: more than the bf16 rounding"
    os.environ["FRAME_QWEN4_GDN_BF16"] = "0"


def main() -> None:
    """Compare on random data, then time one layer of a 1152-token chunk."""
    torch.ops.load_library(sys.argv[1])
    torch.manual_seed(0)
    os.environ["FRAME_QWEN4_GDN_BF16"] = "0"  # the float32 products against PyTorch's float32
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
        assert eo < 1e-4, "the float32 products: the output differs from PyTorch's"
        assert es < 2e-6, "the float32 products: the states differ from PyTorch's"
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
    check_norm()
    del os.environ["FRAME_QWEN4_GDN_BF16"]
    check_precision()
    t = 1152
    q, k = torch.randn(t, HK, D).bfloat16(), torch.randn(t, HK, D).bfloat16()
    v, g, beta = torch.randn(t, HV, D).bfloat16(), -torch.rand(t, HV) * 0.3, torch.rand(t, HV)
    states, cu = torch.zeros(1, HV, D, D), torch.tensor([0, t])
    torch.ops.frame_qwen4.gdn_prefill(q, k, v, g, beta, cu, states, True)
    start = time.time()
    for _ in range(10):
        torch.ops.frame_qwen4.gdn_prefill(q, k, v, g, beta, cu, states, True)
    print(f"1152 tokens: {(time.time() - start) / 10 * 1e3:.1f} ms per layer")
    z, weight, out = torch.randn(t, HV, D).bfloat16(), torch.ones(D), torch.empty(t, HV, D, dtype=torch.bfloat16)
    start = time.time()
    for _ in range(10):
        gated_norm(torch.ops.frame_qwen4.gdn_prefill(q, k, v, g, beta, cu, states, True), z, weight, 1e-6, True)
    print(f"1152 tokens and the norm in PyTorch: {(time.time() - start) / 10 * 1e3:.1f} ms per layer")
    start = time.time()
    for _ in range(10):
        torch.ops.frame_qwen4.gdn_prefill_norm(q, k, v, g, beta, cu, states, True, z, weight, 1e-6, True, out)
    print(f"1152 tokens with the norm: {(time.time() - start) / 10 * 1e3:.1f} ms per layer")


if __name__ == "__main__":
    main()
