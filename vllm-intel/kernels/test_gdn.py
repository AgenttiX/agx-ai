"""Checks gdn.cl (vllm.agx_intel.xpu_gdn) against a PyTorch FP32 reference and times it.

Run in the vllm-intel image with the GPU: python test_gdn.py [--quick] [--f32-state] [--bf16]
(--bf16: BF16 activations and outputs, as Qwen4's, instead of FP16)
"""

import importlib
import sys
import time
from types import SimpleNamespace

import torch

xpu_gdn = importlib.import_module("vllm.agx_intel.xpu_gdn")

H, HV, K, V = 16, 32, 128, 128  # Qwen3.6-35B-A3B: key heads, value heads, head sizes
DIM = 2 * H * K + HV * V
# The tolerance of comparisons with rounded intermediate values (the conv1d output rounded to BF16: ~4e-3)
TOL = 1e-2 if "--bf16" in sys.argv else 5e-3
IO = torch.bfloat16 if "--bf16" in sys.argv else torch.float16  # the activations, outputs and conv weights


def reference(x, a, b, A_log, dt_bias, state, cu, idx, has_init, scale):
    """(o [T, HV, V], the updated state cache) in float32, sequence by sequence and token by token."""
    state = state.float().clone()
    o = torch.zeros(x.shape[0], HV, V, device=x.device)
    for n in range(len(cu) - 1):
        line = int(idx[n])
        if line <= 0:
            continue
        s = state[line].clone() if has_init is None or bool(has_init[n]) else torch.zeros(HV, V, K, device=x.device)
        for t in range(int(cu[n]), int(cu[n + 1])):
            xt = x[t].float()
            q = xt[: H * K].view(H, K)
            k = xt[H * K: 2 * H * K].view(H, K)
            v = xt[2 * H * K:].view(HV, V)
            q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * scale
            k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            q = q.repeat_interleave(HV // H, 0)
            k = k.repeat_interleave(HV // H, 0)
            g = -torch.exp(A_log) * torch.nn.functional.softplus(a[t].float() + dt_bias)
            beta = torch.sigmoid(b[t].float())
            s = s * torch.exp(g)[:, None, None]
            u = beta[:, None] * (v - torch.einsum("hvk,hk->hv", s, k))
            s = s + u[:, :, None] * k[:, None, :]
            o[t] = torch.einsum("hvk,hk->hv", s, q)
        state[line] = s
    return o, state


def sync():
    """Waits for the queue (torch.xpu.synchronize() does not wait with batched command lists)."""
    torch.zeros(1, device="xpu").add_(1).item()


def make(lens, dtype, lines=8):
    """Random inputs for sequences of the lengths."""
    t = sum(lens)
    x = torch.randn(t, DIM, device="xpu").to(IO)
    a = torch.randn(t, HV, device="xpu").to(IO)
    b = torch.randn(t, HV, device="xpu").to(IO)
    A_log = torch.rand(HV, device="xpu") * 2 - 1
    dt_bias = torch.randn(HV, device="xpu")
    # Strided lines like vLLM's state cache (the conv state is in the same blocks)
    state = (torch.randn(lines, HV * V * K + 4096, device="xpu") * 0.1).to(dtype)[:, 64: 64 + HV * V * K]
    state = state.view(lines, HV, V, K)
    cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device="xpu")
    return x, a, b, A_log, dt_bias, state, cu


def run(x, a, b, A_log, dt_bias, state, cu, idx, has_init, scale):
    """gdn.cl: (o, the updated state cache)."""
    state = torch.empty_strided(state.shape, state.stride(), dtype=state.dtype, device=state.device).copy_(state)
    o = torch.empty(x.shape[0], HV, V, device="xpu", dtype=IO)
    xpu_gdn.recurrence(x, a, b, A_log, dt_bias, o, state, cu, idx, has_init, H, scale, len(cu) - 1)
    return o, state


def rel(y, ref):
    """The relative error of y."""
    return ((y.float() - ref).norm() / ref.norm().clamp_min(1e-12)).item()


def check(name, lens, idx, has_init, dtype):
    """One case against the reference."""
    torch.manual_seed(len(lens) * 100 + sum(lens))
    x, a, b, A_log, dt_bias, state, cu = make(lens, dtype)
    idx_t = torch.tensor(idx, dtype=torch.int32, device="xpu")
    hi = None if has_init is None else torch.tensor(has_init, dtype=torch.bool, device="xpu")
    scale = K**-0.5
    o, st = run(x, a, b, A_log, dt_bias, state, cu, idx_t, hi, scale)
    ro, rst = reference(x, a, b, A_log, dt_bias, state, cu.tolist(), idx, has_init, scale)
    live = [i for i in idx if i > 0]
    eo, es = rel(o, ro), rel(st[live], rst[live])
    untouched = [i for i in range(state.shape[0]) if i not in live]
    assert torch.equal(st[untouched], state[untouched]), name
    for n, line in enumerate(idx):
        if line <= 0:
            assert o[int(cu[n]):int(cu[n + 1])].abs().max().item() == 0 if lens[n] else True, name
    tol = 2e-3 if dtype == torch.float32 and "--bf16" not in sys.argv else 5e-3  # BF16 outputs: ~2e-3
    print(f"{name}: lens {lens}, o rel err {eo:.2e}, state rel err {es:.2e}", flush=True)
    assert eo < tol, (name, eo)
    assert es < tol, (name, es)
    return x, a, b, A_log, dt_bias, state, cu, idx_t, scale, o, st


def check_continuation(dtype):
    """A sequence in two chunks (the state carried in the cache) equals the sequence in one."""
    torch.manual_seed(1)
    x, a, b, A_log, dt_bias, state, cu = make([300], dtype)
    idx = torch.tensor([3], dtype=torch.int32, device="xpu")
    o_full, st_full = run(x, a, b, A_log, dt_bias, state, cu, idx, None, K**-0.5)
    cut = 123
    cu1 = torch.tensor([0, cut], dtype=torch.int32, device="xpu")
    cu2 = torch.tensor([0, 300 - cut], dtype=torch.int32, device="xpu")
    hi = torch.tensor([True], device="xpu")
    o1, st1 = run(x[:cut], a[:cut], b[:cut], A_log, dt_bias, state, cu1, idx, hi, K**-0.5)
    o2, st2 = run(x[cut:], a[cut:], b[cut:], A_log, dt_bias, st1, cu2, idx, hi, K**-0.5)
    # Then decode steps of one token each, against the reference of the whole sequence
    e1 = rel(torch.cat([o1, o2]), o_full.float())
    e2 = rel(st2[3], st_full[3].float())
    print(f"continuation 123 + 177: o rel diff {e1:.2e}, state rel diff {e2:.2e}", flush=True)
    assert e1 < TOL, e1
    assert e2 < TOL, e2


def check_conv_decode(dtype):
    """The fused conv1d update (decoding, -DCONV) against vLLM's Triton causal_conv1d_update and the plain kernel."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update  # noqa: PLC0415

    torch.manual_seed(2)
    lines, n = 8, 3
    x_in, a, b, A_log, dt_bias, state, _ = make([1] * n, dtype, lines)
    w = (torch.randn(DIM, 4, device="xpu") * 0.5).to(IO)
    # The conv state like vLLM's: [lines, dim, 3], a strided view of the blocks
    cs = (torch.randn(lines, 3, DIM + 64, device="xpu")).to(IO)[:, :, :DIM].transpose(1, 2)
    idx = torch.tensor([3, 0, 5], dtype=torch.int32, device="xpu")
    cu = torch.arange(n + 1, dtype=torch.int32, device="xpu")
    cs_ref = cs.clone()
    # (causal_conv1d_update writes its output over its input)
    x = causal_conv1d_update(x_in.clone(), cs_ref, w, None, "silu", conv_state_indices=idx, validate_data=False)
    o_ref, st_ref = run(x, a, b, A_log, dt_bias, state, cu, idx, None, K**-0.5)
    st = torch.empty_strided(state.shape, state.stride(), dtype=state.dtype, device=state.device).copy_(state)
    o = torch.empty(n, HV, V, device="xpu", dtype=IO)
    xpu_gdn.recurrence(x_in, a, b, A_log, dt_bias, o, st, cu, idx, None, H, K**-0.5, n, (w, None, cs))
    e1, e2, e3 = rel(o, o_ref.float()), rel(st, st_ref.float()), (cs.float() - cs_ref.float()).abs().max().item()
    print(f"fused conv decode: o rel diff {e1:.2e}, state rel diff {e2:.2e}, conv state max diff {e3:.1e}", flush=True)
    assert e1 < TOL, e1
    assert e2 < TOL, e2
    assert e3 == 0, e3


def check_spec(dtype):
    """Speculative decoding (-DSPEC): the outputs and the state after each token, against runs of the plain kernel."""
    torch.manual_seed(3)
    lens, order, acc = [3, 2, 3], [[5, 4, 3], [1, 2, 6], [0, 0, 0]], [2, 1, 1]
    x, a, b, A_log, dt_bias, state, cu = make(lens, dtype)
    st = torch.empty_strided(state.shape, state.stride(), dtype=state.dtype, device=state.device).copy_(state)
    o = torch.empty(x.shape[0], HV, V, device="xpu", dtype=IO)
    idx = torch.tensor(order, dtype=torch.int32, device="xpu")
    xpu_gdn.recurrence(x, a, b, A_log, dt_bias, o, st, cu, idx, None, H, K**-0.5, 3,
                       num_accepted=torch.tensor(acc, dtype=torch.int32, device="xpu"))
    pos, written = cu.tolist(), set()
    for n in range(2):
        first = torch.tensor([order[n][acc[n] - 1]], dtype=torch.int32, device="xpu")
        for t in range(lens[n]):
            s = slice(pos[n], pos[n] + t + 1)
            cut = torch.tensor([0, t + 1], dtype=torch.int32, device="xpu")
            o_ref, st_ref = run(x[s], a[s], b[s], A_log, dt_bias, state, cut, first, None, K**-0.5)
            assert torch.equal(o[s], o_ref), (n, t)
            assert torch.equal(st[order[n][t]], st_ref[int(first)]), (n, t)
            written.add(order[n][t])
    untouched = [i for i in range(state.shape[0]) if i not in written]
    assert torch.equal(st[untouched], state[untouched])
    assert o[pos[2]:].abs().max().item() == 0
    print("speculative decoding: outputs and states identical to the plain kernel", flush=True)


def check_conv_spec(dtype):
    """The fused conv1d update with drafted tokens (-DCONV -DSPEC) against Triton's and the plain spec kernel.

    vLLM's causal_conv1d_update with num_accepted_tokens, then gdn.cl -DSPEC on its output.
    """
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update  # noqa: PLC0415

    torch.manual_seed(4)
    lines = 8
    lens, order, acc = [3, 2, 3, 3], [[5, 4, 3], [1, 2, 6], [0, 0, 0], [7, 0, 0]], [2, 3, 1, 1]
    x_in, a, b, A_log, dt_bias, state, cu = make(lens, dtype, lines)
    w = (torch.randn(DIM, 4, device="xpu") * 0.5).to(IO)
    # The conv state with MTP 2: [lines, dim, 3 + 2]
    cs = (torch.randn(lines, 5, DIM + 64, device="xpu")).to(IO)[:, :, :DIM].transpose(1, 2)
    idx = torch.tensor(order, dtype=torch.int32, device="xpu")
    num_acc = torch.tensor(acc, dtype=torch.int32, device="xpu")
    cs_ref = cs.clone()
    x = causal_conv1d_update(x_in.clone(), cs_ref, w, None, "silu", conv_state_indices=idx[:, 0],
                             num_accepted_tokens=num_acc, query_start_loc=cu, max_query_len=3, validate_data=False)
    n = len(lens)
    st_ref = torch.empty_strided(state.shape, state.stride(), dtype=state.dtype, device=state.device).copy_(state)
    o_ref = torch.empty(x.shape[0], HV, V, device="xpu", dtype=IO)
    xpu_gdn.recurrence(x, a, b, A_log, dt_bias, o_ref, st_ref, cu, idx, None, H, K**-0.5, n, num_accepted=num_acc)
    st = torch.empty_strided(state.shape, state.stride(), dtype=state.dtype, device=state.device).copy_(state)
    o = torch.empty(x.shape[0], HV, V, device="xpu", dtype=IO)
    xpu_gdn.recurrence(x_in, a, b, A_log, dt_bias, o, st, cu, idx, None, H, K**-0.5, n, (w, None, cs),
                       num_accepted=num_acc)
    e1, e2, e3 = rel(o, o_ref.float()), rel(st, st_ref.float()), (cs.float() - cs_ref.float()).abs().max().item()
    print(f"fused conv speculative: o rel diff {e1:.2e}, state rel diff {e2:.2e}, conv state max diff {e3:.1e}",
          flush=True)
    assert e1 < TOL, e1
    assert e2 < TOL, e2
    assert e3 == 0, e3


def check_norm_gate(dtype):
    """gdn_norm_gate (xpu_gdn.norm_gate) against FLA's Triton kernel, with z as a strided view as in the model."""
    rmsnorm_fn = importlib.import_module("vllm.third_party.flash_linear_attention.ops.layernorm_guard").rmsnorm_fn
    xpu_gdn.NORM_GATE = True  # off by default (VLLM_XPU_OCL_GDN_NORM)
    hv, v = 32, xpu_gdn.HEAD
    # SiLU (Qwen3.5/3.6) and sigmoid (Qwen4) gates; an FP32 weight too
    cases = [("silu", dtype, 1), ("silu", dtype, 3), ("silu", dtype, 40), ("sigmoid", dtype, 3),
             ("sigmoid", torch.float32, 3)]
    for act, wdt, t in cases:
        w = (1 + 0.1 * torch.randn(v, device="xpu")).to(wdt)
        norm = SimpleNamespace(weight=w, eps=1e-6, norm_before_gate=True, activation=act, group_size=None)
        x = torch.randn(t, hv, v, device="xpu").to(dtype)
        qkvz = torch.randn(t, 3 * hv * v, device="xpu").to(dtype)  # z: the last third of in_proj's output
        z = qkvz[:, 2 * hv * v :].reshape(t, hv, v)
        y = xpu_gdn.norm_gate(norm, x, z)
        assert y is not None
        assert y.shape == x.shape
        ref = rmsnorm_fn(x, w, None, z=z, eps=norm.eps, group_size=None, norm_before_gate=True, activation=act)
        diff = (y.float() - ref.float()).abs()
        ulp = diff / ref.float().abs().clamp_min(1e-30)
        same = (y == ref).float().mean().item()
        assert ulp.max().item() < 2 ** -6, (t, ulp.max().item())
        print(f"norm_gate {dtype} {act}, weight {wdt}, T={t}: {same * 100:.2f} % identical to FLA's, "
              f"max rel diff {ulp.max().item():.2g}")


def bench(f, n=10):
    """The best of 3 mean times of f() in seconds."""
    f()
    sync()
    best = float("inf")
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(n):
            f()
        sync()
        best = min(best, (time.perf_counter() - t) / n)
    return best


def timing(dtype):
    """Times one layer for decoding (1 token, also with the fused conv1d) and prefill."""
    x, a, b, A_log, dt_bias, state, cu = make([1], dtype)
    w = (torch.randn(DIM, 4, device="xpu") * 0.5).to(IO)
    cs = torch.randn(8, DIM, 3, device="xpu").to(IO)
    idx = torch.tensor([1], dtype=torch.int32, device="xpu")
    o = torch.empty(1, HV, V, device="xpu", dtype=IO)
    dt = bench(lambda: xpu_gdn.recurrence(x, a, b, A_log, dt_bias, o, state, cu, idx, None, H, K**-0.5, 1,
                                          (w, None, cs)), 20)
    print(f"timing T=1 with the fused conv1d: {dt * 1e3:.3f} ms per layer", flush=True)
    x, a, b, A_log, dt_bias, state, cu = make([3], dtype)
    o = torch.empty(3, HV, V, device="xpu", dtype=IO)
    idx2, acc = (torch.tensor(v, dtype=torch.int32, device="xpu") for v in ([[1, 2, 3]], [3]))
    dt = bench(lambda: xpu_gdn.recurrence(x, a, b, A_log, dt_bias, o, state, cu, idx2, None, H, K**-0.5, 1,
                                          num_accepted=acc), 20)
    print(f"timing T=3, speculative: {dt * 1e3:.3f} ms per layer", flush=True)
    cs5 = torch.randn(8, DIM, 5, device="xpu").to(IO)
    dt = bench(lambda: xpu_gdn.recurrence(x, a, b, A_log, dt_bias, o, state, cu, idx2, None, H, K**-0.5, 1,
                                          (w, None, cs5), num_accepted=acc), 20)
    print(f"timing T=3, speculative with the fused conv1d: {dt * 1e3:.3f} ms per layer", flush=True)
    for lens in ([1], [512], [1516], [2048]):
        x, a, b, A_log, dt_bias, state, cu = make(lens, dtype)
        idx = torch.tensor([1], dtype=torch.int32, device="xpu")
        hi = torch.tensor([True], device="xpu")
        o = torch.empty(x.shape[0], HV, V, device="xpu", dtype=IO)

        def f(x=x, a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=state, cu=cu, o=o, idx=idx, hi=hi):
            xpu_gdn.recurrence(x, a, b, A_log, dt_bias, o, state, cu, idx, hi, H, K**-0.5, 1)

        dt = bench(f, 20 if lens[0] < 100 else 3)
        t = lens[0]
        flops = 6 * t * HV * K * V
        print(f"timing T={t}: {dt * 1e3:.3f} ms per layer, x30 layers {30 * dt * 1e3:.1f} ms, "
              f"{flops / dt / 1e9:.0f} GFLOPS, {t / (30 * dt):.0f} tokens/s for the 30 layers", flush=True)


def main():
    """Check and time."""
    dtype = torch.float32 if "--f32-state" in sys.argv else torch.float16
    check("decode", [1], [2], None, dtype)
    check("decode batch", [1, 1, 1], [5, 0, 1], None, dtype)
    check("decode 4 tokens", [4], [2], None, dtype)
    check("prefill no init", [77], [4], [False], dtype)
    check("prefill prefix", [77], [4], [True], dtype)
    check("mixed batch", [1, 1, 40, 129], [1, 2, 3, 6], [True, True, False, True], dtype)
    check("mixed batch with padding", [1, 33, 0], [7, 2, 0], [True, False, False], dtype)
    if "--quick" not in sys.argv:
        check("long prefill", [600], [1], [False], dtype)
    check_continuation(dtype)
    check_conv_decode(dtype)
    check_spec(dtype)
    check_conv_spec(dtype)
    for io in (torch.float16, torch.bfloat16):
        check_norm_gate(io)
    timing(dtype)


if __name__ == "__main__":
    main()
