"""Checks the fused hyper-connection projections (vllm.agx_intel.xpu_hc) against PyTorch and times them.

Run in the vllm-intel image with the GPU: python test_hc.py
"""

import importlib
import time

import torch

xpu_hc = importlib.import_module("vllm.agx_intel.xpu_hc")
xpu_dense = importlib.import_module("vllm.agx_intel.xpu_dense")
ocl = importlib.import_module("vllm.agx_intel.ocl")
HC, H, LOWRANK, PAD = 4, 2048, 256, 12


def bench(f, n=100):
    """The mean time of f() in seconds."""
    f()
    ocl.wait()
    t = time.perf_counter()
    for _ in range(n):
        f()
    ocl.wait()
    return (time.perf_counter() - t) / n


def rel(a, b):
    """The relative error of a against b."""
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def main():
    """Qwen4-35B-A3B's shapes: down + injection [272, 8192], up [8192, 256], 1-4 rows."""
    w_down = (torch.randn(LOWRANK + HC + PAD, HC * H, device="xpu") * 0.02).bfloat16()
    w_up = (torch.randn(HC * H, LOWRANK, device="xpu") * 0.05).bfloat16()
    for m in range(1, xpu_dense.GEMV_MAX_M + 1):
        xn = torch.randn(m, HC * H, device="xpu").bfloat16()
        # The unfused ops: a bf16 GEMV output, then hc_silu (silu(v / HC), stored as bf16), and hc_gate_mix.
        y = (xn.float() @ w_down.float().T).bfloat16()
        t = y[:, :LOWRANK].float() / HC
        ref_low = (t * torch.sigmoid(t)).bfloat16()
        ref_inj = y[:, LOWRANK:]
        low, inj = xpu_hc.down_silu(xn, w_down, LOWRANK, HC)
        assert low.shape == (m, LOWRANK)
        assert inj.shape == (m, HC + PAD)
        e_low, e_inj = rel(low, ref_low), rel(inj, ref_inj)
        assert e_low < 0.01, (m, e_low)
        assert e_inj < 0.01, (m, e_inj)
        g = (ref_low.float() @ w_up.float().T).bfloat16().float()
        ref_mix = (torch.sigmoid(g) * xn.float()).view(m, HC, H).sum(1).div(HC).bfloat16()
        mix = xpu_hc.up_gate_mix(low, w_up, xn, HC)
        assert mix.shape == (m, H)
        e_mix = rel(mix, ref_mix)
        assert e_mix < 0.01, (m, e_mix)
        dt_down = bench(lambda xn=xn: xpu_hc.down_silu(xn, w_down, LOWRANK, HC))
        dt_up = bench(lambda low=low, xn=xn: xpu_hc.up_gate_mix(low, w_up, xn, HC))
        print(f"M={m}: rel err {e_low:.4f} / {e_inj:.4f} / {e_mix:.4f}, down {dt_down * 1e6:.0f} us, "
              f"up + mix {dt_up * 1e6:.0f} us")
    combine()
    print("OK")


def combine():
    """hc_combine_norm in OpenCL C (VLLM_XPU_HC_COMBINE_OCL=1) against Triton's, 1-4 and 64 rows."""
    hc_ops = importlib.import_module("vllm.models.qwen4_exp.xpu.ops.hc")
    xpu_hc.COMBINE = True
    w_shared = (torch.randn(H, device="xpu") * 0.1).bfloat16()
    w_full = (torch.randn(HC * H, device="xpu") * 0.1).bfloat16()
    for m in (1, 2, 3, 4, 64):
        res = torch.randn(m, HC * H, device="xpu").bfloat16()
        # The block output and the injection logits as views into wider tensors, as in the model.
        wide = torch.randn(m, 2 * H + 8, device="xpu").bfloat16()
        inj = torch.randn(m, LOWRANK + HC + PAD, device="xpu").bfloat16()[:, LOWRANK : LOWRANK + HC]
        gated = hc_ops.GatedSharedMoEOutput(
            routed=wide[:, :H], shared=wide[:, H : 2 * H], shared_gate=torch.randn(m, 1, device="xpu").bfloat16()
        )
        for block, w, injection in ((wide[:, :H], w_shared, inj), (gated, w_full, None), (gated, w_shared, inj)):
            args = (res, block, injection, w, 1e-6, HC)
            got = xpu_hc.combine_norm(*args)
            assert got is not None, m
            ref = hc_ops.hc_combine_norm(*args)
            # out within one BF16 ulp, y within two: the sigmoids of the gates (OpenCL C's exp against Triton's) and the
            # sum of squares (another order) may differ in the last bit of FP32, which flips a rounding now and then
            # (y also inherits out's).
            for a, b, tol in zip(got, ref, (2**-7, 2**-6), strict=True):
                ulp = ((a.float() - b.float()).abs() / b.float().abs().clamp_min(1e-30)).max().item()
                assert ulp <= tol, (m, ulp)
            same = min((a == b).float().mean().item() for a, b in zip(got, ref, strict=True)) * 100
        # A row offset that is not 16-byte aligned: not supported (None), the caller uses Triton's.
        odd = torch.randn(m * HC * H + 1, device="xpu").bfloat16()[1:].view(m, HC * H)
        assert xpu_hc.combine_norm(odd, wide[:, :H], inj, w_shared, 1e-6, HC) is None
        dt_ocl = bench(lambda a=args: xpu_hc.combine_norm(*a))
        dt_tri = bench(lambda a=args: hc_ops.hc_combine_norm(*a))
        print(f"combine_norm M={m}: {same:.2f} % identical, OpenCL C {dt_ocl * 1e6:.0f} us, "
              f"Triton {dt_tri * 1e6:.0f} us")


if __name__ == "__main__":
    main()
