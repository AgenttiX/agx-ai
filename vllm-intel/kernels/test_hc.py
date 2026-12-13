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
    print("OK")


if __name__ == "__main__":
    main()
