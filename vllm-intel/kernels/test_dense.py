"""Checks dense.cl (vllm.agx_intel.xpu_dense) against a PyTorch reference and times it against torch.

Run in the vllm-intel image with the GPU: python test_dense.py [--fp16]
"""

import importlib
import sys
import time

import torch

xpu_dense = importlib.import_module("vllm.agx_intel.xpu_dense")
ocl = importlib.import_module("vllm.agx_intel.ocl")
DTYPE = torch.float16 if "--fp16" in sys.argv else torch.bfloat16


def bench(f, n=50):
    """The mean time of f() in seconds."""
    f()
    ocl.wait()
    t = time.perf_counter()
    for _ in range(n):
        f()
    ocl.wait()
    return (time.perf_counter() - t) / n


def main():
    """Check and time Qwen4-35B-A3B's hyper-connection and router shapes and a square one."""
    for n, k in [(272, 8192), (8192, 256), (256, 2048), (2048, 2048), (100, 64), (36, 2048)]:
        w = (torch.randn(n, k, device="xpu") * 0.02).to(DTYPE)
        for m in range(1, xpu_dense.GEMV_MAX_M + 1):
            x = torch.randn(m, k, device="xpu").to(DTYPE)
            assert xpu_dense.supported(x, w)
            y = xpu_dense.gemv(x, w)
            assert y.dtype == DTYPE
            assert y.shape == (m, n)
            ref = x.float() @ w.float().T
            err = ((y.float() - ref).norm() / ref.norm()).item()
            assert err < 0.01, (n, k, m, err)
            # A strided input (a column slice) is copied first.
            xs = torch.randn(m, k + 8, device="xpu").to(DTYPE)[:, 8:]
            ref_s = xs.float() @ w.float().T
            err_s = ((xpu_dense.gemv(xs, w).float() - ref_s).norm() / ref_s.norm()).item()
            assert err_s < 0.01, (n, k, m, err_s)
            dt = bench(lambda x=x, w=w: xpu_dense.gemv(x, w))
            dt_torch = bench(lambda x=x, w=w: torch.nn.functional.linear(x, w))
            print(f"N={n} K={k} M={m}: rel err {err:.4f}, {dt * 1e6:.0f} us ({n * k * 2 / dt / 1e9:.1f} GB/s), "
                  f"torch {dt_torch * 1e6:.0f} us")
    x = torch.randn(xpu_dense.GEMV_MAX_M + 1, 256, device="xpu").to(DTYPE)
    assert not xpu_dense.supported(x, torch.zeros(16, 256, device="xpu", dtype=DTYPE))
    print("OK")


if __name__ == "__main__":
    main()
