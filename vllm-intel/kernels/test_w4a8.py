"""Checks w4a8.cl (vllm.agx_intel.xpu_w4a8) against a PyTorch reference and times it.

Run in the vllm-intel image with the GPU: python test_w4a8.py [--quick] [--g128] [--bf16] [M ...]
(--g128: a group size of 128; --bf16: bfloat16 activations)
"""

import importlib
import sys
import time

import torch
import vllm.model_executor.kernels.linear  # noqa: F401  (imports xpu_w4a8 first, avoiding a circular import)

xpu_w4a8 = importlib.import_module("vllm.agx_intel.xpu_w4a8")
ocl = importlib.import_module("vllm.agx_intel.ocl")
GROUP = 128 if "--g128" in sys.argv else 32
DTYPE = torch.bfloat16 if "--bf16" in sys.argv else torch.float16


def make(n, k):
    """Random compressed-tensors int4 weights [N, K / 8] (value + 8, 8 per word) and scales [N, K / GROUP]."""
    vals = torch.randint(0, 16, (n, k), dtype=torch.int32, device="xpu")
    packed = torch.zeros((n, k // 8), dtype=torch.int32, device="xpu")
    for i in range(8):
        packed |= vals[:, i::8] << (4 * i)
    scales = (torch.rand(n, k // GROUP, device="xpu") * 0.02 + 0.001).half()
    w = (vals - 8).float().view(n, k // GROUP, GROUP) * scales.float()[..., None]
    return packed, scales, w.view(n, k)


def bench(f, n=20):
    """The mean time of f() in seconds."""
    f()
    ocl.wait()
    t = time.perf_counter()
    for _ in range(n):
        f()
    ocl.wait()
    return (time.perf_counter() - t) / n


MS = [int(a) for a in sys.argv[1:] if a.isdigit()]


def main():
    """Check and time the shapes (only the first two with --quick)."""
    quick = "--quick" in sys.argv
    shapes = [(10240, 2560), (2560, 10240), (2048, 1536), (6144, 1536), (512, 2560)]
    for n, k in shapes[:2] if quick else shapes:
        packed, scales, w = make(n, k)
        wq = xpu_w4a8.repack_q4_0(packed)
        for m in (MS if MS else (1, 2, 3, 4, 8, 16, 100, 512, 2048)):
            x = torch.randn(m, k, device="xpu").to(DTYPE)
            y = xpu_w4a8.linear_impl(x, wq, scales)
            assert y.dtype == DTYPE
            ref = x.float() @ w.T
            err = ((y.float() - ref).norm() / ref.norm()).item()
            assert err < 0.02, (n, k, m, err)
            dt = bench(lambda x=x, wq=wq, scales=scales: xpu_w4a8.linear_impl(x, wq, scales))
            print(f"N={n} K={k} M={m}: rel err {err:.4f}, {dt * 1e6:.0f} us, {n * k * 0.5625 / dt / 1e9:.1f} GB/s, "
                  f"{2 * m * n * k / dt / 1e12:.2f} TOPS")


if __name__ == "__main__":
    main()
