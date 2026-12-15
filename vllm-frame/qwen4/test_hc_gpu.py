r"""Check the hyper-connections' products on the GPU (frame_vk's hc_products, gemm_q8.comp) against float32 and the CPU.

u = up(silu(down(normed) / hc)) for a prompt chunk, with random int8 weights (scales per group of 32): on the GPU (the
activations quantized per row to uint8, as for the other GEMMs), with the CPU's BF16 products (hc_mix of qwen4_ops.cpp
for more than 8 rows), and in float32 with the exact weights. Also hc_mix as a whole with the weights on the GPU
(q8_adopt) against hc_mix on the CPU. Prints the relative RMS errors and the times.

Run it in the image with the GPU:
podman run --rm --device /dev/dri --group-add keep-groups -v .:/t:ro --entrypoint /opt/venv/bin/python3 \
    ghcr.io/agenttix/agx-ai/vllm-frame:latest /t/test_hc_gpu.py /path/to/_C_frame_qwen4.abi3.so \
    /path/to/_C_frame_vk.abi3.so
"""

import sys
import time

import torch  # pyrefly: ignore[missing-import]

H, HC, R, EPS = 2048, 4, 256, 1e-6


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative RMS difference of a from b."""
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def best_ms(f, n: int = 5) -> tuple[float, object]:
    """The best time of n calls of f, and its result."""
    ms, out = float("inf"), None
    for _ in range(n):
        t0 = time.perf_counter()
        out = f()
        ms = min(ms, (time.perf_counter() - t0) * 1e3)
    return ms, out


def main() -> None:
    """2304 and 1151 rows."""
    torch.ops.load_library(sys.argv[1])
    torch.ops.load_library(sys.argv[2])
    g = torch.Generator().manual_seed(0)
    nw = (torch.randn(HC * H, generator=g) * 0.1).bfloat16()
    dq = torch.randint(-127, 128, (R, HC * H), dtype=torch.int8, generator=g)
    ds = torch.rand(R, HC * H // 32, generator=g) * 1e-3
    uq = torch.randint(-127, 128, (HC * H, R), dtype=torch.int8, generator=g)
    us = torch.rand(HC * H, R // 32, generator=g) * 1e-2
    inj = torch.randn(HC, HC * H, generator=g) * 0.01
    dw = (dq.float().view(R, -1, 32) * ds.unsqueeze(-1)).view(R, -1)
    uw = (uq.float().view(HC * H, -1, 32) * us.unsqueeze(-1)).view(HC * H, R)
    gdq, gds = torch.ops.frame_vk.q8_adopt(dq, ds)
    guq, gus = torch.ops.frame_vk.q8_adopt(uq, us)
    assert gdq.data_ptr() != dq.data_ptr(), "the GPU did not take the weights"
    assert guq.data_ptr() != uq.data_ptr(), "the GPU did not take the weights"
    for a, b in ((gdq, dq), (gds, ds), (guq, uq), (gus, us)):
        assert torch.equal(a, b)
    for t in (2304, 1151):
        x = torch.randn(t, HC * H, generator=g).bfloat16()
        # a real normed input: the per-stream RMSNorm of hc_mix
        xs = x.float().view(t, HC, H)
        normed = (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + EPS) * (1 + nw.float().view(HC, H)))
        normed = normed.bfloat16().view(t, -1)
        ref = torch.nn.functional.silu(normed.float() @ dw.t() / HC) @ uw.t()
        ms_gpu, u_gpu = best_ms(lambda normed=normed: torch.ops.frame_vk.hc_products(normed, gdq, guq, 1.0 / HC))
        gt = (dw.bfloat16() @ normed.t()).t()
        u_cpu = torch.nn.functional.linear(torch.nn.functional.silu(gt.float() / HC).bfloat16(), uw.bfloat16())
        print(f"{t} rows: products on the GPU {ms_gpu:.1f} ms; relative error against float32: GPU "
              f"{rel(u_gpu, ref):.2e}, CPU (BF16) {rel(u_cpu, ref):.2e}")
        ms_c, (m_c, i_c) = best_ms(lambda x=x: torch.ops.frame_qwen4.hc_mix(x, nw, dq, ds, uq, us, inj, HC, EPS))
        ms_g, (m_g, i_g) = best_ms(lambda x=x: torch.ops.frame_qwen4.hc_mix(x, nw, gdq, gds, guq, gus, inj, HC, EPS))
        print(f"{t} rows: hc_mix {ms_c:.1f} ms on the CPU, {ms_g:.1f} ms with the GPU; the mix differs by "
              f"{rel(m_g, m_c):.2e}, the injection weights by {rel(i_g, i_c):.2e}")
        assert rel(u_gpu, ref) < 3e-2
        assert torch.equal(i_g, i_c)
    print("OK")


if __name__ == "__main__":
    main()
