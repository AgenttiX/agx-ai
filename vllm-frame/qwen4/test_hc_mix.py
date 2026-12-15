"""Check hc_mix of qwen4_ops.cpp for prompts against PyTorch.

More than 8 rows: BF16 products, the gates from a table of all BF16 values. The reference: the per-stream RMSNorm,
up(silu(down(normed) / hc)), the mean over the streams of sigmoid(up) * normed, and the injection weights
2 * sigmoid(normed . inject / hc).

Run it in the image (README.md): python3 test_hc_mix.py /path/to/_C_frame_qwen4.abi3.so
"""

import sys
import time

import torch  # pyrefly: ignore[missing-import]

H, HC, R, EPS = 2048, 4, 256, 1e-6


def reference(x: torch.Tensor, nw: torch.Tensor, dw: torch.Tensor, uw: torch.Tensor,
              inj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The mix with the op's roundings to BF16 (the normed input, the products' outputs)."""
    t = x.shape[0]
    xs = x.float().view(t, HC, H)
    normed = (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + EPS) * (1 + nw.float().view(HC, H))).bfloat16()
    g = (dw @ normed.view(t, -1).t()).t().float() / HC
    u = torch.nn.functional.linear(torch.nn.functional.silu(g).bfloat16(), uw).float()
    gate = torch.sigmoid(u).view(t, HC, H)
    mixed = (gate * normed.float()).mean(1).bfloat16()
    inject = 2 * torch.sigmoid(normed.view(t, -1).float() @ inj.t() / HC)
    return mixed, inject


def main() -> None:
    """2304 and 1152 rows (prompt chunks), 1151 and 13 rows, random int8 weights."""
    torch.ops.load_library(sys.argv[1])
    g = torch.Generator().manual_seed(0)
    nw = (torch.randn(HC * H, generator=g) * 0.1).bfloat16()
    dq = torch.randint(-127, 128, (R, HC * H), dtype=torch.int8, generator=g)
    ds = torch.rand(R, HC * H // 32, generator=g) * 1e-3
    uq = torch.randint(-127, 128, (HC * H, R), dtype=torch.int8, generator=g)
    us = torch.rand(HC * H, R // 32, generator=g) * 1e-2
    inj = torch.randn(HC, HC * H, generator=g) * 0.01
    dw = (dq.float().view(R, -1, 32) * ds.unsqueeze(-1)).view(R, -1).bfloat16()
    uw = (uq.float().view(HC * H, -1, 32) * us.unsqueeze(-1)).view(HC * H, R).bfloat16()
    for t in (2304, 1152, 1151, 13):
        x = torch.randn(t, HC * H, generator=g).bfloat16()
        ms = float("inf")
        for _ in range(5):  # the best of 5 calls
            t0 = time.perf_counter()
            mixed, inject = torch.ops.frame_qwen4.hc_mix(x, nw, dq, ds, uq, us, inj, HC, EPS)
            ms = min(ms, (time.perf_counter() - t0) * 1e3)
        ref_m, ref_i = reference(x, nw, dw, uw, inj)
        err_m = ((mixed.float() - ref_m.float()).norm() / ref_m.float().norm()).item()
        err_i = ((inject - ref_i).norm() / ref_i.norm()).item()
        print(f"{t} rows: {ms:.1f} ms, relative error of the mix {err_m:.1e}, of the injection weights {err_i:.1e}")
        # BF16 roundings (~4e-3 per value) in a different order than oneDNN's
        assert err_m < 1e-2, err_m
        assert err_i < 1e-3, err_i
    print("OK")


if __name__ == "__main__":
    main()
