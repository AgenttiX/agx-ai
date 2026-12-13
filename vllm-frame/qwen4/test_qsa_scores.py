"""Check qsa_scores of decode_step.h (the QSA indexer's scores while decoding) against qsa.py's PyTorch version.

Run it in the image (README.md): python3 test_qsa_scores.py /path/to/_C_frame_qwen4.abi3.so
"""

import sys
import time

import torch  # pyrefly: ignore[missing-import]


def reference(q: torch.Tensor, compressed: torch.Tensor, table: torch.Tensor, m: int) -> torch.Tensor:
    """QSAIndexerCPU._scores: the keys of groups 0..m through the block table, relu(q . key) summed over the heads."""
    pos = torch.arange(m)
    keys = compressed[table[torch.div(pos, compressed.shape[1], rounding_mode="floor")].long(),
                      pos % compressed.shape[1]].float()
    return torch.relu(torch.einsum("thd,bd->thb", q.float(), keys)).sum(1)


def main() -> None:
    """Queries of 1-8 tokens against 600-8192 groups in shuffled blocks of 288 rows (a cache with other requests)."""
    torch.ops.load_library(sys.argv[1])
    torch.manual_seed(0)
    rows, heads, dim = 288, 4, 128
    # [blocks, rows, 1, hd] as qsa.py's compressed cache; the op gets the [:, :, 0] view
    cache = torch.randn(64, rows, 1, dim).to(torch.bfloat16)
    for n, m in ((1, 600), (3, 2049), (8, 4097), (1, 8192)):
        table = torch.randperm(64)[: (m + rows - 1) // rows].to(torch.int32)
        q = torch.randn(n, heads, dim)
        got = torch.ops.frame_qwen4.qsa_scores(q, cache[:, :, 0], table, m)
        want = reference(q, cache[:, :, 0], table, m)
        err = ((got - want).abs().max() / want.abs().max()).item()
        t0 = time.perf_counter()
        for _ in range(20):
            torch.ops.frame_qwen4.qsa_scores(q, cache[:, :, 0], table, m)
        t1 = time.perf_counter()
        for _ in range(20):
            reference(q, cache[:, :, 0], table, m)
        t2 = time.perf_counter()
        print(f"n={n} m={m}: largest difference {err:.1e} of the largest score; "
              f"{(t1 - t0) / 20 * 1e3:.3f} ms (PyTorch {(t2 - t1) / 20 * 1e3:.3f} ms)")
        assert err < 1e-5, err


if __name__ == "__main__":
    main()
