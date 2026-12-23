"""Check qsa_scores of decode_step.h (the QSA indexer's scores while decoding) against qsa.py's PyTorch version.

The op rounds the queries to bf16 (as qsa_scores_mmla does for the prompts), so the reference takes rounded queries.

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
    """Queries of 1-16 tokens against 600-32003 groups in shuffled blocks of 288, 960 or 100 rows.

    (Blocks of a cache with other requests; with 100 rows, some tiles of 8 keys lie in two blocks.)
    """
    torch.ops.load_library(sys.argv[1])
    torch.manual_seed(0)
    heads, dim = 4, 128
    for n, m, rows in ((1, 600, 288), (3, 2049, 288), (8, 4097, 288), (1, 8192, 288), (5, 3333, 100), (1, 32003, 960),
                       (8, 32003, 960), (12, 4099, 100), (15, 8192, 288), (16, 32003, 960)):
        # [blocks, rows, 1, hd] as qsa.py's compressed cache; the op gets the [:, :, 0] view
        cache = torch.randn(64, rows, 1, dim).to(torch.bfloat16)
        table = torch.randperm(64)[: (m + rows - 1) // rows].to(torch.int32)
        q = torch.randn(n, heads, dim)
        got = torch.ops.frame_qwen4.qsa_scores(q, cache[:, :, 0], table, m)
        want = reference(q.to(torch.bfloat16), cache[:, :, 0], table, m)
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
