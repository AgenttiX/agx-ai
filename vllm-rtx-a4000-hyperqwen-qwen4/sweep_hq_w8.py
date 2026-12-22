"""Sweep HyperQwen's small-M int8 GEMV (hq_w8a16, M <= 16) launch configs on this GPU, in CUDA graphs.

Runs in HyperQwen's image (README.md, Decode kernels on the A4000):

    docker run --rm --gpus '"device=0"' --entrypoint /app/venv/bin/python3 -v $PWD:/w IMAGE \
        /w/sweep_hq_w8.py /w/shapes.txt /w/tuned.json

SHAPES_FILE has lines "[hq_w8 shape] M=.. N=.. K=.. G=.." (as printed by a server whose ``_impl`` of
``vllm/model_executor/layers/quantization/hq_w8a16_op.py`` logs each new shape); OUT_JSON gets the entries that beat
the config in use by more than 5 %, as "NxK": [BLOCK_N, SPLIT_K, num_warps, num_stages] for its ``_SMALL`` table.
For each (N, K) with M <= 16: the current config (the _SMALL entry, else the generic (32, 1, 4, 3)) against a grid,
at M = 1, 4, 9 (one token, MTP verify rows). 40 distinct weights per graph (not in L2), 30 replays.
Exactness: each candidate's output against the current config's (fp32 sums in another order: max rel err printed).
"""

import itertools
import json
from pathlib import Path
import re
import sys

import torch
import triton
from vllm.model_executor.layers.quantization import hq_w8a16_op as op

LAYERS = 40
torch.manual_seed(0)
dev = torch.device("cuda")


def launch(x, wq, scale, y, cfg, counter):
    """One GEMV y = x @ dequant(wq).T with a given (BLOCK_N, SPLIT_K, num_warps, num_stages)."""
    M, K = x.shape
    N = wq.shape[0]
    G = K // scale.shape[1]
    bn, split, nw, ns = cfg
    nt = triton.cdiv(N, bn)
    if split == 1:
        kernel = op._hq_w8_kernel  # noqa: SLF001
        kernel[(nt, 1, 1)](x, wq, scale, y, M, N, K, x.stride(0), y.stride(0), G=G, BLOCK_M=16,
                           BLOCK_N=bn, K_PER=K, num_warps=nw, num_stages=ns)
    else:
        ws = torch.empty(split * 16 * N, dtype=torch.float32, device=x.device)
        kernel = op._hq_w8_sema_kernel  # noqa: SLF001
        kernel[(nt, split)](x, wq, scale, y, ws, counter, M, N, K, x.stride(0), y.stride(0),
                            G=G, BLOCK_M=16, BLOCK_N=bn, SPLIT_K=split, K_PER=K // split,
                            num_warps=nw, num_stages=ns)


def time_cfg(xs, ws, ss, cfg):
    """Microseconds per GEMV over the distinct weights, replayed in a CUDA graph, and the first output."""
    N = ws[0].shape[0]
    M = xs.shape[0]
    counters = [torch.zeros(max(triton.cdiv(N, cfg[0]), 64), dtype=torch.int32, device=dev) for _ in ws]
    ys = [torch.empty(M, N, dtype=torch.bfloat16, device=dev) for _ in ws]
    for i in range(len(ws)):  # compile and warm outside the graph
        launch(xs, ws[i], ss[i], ys[i], cfg, counters[i])
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(len(ws)):
            launch(xs, ws[i], ss[i], ys[i], cfg, counters[i])
    g.replay()
    torch.cuda.synchronize()
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    reps = 30
    t0.record()
    for _ in range(reps):
        g.replay()
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1) * 1000 / reps / len(ws), ys[0].float()


def main() -> None:
    """Sweep every (N, K) of the shapes file with M <= 16."""
    shapes = set()
    for line in Path(sys.argv[1]).read_text().splitlines():
        m = re.search(r"M=(\d+) N=(\d+) K=(\d+) G=(\d+)", line)
        if m and int(m.group(1)) <= 16:
            shapes.add((int(m.group(2)), int(m.group(3)), int(m.group(4))))
    grid = list(itertools.product((16, 32, 64, 128), (1, 2, 4, 8), (4,), (2, 3, 4)))
    best = {}
    for N, K, G in sorted(shapes):
        cur = op._SMALL.get((N, K), (32, 1, 4, 3))  # noqa: SLF001
        ws = [torch.randint(-127, 128, (N, K), dtype=torch.int8, device=dev) for _ in range(LAYERS)]
        ss = [(torch.rand(N, K // G, device=dev) * 0.002 + 0.0005).to(torch.bfloat16) for _ in range(LAYERS)]
        total = {}
        for M in (1, 4, 9):
            xs = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
            t_cur, ref = time_cfg(xs, ws, ss, cur)
            for cfg in grid:
                split = cfg[1]
                if K % (split * G) or (K // split) < G:
                    continue
                try:
                    t, y = time_cfg(xs, ws, ss, cfg)
                except Exception:  # noqa: BLE001 (out of resources etc.)
                    continue
                err = ((y - ref).abs().max() / ref.abs().max()).item()
                if err > 1e-2:
                    print(f"  {N}x{K} M={M} {cfg}: wrong ({err:.3g})")
                    continue
                total.setdefault(cfg, {})[M] = t
            total.setdefault(("cur", *cur), {})[M] = t_cur
        full = {c: v for c, v in total.items() if len(v) == 3}
        # weight: single-token decode (M=1) and MTP verify (4, 9) equally
        score = {c: sum(v.values()) for c, v in full.items()}
        win = min((c for c in score if c[0] != "cur"), key=score.get)
        curk = ("cur", *cur)
        print(f"{N}x{K} G={G}: current {cur} {[round(full[curk][m], 1) for m in (1, 4, 9)]} us; "
              f"best {win} {[round(full[win][m], 1) for m in (1, 4, 9)]} us "
              f"({100 * (1 - score[win] / score[curk]):.0f} % less)", flush=True)
        if score[win] < 0.95 * score[curk]:
            best[f"{N}x{K}"] = list(win)
        del ws, ss
        torch.cuda.empty_cache()
    Path(sys.argv[2]).write_text(json.dumps(best, indent=1))
    print("tuned entries:", best)


if __name__ == "__main__":
    main()
