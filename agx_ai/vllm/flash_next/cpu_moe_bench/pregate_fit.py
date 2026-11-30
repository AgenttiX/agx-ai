"""Fit a per-layer correction of the pre-gating hints (QWEN38_CPU_EXPERTS_PREGATE) and evaluate it.

The GPU predicts layer l+1's experts by applying layer l+1's router W to layer l's MoE input x_l, while the router
actually sees x_{l+1} (after another attention block and another hyper-connection mix and norm). This fits, for each
layer l+1, a scale per hidden dimension d and a bias per expert c so that W (d * x_l) + c approximates the router's
logits W x_{l+1} (least squares, regularized towards d = 1, c = 0). Both are cheap on the GPU: the scale is a
multiplication of the 4 x 2560 input, the bias an addition to the 4 x 512 logits.

Reads a dump of the decode requests (``QWEN38_DECODE_XDUMP``, see ``pregate_eval.py``), fits on the first part of
its decode steps and evaluates the prefetch (the CPU experts that a budget of 7 per layer would have prefetched) on
the rest, against the plain pre-gating. With ``--out``, fits on all steps and writes the corrections as FP32
[47, 2560 + 512] (layers 1..47: d, then c) for ``QWEN38_CPU_EXPERTS_PREGATE_FIT``.

    python3 -m agx_ai.vllm.flash_next.cpu_moe_bench.pregate_fit DUMP [DUMP ...] \
        --model ~/.cache/vllm-models/Qwen3.8-Flash-Next-W4A16-FP8PLE-dense8-view [--out pregate_fit.bin]

Needs numpy.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_trace import CPU, LAYERS, RVII_DATA, placement
from pregate_eval import TOPK, load_routers, read_steps

H: int = 2560
E: int = 512


def layer_pairs(steps: list, layer: int) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """For a layer >= 1: the previous layer's inputs, this layer's inputs and this layer's routing, per token."""
    xs, ys, ids = [], [], []
    for step in steps:
        t, _, x_prev = step[layer - 1]
        t2, routes, x = step[layer]
        n = min(t, t2)
        xs.append(x_prev[:n])
        ys.append(x[:n])
        ids += [routes[i * TOPK:(i + 1) * TOPK] for i in range(n)]
    return np.concatenate(xs).astype(np.float64), np.concatenate(ys).astype(np.float64), ids


def fit_layer(w: np.ndarray, x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """The scales d [H] and biases c [E] minimizing |W (d * x) + c - W y|^2 + lam * s * |d - 1|^2.

    s is the mean diagonal of the normal equations' matrix, which makes lam independent of the scale of x.
    """
    m = w.T.astype(np.float64) @ w.astype(np.float64)  # [H, H]
    n = x.shape[0]
    target = y @ w.T.astype(np.float64)  # [n, E]
    c = np.zeros(E)
    d = np.ones(H)
    for _ in range(2):  # alternate: d for the current c, then c as the mean residual
        g = (x.T @ x) * m
        b = (x * ((target - c) @ w.astype(np.float64))).sum(axis=0)
        reg = lam * n * float(np.mean(np.diag(g))) / max(n, 1)
        d = np.linalg.solve(g + reg * np.eye(H), b + reg * np.ones(H))
        pred = (x * d) @ w.T.astype(np.float64)
        c = (target - pred).mean(axis=0)
    return d, c


def ranked(logits: np.ndarray, where: list[int]) -> list[int]:
    """The CPU experts of the top 10 per token, most tokens first, then by summed probability."""
    top = np.argsort(-logits, axis=1)[:, :TOPK]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    score: dict[int, list[float]] = defaultdict(lambda: [0, 0.0])
    for t in range(logits.shape[0]):
        for e in top[t]:
            if where[e] == CPU:
                score[int(e)][0] += 1
                score[int(e)][1] += float(p[t, e])
    return sorted(score, key=lambda e: (-score[e][0], -score[e][1]))


RANKINGS: tuple[str, ...] = ("count", "prob", "prob+prev 0.1", "prob+prev 0.3", "allprob", "allprob+prev 0.1")


def rank_variant(logits: np.ndarray, where: list[int], prev: set[int], variant: str) -> list[int]:
    """The CPU experts ranked by a variant of the score.

    "count": the tokens choosing them, then the summed probability; "prob": the summed probability of the top-10
    choices; "allprob": the summed probability over all tokens, also outside the top 10. "+prev b" adds b for the
    experts that the previous step's same layer used.
    """
    if variant == "count":
        return ranked(logits, where)
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    if variant.startswith("allprob"):
        score = p.sum(axis=0)
        cand = [e for e in range(E) if where[e] == CPU]
    else:
        top = np.argsort(-logits, axis=1)[:, :TOPK]
        mask = np.zeros_like(p)
        np.put_along_axis(mask, top, 1.0, axis=1)
        score = (p * mask).sum(axis=0)
        cand = [e for e in {int(e) for e in top.ravel()} if where[e] == CPU]
    bonus = float(variant.rsplit(maxsplit=1)[-1]) if "+prev" in variant else 0.0
    return sorted(cand, key=lambda e: -(score[e] + (bonus if e in prev else 0.0)))


def evaluate(steps: list, routers: np.ndarray, where: list[list[int]], fits: dict[int, tuple] | None,
             budget: int) -> dict[str, tuple[float, float, float]]:
    """Evaluate the prefetch of each ranking variant.

    Returns per variant the CPU experts per layer, those prefetched and used per layer, and the share of the
    prefetched ones that are used.
    """
    total = 0
    used = dict.fromkeys(RANKINGS, 0)
    prefetched = dict.fromkeys(RANKINGS, 0)
    prev: list[set[int]] = [set() for _ in range(LAYERS)]
    for step in steps:
        for layer in range(1, LAYERS):
            t, routes, _ = step[layer]
            actual = {e for e in routes if e >= 0 and where[layer][e] == CPU}
            x = step[layer - 1][2][:t].astype(np.float64)
            w = routers[layer].astype(np.float64)
            if fits is not None:
                d, c = fits[layer]
                logits = (x * d) @ w.T + c
            else:
                logits = x @ w.T
            total += len(actual)
            for v in RANKINGS:
                pre = rank_variant(logits, where[layer], prev[layer], v)[:budget]
                used[v] += len(actual & set(pre))
                prefetched[v] += len(pre)
            prev[layer] = actual
    pairs = len(steps) * (LAYERS - 1)
    return {v: (total / pairs, used[v] / pairs, used[v] / max(1, prefetched[v])) for v in RANKINGS}


def main(argv: list[str] | None = None) -> int:
    """Command line interface."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump", type=Path, nargs="+")
    parser.add_argument("--model", type=Path, required=True, help="the checkpoint directory (with the index)")
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache" / "huggingface" / "hub")
    parser.add_argument("--rankings", type=Path, default=RVII_DATA / "rankings-measured.json")
    parser.add_argument("--hot", type=int, default=24)
    parser.add_argument("--rvii", type=int, default=135)
    parser.add_argument("--budget", type=int, default=7, help="experts prefetched per layer")
    parser.add_argument("--train", type=float, default=0.5, help="the share of the steps to fit on")
    parser.add_argument("--lam", type=float, nargs="+", default=[0.01, 0.1, 1.0], help="regularization strengths")
    parser.add_argument("--out", type=Path, help="fit on all steps with the first --lam and write the corrections")
    args = parser.parse_args(argv)

    where = placement(args.rankings, args.hot, args.rvii)
    routers = load_routers(args.model, args.hub)
    steps = [s for d in args.dump for s in read_steps(d)]
    print(f"{len(steps)} decode steps")
    if args.out:
        out = np.zeros((LAYERS - 1, H + E), dtype=np.float32)
        for layer in range(1, LAYERS):
            x, y, _ = layer_pairs(steps, layer)
            d, c = fit_layer(routers[layer], x, y, args.lam[0])
            out[layer - 1, :H], out[layer - 1, H:] = d, c
        out.tofile(args.out)
        print(f"wrote {args.out}: d mean {out[:, :H].mean():.3f}, std {out[:, :H].std():.3f}; "
              f"c std {out[:, H:].std():.3f}")
        return 0

    n_train = int(len(steps) * args.train)
    train, test = steps[:n_train], steps[n_train:]
    print(f"fit on {len(train)}, evaluated on {len(test)} steps, budget {args.budget}")
    for lam in [None, *args.lam]:
        fits = None
        if lam is not None:
            fits = {}
            for layer in range(1, LAYERS):
                x, y, _ = layer_pairs(train, layer)
                fits[layer] = fit_layer(routers[layer], x, y, lam)
        name = "pre-gating" if lam is None else f"fitted (lam {lam:g})"
        for v, (cpu, used, share) in evaluate(test, routers, where, fits, args.budget).items():
            print(f"  {name:18s} {v:17s}: {used:.2f} of {cpu:.2f} CPU experts per layer prefetched and used "
                  f"({used / cpu:.1%}), {share:.1%} of the prefetched used", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
