r"""Exactness and speed of agx_gfx906/encoder_attn.py against vLLM's Triton prefill kernel (bidirectional attention).

Run in the image, with this directory mounted:
    docker run --rm --device /dev/dri --device /dev/kfd --group-add video -v $PWD/vllm-radeon-vii:/w \
        --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-gfx906:latest /w/test_encoder_attn.py
"""

from collections.abc import Callable
import importlib.util
import itertools
import sys
import time
from types import ModuleType

import torch
from vllm.v1.attention.ops.triton_prefill_attention import context_attention_fwd  # pyrefly: ignore

_spec = importlib.util.spec_from_file_location("encoder_attn", "/w/agx_gfx906/encoder_attn.py")
assert _spec is not None
assert _spec.loader is not None
ea: ModuleType = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ea)

# EmbeddingGemma 2: 4 query heads, 2 KV heads of 256, scale 1 (normalized q and k), a window of 512 on 20 of 24 layers.
HEADS: int = 4
KV_HEADS: int = 2
DIM: int = 256
SCALE: float = 1.0
WINDOW = (512, 512)
CASES: dict[str, list[int]] = {
    "1 token": [1],
    "7 tokens": [7],
    "16 x 500": [500] * 16,
    "64 x 100": [100] * 64,
    "mixed short": [3, 50, 120, 128, 129, 500, 511, 512, 513, 514],
    "mixed long": [700, 2000, 37, 1500, 4],
    "8192": [8192],
    "64 x 128": [128] * 64,
}


def make(lens: list[int]) -> tuple[torch.Tensor, ...]:
    """Normalized random q and k (as after Gemma's q_norm and k_norm), random v, and the start offsets."""
    t = sum(lens)
    q = torch.nn.functional.normalize(torch.randn(t, HEADS, DIM, device="cuda"), dim=-1) * 4
    k = torch.nn.functional.normalize(torch.randn(t, KV_HEADS, DIM, device="cuda"), dim=-1) * 4
    v = torch.randn(t, KV_HEADS, DIM, device="cuda")
    starts = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32)
    return q.half(), k.half(), v.half(), starts


def reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, starts: torch.Tensor,
              window: tuple[int, int]) -> torch.Tensor:
    """FP32 attention per text with the window mask."""
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    s = starts.tolist()
    for a, b in itertools.pairwise(s):
        pos = torch.arange(b - a, device=q.device)
        mask = ea.band(pos, pos, window)
        qq, kk, vv = (x[a:b].float().transpose(0, 1) for x in (q, k, v))
        kk = kk.repeat_interleave(HEADS // KV_HEADS, 0)
        vv = vv.repeat_interleave(HEADS // KV_HEADS, 0)
        for h in range(HEADS):  # one head at a time: 256 MiB of scores for 8192 tokens
            att = (qq[h] @ kk[h].T * SCALE).masked_fill(~mask, float("-inf")).softmax(-1)
            out[a:b, h] = att @ vv[h]
    return out


def triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, starts: torch.Tensor,
           window: tuple[int, int]) -> torch.Tensor:
    """VLLM's Triton prefill kernel."""
    o = torch.empty_like(q)
    s = starts.to(q.device)
    context_attention_fwd(q, k, v, o, s[:-1], s[1:] - s[:-1], int((s[1:] - s[:-1]).max()), is_causal=False,
                          softmax_scale=SCALE, sliding_window_q=window[0], sliding_window_k=window[1])
    return o


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, starts: torch.Tensor,
         window: tuple[int, int]) -> torch.Tensor:
    """agx_gfx906/encoder_attn.py."""
    o = torch.empty_like(q)
    ea.forward(q, k, v, o, starts, window, SCALE)
    return o


def timed(fn: Callable[..., torch.Tensor], *args: object) -> float:
    """Milliseconds per call (wall time, so including the host's work)."""
    fn(*args)
    torch.cuda.synchronize()
    reps = 5
    t = time.perf_counter()
    for _ in range(reps):
        fn(*args)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1e3


def main() -> int:
    """Compare both kernels with the FP32 reference for every case; 1 if the SDPA path is less exact."""
    torch.manual_seed(0)
    fails = 0
    print(f"{'case':12s} {'window':>10s} {'Triton err':>10s} {'SDPA err':>9s} {'Triton ms':>9s} {'SDPA ms':>8s}")
    for name, lens in CASES.items():
        q, k, v, starts = make(lens)
        for window in (WINDOW, (-1, -1)):
            ref = reference(q, k, v, starts, window)
            et = (triton(q, k, v, starts, window).float() - ref).abs().max().item()
            es = (sdpa(q, k, v, starts, window).float() - ref).abs().max().item()
            # The kernels round p to FP16 before p @ v, like SDPA: the error is that of FP16 outputs.
            ok = es <= max(2 * et, 2e-3)
            fails += not ok
            tt = timed(triton, q, k, v, starts, window)
            ts = timed(sdpa, q, k, v, starts, window)
            print(f"{name:12s} {window[0]:>10d} {et:10.1e} {es:9.1e} {tt:9.2f} {ts:8.2f} {'' if ok else 'FAIL'}",
                  flush=True)
    print("FAILS", fails)
    return int(fails > 0)


if __name__ == "__main__":
    sys.exit(main())
