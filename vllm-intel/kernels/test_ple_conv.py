"""Checks the Triton kernels of Qwen4's PLE convolution (vllm.models.qwen4_exp.common.ops.ple.ple_conv) on XPU.

Run in the vllm-intel:qwen4 image with the GPU: python test_ple_conv.py
Every tap of the convolution alone (a one-hot kernel) against PyTorch, in the three modes (prompts, decoding, and
verifying drafted tokens), with and without an initial state. The memory around each request's state is filled with
large values, so that a tap read from the wrong place is seen. Qwen4-35B-A3B's shapes: 8192 channels, 4 taps with a
dilation of 3 (a state of 9 tokens), 2 drafted tokens.
"""

import importlib
import sys

import torch

ple = importlib.import_module("vllm.models.qwen4_exp.common.ops.ple")
ocl = importlib.import_module("vllm.agx_intel.ocl")
C, K, DIL, SPEC = 8192, 4, 3, 2
STATE = (K - 1) * DIL
WIDTH = STATE + SPEC
JUNK = 1000.0
failed = 0


def bf(x: torch.Tensor) -> torch.Tensor:
    """Round to BF16."""
    return x.to(torch.bfloat16).float()


def case(mode: str, lens: list[int], init: list[bool], taps: list[int], accepted: list[int] | None = None,
         mixed: bool = False) -> None:
    """One call with requests of the given lengths, using only the given taps (mixed: rows scattered by a token map)."""
    global failed  # noqa: PLW0603
    n, reqs = sum(lens), len(lens)
    x = torch.randint(1, 200, (n, C)) / 16.0
    pool = torch.full((reqs + 3, WIDTH, C), JUNK)
    slots = torch.randperm(reqs + 2)[:reqs] + 1
    old = torch.randint(1, 200, (reqs, WIDTH, C)) / 16.0
    for r in range(reqs):
        if init[r]:
            pool[slots[r]] = old[r]
    weight = torch.zeros(C, K)
    weight[:, taps] = 0.5
    out, new = torch.zeros(n, C), []
    start = [sum(lens[:r]) for r in range(reqs + 1)]
    for r in range(reqs):
        offset = min(max(accepted[r] - 1, 0), SPEC) if accepted else 0
        history = old[r, offset : offset + STATE] if init[r] else torch.zeros(STATE, C)
        full = torch.cat([history, x[start[r] : start[r + 1]]])
        conv = sum(weight[:, k] * full[k * DIL : k * DIL + lens[r]] for k in range(K))
        out[start[r] : start[r + 1]] = bf(bf(conv) * bf(conv).sigmoid())
        new.append(full[1:] if mode == "spec" else full[-STATE:])
    xpu = {"device": "xpu"}
    rows = torch.randperm(n) if mixed else torch.arange(n)
    x = x[rows.argsort()]  # token t is in row rows[t]
    state = pool.to("xpu", torch.bfloat16)
    residual = torch.zeros(n, C, dtype=torch.bfloat16, **xpu)
    ple.ple_conv(
        x.to("xpu", torch.bfloat16), residual, state.transpose(1, 2), weight.to("xpu", torch.bfloat16),
        slots.to("xpu", torch.int32), torch.zeros_like(residual), mode=mode, dilation=DIL,
        query_start_loc=torch.tensor(start, dtype=torch.int32, **xpu),
        num_accepted_tokens=torch.tensor(accepted, dtype=torch.int32, **xpu) if accepted else None,
        has_initial_states=None if mode == "spec" else torch.tensor(init, **xpu),
        spec_query_len=SPEC + 1,
        token_indices=rows.to("xpu", torch.int32) if mixed else None,
    )
    ocl.wait()
    got, states = residual.cpu().float()[rows], state.cpu().float()
    wrong = ((got - out).abs() > 0.02 * out.abs() + 0.01) | got.isnan()
    wrong_states = [r for r in range(reqs) if not torch.equal(states[slots[r], : new[r].shape[0]], new[r])]
    untouched = all((states[s] == JUNK).all() for s in range(reqs + 3) if s not in slots.tolist())
    ok = not wrong.any() and not wrong_states and untouched
    failed += not ok
    if not ok or "-v" in sys.argv:
        rows = wrong.any(1).nonzero().flatten().tolist()[:12]
        print(f"{'ok   ' if ok else 'WRONG'} {mode}{' mixed' if mixed else ''} lengths {lens} initial state {init} "
              f"taps {taps}: wrong rows {rows}, wrong states {wrong_states}, others untouched {untouched}")


def main() -> None:
    """All modes and taps."""
    for taps in ([0], [1], [2], [3], [0, 1, 2, 3]):
        for lens, init in (([72], [False]), ([72], [True]), ([20], [True]), ([5], [False]), ([1], [True]),
                           ([12, 30, 3], [True, False, True])):
            case("prefill", lens, init, taps)
        case("prefill", [12, 30, 3], [True, False, True], taps, mixed=True)
        case("spec", [3, 3], [True, True], taps, [2, 1], mixed=True)
        case("decode", [1], [True], taps)
        case("decode", [1, 1, 1], [True, False, True], taps)
        for accepted in (1, 2, 3):
            case("spec", [3], [True], taps, [accepted])
        case("spec", [3, 3], [True, True], taps, [3, 1])
    print("OK" if not failed else f"{failed} cases failed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
