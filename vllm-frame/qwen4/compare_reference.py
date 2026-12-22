"""Compare a vLLM server's prompt logprobs with those of reference.py (transformers).

Per 256 positions: the mean absolute difference of the log-probability of the actual next token, and how often the top
token is the same (../changelog.md#qwen4-35b-a3b-2026-12-06).

usage (in the image, for torch): python3 compare_reference.py TOKENS.json REF.pt [PORT] [N]
"""

import json
import sys
import urllib.request

import torch  # pyrefly: ignore[missing-import]


def main() -> None:
    """Request the prompt logprobs and compare them."""
    ids = json.load(open(sys.argv[1]))  # noqa: PTH123, SIM115
    ref = torch.load(sys.argv[2])
    port = sys.argv[3] if len(sys.argv) > 3 else "9935"
    n = int(sys.argv[4]) if len(sys.argv) > 4 else len(ids)
    ids = ids[:n]
    url = f"http://localhost:{port}/v1"
    with urllib.request.urlopen(f"{url}/models") as r:
        model = json.load(r)["data"][0]["id"]
    req = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 5}
    request = urllib.request.Request(f"{url}/completions", json.dumps(req).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as r:
        out = json.load(r)
    plp = out["choices"][0]["prompt_logprobs"]
    diffs, agree = [], 0
    for i in range(1, n):
        top = min(plp[i].items(), key=lambda kv: kv[1]["rank"])[0]
        diffs.append(abs(plp[i][str(ids[i])]["logprob"] - ref["lp_next"][i - 1].item()))
        agree += int(int(top) == ref["top1"][i - 1].item())
    d = torch.tensor(diffs)
    for lo in range(1, n, 256):
        seg = d[lo - 1 : lo + 255]
        print(f"positions {lo}-{lo + 256}: mean |dlogprob| {seg.mean():.4f}, max {seg.max():.3f}")
    print(f"top-1 agreement {agree}/{n - 1}; mean |dlogprob| {d.mean():.4f}")


if __name__ == "__main__":
    main()
