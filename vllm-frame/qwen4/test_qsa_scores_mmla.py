"""Check qsa_scores_mmla and qsa_select of qwen4_ops.cpp (the QSA indexer's prompt scores and selection).

qsa_scores_mmla against qsa.py's float32 version, and the time of both; then qsa_select (the 512 best groups per
query) against a PyTorch reference with ties, and its time.

The op rounds the queries to bf16 (the keys are bf16 in the cache), so it is compared with the float32 scores of the
bf16-rounded queries (equal up to the order of the sums) and of the float32 ones (the rounding's effect), and the
selection of the 512 best groups per query is compared. Run it in the image (README.md):
python3 test_qsa_scores_mmla.py /path/to/_C_frame_qwen4.abi3.so
"""

import sys
import time

import torch  # pyrefly: ignore[missing-import]


def reference(q: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """QSAIndexerCPU._scores: relu(q . key) summed over the heads, float32."""
    return torch.relu(torch.einsum("thd,bd->thb", q.float(), keys.float())).sum(1)


def select_reference(scores: torch.Tensor, visible: int, topk: int) -> list[int]:
    """The topk best groups of one query's scores[:visible], ties to the lower group, in group order."""
    order = sorted(range(visible), key=lambda g: (-scores[g].item(), g))
    return sorted(order[:topk])


def check_select() -> None:
    """qsa_select against select_reference: scores with many ties, and negative ones (the comparison fallback)."""
    ratio, topk, width = 4, 512, 2048 + 3
    for name, scores in (("ties", (torch.rand(6, 3000) * 20).floor()), ("negative", torch.randn(6, 3000))):
        visible = torch.tensor([3000, 2999, 600, 513, 512, 100])
        positions = visible * ratio + torch.tensor([0, 1, 2, 2, 0, 2])  # the open group: at most 3 tokens
        rows, count = torch.ops.frame_qwen4.qsa_select(scores, visible, positions, topk, ratio, width)
        for i in range(6):
            vb = int(visible[i])
            groups = select_reference(scores[i], vb, topk) if vb > topk else list(range(vb))
            tail = list(range(vb * ratio, int(positions[i]) + 1))
            want = [g * ratio + o for g in groups for o in range(ratio)] + tail
            assert rows[i, : int(count[i])].tolist() == want, (name, i)
        print(f"qsa_select, {name}: as the reference")
    # Many groups: candidates from the threshold of a sample (every 4th group of 9001), or all of them if too few pass
    m = 9001
    sampled = torch.arange(m) % 4 == 0
    cases = {
        "many groups": torch.rand(3, m),
        "many groups with ties": (torch.rand(3, m) * 30).floor(),
        "many groups, mostly zero": torch.rand(3, m) * (torch.rand(3, m) < 0.03),
        "many groups, the best ones all in the sample": torch.rand(3, m) + 5 * (sampled & (torch.arange(m) < 1200)),
        "many groups, the best ones outside the sample": torch.rand(3, m) + 5 * ~sampled,
        "many groups, all equal": torch.ones(3, m),
        "many groups, negative": torch.randn(3, m) - 9,
    }
    visible = torch.tensor([m, m - 7, m - 4000])
    for name, scores in cases.items():
        rows, count = torch.ops.frame_qwen4.qsa_select(scores, visible, visible * ratio, topk, ratio, width)
        for i in range(3):
            want = [g * ratio + o for g in select_reference(scores[i], int(visible[i]), topk) for o in range(ratio)]
            assert rows[i, : int(count[i])].tolist() == [*want, int(visible[i]) * ratio], (name, i)
        print(f"qsa_select, {name}: as the reference")
    for m in (8192, 32768):
        scores = torch.rand(2304, m)
        visible = torch.full((2304,), m)
        positions = visible * ratio + 2
        start = time.time()
        for t in range(0, 2304, 256):
            torch.ops.frame_qwen4.qsa_select(scores[t : t + 256], visible[t : t + 256], positions[t : t + 256], topk,
                                             ratio, width)
        print(f"qsa_select, 2304 queries x {m} groups: {(time.time() - start) * 1e3:.0f} ms")


def main() -> None:
    """Shapes of a prompt chunk's runs (odd counts too), then the time of a 2304-token chunk at depth."""
    torch.ops.load_library(sys.argv[1])
    torch.manual_seed(0)
    check_select()
    for n, m in ((1, 9), (7, 1000), (256, 4099), (255, 8192)):
        q = torch.randn(n, 4, 128)
        keys = torch.randn(m, 128).to(torch.bfloat16)
        got = torch.ops.frame_qwen4.qsa_scores_mmla(q, keys)
        exact = reference(q.to(torch.bfloat16).float(), keys)
        f32 = reference(q, keys)
        rel = ((got - exact).abs().max() / exact.abs().max()).item()
        rel32 = ((got - f32).abs().max() / f32.abs().max()).item()
        k = min(512, m)
        same = sum(len(set(got[i].topk(k).indices.tolist()) & set(f32[i].topk(k).indices.tolist()))
                   for i in range(n)) / (n * k)
        print(f"n {n}, m {m}: max error {rel:.1e} (bf16 queries), {rel32:.1e} (float32 queries); "
              f"top-{k} groups shared with float32: {same * 100:.2f} %")
        assert rel < 1e-5
    for m in (8192, 32768):
        q = torch.randn(2304, 4, 128)
        keys = torch.randn(m, 128).to(torch.bfloat16)
        start = time.time()
        for t in range(0, 2304, 256):
            torch.ops.frame_qwen4.qsa_scores_mmla(q[t : t + 256], keys)
        op = time.time() - start
        start = time.time()
        kf = keys.float()
        for t in range(0, 2304, 256):
            torch.relu(torch.einsum("thd,bd->thb", q[t : t + 256], kf)).sum(1)
        ref = time.time() - start
        print(f"2304 queries x {m} groups: {op * 1e3:.0f} ms (float32 einsum {ref * 1e3:.0f} ms)")


if __name__ == "__main__":
    main()
