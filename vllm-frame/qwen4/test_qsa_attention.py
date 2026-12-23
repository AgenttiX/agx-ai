"""Check qsa_attention of qwen4_ops.cpp against PyTorch and time it.

Decoding-like selections (any order, the float32 kernel) and prompt-like ones (aligned groups of 4 tokens, as the
indexer selects them; more than 8 queries use the BFMMLA kernel); then the time of decoding (1 query, 2051 selected
tokens) and of 256 queries. Run it in the image with the extension built by build.sh (README.md):
python3 test_qsa_attention.py /path/to/_C_frame_qwen4.abi3.so
"""

import sys
import time

import torch  # pyrefly: ignore[missing-import]


def _grouped(pos: int, topk: bool) -> torch.Tensor:
    """The tokens that the indexer selects for a query at pos.

    All, or 512 random complete groups of 4, and the open group.
    """
    groups = (pos + 1) // 4
    g = torch.randperm(groups)[:512] if topk else torch.arange(groups)
    return torch.cat([(g.unsqueeze(1) * 4 + torch.arange(4)).flatten(), torch.arange(groups * 4, pos + 1)])


def _reference(q: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, blk: torch.Tensor, pos: torch.Tensor, bs: int,
               hkv: int) -> torch.Tensor:
    """The attention of one query [hq, d] over the tokens pos of a request (float64)."""
    hq, d = q.shape
    ks = kc[blk[pos // bs].long(), pos % bs].double()
    vs = vc[blk[pos // bs].long(), pos % bs].double()
    p = torch.softmax(torch.einsum("hgd,mhd->hgm", q.double().view(hkv, hq // hkv, d), ks) * d**-0.5, -1)
    return torch.einsum("hgm,mhd->hgd", p, vs).reshape(hq, d)


def main() -> None:
    """Compare with PyTorch on random data, then time it."""
    torch.ops.load_library(sys.argv[1])
    torch.manual_seed(0)
    blocks, bs, hkv, d, hq = 40, 64, 2, 256, 16
    kv = torch.randn(blocks, hkv, bs, 2 * d).to(torch.bfloat16)
    kc, vc = kv.transpose(1, 2).split(d, dim=-1)
    table = torch.randperm(blocks).view(2, 20).to(torch.int32)
    n = 5
    q = torch.randn(n, hq, d)
    token_to_req = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int32)
    selected = [torch.randperm(1200)[:c] for c in (5, 1000, 1, 300, 1200)]
    rows = torch.zeros(n, max(len(s) for s in selected), dtype=torch.int32)
    count = torch.tensor([len(s) for s in selected], dtype=torch.int32)
    for i, s in enumerate(selected):
        rows[i, : len(s)] = s
    out = torch.ops.frame_qwen4.qsa_attention(q, kc, vc, table, token_to_req, rows, count, d**-0.5)
    for t in range(n):
        blk = table[token_to_req[t]]
        pos = selected[t]
        ks = kc[blk[pos // bs].long(), pos % bs].float()
        vs = vc[blk[pos // bs].long(), pos % bs].float()
        p = torch.softmax(torch.einsum("hgd,mhd->hgm", q[t].view(hkv, hq // hkv, d), ks) * d**-0.5, -1)
        ref = torch.einsum("hgm,mhd->hgd", p, vs).reshape(hq, d)
        print(f"query {t}: max abs difference {(out[t] - ref).abs().max().item():.2e}")

    for name, n, start, topk in (("causal, positions 1000-1063", 64, 1000, False),
                                 ("verification, 16 tokens from 1200", 16, 1200, True),
                                 ("causal, positions 0-63", 64, 0, False),
                                 ("groups in any order, positions 1200-1231", 32, 1200, True)):
        q = torch.randn(n, hq, d) * 0.5
        sels = [_grouped(start + i, topk) for i in range(n)]
        rows = torch.zeros(n, max(len(s) for s in sels), dtype=torch.int32)
        for i, s in enumerate(sels):
            rows[i, : len(s)] = s
        count = torch.tensor([len(s) for s in sels], dtype=torch.int32)
        ttr = torch.ones(n, dtype=torch.int32)
        out = torch.ops.frame_qwen4.qsa_attention(q, kc, vc, table, ttr, rows, count, d**-0.5)
        ref = torch.stack([_reference(q[t], kc, vc, table[1], sels[t], bs, hkv) for t in range(n)])
        print(f"{name}: relative difference {((out.double() - ref).norm() / ref.norm()).item():.1e} (BF16: ~2e-3)")

    rows1 = torch.randperm(1200).repeat(2)[:2051].view(1, -1).to(torch.int32)
    count1 = torch.tensor([2051], dtype=torch.int32)
    q1 = torch.randn(1, hq, d)
    start = time.time()
    for _ in range(20):
        torch.ops.frame_qwen4.qsa_attention(q1, kc, vc, table, token_to_req[:1], rows1, count1, 0.06)
    print(f"decoding (1 query, 2051 tokens): {(time.time() - start) / 20 * 1e3:.2f} ms")
    sels = [_grouped(1000 + i, True)[:1000] for i in range(256)]  # the positions of a request: 0-1279
    rows = torch.stack([s.to(torch.int32) for s in sels])
    count = torch.full((256,), rows.shape[1], dtype=torch.int32)
    qn, ones = torch.randn(256, hq, d), torch.ones(256, dtype=torch.int32)
    torch.ops.frame_qwen4.qsa_attention(qn, kc, vc, table, ones, rows, count, 0.06)
    start = time.time()
    torch.ops.frame_qwen4.qsa_attention(qn, kc, vc, table, ones, rows, count, 0.06)
    print(f"256 queries x {rows.shape[1]} tokens: {(time.time() - start) * 1e3:.1f} ms")


if __name__ == "__main__":
    main()
