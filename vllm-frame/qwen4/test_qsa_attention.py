"""Check qsa_attention of qwen4_ops.cpp against PyTorch and time it.

Decoding: 1 query and 2051 selected tokens; a prompt: 64 queries. Run it in the image with the extension built by
build.sh (README.md): python3 test_qsa_attention.py /path/to/_C_frame_qwen4.abi3.so
"""

import sys
import time

import torch  # pyrefly: ignore[missing-import]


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

    rows1 = torch.randperm(1200).repeat(2)[:2051].view(1, -1).to(torch.int32)
    count1 = torch.tensor([2051], dtype=torch.int32)
    q1 = torch.randn(1, hq, d)
    start = time.time()
    for _ in range(20):
        torch.ops.frame_qwen4.qsa_attention(q1, kc, vc, table, token_to_req[:1], rows1, count1, 0.06)
    print(f"decoding (1 query, 2051 tokens): {(time.time() - start) / 20 * 1e3:.2f} ms")
    qn, zeros = torch.randn(64, hq, d), torch.zeros(64, dtype=torch.int32)
    start = time.time()
    torch.ops.frame_qwen4.qsa_attention(qn, kc, vc, table, zeros, rows1.repeat(64, 1), count1.repeat(64), 0.06)
    print(f"64 queries: {(time.time() - start) * 1e3:.1f} ms")


if __name__ == "__main__":
    main()
