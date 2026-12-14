"""Checks qsa_ops.cl (xpu_qsa_ops.py) against the Triton kernels it replaces: bit-identical results expected.

Run in the qwen4 image with the files mounted next to the agx_intel modules (see ../README.md).
"""
import torch
from vllm.agx_intel import xpu_qsa_ops
from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope
from vllm.models.qwen4_exp.xpu.ops.qsa import qsa_compress_groups_with_ratio, qsa_store_cache_rows

DEV = "xpu"
BF = torch.bfloat16


def check_store():
    """Rows of bf16 keys and int64 positions to valid, negative and out-of-range slots."""
    torch.manual_seed(1)
    for dtype, width in ((BF, 128), (torch.int64, 3)):
        cache = (torch.randn(6, 64, 1, width, device=DEV) * 100).to(dtype)
        slots = torch.tensor([5, 70, -1, 383, 384, 129], dtype=torch.int64, device=DEV)
        rows = (torch.randn(6, 1, width, device=DEV) * 100).to(dtype)
        if dtype == torch.int64:  # transposed, as the QSA indexer's positions
            rows = (torch.randn(width, 1, 6, device=DEV) * 100).to(dtype).transpose(0, 2)
        ref = cache.clone()
        qsa_store_cache_rows(ref, slots, rows)
        assert xpu_qsa_ops.store_rows(cache, slots, rows)
        assert torch.equal(cache, ref), dtype
    print("store rows: identical", flush=True)


def check_compress(rope: bool):
    """Two requests of 3 rows (MTP 2) and one of 1, groups spanning the ring and this step's rows."""
    torch.manual_seed(2)
    hd, ratio, ring_size, blocks = 128, 4, 8, 5
    qsl = torch.tensor([0, 3, 6, 7], dtype=torch.int32, device=DEV)
    token_to_req = torch.tensor([0, 0, 0, 1, 1, 1, 2], dtype=torch.int32, device=DEV)
    logical = torch.tensor([10, 11, 12, 2, 3, 4, 40], dtype=torch.int64, device=DEV)
    cslots = torch.tensor([3, -1, 7, 1, 2, -1, 9], dtype=torch.int64, device=DEV)
    rows = token_to_req.numel()
    raw = torch.randn(rows, 1, hd, device=DEV).to(BF)
    # as canonical_qsa_rope_positions() gives them: positions [3, T] transposed
    raw_pos = torch.randint(0, 1000, (3, rows + 5), dtype=torch.int64, device=DEV)[:, :rows].transpose(0, 1)[:, None]
    ring = torch.randn(blocks, ring_size, 1, hd, device=DEV).to(BF)
    table = torch.tensor([[2, 0], [4, 0], [1, 0]], dtype=torch.int32, device=DEV)
    rope_cache = torch.randint(0, 1000, (blocks, ring_size, 1, 3), dtype=torch.int64, device=DEV) if rope else None
    args = (raw, raw_pos, ring, table, token_to_req, qsl, logical, cslots, ratio, rope_cache)
    p_ref, f_ref = qsa_compress_groups_with_ratio(*args)
    out = xpu_qsa_ops.compress_groups(*args)
    assert out is not None
    assert torch.equal(out[0], p_ref)
    assert torch.equal(out[1], f_ref)
    print(f"compress groups (rope positions {rope}): identical", flush=True)


def check_mrope(t: int, nq: int, nk: int, hd: int, rd: int, interleaved: bool, neox: bool, strided: bool):
    """In-place rotation against triton_mrope with cos and sin gathered from the cache."""
    torch.manual_seed(3)
    section = [11, 11, 10] if rd == 64 else [rd // 6, rd // 6, rd // 2 - 2 * (rd // 6)]
    cache = torch.randn(4096, rd, device=DEV).to(BF)
    if strided:  # as first_positions.transpose(0, 1) of the QSA indexer
        pos = torch.randint(0, 4096, (t, 3), dtype=torch.int64, device=DEV).transpose(0, 1)
    else:
        pos = torch.randint(0, 4096, (3, t + 5), dtype=torch.int64, device=DEV)[:, :t]
    q = torch.randn(t, nq * hd, device=DEV).to(BF)
    k = torch.randn(t, max(nk, 1) * hd, device=DEV).to(BF)
    cos, sin = cache[pos].chunk(2, dim=-1)
    q_ref, k_ref = q.clone(), k.clone()
    triton_mrope(q_ref, k_ref, cos, sin, section, hd, rd, interleaved, neox)
    assert xpu_qsa_ops.mrope(q, k if nk else None, pos, cache, section, hd, rd, interleaved, neox)
    dq = (q.float() - q_ref.float()).abs().max().item()
    same = (q == q_ref).float().mean().item()
    msg = f"mrope T={t} heads {nq}+{nk} hd {hd} rd {rd} interleaved {interleaved} neox {neox} strided {strided}"
    print(f"{msg}: q identical {same:.4%}, max diff {dq:.2e}", flush=True)
    assert torch.equal(q, q_ref)
    if nk:
        assert torch.equal(k, k_ref)


def main():
    """All checks."""
    xpu_qsa_ops.ENABLED = True  # off by default in the server
    check_store()
    check_compress(False)
    check_compress(True)
    for t in (1, 3, 40):
        check_mrope(t, 16, 2, 256, 64, True, True, False)  # the full-attention layers
        check_mrope(t, 4, 0, 128, 64, True, True, False)  # the QSA indexer's queries
        check_mrope(t, 1, 0, 128, 64, True, True, True)  # its compressed keys
    check_mrope(3, 4, 2, 128, 64, False, True, False)
    check_mrope(3, 4, 2, 128, 64, True, False, False)


if __name__ == "__main__":
    main()
