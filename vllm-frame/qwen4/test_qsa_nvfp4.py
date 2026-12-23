"""Check the NVFP4 K/V cache of qwen4_ops.cpp (kv-cache-dtype nvfp4) and time it.

- The store (qsa_prepare with a uint8 cache) bit for bit against the quantization of vLLM's _store_qat_row (the
  reference of ../../tests/vllm/patches/test_vllm_qsa_nvfp4.py: an E4M3 scale per 16 values, codes rounded to the
  nearest even), random rows plus all-zero, tiny, huge, infinite and NaN groups;
- qsa_attention on NVFP4 rows bit for bit against the bf16 kernels on the same rows dequantized (the products of the
  E2M1 values and E4M3 scales are exact in bf16), in the decoding kernel and in the BFMMLA kernel of prompts, also
  with selections far apart in a long context (the BFMMLA kernel packs only the selected groups);
- the time of decoding (1 query, 2051 selected tokens) and of 256 prompt queries, NVFP4 against bf16.

Run it in the image with the extension built by build.sh (README.md):
python3 test_qsa_nvfp4.py /path/to/_C_frame_qwen4.abi3.so
"""

import sys
import time

import torch  # pyrefly: ignore[missing-import]

D = 256  # head size
NVW = D // 2 + D // 16  # bytes of an NVFP4 row
HKV, HQ = 2, 16
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def quantize_ref(x: torch.Tensor) -> torch.Tensor:
    """[n, 256] float -> [n, 144] uint8 NVFP4 rows, as vLLM's _store_qat_row (its test: see above)."""
    groups = x.float().reshape(x.shape[0], D // 16, 16)
    a = groups.abs()
    amax = torch.where(a == a, a, torch.inf).amax(-1)  # noqa: PLR0124 (NaN test)
    scale = (amax * torch.tensor(1.0 / 6.0, dtype=torch.float32)).clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn)
    scale_bytes = torch.where(amax < torch.inf, scale.view(torch.uint8), torch.tensor(0x7F, dtype=torch.uint8))
    s = scale.float()[..., None]
    code = (
        (a > 0.25 * s).int()
        + (a >= 0.75 * s).int()
        + (a > 1.25 * s).int()
        + (a >= 1.75 * s).int()
        + (a > 2.5 * s).int()
        + (a >= 3.5 * s).int()
        + (a > 5.0 * s).int()
    )
    sign = (groups.view(torch.int32) >> 31) & 1
    nib = (code | (sign << 3)).reshape(x.shape[0], D // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).to(torch.uint8)
    return torch.cat([packed, scale_bytes.to(torch.uint8)], dim=1)


def dequantize_ref(rows: torch.Tensor) -> torch.Tensor:
    """[..., 144] uint8 -> [..., 256] float32."""
    packed = rows[..., : D // 2].long()
    nib = torch.stack([packed & 15, packed >> 4], dim=-1).flatten(-2)
    value = E2M1[nib & 7] * torch.where(nib >= 8, -1.0, 1.0)
    scale = rows[..., D // 2 :].contiguous().view(torch.float8_e4m3fn).float()
    return (value.unflatten(-1, (D // 16, 16)) * scale[..., None]).flatten(-2)


def _store(k: torch.Tensor, v: torch.Tensor, kv: torch.Tensor, slots: torch.Tensor) -> None:
    """qsa_prepare of one request's n tokens (positions 0..n-1) into the cache kv [blocks, Hkv, bs, 2 C]."""
    n = k.shape[0]
    c = kv.shape[-1] // 2
    key_cache, value_cache = kv.transpose(1, 2).split(c, dim=-1)
    nh, hd = 4, 128
    torch.ops.frame_qwen4.qsa_prepare(
        k, v, key_cache, value_cache, slots, torch.randn(n, (nh + 1) * hd).to(torch.bfloat16),
        torch.arange(n), torch.randn(n + 8, 64), torch.zeros(hd), torch.zeros(hd), 1e-6,
        torch.zeros(1, 8, hd, dtype=torch.bfloat16), torch.tensor([0, n]), torch.tensor([n]),
        torch.zeros(1, 1, dtype=torch.int32), torch.full((n,), -1), n,
        torch.zeros(4, 128, hd, dtype=torch.bfloat16), torch.arange(4, dtype=torch.int32).view(1, -1), 4, nh)


def check_store() -> None:
    """The NVFP4 rows that qsa_prepare writes, against quantize_ref."""
    n, bs, blocks = 300, 64, 12
    k = torch.randn(n, HKV, D) * torch.logspace(-6, 4, n).view(n, 1, 1)
    k[0] = 0
    k[1, 0, :16] = 1e-6  # below the smallest scale
    k[2, 1, 16:32] = 3e4  # above 448 * 6
    k[3, 0, 40] = float("inf")
    k[3, 1, 100] = float("nan")
    k[4, 0, 50] = float("-inf")
    k[5] = -0.0
    k = k.to(torch.bfloat16)
    v = (torch.randn(n, HKV, D) * 3).to(torch.bfloat16)
    kv = torch.zeros(blocks, HKV, bs, 2 * NVW, dtype=torch.uint8)
    slots = torch.randperm(blocks * bs)[:n]
    slots[7] = -1  # not stored
    _store(k, v, kv, slots)
    key_cache, value_cache = kv.transpose(1, 2).split(NVW, dim=-1)
    keep = slots >= 0
    got_k = key_cache[slots[keep] // bs, slots[keep] % bs]  # [m, Hkv, 144]
    got_v = value_cache[slots[keep] // bs, slots[keep] % bs]
    want_k = quantize_ref(k[keep].reshape(-1, D).float()).view(-1, HKV, NVW)
    want_v = quantize_ref(v[keep].reshape(-1, D).float()).view(-1, HKV, NVW)
    bad_k = (got_k != want_k).any(-1).sum().item()
    bad_v = (got_v != want_v).any(-1).sum().item()
    untouched = kv.view(-1, 2 * NVW).count_nonzero().item()
    print(f"store: {bad_k} key and {bad_v} value rows differ from the reference of {2 * int(keep.sum())}")
    assert bad_k == 0
    assert bad_v == 0
    assert untouched > 0


def _selected(pos: int, topk: bool, spread: int = 1) -> torch.Tensor:
    """All tokens up to pos, or 512 random complete groups of 4 (every spread-th group) and the open group."""
    groups = (pos + 1) // 4
    g = torch.randperm(groups // spread)[:512] * spread if topk else torch.arange(groups)
    return torch.cat([(g.unsqueeze(1) * 4 + torch.arange(4)).flatten(), torch.arange(groups * 4, pos + 1)])


def _rows(sels: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    rows = torch.zeros(len(sels), max(len(s) for s in sels), dtype=torch.int32)
    for i, s in enumerate(sels):
        rows[i, : len(s)] = s
    return rows, torch.tensor([len(s) for s in sels], dtype=torch.int32)


def check_attention() -> None:
    """qsa_attention on an NVFP4 cache equals the bf16 kernels on its dequantized rows (bit for bit)."""
    blocks, bs = 360, 64  # 2 requests of 180 blocks (11520 tokens)
    nv = torch.randint(0, 256, (blocks, HKV, bs, 2 * NVW), dtype=torch.uint8)
    nv[..., D // 2 : NVW] = torch.randint(0x20, 0x48, (blocks, HKV, bs, D // 16), dtype=torch.uint8)  # sane scales
    nv[..., NVW + D // 2 :] = torch.randint(0x20, 0x48, (blocks, HKV, bs, D // 16), dtype=torch.uint8)
    kn, vn = nv.transpose(1, 2).split(NVW, dim=-1)
    bf = torch.cat([dequantize_ref(nv[..., :NVW]), dequantize_ref(nv[..., NVW:])], dim=-1).to(torch.bfloat16)
    kb, vb = bf.transpose(1, 2).split(D, dim=-1)
    table = torch.randperm(blocks).view(2, -1).to(torch.int32)
    cases = (("decoding, any order", 5, None),
             ("verification, 16 tokens", 16, (11000, True, 1)),
             ("prompt, causal at 1000", 64, (1000, False, 1)),
             ("prompt, groups at 11000", 32, (11000, True, 1)),
             ("prompt, groups far apart at 11400", 24, (11400, True, 5)))
    for name, n, spec in cases:
        q = torch.randn(n, HQ, D) * 0.3
        if spec is None:
            sels = [torch.randperm(11000)[:c] for c in (5, 2051, 1, 300, 1200)]
            ttr = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int32)
        else:
            start, topk, spread = spec
            sels = [_selected(start + i, topk, spread) for i in range(n)]
            ttr = torch.ones(n, dtype=torch.int32)
        rows, count = _rows(sels)
        got = torch.ops.frame_qwen4.qsa_attention(q, kn, vn, table, ttr, rows, count, D**-0.5)
        want = torch.ops.frame_qwen4.qsa_attention(q, kb, vb, table, ttr, rows, count, D**-0.5)
        ok = torch.equal(got, want) and bool(got.isfinite().all())
        if not ok:
            print(f"max difference {(got - want).abs().max().item()}, NaNs {got.isnan().sum().item()}")
        print(f"attention, {name}: {'bit-identical' if ok else 'DIFFERENT'} to bf16 on the dequantized rows")
        assert ok


def timing() -> None:
    """Decoding (1 query, 2051 tokens) and 256 prompt queries x ~2051 tokens, NVFP4 and bf16."""
    blocks, bs = 80, 64
    nv = torch.randint(0, 256, (blocks, HKV, bs, 2 * NVW), dtype=torch.uint8)
    nv[..., D // 2 : NVW] = 0x30
    nv[..., NVW + D // 2 :] = 0x30
    bf = torch.cat([dequantize_ref(nv[..., :NVW]), dequantize_ref(nv[..., NVW:])], dim=-1).to(torch.bfloat16)
    caches = {"NVFP4": nv.transpose(1, 2).split(NVW, dim=-1), "bf16": bf.transpose(1, 2).split(D, dim=-1)}
    table = torch.randperm(blocks).view(1, -1).to(torch.int32)
    rows1 = torch.randperm(5000)[:2051].view(1, -1).to(torch.int32)
    count1 = torch.tensor([2051], dtype=torch.int32)
    q1 = torch.randn(1, HQ, D)
    sels = [_selected(4800 + i, True) for i in range(256)]
    rows, count = _rows(sels)
    qn, zeros = torch.randn(256, HQ, D), torch.zeros(256, dtype=torch.int32)
    for name, (kc, vc) in caches.items():
        for n in (1, 2, 4, 8, 16):  # decoding and verification steps: n rows of one request, neighbouring selections
            qv = torch.randn(n, HQ, D)
            groups = torch.randperm(1200)[:512].sort().values
            sel = (groups.unsqueeze(1) * 4 + torch.arange(4)).flatten()
            rv, cv = _rows([torch.cat([sel, torch.arange(4800, 4801 + i)]) for i in range(n)])
            torch.ops.frame_qwen4.qsa_attention(qv, kc, vc, table, zeros[:n], rv, cv, 0.06)
            start = time.time()
            for _ in range(20):
                torch.ops.frame_qwen4.qsa_attention(qv, kc, vc, table, zeros[:n], rv, cv, 0.06)
            print(f"{name}: {n} rows x 2051 tokens {(time.time() - start) / 20 * 1e3:.2f} ms")
        for _ in range(3):
            torch.ops.frame_qwen4.qsa_attention(q1, kc, vc, table, zeros[:1], rows1, count1, 0.06)
        start = time.time()
        for _ in range(50):
            torch.ops.frame_qwen4.qsa_attention(q1, kc, vc, table, zeros[:1], rows1, count1, 0.06)
        dec = (time.time() - start) / 50 * 1e3
        torch.ops.frame_qwen4.qsa_attention(qn, kc, vc, table, zeros, rows, count, 0.06)
        start = time.time()
        for _ in range(3):
            torch.ops.frame_qwen4.qsa_attention(qn, kc, vc, table, zeros, rows, count, 0.06)
        pre = (time.time() - start) / 3 * 1e3
        print(f"{name}: decoding (1 query, 2051 tokens) {dec:.2f} ms, "
              f"256 queries x {rows.shape[1]} tokens {pre:.1f} ms")


def main() -> None:
    """The store, the attention, then the timings."""
    torch.ops.load_library(sys.argv[1])
    torch.manual_seed(0)
    check_store()
    check_attention()
    timing()


if __name__ == "__main__":
    main()
