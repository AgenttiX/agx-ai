"""Tests of the NVFP4 K/V cache kernels of the CUDA-core QSA attention (vllm/patches/qsa_cc.cu, dp4a_w4a8_cpu.cpp).

Qwen4's QAT NVFP4 cache (kv-cache-dtype nvfp4 with v0.35-offload.patch;
../vllm-t480/changelog.md#nvfp4-kv-cache-2026-12-20) against a PyTorch reference:

- the store (qsa_store_nvfp4) bit for bit against the quantization of vLLM's _store_qat_row (an E4M3 scale per 16
  values, round to nearest even), random rows plus all-zero, tiny and NaN groups;
- the prefill attention (qsa_cc with NVFP4 rows) against FP32 attention over the dequantized rows, with the pages read
  from the cache in VRAM or in pinned host memory, and from GPU copies of all or some of them, in each variant;
- the split-key decode attention (qsa_cc with a few rows), NVFP4 and FP8 rows, also in a CUDA graph;
- the CPU decode attention (qsa_decode_cpu) likewise for one query row;
- FP8 indexer keys (indexer_kv_dtype "fp8"): the prefill scores (qsa_idx_logits) and the CPU decode equal those from
  FP16 keys of the same values, bit for bit;
- the attention over the selected blocks (vLLM v0.36.0) as over their packed tokens (v0.35.0), bit for bit;
- a prefill chunk's selection and attention in slices of rows, and the fused norm and RoPE with only the positions' rows
  of the table (VLLM_QWEN4_SLICE_ROWS and VLLM_ROPE_CACHE_IN_RAM of v0.35-offload.patch): as in one piece, bit for bit;
- (slow) the prefill kernel's time per layer with NVFP4 and FP8 rows.

They need PyTorch with CUDA, nvcc, a GPU and vLLM, and are skipped otherwise. In a vLLM image:
``uv run -m agx_ai.vllm.kernel_tests tests/vllm/patches/test_vllm_qsa_nvfp4.py`` (``--image`` for another image; the
timings with ``--run-slow -- -s``).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import sys
import time
import types

import pytest

from tests.vllm.patches import kernel_dir

torch: types.ModuleType = pytest.importorskip("torch")
cpp_extension: types.ModuleType = pytest.importorskip("torch.utils.cpp_extension")

D: int = 256  # head size
G: int = 8  # query heads per KV head
HKV: int = 2  # KV heads
RATIO: int = 4  # the indexer's compression ratio
TOPK: int = 2048  # selected tokens per query
NVW: int = D // 2 + D // 16  # bytes of an NVFP4 row
E2M1: torch.Tensor = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def available() -> None:
    """Skip without a compiler, a GPU or vLLM."""
    if shutil.which("c++") is None or cpp_extension.CUDA_HOME is None or not torch.cuda.is_available():
        pytest.skip("no C++ compiler, CUDA toolkit or GPU")
    pytest.importorskip("vllm")


@pytest.fixture(scope="module")
def cc(available: None, tmp_path_factory: pytest.TempPathFactory) -> types.ModuleType:
    """qsa_cc.py (compiles qsa_cc.cu on first use)."""
    work = kernel_dir(["qsa_cc.py"], ["qsa_cc.cu"], tmp_path_factory)
    module = _load_module("agx_test_qsa_cc", work / "qsa_cc.py")
    if not module.cuda_cores_only(torch.cuda.current_device()):
        pytest.skip("the CUDA-core QSA kernels are for GPUs without tensor cores")
    return module


@pytest.fixture(scope="module")
def uva() -> types.FunctionType:
    """The get_accelerator_view_from_cpu_tensor of vLLM (a GPU view of pinned host memory, as kv_cache_host)."""
    return pytest.importorskip("vllm.utils.torch_utils").get_accelerator_view_from_cpu_tensor


@pytest.fixture(scope="module")
def dp4a(available: None, tmp_path_factory: pytest.TempPathFactory) -> types.ModuleType:
    """dp4a_w4a8.py (compiles dp4a_w4a8.cu and dp4a_w4a8_cpu.cpp on first use)."""
    work = kernel_dir(["dp4a_w4a8.py"], ["dp4a_w4a8.cu", "dp4a_w4a8_cpu.cpp"], tmp_path_factory)
    return _load_module("agx_test_dp4a", work / "dp4a_w4a8.py")


def quantize_ref(x: torch.Tensor) -> torch.Tensor:
    """[n, 256] float -> [n, 144] uint8 NVFP4 rows, as vLLM's _store_qat_row."""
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
    value = E2M1.to(rows.device)[nib & 7] * torch.where(nib >= 8, -1.0, 1.0)
    scale = rows[..., D // 2 :].contiguous().view(torch.float8_e4m3fn).float()
    return (value.unflatten(-1, (D // 16, 16)) * scale[..., None]).flatten(-2)


def test_store(cc: types.ModuleType) -> None:
    torch.manual_seed(0)
    n = 4096
    magnitudes = torch.logspace(-6, 3, n, device="cuda")[:, None, None]
    x = (torch.randn(n, HKV, D, dtype=torch.float16, device="cuda") * magnitudes).half()
    x[0] = 0
    x[1, 0, :16] = 1e-7
    x[2, 1, 5] = float("nan")
    x[3, 0, 40] = float("inf")
    x[4, :, :] = -0.0
    pages, page = 8, 1024
    cache = torch.zeros(pages, page, HKV, 2 * NVW, dtype=torch.uint8, device="cuda")
    k_cache = cache[..., :NVW]
    slots = torch.randperm(pages * page, device="cuda")[:n]
    slots[7] = -1
    cc.store_nvfp4(x, slots, k_cache)
    got = cache.view(-1, HKV, 2 * NVW)[slots[slots >= 0], :, :NVW].cpu()
    want = quantize_ref(x[slots >= 0].reshape(-1, D).cpu()).view(-1, HKV, NVW)
    bad = (got != want).any(-1)
    assert not bad.any(), f"store: {bad.sum().item()} rows differ, e.g. {got[bad][0]} != {want[bad][0]}"
    assert (cache[..., NVW:] == 0).all(), "store: wrote the V half"
    # The int32 slots too.
    cache.zero_()
    cc.store_nvfp4(x, slots.int(), k_cache)
    assert (cache.view(-1, HKV, 2 * NVW)[slots[slots >= 0], :, :NVW].cpu() == want).all()
    print(f"store: {n * HKV} rows bit-exact")


def max_excess(got: torch.Tensor, want: torch.Tensor, half2: bool = False) -> float:
    """The largest error beyond ~2 FP16 steps (the output is rounded to FP16 before and after the gate): <= 0 passes.

    half2: the products and partial sums are FP16 too, with an error of up to ~1e-2 here, for FP8 and NVFP4 alike.
    """
    got, want = got.float().cpu(), want.float().cpu()
    return ((got - want).abs() - ((2e-2 if half2 else 1e-3) + 2.0**-9 * want.abs())).max().item()


def reference_attention(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor,
    token_to_req: torch.Tensor,
    gate: torch.Tensor,
    page: int,
    scale: float,
) -> torch.Tensor:
    """FP32 attention of each row over its selected tokens' rows (NVFP4, or values in FP32), gated as the kernels."""
    out = torch.empty(q.shape, dtype=torch.float16)
    if kv.is_floating_point():
        k_all, v_all = kv.cpu().split(D, dim=-1)
    else:
        k_all, v_all = dequantize_ref(kv[..., :NVW].cpu()), dequantize_ref(kv[..., NVW:].cpu())
    qf, gf = q.float().cpu(), gate.float().cpu()
    for r in range(q.shape[0]):
        count = int(indices[r, -1])
        tok = indices[r, :count].long().cpu()
        req = int(token_to_req[r])
        phys = table[req].cpu()[tok // page]
        k = k_all[phys, tok % page]  # [n, HKV, D]
        v = v_all[phys, tok % page]
        for h in range(HKV):
            s = qf[r, h * G : (h + 1) * G] @ k[:, h].T * scale
            p = torch.softmax(s, dim=-1)
            o = (p @ v[:, h]).half().float()
            out[r, h * G : (h + 1) * G] = (o * torch.sigmoid(gf[r, h * G : (h + 1) * G])).half()
    return out


def make_case(
    rows: int, ctx: int, page: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Queries, a cache of NVFP4 rows on the CPU, the block table of 2 requests, token_to_req, gates, selections."""
    torch.manual_seed(1)
    pages_per_req = (ctx + page - 1) // page
    num_blocks = 2 * pages_per_req + 3
    kv_rows = torch.randn(num_blocks * page, HKV, 2, D, device="cuda") * 2
    kv = torch.empty(num_blocks, page, HKV, 2 * NVW, dtype=torch.uint8)
    flat = kv_rows.reshape(-1, D).cpu()
    q8 = quantize_ref(flat).view(num_blocks, page, HKV, 2, NVW)
    kv[..., :NVW] = q8[:, :, :, 0]
    kv[..., NVW:] = q8[:, :, :, 1]
    table = torch.randperm(num_blocks - 1, dtype=torch.int32)[: 2 * pages_per_req].view(2, pages_per_req)
    q = (torch.randn(rows, HKV * G, D, device="cuda") * 2).half()
    gate = torch.randn(rows, HKV * G, D, device="cuda").half()
    token_to_req = (torch.arange(rows, device="cuda") % 2).int()
    indices = torch.full((rows, TOPK + 1), -1, dtype=torch.int32)
    for r in range(rows):
        pos = ctx - rows + r
        n = min(TOPK, pos + 1)
        indices[r, :n] = torch.randperm(pos + 1)[:n].sort().values.int()
        indices[r, TOPK] = n
    return q, kv, table, token_to_req, gate, indices


def test_prefill(cc: types.ModuleType, uva: types.FunctionType) -> None:
    page, ctx, rows = 512, 6000, 96
    q, kv, table, token_to_req, gate, indices = make_case(rows, ctx, page)
    scale = D**-0.5
    want = reference_attention(q, kv, indices, table, token_to_req, gate, page, scale)
    kv_host = kv.pin_memory()
    kv_uva = uva(kv_host)
    for name, cache in (("GPU", kv.cuda()), ("host", kv_uva)):
        k_cache, v_cache = cache[..., :NVW], cache[..., NVW:]
        for stage_pages in (None, table.shape[1], 3):
            stage = None
            if stage_pages is not None:
                width = table.shape[1]
                rows_ = table[:, width - stage_pages :].cuda()
                staged = cache.index_select(0, rows_.reshape(-1).long())
                stage_map = torch.full_like(table, -1).cuda()
                copies = torch.arange(2 * stage_pages, dtype=torch.int32).view(2, -1)
                stage_map[:, width - stage_pages :] = copies.cuda()
                stage = (staged[..., :NVW], staged[..., NVW:], stage_map)
            for variant in (0, 1, 2, 3, 4, 6):  # 1 and 3: half2 products
                out = torch.empty_like(q)
                setattr(cc, "_VARIANT", variant)  # noqa: B010 (a module's private setting)
                cc.attention(
                    q, k_cache, v_cache, indices.cuda(), table.cuda(), token_to_req, gate, out, scale, 1.0, stage
                )
                err = (out.float().cpu() - want.float()).abs().max().item()
                excess = max_excess(out, want, half2=variant in (1, 3))
                assert excess <= 0, f"prefill {name} stage {stage_pages} variant {variant}: max error {err}"
            print(f"prefill ({name}, staged pages {stage_pages}): max abs error {err:.2e}, within 2 FP16 steps")
    setattr(cc, "_VARIANT", -1)  # noqa: B010


@pytest.mark.parametrize(("rows", "nvfp4"), [(200, True), (200, False), (1, True), (3, False)])
def test_block_selection(cc: types.ModuleType, rows: int, nvfp4: bool) -> None:
    """The selected blocks with the query positions (vLLM v0.36.0) as their packed tokens (v0.35.0), bitwise."""
    page, ctx, blocks_max = 512, 2100, TOPK // RATIO
    q, kv, table, token_to_req, gate, _ = make_case(rows, ctx, page)
    if not nvfp4:
        kv = torch.randint(0, 120, (*kv.shape[:3], 2 * D), dtype=torch.uint8)
    width = NVW if nvfp4 else D
    # From fewer visible blocks than the selection holds to more, with every size of the incomplete last block.
    positions = torch.linspace(0, ctx - 1, rows).long() if rows > 3 else torch.arange(ctx - rows, ctx)
    blocks = torch.full((rows, blocks_max), -1, dtype=torch.int32)
    packed = torch.full((rows, TOPK + RATIO), -1, dtype=torch.int32)
    for r, position in enumerate(positions.tolist()):
        visible = (position + 1) // RATIO
        selected = torch.randperm(visible)[:blocks_max].sort().values
        blocks[r, :len(selected)] = selected
        tokens = torch.cat([(selected[:, None] * RATIO + torch.arange(RATIO)).flatten(),
                            torch.arange(visible * RATIO, position + 1)])
        packed[r, :len(tokens)] = tokens
        packed[r, -1] = len(tokens)
    kv, table = kv.cuda(), table.cuda()
    args = (table, token_to_req, gate)
    want, got = torch.empty_like(q), torch.empty_like(q)
    cc.attention(q, kv[..., :width], kv[..., width:], packed.cuda(), *args, want, D**-0.5, 1.0)
    cc.attention(q, kv[..., :width], kv[..., width:], blocks.cuda(), *args, got, D**-0.5, 1.0, None,
                 positions.cuda(), RATIO)
    assert torch.equal(got, want)
    assert want.isfinite().all()
    assert want.abs().max() > 0


def test_prefill_slices(cc: types.ModuleType) -> None:
    """A chunk's selection expanded and attended in slices of rows (VLLM_QWEN4_SLICE_ROWS) as in one call, bitwise."""
    ops = pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.qsa_indexer")
    if not hasattr(ops, "expand_qsa_block_indices"):
        pytest.skip("vLLM v0.36.0 does not expand the selection")
    page, ctx, rows, width = 512, 9000, 200, TOPK + RATIO
    q, kv, table, token_to_req, gate, _ = make_case(rows, ctx, page)
    kv, table = kv.cuda(), table.cuda()
    positions = torch.arange(ctx - rows, ctx, device="cuda")
    visible = ((positions + 1) // RATIO).int()
    blocks = torch.stack([torch.randperm(int(v), device="cuda")[:TOPK // RATIO].sort().values for v in visible]).int()

    def attend(size: int) -> tuple[torch.Tensor, torch.Tensor]:
        out, selections = torch.empty_like(q), []
        buffer = torch.empty(size, width, dtype=torch.int32, device="cuda")
        for start in range(0, rows, size):
            part = slice(start, min(start + size, rows))
            selection = buffer[:part.stop - start]
            ops.expand_qsa_block_indices(blocks[part], positions[part], visible[part], RATIO, TOPK, selection)
            cc.attention(q[part], kv[..., :NVW], kv[..., NVW:], selection, table, token_to_req[part], gate[part],
                         out[part], D**-0.5, 1.0, None)
            selections.append(selection.clone())
        return out, torch.cat(selections)

    want, want_selection = attend(rows)
    # At least 16 rows in each slice, as in Qwen4ExpQSAImpl.attend: fewer rows split their keys and round differently.
    for size in (67, 100):
        got, selection = attend(size)
        assert torch.equal(selection, want_selection)
        assert torch.equal(got, want), size


def test_rope_rows() -> None:
    """The fused norm and RoPE with only the positions' rows of the table (VLLM_ROPE_CACHE_IN_RAM) as with all of it."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    fused = pytest.importorskip("vllm.model_executor.layers.fused_qk_norm_rope").fused_qk_rmsnorm_rope_gate
    torch.manual_seed(6)
    rows, rotary = 300, 64
    angles = torch.arange(20000, device="cuda").float()[:, None] / 10000 ** (
        torch.arange(0, rotary, 2, device="cuda").float() / rotary)
    table = torch.cat([angles.cos(), angles.sin()], dim=-1).half()
    host = table.cpu().pin_memory()
    q_gate = torch.randn(rows, HKV * G * 2 * D, device="cuda").half()
    k = torch.randn(rows, HKV * D, device="cuda").half()
    norm = torch.rand(D, device="cuda").half()
    for shape, section in (((rows,), None), ((3, rows), [12, 10, 10])):
        positions = torch.randint(0, table.shape[0], shape, device="cuda")
        gathered = host[positions.reshape(-1).cpu()].cuda()
        index = torch.arange(positions.numel(), device="cuda").view(shape)
        want, got = (
            fused(q_gate, k, norm, norm, t, p, 1e-6, HKV * G, HKV, D, rotary, mrope_section=section, norm_beta=1.0)
            for t, p in ((table, positions), (gathered, index)))
        assert all(torch.equal(a, b) for a, b in zip(want, got, strict=True)), section


@pytest.mark.parametrize("rows", [1, 2, 3, 15])
@pytest.mark.parametrize("ctx", [20, 1803, 6000])  # fewer keys than splits x 8, than the top-k, and more
def test_split_decode(cc: types.ModuleType, rows: int, ctx: int) -> None:
    """A few rows with their keys split over warps, called directly and replayed from a CUDA graph."""
    page = 512
    q, kv, table, token_to_req, gate, indices = make_case(rows, ctx, page)
    # The same values as FP8 rows: E4M3 bytes, whose decode's 2^-8 the caller's scales take back.
    values = torch.cat([dequantize_ref(kv[..., :NVW]), dequantize_ref(kv[..., NVW:])], dim=-1)
    f8 = values.to(torch.float8_e4m3fn)
    ind, tab = indices.cuda(), table.cuda()
    for cache_, width, fold in ((kv, NVW, 1.0), (f8.view(torch.uint8), D, 256.0)):
        want = reference_attention(
            q, kv if width == NVW else f8.float(), indices, table, token_to_req, gate, page, D**-0.5
        )
        cache = cache_.cuda()
        k, v = cache[..., :width], cache[..., width:]
        out = torch.full_like(q, float("nan"))
        cc.attention(q, k, v, ind, tab, token_to_req, gate, out, D**-0.5 * fold, fold, None)
        assert max_excess(out, want) <= 0, f"width {width}"
        replayed = torch.full_like(q, float("nan"))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cc.attention(q, k, v, ind, tab, token_to_req, gate, replayed, D**-0.5 * fold, fold, None)
        replayed.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(replayed, out), f"width {width}: the CUDA graph's output differs"


@pytest.mark.slow
def test_prefill_speed(cc: types.ModuleType) -> None:
    """One QSA layer of a 3264-token chunk over 2048 selected keys each, NVFP4 against FP8 rows on the GPU."""
    torch.manual_seed(2)
    rows, page, ctx = 3264, 1088, 32768
    blocks = ctx // page + 2
    q = torch.randn(rows, HKV * G, D, device="cuda").half()
    gate = torch.randn_like(q)
    table = torch.arange(blocks - 1, dtype=torch.int32, device="cuda")[None]
    token_to_req = torch.zeros(rows, dtype=torch.int32, device="cuda")
    indices = torch.sort(torch.randint(0, ctx - rows, (rows, TOPK), device="cuda", dtype=torch.int32)).values
    indices = torch.cat([indices, torch.full((rows, 1), TOPK, dtype=torch.int32, device="cuda")], dim=1)
    out = torch.empty_like(q)
    for name, width in (("fp8", D), ("nvfp4", NVW)):
        cache = torch.randint(0, 256, (blocks, page, HKV, 2 * width), dtype=torch.uint8, device="cuda")
        if width == D:
            cache &= 0x77  # finite FP8
        k, v = cache[..., :width], cache[..., width:]
        for _ in range(2):
            cc.attention(q, k, v, indices, table, token_to_req, gate, out, D**-0.5, 1.0, None)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(3):
            cc.attention(q, k, v, indices, table, token_to_req, gate, out, D**-0.5, 1.0, None)
        torch.cuda.synchronize()
        print(f"prefill kernel, {name}: {(time.perf_counter() - t) / 3 * 1e3:.1f} ms per layer (3264 rows)")
        del cache


def test_cpu_decode(dp4a: types.ModuleType, uva: types.FunctionType) -> None:
    """One decode row at position ctx - 1, attending to all of its blocks (fewer than the top-k) and the tail."""
    torch.manual_seed(3)
    page, ctx = 1024, 1803  # all 450 blocks (< 512) and a tail of 3 tokens: no top-k
    pages = (ctx + page - 1) // page
    q, kv, table, _, gate, _ = make_case(1, ctx, page)
    kv_host = kv.pin_memory()
    kv_uva = uva(kv_host)
    # The indexer's compressed keys: [blocks, cpage, 1, 128] fp16, all blocks visible.
    cpage = page // RATIO
    ckc_host = torch.randn(pages + 1, cpage, 1, 128).half().pin_memory()
    ckc = uva(ckc_host)
    ctab = torch.arange(pages, dtype=torch.int32, device="cuda")[None]
    visible = torch.tensor([ctx // RATIO], dtype=torch.int32, device="cuda")
    pos = torch.tensor([ctx - 1], dtype=torch.int64, device="cuda")
    qi = torch.randn(1, 4, 128, device="cuda").half()
    out = torch.zeros_like(q)
    mtab = table[:1].cuda()
    dp4a.qsa_decode_cpu(
        qi, ckc, ctab, visible, pos, q, gate, kv_uva[..., :NVW], kv_uva[..., NVW:], mtab, out,
        D**-0.5 * 1.4426950408889634, 1.0, TOPK // RATIO, RATIO,
    )
    torch.cuda.synchronize()
    indices = torch.full((1, TOPK + 1), -1, dtype=torch.int32)
    indices[0, :ctx] = torch.arange(ctx, dtype=torch.int32)
    indices[0, TOPK] = ctx
    want = reference_attention(q, kv, indices, table[:1], torch.zeros(1), gate, page, D**-0.5)
    err = (out.float().cpu() - want.float()).abs().max().item()
    assert max_excess(out, want) <= 0, f"CPU decode: max error {err}"
    print(f"CPU decode: max abs error {err:.2e}, within 2 FP16 steps")


def _fp8_keys(n: int, scale: float = 3.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Random indexer keys [n, 128] as E4M3 bytes and as FP16 with the same values (E4M3 is exact in FP16)."""
    x = torch.randn(n, 128) * scale
    x[0, :4] = torch.tensor([448.0, -448.0, 2.0**-9, 0.0])  # the extremes and a subnormal
    f8 = x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return f8.view(torch.uint8), f8.half()


def test_index_fp8_prefill(cc: types.ModuleType) -> None:
    """The indexer's prefill scores from FP8 keys equal those from FP16 keys of the same values, bit for bit.

    (The kernel's 2^-8 and 2^8 are exact.) The keys are gathered by stage_index_keys from an FP8 cache.
    """
    if torch.cuda.get_device_capability()[0] >= 7:
        pytest.skip("the indexer's CUDA-core kernel is for GPUs below sm_70")
    torch.manual_seed(5)
    page, pages, rows = 64, 40, 300  # 2 requests of 150 query rows over up to 2560 columns
    k8, k16 = _fp8_keys(2 * pages * page)
    cache8 = k8.view(2 * pages, page, 1, 128).view(torch.float8_e4m3fn).cuda()
    cache16 = k16.view(2 * pages, page, 1, 128).cuda()
    table = torch.randperm(2 * pages, dtype=torch.int32).view(2, pages).cuda()
    q = torch.randn(rows, 4, 128, device="cuda").half()
    qsl = torch.tensor([0, rows // 2, rows], dtype=torch.int32, device="cuda")
    visible = torch.randint(1, pages * page + 1, (rows,), dtype=torch.int32, device="cuda")
    assert cc.index_supported(q, cache8)
    logits = {}
    for name, cache in (("fp8", cache8), ("fp16", cache16)):
        keys = cc.stage_index_keys(cache, table, pages)
        out = torch.full((rows, pages * page), -1.0, device="cuda")
        cc.index_logits(q, keys, qsl, visible, out, 0, rows, rows // 2)
        logits[name] = out
    assert cc.stage_index_keys(cache8, table, pages).dtype == torch.uint8
    assert torch.equal(logits["fp8"], logits["fp16"])
    # And against PyTorch: sum over heads of relu(q_h . k) for the visible columns.
    keys = cache16[table.long()].reshape(2, pages * page, 128).float()
    want = torch.einsum("rhd,rcd->rhc", q.float(), keys[(torch.arange(rows, device="cuda") >= rows // 2).long()])
    want = want.clamp_min(0).sum(1)
    mask = torch.arange(pages * page, device="cuda")[None] < visible[:, None]
    assert torch.allclose(logits["fp8"][mask], want[mask], rtol=1e-4, atol=1e-3)


def test_index_fp8_cpu_decode(dp4a: types.ModuleType, uva: types.FunctionType) -> None:
    """The CPU decode with FP8 indexer keys gives the output of FP16 keys of the same values, with a top-k.

    The scores are bit-identical, so the same 512 of 2000 blocks are selected; both are checked against PyTorch.
    """
    torch.manual_seed(6)
    # 2000 blocks: the top 512 are selected. Pages of 4096 tokens: block tables no wider than test_cpu_decode's (the
    # CPU decode sizes its buffers on the first call of a process).
    page, ctx = 4096, 8003
    pages = (ctx + page - 1) // page
    q, kv, table, _, gate, _ = make_case(1, ctx, page)
    kv_uva = uva(kv.pin_memory())
    cpage = page // RATIO
    k8, k16 = _fp8_keys((pages + 1) * cpage, scale=0.5)
    ck8 = uva(k8.view(pages + 1, cpage, 1, 128).pin_memory())
    ck16 = uva(k16.view(pages + 1, cpage, 1, 128).pin_memory())
    ctab = torch.arange(pages, dtype=torch.int32, device="cuda")[None]
    visible = torch.tensor([ctx // RATIO], dtype=torch.int32, device="cuda")
    pos = torch.tensor([ctx - 1], dtype=torch.int64, device="cuda")
    qi = torch.randn(1, 4, 128, device="cuda").half()
    mtab = table[:1].cuda()
    outs = []
    for ckc in (ck8, ck16):
        out = torch.zeros_like(q)
        dp4a.qsa_decode_cpu(
            qi, ckc, ctab, visible, pos, q, gate, kv_uva[..., :NVW], kv_uva[..., NVW:], mtab, out,
            D**-0.5 * 1.4426950408889634, 1.0, TOPK // RATIO, RATIO,
        )
        torch.cuda.synchronize()
        outs.append(out)
    assert outs[0].abs().sum() > 0
    assert torch.equal(outs[0], outs[1])
    # Against PyTorch: the top 512 of the 2000 blocks by sum_h relu(qi_h . k), their tokens and the open group's tail.
    keys = k16.float().view(pages + 1, cpage, 128)[:pages].reshape(-1, 128)[: ctx // RATIO]
    scores = (qi[0].float().cpu() @ keys.T).clamp_min(0).sum(0)
    blocks = scores.topk(TOPK // RATIO).indices.sort().values
    tail = torch.arange(ctx // RATIO * RATIO, ctx)
    tokens = torch.cat([(blocks[:, None] * RATIO + torch.arange(RATIO)).flatten(), tail])
    indices = torch.cat([tokens, torch.tensor([tokens.numel()])]).int()[None]
    want = reference_attention(q, kv, indices, table[:1], torch.zeros(1), gate, page, D**-0.5)
    assert max_excess(outs[0], want) <= 0
