"""Tests of the host-side logic of the Intel GPU kernels of vllm-intel (agx_ai/vllm/intel), without vLLM or a GPU.

The kernels themselves are tested on the GPU in the image by vllm-intel/kernels/test_*.py.
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
import sys
import types
from typing import Any

import pytest

torch: types.ModuleType = pytest.importorskip("torch")


class _StubModule(types.ModuleType):
    """A module whose missing attributes are new empty classes (enough to import the modules without vLLM)."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        value = type(name, (), {})
        setattr(self, name, value)
        return value


@pytest.fixture
def intel(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """The modules xpu_attn and xpu_w4a8, imported with stubs of the vLLM modules that they use."""
    for name in ("vllm", "vllm.logger", "vllm.platforms", "vllm.scalar_type", "vllm.model_executor",
                 "vllm.model_executor.parameter", "vllm.model_executor.kernels",
                 "vllm.model_executor.kernels.linear", "vllm.model_executor.kernels.linear.mixed_precision",
                 "vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel"):
        monkeypatch.setitem(sys.modules, name, _StubModule(name))
    sys.modules["vllm.logger"].init_logger = logging.getLogger  # type: ignore[attr-defined]
    for name in ("agx_ai.vllm.intel.ocl", "agx_ai.vllm.intel.xpu_attn", "agx_ai.vllm.intel.xpu_w4a8",
                 "agx_ai.vllm.intel.qwen4_draft_vocab"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return types.SimpleNamespace(attn=importlib.import_module("agx_ai.vllm.intel.xpu_attn"),
                                 w4a8=importlib.import_module("agx_ai.vllm.intel.xpu_w4a8"),
                                 draft=importlib.import_module("agx_ai.vllm.intel.qwen4_draft_vocab"))


@pytest.mark.parametrize("kv_int8", [False, True])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("g", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("d", [64, 128, 256, 512])
def test_attn_geometry(intel: types.SimpleNamespace, d: int, g: int, decode: bool, kv_int8: bool) -> None:
    """The tile geometry meets the divisibility requirements of attn.cl and fits in 64 KiB of shared memory."""
    r, nsg, rb, pcg, sbuf = intel.attn._geometry(d, g, kv_int8, decode and g <= 8)  # noqa: SLF001
    assert r % g == 0
    assert 1 <= nsg <= 64
    assert nsg % (r // rb) == 0
    assert nsg % pcg == 0
    assert r % (nsg // pcg) == 0
    assert sbuf in (1, 2)
    n = 16 * nsg * rb // r
    q_bytes = r * d * (1 if kv_int8 else 2) + (r * d // 16 if kv_int8 else 0)
    assert q_bytes + sbuf * (r * n * 4 + n * 8) + r * 12 <= 64 * 1024


def test_attn_supported(intel: types.SimpleNamespace) -> None:
    """Only the supported features and 16-byte aligned cache rows (on XPU) go to the kernel."""
    q = torch.zeros(4, 8, 256, dtype=torch.float16)
    k = torch.zeros(10, 16, 2, 256, dtype=torch.float16)
    base = {"q": q, "k": k, "head_size": 256, "kv_int8": False, "kv_quantized": False, "causal": True,
            "window_size": None, "softcap": 0.0}
    supported = intel.attn.supported
    # The tensors are on the CPU.
    assert not supported(**base)
    device = types.SimpleNamespace(type="xpu")
    xpu_q = types.SimpleNamespace(device=device, dtype=q.dtype, shape=q.shape)

    class XpuK:
        """K on the "XPU": a view with the strides and the data pointer of a CPU tensor."""

        def __init__(self, t: Any, ptr_offset: int = 0) -> None:
            self.t, self.shape, self.ptr_offset = t, t.shape, ptr_offset

        def data_ptr(self) -> int:
            return (self.t.data_ptr() // 64 * 64) + self.ptr_offset

        def stride(self) -> tuple[int, ...]:
            return self.t.stride()

        def element_size(self) -> int:
            return self.t.element_size()

    ok = {**base, "q": xpu_q, "k": XpuK(k)}
    assert supported(**ok)
    assert supported(**{**ok, "window_size": (511, 0)})
    assert not supported(**{**ok, "window_size": (511, 511)})
    assert not supported(**{**ok, "causal": False})
    assert not supported(**{**ok, "softcap": 30.0})
    assert not supported(**{**ok, "kv_quantized": True})
    assert supported(**{**ok, "kv_quantized": True, "kv_int8": True})
    assert not supported(**{**ok, "sinks": torch.zeros(1)})
    assert supported(**{**ok, "sinks": None})
    # Image ranges: without a sliding window, or within it (Gemma 4), not widening it.
    mm = torch.zeros(1, 2, 2, dtype=torch.int32)
    assert supported(**{**ok, "mm_prefix_range": mm})
    assert not supported(**{**ok, "mm_prefix_range": mm, "window_size": (511, 0)})
    assert supported(**{**ok, "mm_prefix_range": mm, "window_size": (511, 0), "mm_prefix_clamp_sliding_window": True})
    assert not supported(**{**ok, "mm_prefix_range": torch.zeros(4, dtype=torch.int32)})
    assert not supported(**{**ok, "k": XpuK(k, ptr_offset=8)})
    # An int8 cache of K and V with a head size of 256, each followed by its fp32 scale (padded): V starts
    # k.shape[3] elements after K. 4 bytes of padding leave V and the rows unaligned, 16 bytes (on XPU) align them.
    int8 = {**ok, "kv_int8": True, "kv_quantized": True}
    for pad, aligned in ((4, False), (16, True)):
        k8 = torch.zeros(10, 16, 2, 2 * (256 + pad), dtype=torch.int8)[..., :256 + pad]
        assert supported(**{**int8, "k": XpuK(k8)}) is aligned


def test_repack_q4_0(intel: types.SimpleNamespace) -> None:
    """compressed-tensors int4 (8 values per int32, value j in bits 4j) -> q4_0 blocks (byte i: values i and i+16)."""
    n, k = 5, 64
    gen = torch.Generator().manual_seed(0)
    vals = torch.randint(0, 16, (n, k), generator=gen, dtype=torch.int64)
    packed = torch.zeros((n, k // 8), dtype=torch.int64)
    for j in range(8):
        packed |= vals[:, j::8] << (4 * j)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    out = intel.w4a8.repack_q4_0(packed, rows_per_chunk=2)
    assert out.shape == (n, k // 32, 4)
    assert out.dtype == torch.int32
    b = out.view(torch.uint8).reshape(n, k // 32, 16).to(torch.int64)
    blocks = vals.reshape(n, k // 32, 32)
    assert torch.equal(b & 15, blocks[:, :, :16])
    assert torch.equal(b >> 4, blocks[:, :, 16:])


def test_draft_vocab_ids(intel: types.SimpleNamespace, tmp_path: Path) -> None:
    """The first N ids, sorted and without duplicates, and an even number of them; ids out of range are refused."""
    path = tmp_path / "v.txt"
    path.write_text("# comment\n9\n3\n3\n7\n1\n5\n", encoding="utf-8")
    assert intel.draft.read_ids(str(path), 10) == [1, 3, 7, 9]  # 5 is dropped: an odd number
    assert intel.draft.read_ids(f"{path}:2", 10) == [3, 9]
    with pytest.raises(ValueError, match="out of range"):
        intel.draft.read_ids(str(path), 9)


def test_draft_head(intel: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """The subset's logits are those of the whole lm_head, and the other tokens can never be drafted."""
    monkeypatch.setattr(intel.draft.xpu_w4a8, "linear_impl", lambda x, wq, _: x @ wq.T)
    gen = torch.Generator().manual_seed(0)
    w, x = torch.randn(10, 4, generator=gen), torch.randn(3, 4, generator=gen)
    out = intel.draft.DraftHead([1, 4, 5, 8], w, w).logits(x)
    # The GEMM of the 4 rows may round differently from that of all 10: an absolute tolerance for logits near 0.
    assert torch.allclose(out[:, [1, 4, 5, 8]], (x @ w.T)[:, [1, 4, 5, 8]], atol=1e-6)
    assert torch.isinf(out[:, [0, 2, 3, 6, 7, 9]]).all()
