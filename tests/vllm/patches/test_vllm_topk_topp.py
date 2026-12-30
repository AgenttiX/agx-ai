"""Tests of vLLM's Triton kernel for top-k and top-p, which vllm/v0.36.patch enables for Turing and Pascal (sm_61+).

They need vLLM v0.36.0 or newer and a GPU, and are skipped otherwise. In a vLLM image:
``uv run -m agx_ai.vllm.kernel_tests tests/vllm/patches/test_vllm_topk_topp.py`` with
``--image ghcr.io/agenttix/agx-ai/vllm:v0.36``.
"""

from __future__ import annotations

import types
from typing import Any

import pytest

torch: types.ModuleType = pytest.importorskip("torch")
# Before importing the sampler, which loads the CUDA libraries that the CI does not have
if not torch.cuda.is_available():
    pytest.skip("no GPU", allow_module_level=True)
pytest.importorskip("vllm")
kernel: types.ModuleType = pytest.importorskip("vllm.v1.sample.ops.topk_topp_triton")
sampler: types.ModuleType = pytest.importorskip("vllm.v1.sample.ops.topk_topp_sampler")

if not hasattr(kernel, "is_supported"):
    pytest.skip("vLLM v0.35 or older", allow_module_level=True)

VOCAB = 262144


def _logits(rows: int, kind: str) -> Any:
    """Distinct FP32 logits: with ties, PyTorch's sort and the kernel may keep different tokens."""
    generator = torch.Generator("cuda").manual_seed(rows)
    order = torch.rand(rows, VOCAB, device="cuda", generator=generator).argsort(dim=1)
    values = torch.linspace(-10, 0, VOCAB, device="cuda")
    if kind == "peaked":
        values = values.clone()
        values[-50:] += torch.linspace(1, 12, 50, device="cuda")
    return values.expand(rows, -1).gather(1, order)


def test_supported() -> None:
    """The kernel is used on this GPU from sm_61 on, with the vocabularies of Gemma 4 and Qwen4."""
    supported = torch.cuda.get_device_capability() >= (6, 1)
    assert kernel.is_supported(VOCAB) == supported
    assert kernel.is_supported(248320) == supported


@pytest.mark.parametrize("rows", [1, 4, 64])
@pytest.mark.parametrize("kind", ["peaked", "flat"])
@pytest.mark.parametrize(("k", "p"), [(64, 0.95), (20, 0.8), (VOCAB, 0.95), (1000, 1.0)])
def test_same_as_pytorch(rows: int, kind: str, k: int, p: float) -> None:
    """The kernel keeps the same tokens as PyTorch's fallback, with their logits unchanged."""
    if not kernel.is_supported(VOCAB):
        pytest.skip("not supported on this GPU")
    logits = _logits(rows, kind)
    top_k = torch.full((rows,), k, dtype=torch.int32, device="cuda")
    top_p = torch.full((rows,), p, device="cuda")
    # PyTorch sorts a few rows at a time, as it needs much more memory
    expected = torch.cat([
        sampler.apply_top_k_top_p_pytorch(logits[i:i + 4].clone(), top_k[i:i + 4], top_p[i:i + 4])
        for i in range(0, rows, 4)])
    result = kernel.apply_top_k_top_p_triton(logits.clone(), top_k, top_p)
    kept, expected_kept = torch.isfinite(result), torch.isfinite(expected)
    # A cut in the long tail of a flat distribution depends on the rounding of the cumulative sum
    tolerance = 0 if k <= 1000 or kind == "peaked" else VOCAB // 1000
    assert (kept.sum(1) - expected_kept.sum(1)).abs().max().item() <= tolerance
    assert (kept ^ expected_kept).sum(1).max().item() <= tolerance
    both = kept & expected_kept
    assert torch.equal(result[both], logits[both])
