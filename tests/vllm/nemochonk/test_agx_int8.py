"""Tests of the int8 dense layers of Mistral 5 Nano (agx_ai/vllm/nemochonk/agx_int8.py)."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")

import torch

from agx_ai.vllm.nemochonk import agx_int8


@pytest.mark.parametrize(("oproj", "latent", "expected"), [
    (None, None, {"wq_b", "o_proj"}),
    ("0", None, {"wq_b"}),
    ("1", "1", {"wq_b", "o_proj", "routed_expert_down_proj", "routed_expert_up_proj"}),
    ("0", "1", {"wq_b", "routed_expert_down_proj", "routed_expert_up_proj"}),
])
def test_small_layers_by_environment(monkeypatch: pytest.MonkeyPatch, oproj: str | None, latent: str | None,
                                     expected: set[str]) -> None:
    for name, value in (("NEMOCHONK_INT8_OPROJ", oproj), ("NEMOCHONK_INT8_LATENT", latent)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert set(agx_int8.small_int8()) == expected


def test_quantize_error_within_half_a_step() -> None:
    weight = (torch.randn(64, 512) * 0.02).to(torch.bfloat16)
    q, scale = agx_int8.quantize(weight)
    assert q.dtype == torch.int8
    assert scale.shape == (64, 4)
    restored = q.float().view(64, 4, 128) * scale.unsqueeze(-1)
    assert torch.all((restored.view(64, 512) - weight.float()).abs() <= scale.repeat_interleave(128, 1) / 2 + 1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_side_counters_give_the_same_sums() -> None:
    device = torch.device("cuda")
    done = agx_int8._DONE.setdefault(device, torch.zeros(4096, dtype=torch.int32, device=device))  # noqa: SLF001
    side_done = agx_int8._SIDE_DONE.setdefault(device, torch.zeros(4096, dtype=torch.int32, device=device))  # noqa: SLF001
    x = torch.randn(3, 3072, device=device).to(torch.bfloat16)
    w = (torch.randn(512, 3072, device=device) * 0.02).to(torch.bfloat16)  # split into 6 parts (tiles())
    main = agx_int8.small_linear(x, w, out_dtype=torch.float32)
    side = agx_int8.small_linear(x, w, out_dtype=torch.float32, side=True)
    assert torch.equal(main, side)
    torch.testing.assert_close(main, x.float() @ w.float().t(), rtol=1e-4, atol=1e-4)
    assert not done.any()  # reset by the last part of each block, for the next launch
    assert not side_done.any()
