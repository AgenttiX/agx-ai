"""Tests of the fitted correction of the pre-gating hints (agx_ai/vllm/flash_next/cpu_moe_bench/pregate_fit.py)."""

from __future__ import annotations

import numpy as np
import pytest

from agx_ai.vllm.flash_next.cpu_moe_bench import pregate_fit


def test_fit_layer_recovers_correction(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a target that a scale and a bias explain exactly, the fit reproduces its logits."""
    h, e = 256, 64  # smaller than the model's 2560 and 512 for speed
    monkeypatch.setattr(pregate_fit, "H", h)
    monkeypatch.setattr(pregate_fit, "E", e)
    rng = np.random.default_rng(0)
    w = rng.standard_normal((e, h)) / np.sqrt(h)
    x = rng.standard_normal((64, h))
    d = 1 + 0.3 * rng.standard_normal(h)
    c = 0.2 * rng.standard_normal(e)
    # y such that W y = W (d * x) + c: add the minimum-norm solution of W v = c to every token.
    y = d * x + np.linalg.lstsq(w, c, rcond=None)[0]
    d_fit, c_fit = pregate_fit.fit_layer(w, x, y, lam=1e-6)
    target = y @ w.T
    plain = x @ w.T
    fitted = (x * d_fit) @ w.T + c_fit
    assert np.abs(fitted - target).mean() < 0.05 * np.abs(plain - target).mean()
    # Strong regularization keeps the scale at 1.
    d_reg, _ = pregate_fit.fit_layer(w, x, y, lam=1e6)
    assert np.allclose(d_reg, 1, atol=1e-3)


def test_ranked() -> None:
    """CPU experts only, by the tokens choosing them, then by their summed probability."""
    e = pregate_fit.E
    where = [pregate_fit.CPU] * e
    where[e - 3] = 0  # on the GPU
    # The other experts fill the top 10 of both tokens from the lowest index up: 0-6 for both, 7 for the second.
    logits = np.tile(-10 - 0.001 * np.arange(e), (2, 1))
    logits[:, e - 3] = 5  # the top choice of both tokens, but on the GPU
    logits[0, e - 2] = 3
    logits[1, e - 2] = 1  # chosen by both tokens
    logits[0, e - 1] = 4  # by one token, with a higher probability
    order = pregate_fit.ranked(logits, where)
    assert order == [e - 2, *range(7), e - 1, 7]
    assert e - 3 not in order
    assert pregate_fit.rank_variant(logits, where, set(), "count") == order
    assert pregate_fit.rank_variant(logits, where, set(), "prob")[0] == e - 1
