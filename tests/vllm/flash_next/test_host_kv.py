"""Tests of the block sizing of Flash-Next's host K/V (agx_ai/vllm/flash_next/host_kv.py), without vLLM or a GPU."""

import importlib

import pytest

from agx_ai.vllm.flash_next import host_kv as host_kv_module


def _module(monkeypatch: pytest.MonkeyPatch, host_bytes: int):
    monkeypatch.setenv("QWEN38_HOST_KV_BYTES", str(host_bytes))
    return importlib.reload(host_kv_module)


def test_block_alignment() -> None:
    host_kv = host_kv_module
    # A QSA page of 3200 tokens (1 KiB each): 2^17 * 25 bytes, so 16 pages span whole 2 MiB granules.
    assert host_kv.block_alignment(3200 * 1024) == 16
    assert host_kv.block_alignment(4 << 20) == 1
    assert (host_kv.block_alignment(3_276_800) * 3_276_800) % (2 << 20) == 0


def test_plan_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    page = 3200 * 1024
    host_kv = _module(monkeypatch, 16 << 30)
    assert host_kv.enabled()
    device, total = host_kv.plan_blocks(page, 13, 41)
    assert device == 32  # aligned down to 16 blocks
    assert total % 16 == 0
    host_bytes = (total - device) * page * 13
    assert host_bytes <= 16 << 30 < host_bytes + 16 * page * 13


def test_plan_blocks_too_small(monkeypatch: pytest.MonkeyPatch) -> None:
    host_kv = _module(monkeypatch, 1 << 20)
    with pytest.raises(ValueError, match="too little memory"):
        host_kv.plan_blocks(3200 * 1024, 13, 41)


def test_qsa_layers() -> None:
    assert host_kv_module.is_qsa_kv_layer("language_model.model.layers.3.self_attn.attn")
    assert host_kv_module.is_qsa_kv_layer("mtp.layers.48.self_attn.attn")
    assert not host_kv_module.is_qsa_kv_layer("language_model.model.layers.3.self_attn.indexer.compressed_key_cache")
    assert not host_kv_module.is_qsa_kv_layer("language_model.model.layers.0.linear_attn")


def test_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    host_kv = _module(monkeypatch, 0)
    assert not host_kv.enabled()
    assert host_kv.state() is None
