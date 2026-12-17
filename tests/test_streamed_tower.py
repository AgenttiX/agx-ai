"""Tests of agx_ai.vllm.patches.streamed_tower without a GPU (the copies between RAM and the GPU need one)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("torch")

import torch
from torch import nn

from agx_ai.vllm.patches import streamed_tower
from agx_ai.vllm.patches.streamed_tower import HostModule, StreamedTower, image_batches


def test_image_batches() -> None:
    # Two images together, the third in a batch of its own
    assert image_batches([[1, 2, 2], [1, 2, 4], [1, 2, 2]], 12) == [
        (0, 12, [[1, 2, 2], [1, 2, 4]]), (12, 16, [[1, 2, 2]])]
    # An image larger than the limit is not split
    assert image_batches([[1, 4, 4], [1, 2, 2]], 8) == [(0, 16, [[1, 4, 4]]), (16, 20, [[1, 2, 2]])]
    assert image_batches([], 8) == []


def test_host_module() -> None:
    module = nn.Sequential(nn.Linear(3, 5), nn.LayerNorm(5))
    x = torch.randn(2, 3)
    expected = module(x)
    host = HostModule(module, pin=False)
    assert torch.equal(module(x), expected)
    # The parameters follow a copy of the buffer, and come back
    host.bind(torch.zeros_like(host.host))
    assert not module(x).any()
    host.bind(host.host)
    assert torch.equal(module(x), expected)


def test_host_module_types() -> None:
    with pytest.raises(ValueError, match="several types"):
        HostModule(nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2).half()]), pin=False)


class _Tower(nn.Module):
    """The parts of vLLM's Qwen3_VisionTransformer that the streaming uses."""

    def __init__(self) -> None:
        super().__init__()
        self.deepstack_visual_indexes = [0, 2]
        self.patch_embed = nn.Linear(2, 2)
        self.pos_embed = nn.Embedding(2, 2)
        self.blocks = nn.ModuleList(nn.Linear(2, 2) for _ in range(4))
        self.deepstack_merger_list = nn.ModuleList(nn.Linear(2, 2) for _ in range(2))
        self.merger = nn.Linear(2, 2)

    def forward(self, x: Any, grid_thw: Any) -> Any:
        return x, grid_thw


def test_execution_order() -> None:
    tower = _Tower()
    order = StreamedTower(tower, torch.device("cpu")).order
    blocks, deepstack = list(tower.blocks), list(tower.deepstack_merger_list)
    expected = [blocks[0], deepstack[0], blocks[1], blocks[2], deepstack[1], blocks[3], tower.merger]
    assert len(order) == len(expected)
    assert all(a is b for a, b in zip(order, expected, strict=True))


def test_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the environment variables, the model is left as it is; a text-only model has no tower."""
    for variable in ("VLLM_STREAM_VISION_TOWER", "VLLM_EMBED_TOKENS_UVA"):
        monkeypatch.delenv(variable, raising=False)
    tower, embedding = _Tower(), nn.Embedding(2, 2)
    streamed_tower.stream_tower(tower)
    streamed_tower.token_embedding_in_ram(embedding)
    assert "forward" not in vars(tower)
    assert not hasattr(embedding.weight, "_vllm_is_uva_offloaded")
    monkeypatch.setenv("VLLM_STREAM_VISION_TOWER", "1")
    streamed_tower.stream_tower(SimpleNamespace())
