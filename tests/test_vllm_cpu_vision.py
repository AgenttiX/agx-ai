"""Tests of agx_ai.vllm.patches.cpu_vision: the frame batches, and the streamed tower against transformers' tower.

The streamed tower (QWEN38_VISION_DEVICE=stream) needs a GPU and is skipped otherwise. In the vllm-pascal image
(which has no pytest): ``docker run --rm --gpus all -m 8g -v .:/w:ro -w /w --entrypoint sh IMAGE -c "uv pip install -q
pytest && python3 -m pytest -p no:cacheprovider -o addopts= tests/test_vllm_cpu_vision.py"``.
"""

from __future__ import annotations

import types
from typing import Any

import pytest

torch: types.ModuleType = pytest.importorskip("torch")
try:
    # (In the development environment, transformers' import of torchaudio may fail with an OSError.)
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    from agx_ai.vllm.patches import cpu_vision
except (ImportError, OSError) as error:
    pytest.skip(f"transformers' Qwen3-VL model: {error}", allow_module_level=True)


def test_frame_batches() -> None:
    # A video of 5 frames of 6 patches in batches of 2 frames
    assert cpu_vision.frame_batches([[5, 2, 3]], 12) == [
        (0, 12, [[2, 2, 3]]), (12, 24, [[2, 2, 3]]), (24, 30, [[1, 2, 3]])]
    # Small images together, two of the same size not merged into one item
    assert cpu_vision.frame_batches([[1, 2, 2], [1, 2, 2], [2, 2, 4]], 16) == [
        (0, 16, [[1, 2, 2], [1, 2, 2], [1, 2, 4]]), (16, 24, [[1, 2, 4]])]
    # A frame larger than the limit is a batch of its own
    assert cpu_vision.frame_batches([[2, 4, 4]], 8) == [(0, 16, [[1, 4, 4]]), (16, 32, [[1, 4, 4]])]


def test_streamed_tower(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")

    torch.manual_seed(0)
    # Qwen4's tower in miniature: head size 72 (as Qwen4's), 3 groups of STREAM_HEADS heads, an MLP that is the
    # largest piece, the merger's matrices in several slices of rows
    params: dict[str, Any] = {
        "depth": 3, "hidden_size": 864, "num_heads": 12, "intermediate_size": 1600, "out_hidden_size": 640,
        "num_position_embeddings": 256, "deepstack_visual_indexes": [], "attn_implementation": "sdpa"}
    cfg = Qwen3VLVisionConfig(**params)
    model = Qwen3VLVisionModel(cfg).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.05 if p.dim() > 1 else 0.2)
    with torch.device("cuda"):  # as vLLM builds the model
        tower = cpu_vision.StreamedTower(model)
    assert len(tower.merger_rows[0]) > 2  # the merger's first matrix in more than one piece
    # Batches of up to 600 patches: the video's 3 frames in 2 batches, the two images together
    monkeypatch.setattr(cpu_vision, "STREAM_PATCHES", 600)
    grid = torch.tensor([[3, 16, 12], [1, 8, 8], [1, 12, 16]])
    x = torch.randn(int(grid.prod(-1).sum()), 3 * 2 * 16 * 16)
    with torch.inference_mode():
        expected = model(x, grid_thw=grid)
        expected = getattr(expected, "pooler_output", expected)
        result = tower(x, grid, torch.device("cuda")).cpu()
    assert result.shape == expected.shape
    assert torch.allclose(result, expected, rtol=1e-3, atol=1e-4), (result - expected).abs().max()


def test_streamed_tower_in_vllm_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """CpuVisionTower with QWEN38_VISION_DEVICE=stream: the tower in a memory pool of its own, BF16 embeddings."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    torch.manual_seed(1)
    params: dict[str, Any] = {
        "depth": 2, "hidden_size": 288, "num_heads": 4, "intermediate_size": 512, "out_hidden_size": 256,
        "num_position_embeddings": 64, "deepstack_visual_indexes": []}
    reference = Qwen3VLVisionModel(Qwen3VLVisionConfig(**(params | {"attn_implementation": "sdpa"}))).float().eval()
    with torch.no_grad():
        for p in reference.parameters():
            p.normal_(0.0, 0.05 if p.dim() > 1 else 0.2)
    monkeypatch.setenv(cpu_vision.DEVICE_ENV, "stream")
    monkeypatch.setenv(cpu_vision.GPU_ATTENTION_ENV, "0")
    with torch.device("cuda"):  # as vLLM builds the model
        tower = cpu_vision.CpuVisionTower(Qwen3VLVisionConfig(**params))
    tower.load_weights(reference.named_parameters())
    grid = torch.tensor([[1, 8, 12], [2, 4, 4]])
    x = torch.randn(int(grid.prod(-1).sum()), 3 * 2 * 16 * 16)
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved()
    with torch.inference_mode():
        expected = reference(x, grid_thw=grid)
        expected = getattr(expected, "pooler_output", expected)
        result = tower(x, grid)
    assert result.device.type == "cuda"
    assert result.dtype == torch.bfloat16
    assert torch.allclose(result.float().cpu(), expected.bfloat16().float(), rtol=2e-2, atol=2e-3)
    # Only the embeddings stay on the GPU (the tower's pool is given back)
    assert torch.cuda.memory_reserved() - reserved <= 2 * 20 * 2**20
