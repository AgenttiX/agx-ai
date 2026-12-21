"""Tests of agx_ai.vllm.patches.cpu_vision: the frame batches, and the streamed tower against transformers' tower.

The streamed tower (QWEN38_VISION_DEVICE=stream) needs a GPU and is skipped otherwise. In the vllm-pascal image
(which has no pytest): ``docker run --rm --gpus all -m 8g -v .:/w:ro -w /w --entrypoint sh IMAGE -c "uv pip install -q
pytest && python3 -m pytest -p no:cacheprovider -o addopts= tests/test_vllm_cpu_vision.py"``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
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


@pytest.fixture(scope="module")
def kernels(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """This repository's cc_tower.py and cc_gemm.cu (compiled here; the image may have older ones)."""
    if not torch.cuda.is_available() or shutil.which("nvcc") is None:
        pytest.skip("needs a GPU and nvcc")
    pytest.importorskip("vllm")
    repo = Path(__file__).parents[1]
    work = tmp_path_factory.mktemp("cc_tower")
    shutil.copy(repo / "agx_ai" / "vllm" / "patches" / "cc_tower.py", work)
    shutil.copy(repo / "vllm" / "patches" / "cc_gemm.cu", work)
    spec = importlib.util.spec_from_file_location("agx_test_cc_tower", work / "cc_tower.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _random_model(params: dict[str, Any]) -> Any:
    """A tower with random weights that BF16 holds exactly, as those of the checkpoints."""
    model = Qwen3VLVisionModel(Qwen3VLVisionConfig(**(params | {"attn_implementation": "sdpa"}))).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_((torch.randn_like(p) * (0.05 if p.dim() > 1 else 0.2)).bfloat16())
    return model


def test_gemm(kernels: Any) -> None:
    """The FP32 GEMM with BF16 weights against FP64, for sizes that do and do not fill the 128 x 128 tiles."""
    torch.manual_seed(2)
    for m, n, k in ((512, 864, 1152), (1, 8, 8), (130, 257, 24), (77, 640, 4304)):
        x, bias = torch.randn(m, k, device="cuda"), torch.randn(n, device="cuda")
        w = torch.randn(n, k, device="cuda").bfloat16()
        for b in (bias, None):
            expected = torch.nn.functional.linear(x.double(), w.double(), None if b is None else b.double())
            error = (kernels.cc_gemm_bf16w(x, w, b).double() - expected).abs().max()
            assert error < 1e-6 * k ** 0.5 * 10, (m, n, k, error)


def test_attention(kernels: Any) -> None:
    """The FP32 attention against FP64, for token counts that do and do not fill the 64 x 64 tiles, with strides."""
    torch.manual_seed(3)
    for n, nk in ((256, 256), (100, 300), (1, 1), (65, 63)):
        q = torch.randn(n, 4, 72, device="cuda") * 3
        k, v = torch.randn(2, nk, 3, 4, 72, device="cuda").unbind(0)
        k, v = k[:, 0] * 3, v[:, 1]
        out = torch.full((n, 6, 72), 7.0, device="cuda")
        kernels.cc_attn_fp32(q, k, v, out[:, 1:5], 72 ** -0.5)
        scores = q.double().transpose(0, 1) @ k.double().permute(1, 2, 0) * 72 ** -0.5
        expected = (torch.softmax(scores, -1) @ v.double().transpose(0, 1)).transpose(0, 1)
        error = (out[:, 1:5].double() - expected).abs().max()
        assert error < 4e-5, (n, nk, error)
        assert (out[:, [0, 5]] == 7).all()  # nothing written beside the heads


def test_frame_batches() -> None:
    # A video of 5 frames of 6 patches in batches of 2 frames
    assert cpu_vision.frame_batches([[5, 2, 3]], 12) == [
        (0, 12, [[2, 2, 3]]), (12, 24, [[2, 2, 3]]), (24, 30, [[1, 2, 3]])]
    # Small images together, two of the same size not merged into one item
    assert cpu_vision.frame_batches([[1, 2, 2], [1, 2, 2], [2, 2, 4]], 16) == [
        (0, 16, [[1, 2, 2], [1, 2, 2], [1, 2, 4]]), (16, 24, [[1, 2, 4]])]
    # A frame larger than the limit is a batch of its own
    assert cpu_vision.frame_batches([[2, 4, 4]], 8) == [(0, 16, [[1, 4, 4]]), (16, 32, [[1, 4, 4]])]


@pytest.mark.parametrize("pytorch", [False, True])
def test_streamed_tower(monkeypatch: pytest.MonkeyPatch, kernels: Any, pytorch: bool) -> None:
    monkeypatch.setattr(cpu_vision, "_load_kernels", lambda: None if pytorch else kernels)
    torch.manual_seed(0)
    # Qwen4's tower in miniature: head size 72 (as Qwen4's), 3 groups of STREAM_HEADS heads, an MLP that is the
    # largest piece, the merger's matrices in several slices of rows
    params: dict[str, Any] = {
        "depth": 3, "hidden_size": 864, "num_heads": 12, "intermediate_size": 1600, "out_hidden_size": 640,
        "num_position_embeddings": 256, "deepstack_visual_indexes": []}
    model = _random_model(params)
    # Batches of up to 600 patches: the video's 3 frames in 2 batches, the two images together
    monkeypatch.setattr(cpu_vision, "STREAM_PATCHES", 600)
    grid = torch.tensor([[3, 16, 12], [1, 8, 8], [1, 12, 16]])
    x = torch.randn(int(grid.prod(-1).sum()), 3 * 2 * 16 * 16)
    with torch.inference_mode():
        expected = model(x, grid_thw=grid).pooler_output
    with torch.device("cuda"):  # as vLLM builds the model
        tower = cpu_vision.StreamedTower(model)
    assert len(tower.merger_rows[0]) > 2  # the merger's first matrix in more than one piece
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
    with torch.inference_mode():
        # The CPU tower with the BF16 weights in RAM (the fallback) computes in FP32 as before
        assert torch.equal(model(x, grid_thw=grid).pooler_output, expected)
        result = tower(x, grid, torch.device("cuda")).cpu()
    assert result.shape == expected.shape
    assert torch.allclose(result, expected, rtol=1e-3, atol=1e-4), (result - expected).abs().max()


def test_streamed_tower_in_vllm_module(monkeypatch: pytest.MonkeyPatch, kernels: Any) -> None:
    """CpuVisionTower with QWEN38_VISION_DEVICE=stream: the tower in a memory pool of its own, BF16 embeddings."""
    monkeypatch.setattr(cpu_vision, "_load_kernels", lambda: kernels)
    torch.manual_seed(1)
    params: dict[str, Any] = {
        "depth": 2, "hidden_size": 288, "num_heads": 4, "intermediate_size": 512, "out_hidden_size": 256,
        "num_position_embeddings": 64, "deepstack_visual_indexes": []}
    reference = _random_model(params)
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
        expected = reference(x, grid_thw=grid).pooler_output
        result = tower(x, grid)
    assert result.device.type == "cuda"
    assert result.dtype == torch.bfloat16
    assert torch.allclose(result.float().cpu(), expected.bfloat16().float(), rtol=2e-2, atol=2e-3)
    # Only the embeddings stay on the GPU (the tower's pool is given back)
    assert torch.cuda.memory_reserved() - reserved <= 2 * 20 * 2**20
