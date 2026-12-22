"""Tests of the decode routing in one kernel with the hand-off to the CPU's experts (dp4a_w4a8.cu, dp4a_w4a8_cpu.cpp).

dp4a_w4a8_moe_cpu_routed (VLLM_DP4A_CPU_MOE_ROUTE) against the three kernels that it replaces: the router's GEMV
(cuBLAS), vLLM's topk_softmax and dp4a_w4a8_moe_cpu, eagerly and in a CUDA graph. The logits of the two GEMVs may differ
by the last bit of FP16, as their FP32 sums are in another order, so the weights in this test are small multiples of a
power of two, whose sums are exact in both.

They need PyTorch with CUDA, nvcc, a GPU and vLLM, and are skipped otherwise. In the vllm-pascal image (which has no
pytest): ``docker run --rm --gpus all -m 8g -v .:/w:ro -w /w --entrypoint sh IMAGE -c "uv pip install -q pytest &&
python3 -m pytest -p no:cacheprovider -o addopts= tests/vllm/patches/test_vllm_dp4a_route.py"``
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import sys
import types

import pytest

torch: types.ModuleType = pytest.importorskip("torch")
cpp_extension: types.ModuleType = pytest.importorskip("torch.utils.cpp_extension")

REPO = Path(__file__).parents[3]
E: int = 60  # experts, not a multiple of the 4 rows per block's 32 lanes
K: int = 512  # hidden size
INNER: int = 128  # the experts' intermediate size
TOP_K: int = 8


@pytest.fixture(scope="module")
def dp4a(tmp_path_factory: pytest.TempPathFactory) -> types.ModuleType:
    """dp4a_w4a8.py next to its kernel sources (compiled on first use)."""
    if shutil.which("c++") is None or cpp_extension.CUDA_HOME is None or not torch.cuda.is_available():
        pytest.skip("no C++ compiler, CUDA toolkit or GPU")
    pytest.importorskip("vllm")
    work = tmp_path_factory.mktemp("dp4a_route")
    shutil.copy(REPO / "agx_ai" / "vllm" / "patches" / "dp4a_w4a8.py", work)
    for f in ("dp4a_w4a8.cu", "dp4a_w4a8_cpu.cpp"):
        shutil.copy(REPO / "vllm" / "patches" / f, work)
    spec = importlib.util.spec_from_file_location("agx_test_dp4a_route", work / "dp4a_w4a8.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["agx_test_dp4a_route"] = module
    spec.loader.exec_module(module)
    return module


def _experts() -> tuple[torch.Tensor, ...]:
    """Random q4_0 blocks and FP16 scales of the gate/up and down projections in pinned memory, as GPU views."""
    uva = pytest.importorskip("vllm.utils.torch_utils").get_accelerator_view_from_cpu_tensor
    parts = []
    for rows, cols in ((2 * INNER, K), (K, INNER)):
        parts.append(torch.randint(-(2**31), 2**31 - 1, (E, rows, cols // 8), dtype=torch.int32).pin_memory())
        parts.append((torch.rand(E, rows, cols // 32) * 0.01 + 0.001).half().pin_memory())
    views = tuple(uva(p) for p in parts)
    for view, host in zip(views, parts, strict=True):
        view.host = host  # keep the pinned memory alive
    return views


def test_routed_decode(dp4a: types.ModuleType) -> None:
    ops = pytest.importorskip("vllm._custom_ops")
    torch.manual_seed(0)
    w13q, w13d, w2q, w2d = _experts()
    router = (torch.randint(-8, 9, (E, K), device="cuda") / 64).half()
    x = torch.empty(1, K, dtype=torch.float16, device="cuda")
    out = {name: torch.empty_like(x) for name in ("reference", "routed", "graph")}
    ids = torch.empty(1, TOP_K, dtype=torch.int32, device="cuda")
    weights, rows = torch.empty(1, TOP_K, device="cuda"), torch.empty_like(ids)

    def routed(result: torch.Tensor) -> None:
        dp4a.dp4a_w4a8_moe_cpu_routed(x, router, w13q, w13d, w2q, w2d, result, TOP_K, True, 0)

    x.zero_()
    routed(out["routed"])  # the buffers and the CPU threads, before the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        routed(out["graph"])
    for step in range(50):
        x.copy_((torch.randint(-8, 9, (1, K), device="cuda") / 64).half())
        if step == 0:
            x.zero_()  # all logits equal: the first experts
        ops.topk_softmax(weights, ids, rows, torch.nn.functional.linear(x, router), True)
        dp4a.dp4a_w4a8_moe_cpu(x, w13q, w13d, w2q, w2d, ids, weights, out["reference"], 0)
        routed(out["routed"])
        graph.replay()
        torch.cuda.synchronize()
        # The probabilities' last bit may differ (another order of the softmax's sum)
        for name in ("routed", "graph"):
            assert torch.allclose(out[name], out["reference"], rtol=2e-3, atol=1e-5), (step, name)
        assert torch.equal(out["graph"], out["routed"])
    assert out["reference"].abs().max() > 0
