"""Tests of the decode routing in one kernel with the hand-off to the CPU's experts (dp4a_w4a8.cu, dp4a_w4a8_cpu.cpp).

dp4a_w4a8_moe_cpu_routed (VLLM_DP4A_CPU_MOE_ROUTE) against the three kernels that it replaces: the router's GEMV
(cuBLAS), vLLM's topk_softmax and dp4a_w4a8_moe_cpu, eagerly and in a CUDA graph. The logits of the two GEMVs may differ
by the last bit of FP16, as their FP32 sums are in another order, so the weights in this test are small multiples of a
power of two, whose sums are exact in both.

dp4a_w4a8_moe_cpu itself against the same computation in PyTorch, with one scale per block and with scales that repeat
4 times (read as compact scales), and with the largest possible sums, which must not saturate in the AVX2 kernel.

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
# The kernel caches the compact scales by address, so the experts' memory must not be reused within the process
_KEEP: list[torch.Tensor] = []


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


def _experts(inner: int = INNER, repeat: int = 1) -> tuple[torch.Tensor, ...]:
    """Random q4_0 blocks and FP16 scales of the gate/up and down projections in pinned memory, as GPU views.

    Each scale repeats ``repeat`` times. The rows 0-3 of each projection have only the largest or smallest weights.
    """
    uva = pytest.importorskip("vllm.utils.torch_utils").get_accelerator_view_from_cpu_tensor
    parts = []
    for rows, cols in ((2 * inner, K), (K, inner)):
        blocks = torch.randint(-(2**31), 2**31 - 1, (E, rows, cols // 8), dtype=torch.int32)
        blocks[:, 0:2], blocks[:, 2:4] = -1, 0  # nibbles of 15 (weight 7) and 0 (weight -8)
        scales = torch.rand(E, rows, cols // 32 // repeat) * 0.01 + 0.001
        parts.append(blocks.pin_memory())
        parts.append(scales.repeat_interleave(repeat, dim=2).half().pin_memory())
    _KEEP.extend(parts)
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


def _linear(x: torch.Tensor, blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """One activation vector, quantized to int8 per 32 values, times the rows of q4_0 blocks, in FP64."""
    raw = blocks.contiguous().view(torch.uint8).reshape(blocks.shape[0], -1, 16)
    weights = torch.cat((raw & 15, raw >> 4), dim=2).double() - 8
    groups = x.double().reshape(-1, 32)
    step = groups.abs().amax(dim=1, keepdim=True) / 127
    quantized = torch.where(step > 0, (groups / step).round(), 0.0)
    return ((weights * quantized).sum(dim=2) * scales.double() * step.T).sum(dim=1)


@pytest.mark.parametrize("repeat", [1, 4])
def test_cpu_experts(dp4a: types.ModuleType, repeat: int) -> None:
    torch.manual_seed(1)
    inner = 256
    experts = _experts(inner, repeat)
    w13q, w13d, w2q, w2d = (view.host for view in experts)
    out = torch.empty(1, K, dtype=torch.float16, device="cuda")
    errors = []
    for step in range(10):
        x = torch.randn(1, K).half()
        if step in {4, 5}:
            x.fill_(1.0 if step == 4 else -1.0)  # every quantized activation is 127 or -127
        ids = torch.randperm(E)[:TOP_K].int()[None]
        weights = torch.softmax(torch.randn(1, TOP_K), dim=1)
        dp4a.dp4a_w4a8_moe_cpu(x.cuda(), *experts, ids.cuda(), weights.cuda(), out, 0)
        torch.cuda.synchronize()
        reference = torch.zeros(K, dtype=torch.float64)
        for e, weight in zip(ids[0].tolist(), weights[0].double(), strict=True):
            gate, up = _linear(x[0], w13q[e], w13d[e]).split(inner)
            reference += weight * _linear(torch.nn.functional.silu(gate) * up, w2q[e], w2d[e])
        errors.append(((out[0].cpu().double() - reference).abs().max() / reference.abs().max()).item())
    # Usually 2-4e-4 (FP16 and FP32). An activation halfway between two int8 values may round to the other one than in
    # FP64, which changes the output by up to 5e-3.
    assert sorted(errors)[len(errors) // 2] < 1e-3, errors
    assert max(errors) < 1e-2, errors
