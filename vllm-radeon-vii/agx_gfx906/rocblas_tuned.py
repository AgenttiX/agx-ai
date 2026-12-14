# SPDX-License-Identifier: Apache-2.0
"""agx-ai: FP16 linear layers of many tokens with the fastest rocBLAS solution of their shape, chosen by timing.

rocBLAS's default choice for F.linear ran EmbeddingGemma 2's projections (K = 512-2048) at 11 TFLOPS, while another of
its solutions reached 16-19: 0.80 -> 0.53 ms (o_proj), 3.12 -> 1.81 ms (gate_up_proj) and 1.65 -> 1.08 ms (down_proj)
for 8192 tokens, with the same result up to the summation order. PyTorch's TunableOp finds them too, but only for the
exact token count it was tuned for. A solution chosen for one token count also computes the others; it is faster from
~2000 tokens, so it is used only from MIN_TOKENS on (prompts, embeddings), never in CUDA graphs.

The first call of each weight shape with at least MIN_TOKENS tokens (in vLLM, the profiling run) times all solutions
(~1 s per shape) and keeps the best if it is at least MIN_GAIN faster than the default. Opt-in with
VLLM_GFX906_ROCBLAS_TUNE=1; called by rocm_unquantized_gemm_impl of vLLM (kernels.patch).
"""

import ctypes
import functools
import logging
import os

import torch

ENABLED: bool = os.environ.get("VLLM_GFX906_ROCBLAS_TUNE", "0") == "1"
MIN_TOKENS = 2048
MIN_GAIN = 1.05
_OP_N, _OP_T, _F16, _F32 = 111, 112, 150, 151
_ALGO_STANDARD, _ALGO_SOLUTION_INDEX = 0, 1
_P, _I = ctypes.c_void_p, ctypes.c_int
_ONE, _ZERO = ctypes.c_float(1.0), ctypes.c_float(0.0)
# (out features, in features) -> solution index, or None for rocBLAS's default
_best: dict[tuple[int, int], int | None] = {}
logger: logging.Logger = logging.getLogger(__name__)


@functools.cache
def _rocblas() -> tuple[ctypes.CDLL, ctypes.c_void_p]:
    # The library that PyTorch has loaded (one copy of its kernels)
    lib = ctypes.CDLL("librocblas.so.5")
    handle = _P()
    if lib.rocblas_create_handle(ctypes.byref(handle)) != 0:
        raise RuntimeError("rocblas_create_handle failed")
    return lib, handle


def _gemm(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, solution: int | None) -> int:
    """Compute y = x @ w.T as rocBLAS's column-major w.T^T x (F.linear's TN GEMM); returns rocBLAS's status."""
    lib, handle = _rocblas()
    lib.rocblas_set_stream(handle, _P(torch.cuda.current_stream().cuda_stream))
    n_tok, k = x.shape
    m = w.shape[0]
    algo, index = (_ALGO_STANDARD, 0) if solution is None else (_ALGO_SOLUTION_INDEX, solution)
    return lib.rocblas_gemm_ex(
        handle, _OP_T, _OP_N, m, n_tok, k, ctypes.byref(_ONE), _P(w.data_ptr()), _F16, k, _P(x.data_ptr()), _F16, k,
        ctypes.byref(_ZERO), _P(y.data_ptr()), _F16, m, _P(y.data_ptr()), _F16, m, _F32, algo, _I(index), 0,
    )


def _solutions(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> list[int]:
    lib, handle = _rocblas()
    n_tok, k = x.shape
    m = w.shape[0]
    args = [handle, _OP_T, _OP_N, m, n_tok, k, ctypes.byref(_ONE), _P(w.data_ptr()), _F16, k, _P(x.data_ptr()), _F16,
            k, ctypes.byref(_ZERO), _P(y.data_ptr()), _F16, m, _P(y.data_ptr()), _F16, m, _F32,
            _ALGO_SOLUTION_INDEX, 0]
    size = _I(0)
    if lib.rocblas_gemm_ex_get_solutions(*args, None, ctypes.byref(size)) != 0 or size.value == 0:
        return []
    arr = (_I * size.value)()
    lib.rocblas_gemm_ex_get_solutions(*args, arr, ctypes.byref(size))
    return list(arr)[: size.value]


def _time(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, solution: int | None, reps: int = 3) -> float:
    if _gemm(x, w, y, solution) != 0:
        return float("inf")
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        _gemm(x, w, y, solution)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / reps


def _tune(x: torch.Tensor, w: torch.Tensor) -> int | None:
    y = torch.empty(x.shape[0], w.shape[0], device=x.device, dtype=x.dtype)
    default = _time(x, w, y, None)
    best, best_ms = None, default
    for s in _solutions(x, w, y):
        ms = _time(x, w, y, s)
        if ms < best_ms:
            best, best_ms = s, ms
    if best is not None and default < MIN_GAIN * best_ms:
        best = None
    logger.info("agx-ai: rocBLAS for %d tokens x %s: default %.3f ms, %s", x.shape[0], tuple(w.shape), default,
                "kept" if best is None else f"solution {best} {best_ms:.3f} ms")
    return best


def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    """F.linear(x, w) with the tuned solution, or None if it does not apply (then the caller computes it)."""
    if (not ENABLED or x.dtype != torch.float16 or w.dtype != torch.float16 or w.dim() != 2
            or not w.is_contiguous() or not x.is_contiguous() or x.numel() // x.shape[-1] < MIN_TOKENS
            or torch.cuda.is_current_stream_capturing()):
        return None
    x2 = x.reshape(-1, x.shape[-1])
    key = (w.shape[0], w.shape[1])
    if key not in _best:
        _best[key] = _tune(x2, w)
    solution = _best[key]
    if solution is None:
        return None
    y = torch.empty(*x.shape[:-1], w.shape[0], device=x.device, dtype=x.dtype)
    if _gemm(x2, w, y.view(-1, w.shape[0]), solution) != 0:
        return None
    return y
