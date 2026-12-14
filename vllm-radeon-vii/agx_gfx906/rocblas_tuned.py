# SPDX-License-Identifier: Apache-2.0
"""agx-ai: FP16 linear layers of many tokens with the fastest rocBLAS solution of their shape, chosen by timing.

rocBLAS's default choice for F.linear ran EmbeddingGemma 2's projections (K = 512-2048) at 11 TFLOPS, while another of
its solutions reached 16-19: 0.80 -> 0.53 ms (o_proj), 3.12 -> 1.81 ms (gate_up_proj) and 1.65 -> 1.08 ms (down_proj)
for 8192 tokens, with the same result up to the summation order. PyTorch's TunableOp finds them too, but only for the
exact token count it was tuned for. A solution chosen for one token count also computes the others; it is faster from
~2000 tokens, so it is used only from MIN_TOKENS on (prompts, embeddings), never in CUDA graphs.

The first call of each weight shape with at least MIN_TOKENS tokens times all ~164 solutions on random inputs of
TUNE_TOKENS tokens (~1 s per shape), and keeps the best if it is at least MIN_GAIN faster than the default. The choices
are saved in the vLLM cache directory (CACHE_FILE, per GPU architecture and HIP version), so only the first large
request after the first start waits for them (EmbeddingGemma 2: 8 shapes). Opt-in with VLLM_GFX906_ROCBLAS_TUNE=1;
called by rocm_unquantized_gemm_impl of vLLM (kernels.patch).
"""

import ctypes
import functools
import json
import logging
import os
from pathlib import Path

import torch

ENABLED: bool = os.environ.get("VLLM_GFX906_ROCBLAS_TUNE", "0") == "1"
MIN_TOKENS = 2048
MIN_GAIN = 1.05
TUNE_TOKENS = 8192
CACHE_FILE: Path = Path(os.environ.get("VLLM_CACHE_ROOT", "~/.cache/vllm")).expanduser() / "agx_rocblas_tuned.json"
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


def _cache_key(w: torch.Tensor) -> str:
    props = torch.cuda.get_device_properties(w.device)
    return f"{props.gcnArchName}|hip {torch.version.hip}|{w.shape[0]}x{w.shape[1]}"


def _load_cache() -> dict[str, int | None]:
    try:
        return json.loads(CACHE_FILE.read_text())
    except (OSError, ValueError):
        return {}


def _save_cache(key: str, solution: int | None) -> None:
    try:
        cache = _load_cache()
        cache[key] = solution
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_FILE.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cache, indent=1, sort_keys=True))
        tmp.replace(CACHE_FILE)
    except OSError as e:
        logger.warning("agx-ai: could not save the rocBLAS choices to %s: %s", CACHE_FILE, e)


def _tune(w: torch.Tensor) -> int | None:
    """The fastest solution for random inputs of TUNE_TOKENS tokens, or None if not MIN_GAIN faster than the default."""
    x = torch.randn(TUNE_TOKENS, w.shape[1], device=w.device, dtype=w.dtype)
    y = torch.empty(TUNE_TOKENS, w.shape[0], device=w.device, dtype=w.dtype)
    default = min(_time(x, w, y, None), _time(x, w, y, None))
    # One timed call per solution, then the five fastest again
    first = sorted((_time(x, w, y, s, reps=1), s) for s in _solutions(x, w, y))
    timed = sorted((min(ms, _time(x, w, y, s, reps=5)), s) for ms, s in first[:5] if ms != float("inf"))
    best, best_ms = (timed[0][1], timed[0][0]) if timed else (None, default)
    if best is not None and default < MIN_GAIN * best_ms:
        best = None
    logger.info("agx-ai: rocBLAS for %s: default %.3f ms, %s", tuple(w.shape), default,
                "kept" if best is None else f"solution {best} {best_ms:.3f} ms")
    return best


def _choice(w: torch.Tensor) -> int | None:
    key = (w.shape[0], w.shape[1])
    if key not in _best:
        cache_key = _cache_key(w)
        cache = _load_cache()
        if cache_key in cache:
            _best[key] = cache[cache_key]
        else:
            _best[key] = _tune(w)
            _save_cache(cache_key, _best[key])
    return _best[key]


def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    """F.linear(x, w) with the tuned solution, or None if it does not apply (then the caller computes it)."""
    if (not ENABLED or x.dtype != torch.float16 or w.dtype != torch.float16 or w.dim() != 2
            or not w.is_contiguous() or not x.is_contiguous() or x.numel() // x.shape[-1] < MIN_TOKENS
            or torch.cuda.is_current_stream_capturing()):
        return None
    x2 = x.reshape(-1, x.shape[-1])
    solution = _choice(w)
    if solution is None:
        return None
    y = torch.empty(*x.shape[:-1], w.shape[0], device=x.device, dtype=x.dtype)
    if _gemm(x2, w, y.view(-1, w.shape[0]), solution) != 0:
        return None
    return y
