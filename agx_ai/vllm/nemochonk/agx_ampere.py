"""What the modules of Mistral 5 Nano share: the compiled kernels, and int8 as the stand-in for FP8 (E4M3) on Ampere.

Triton has no FP8 on Ampere. The caches keep their layouts (one byte per value and FP32 scales per 128 values). The int8
scales are not rounded to powers of two, as the kernels multiply with them in FP32.
"""

import ctypes
import functools
import os
from pathlib import Path

import torch
from vllm.platforms import current_platform

#: Whether the caches store int8 instead of FP8
INT8: bool = current_platform.is_cuda() and not current_platform.has_device_capability(89)
#: The dtype of the values of the key-value and the indexer's caches
CACHE_DTYPE: torch.dtype = torch.int8 if INT8 else torch.float8_e4m3fn
#: The compiled kernels and the ranking of the experts (vllm-rtx3090-nemochonk/experts)
DIRECTORY: Path = Path(os.environ.get("NEMOCHONK_DIR", "/opt/nemochonk"))


@functools.cache
def library() -> ctypes.CDLL:
    """The compiled kernels."""
    lib = ctypes.CDLL(str(DIRECTORY / "libexperts.so"))
    for name in ("nemo_expert_bytes", "nemo_shared_bytes", "nemo_topk_bytes"):
        getattr(lib, name).restype = ctypes.c_size_t
    lib.nemo_server_start.restype = ctypes.c_void_p
    return lib


def check(code: int) -> None:
    """Raise an error if a function of the library has failed."""
    if code:
        raise RuntimeError(f"CUDA error {code} in libexperts.so")


def pointer(x: torch.Tensor | int) -> ctypes.c_void_p:
    """The address of a tensor for the library."""
    return ctypes.c_void_p(x if isinstance(x, int) else x.data_ptr())


def stream() -> ctypes.c_void_p:
    """The current CUDA stream for the library."""
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
