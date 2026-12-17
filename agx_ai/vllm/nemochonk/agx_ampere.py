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


class HostEmbedding(torch.nn.Module):
    """A token embedding in pinned RAM, read by the GPU over PCIe (NEMOCHONK_EMBED_RAM=1): 1.5 GiB less VRAM."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.rows: int = weight.shape[0]
        self.table: torch.Tensor = weight.detach().to("cpu").pin_memory()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """The rows of the ids (0 for those out of range)."""
        flat = ids.reshape(-1).long()
        out = torch.empty((flat.shape[0], self.table.shape[1]), dtype=self.table.dtype, device=ids.device)
        check(library().nemo_gather(pointer(self.table), pointer(flat), pointer(out), flat.shape[0],
                                    self.table.shape[1] * self.table.element_size(), ctypes.c_longlong(self.rows),
                                    stream()))
        return out.view(*ids.shape, -1)


def embedding_to_ram(module: torch.nn.Module) -> None:
    """Move a VocabParallelEmbedding's weight to pinned RAM (once), and read its rows from there."""
    if os.environ.get("NEMOCHONK_EMBED_RAM", "1") != "1" or getattr(module, "agx_host", None) is not None:
        return
    host = HostEmbedding(module.weight)
    module.agx_host = host
    module.forward = host.forward
    del module.weight
    module.register_buffer("weight", torch.empty(0, dtype=host.table.dtype, device="cuda"), persistent=False)
    torch.cuda.empty_cache()
