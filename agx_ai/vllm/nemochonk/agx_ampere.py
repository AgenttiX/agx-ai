"""What the modules of Mistral 5 Nano share: the compiled kernels, and int8 as the stand-in for FP8 (E4M3) on Ampere.

Triton has no FP8 on Ampere. The caches keep their layouts (one byte per value and FP32 scales per 128 values). The int8
scales are not rounded to powers of two, as the kernels multiply with them in FP32.
"""

import ctypes
import functools
import mmap
import os
from pathlib import Path
from typing import Any, NamedTuple

import torch
from vllm.platforms import current_platform

#: Whether the caches store int8 instead of FP8
INT8: bool = current_platform.is_cuda() and not current_platform.has_device_capability(89)
#: The dtype of the values of the key-value and the indexer's caches
CACHE_DTYPE: torch.dtype = torch.int8 if INT8 else torch.float8_e4m3fn
#: Whether the sparse attention's K/V rows are in pinned RAM (NEMOCHONK_KV_RAM=1): the VRAM keeps the indexer's keys
#: and the Gated DeltaProduct states, so that the context can be much longer
KV_RAM: bool = os.environ.get("NEMOCHONK_KV_RAM", "0") == "1"
#: Bytes per token that the attention layers keep in the shared VRAM blocks with KV_RAM (unused; the smallest aligned)
KV_RAM_STUB_BYTES: int = 16
#: The compiled kernels and the ranking of the experts (vllm-rtx3090-nemochonk/experts)
DIRECTORY: Path = Path(os.environ.get("NEMOCHONK_DIR", "/opt/nemochonk"))


@functools.cache
def huge_pages() -> bool:
    """Whether the large host buffers (the experts, the K/V) ask for transparent huge pages (NEMOCHONK_THP=1).

    Off by default: with the RAM fragmented (the checkpoint in the page cache, earlier starts), each 2 MiB fault waits
    for the kernel's direct compaction, and the load took over 10 min instead of 84 s and once
    failed to pin the experts.
    """
    return os.environ.get("NEMOCHONK_THP", "0") == "1"


@functools.cache
def library() -> ctypes.CDLL:
    """The compiled kernels."""
    lib = ctypes.CDLL(str(DIRECTORY / "libexperts.so"))
    for name in ("nemo_expert_bytes", "nemo_hot_bytes", "nemo_shared_bytes", "nemo_topk_bytes", "nemo_board_bytes",
                 "nemo_direct_bytes"):
        getattr(lib, name).restype = ctypes.c_size_t
    lib.nemo_server_start.restype = lib.nemo_place_start.restype = lib.nemo_arena.restype = ctypes.c_void_p
    lib.nemo_prompt_begin.restype = ctypes.c_void_p
    lib.nemo_prompt_send.restype = ctypes.c_uint64
    lib.nemo_prompt_wait.restype = lib.nemo_server_wait.restype = ctypes.c_double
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


_PINNED: list[mmap.mmap] = []


def empty_pinned(numel: int, dtype: torch.dtype) -> torch.Tensor:
    """A pinned CPU tensor of exactly this size, kept for the process.

    pin_memory=True rounds every buffer up to the next power of two (PyTorch's caching host allocator): the token
    embedding (1.5 GiB) took 2 GiB of locked RAM, a layer of the vision tower (109 MB) 128 MiB.
    """
    size = numel * dtype.itemsize
    memory = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    if huge_pages():
        memory.madvise(mmap.MADV_HUGEPAGE)
    address = ctypes.addressof(ctypes.c_char.from_buffer(memory))
    check(library().nemo_pin(pointer(address), ctypes.c_size_t(size)))
    _PINNED.append(memory)
    return torch.frombuffer(memory, dtype=dtype)


class HostEmbedding(torch.nn.Module):
    """A token embedding in pinned RAM, read by the GPU over PCIe (NEMOCHONK_EMBED_RAM=1): 1.5 GiB less VRAM.

    With tensor parallelism, each GPU has the rows of its part of the vocabulary (from ``start``, ``rows`` of them,
    zeros for the other ids), and the parts are summed with an all-reduce, as in VocabParallelEmbedding.
    """

    def __init__(self, weight: torch.Tensor, start: int = 0, rows: int | None = None, ranks: int = 1) -> None:
        super().__init__()
        self.rows: int = weight.shape[0] if rows is None else rows
        self.start: int = start
        self.ranks: int = ranks
        part = weight.detach()[:self.rows]
        self.table: torch.Tensor = empty_pinned(part.numel(), part.dtype).view(part.shape)
        self.table.copy_(part)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """The rows of the ids (0 for those out of range)."""
        flat = ids.reshape(-1).long()
        if self.start:
            flat = flat - self.start
        out = torch.empty((flat.shape[0], self.table.shape[1]), dtype=self.table.dtype, device=ids.device)
        check(library().nemo_gather(pointer(self.table), pointer(flat), pointer(out), flat.shape[0],
                                    self.table.shape[1] * self.table.element_size(), ctypes.c_longlong(self.rows),
                                    stream()))
        if self.ranks > 1:
            from vllm.distributed import tensor_model_parallel_all_reduce  # noqa: PLC0415

            out = tensor_model_parallel_all_reduce(out)
        return out.view(*ids.shape, -1)


def embedding_to_ram(module: torch.nn.Module) -> None:
    """Move a VocabParallelEmbedding's weight to pinned RAM (once), and read its rows from there."""
    if os.environ.get("NEMOCHONK_EMBED_RAM", "1") != "1" or getattr(module, "agx_host", None) is not None:
        return
    ranks = getattr(module, "tp_size", 1)
    if ranks > 1:
        shard = module.shard_indices
        host = HostEmbedding(module.weight, shard.org_vocab_start_index, shard.num_org_elements, ranks)
    else:
        host = HostEmbedding(module.weight)
    module.agx_host = host
    module.forward = host.forward
    del module.weight
    module.register_buffer("weight", torch.empty(0, dtype=host.table.dtype, device="cuda"), persistent=False)
    torch.cuda.empty_cache()


class _CudaArray:
    """An address as a CUDA array (``__cuda_array_interface__``), for a tensor of the GPU over pinned host memory."""

    def __init__(self, address: int, shape: tuple[int, ...]) -> None:
        self.__cuda_array_interface__: dict[str, Any] = {
            "shape": shape, "typestr": "|u1", "data": (address, False), "version": 3, "strides": None}


#: The positions whose K/V rows are kept in the VRAM too (NEMOCHONK_KV_VRAM; 528 bytes each for each of the 9 layers)
KV_VRAM: int = int(os.environ.get("NEMOCHONK_KV_VRAM", "64512"))


class Mirror(NamedTuple):
    """The latest blocks of a layer's K/V rows in the VRAM, a write-through copy of those in the RAM.

    Block b is in frame b % frames, if the frame's tag is b. The writer claims a frame when it writes a block's first
    row, so that a frame never has only some of its block's rows.
    """

    #: ``[frames, block_size, row_bytes]``
    rows: torch.Tensor
    #: int32 ``[frames]``: the block in each frame, -1 for none
    tags: torch.Tensor
    #: From the address of the rows in the RAM to the one of those in the VRAM, in units of 16 bytes: a kernel that does
    #: not know that its addresses are multiples of 16 loads the rows byte by byte (450 instead of 23 µs per layer)
    offset: int


_HOST_KV: dict[int, tuple[mmap.mmap, torch.Tensor]] = {}
_MIRRORS: dict[int, Mirror] = {}


def mirror(rows: torch.Tensor) -> Mirror | None:
    """The mirror of a layer's rows in the RAM (from host_kv), if it has one."""
    return _MIRRORS.get(rows.data_ptr())


def host_kv(stub: torch.Tensor, row_bytes: int) -> torch.Tensor:
    """The K/V rows in pinned RAM of an attention layer whose VRAM page ``[blocks, block_size, stub]`` is a stub.

    ``[blocks, block_size, row_bytes]`` on the GPU, at the address of the host memory (read over PCIe), allocated at the
    first call (outside CUDA graph capture) and kept for the layer's cache tensor.
    """
    key = stub.data_ptr()
    if key not in _HOST_KV:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("The host K/V must be allocated before the CUDA graphs are captured")
        blocks, block_size = stub.shape[0], stub.shape[1]
        size = blocks * block_size * row_bytes
        memory = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        if huge_pages():
            memory.madvise(mmap.MADV_HUGEPAGE)
        address = ctypes.addressof(ctypes.c_char.from_buffer(memory))
        check(library().nemo_pin(pointer(address), ctypes.c_size_t(size)))
        view = torch.as_tensor(_CudaArray(address, (blocks, block_size, row_bytes)), device=stub.device)
        _HOST_KV[key] = (memory, view)
        frames = min(blocks, (KV_VRAM + block_size - 1) // block_size)
        if frames:
            copy = torch.empty((frames, block_size, row_bytes), dtype=torch.uint8, device=stub.device)
            tags = torch.full((frames,), -1, dtype=torch.int32, device=stub.device)
            _MIRRORS[address] = Mirror(copy, tags, (copy.data_ptr() - address) // 16)
    return _HOST_KV[key][1]
