# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415, PLW0603  (runs inside vLLM: a lazy import of the JIT loader, module state)
"""agx-ai patch: rows of Qwen4's PLE n-gram table read with direct I/O into a row cache (ple_rows.cpp next to it).

For the disk offload of the table (engram-config ``{"disk_offload": true}``), whose rows vLLM reads with one buffered
``preadv`` per row from Python: 4.5 ms per decode step and 1.0 s per prefill chunk of ~2k tokens on the T550, while
each missing row read ahead 128 KiB into the page cache, which grew by gigabytes and pushed the processes' memory
into swap (vllm-t550/changelog.md#the-n-gram-rows-2026-12-09). Here the rows come from a direct-mapped cache in RAM
(``VLLM_PLE_CACHE_MIB``, 64 by default: 0.5M rows of 128 bytes) or are read with ``O_DIRECT`` from up to
``VLLM_PLE_THREADS`` threads (32). Opt-in with ``VLLM_PLE_DIRECT_IO=1``; models/qwen4_exp/nvidia/ngram_embedding.py
(../../../vllm/v0.34.patch) calls it. Compiled on first use with torch's JIT extension loader (cached in
TORCH_EXTENSIONS_DIR). Without direct I/O (a file system that refuses ``O_DIRECT``, or ``VLLM_PLE_BUFFERED=1``), the
rows are read with buffered ``pread`` and no read-ahead (``POSIX_FADV_RANDOM``). On ZFS, buffered reads are cached in
its ARC, whereas a direct read fetches the row's whole record (128 KiB by default) from the disk every time.

AsyncStage (``VLLM_PLE_ASYNC_TOKENS``: steps of up to that many tokens, all by default; 0 for none): the rows of a
step are read by a thread of the extension while the GPU computes the layers before the PLE layer (Qwen4's layer 2),
posted and awaited by two kernels of ple_rows_gpu.cu in the step's stream. Before, the host synchronized the stream
before every step to read its rows, so the GPU idled for the read and for the host's work for the next step.
"""

import logging
import os
from pathlib import Path
import threading
from typing import Any

import torch
from vllm.logger import init_logger

logger: logging.Logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_PLE_DIRECT_IO", "0") == "1"
CACHE_MIB = int(os.environ.get("VLLM_PLE_CACHE_MIB", "64"))
# Buffered reads even where the file system takes O_DIRECT (e.g. ZFS, whose ARC then caches the records).
BUFFERED = os.environ.get("VLLM_PLE_BUFFERED", "0") == "1"
THREADS = int(os.environ.get("VLLM_PLE_THREADS", "32"))
# At least this many missing rows per thread: a decode step's 16 rows on 4 threads.
ROWS_PER_THREAD = int(os.environ.get("VLLM_PLE_ROWS_PER_THREAD", "4"))
# The GIL is released only for reads of more rows than this (see ple_rows.cpp).
GIL_ROWS = int(os.environ.get("VLLM_PLE_GIL_ROWS", "256"))
# Steps of up to this many tokens read their rows on the AsyncStage's thread (0: none; by default all steps, up to the
# table's staging rows).
ASYNC_TOKENS = int(os.environ.get("VLLM_PLE_ASYNC_TOKENS", str(1 << 30)))
# How often the AsyncStage's thread looks for a posted step.
ASYNC_POLL_US = int(os.environ.get("VLLM_PLE_ASYNC_POLL_US", "100"))

_ext = None
_lock = threading.Lock()


def _load() -> Any:
    """The compiled extension (compiled on the first call)."""
    global _ext
    with _lock:
        if _ext is None:
            from torch.utils.cpp_extension import load

            logger.info("Compiling the PLE row reader (cached in TORCH_EXTENSIONS_DIR)")
            here = Path(__file__).resolve().parent
            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}"
            _ext = load(name=f"agx_ple_rows_sm{arch}",
                        sources=[str(here / "ple_rows.cpp"), str(here / "ple_rows_gpu.cu")], extra_cflags=["-O2"],
                        extra_cuda_cflags=["-O2", f"-gencode=arch=compute_{arch},code=sm_{arch}"])
    return _ext


class RowReader:
    """The rows of one plane of the table (e.g. its FP8 values), in checkpoint shards of shard_size rows."""

    def __init__(self, fds: torch.Tensor, bases: torch.Tensor, shard_size: int, num_rows: int, row_bytes: int) -> None:
        """fds, bases: int64 [shards], the buffered fd of each shard's file and the byte offset of its first row."""
        ext = _load()
        self.ext: Any = ext
        self.shard_size: int = shard_size
        self.num_rows: int = num_rows
        self.bases: torch.Tensor = bases.clone()
        # The same files opened again for direct I/O (one fd per file).
        self.direct: bool = not BUFFERED
        direct_fds: dict[int, int] = {}
        for fd in sorted(set(fds.tolist())) if self.direct else ():
            path = str(Path(f"/proc/self/fd/{fd}").readlink())
            dfd = ext.open_direct(path)
            if dfd < 0:
                logger.warning("No direct I/O for %s (%s): reading the PLE rows buffered", path, os.strerror(-dfd))
                self.direct = False
                break
            direct_fds[fd] = dfd
        if self.direct:
            self.fds: torch.Tensor = torch.tensor([direct_fds[fd] for fd in fds.tolist()], dtype=torch.int64)
        else:
            for dfd in direct_fds.values():
                os.close(dfd)
            self.fds = fds.clone()
            for fd in set(fds.tolist()):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        slots = (CACHE_MIB << 20) // (row_bytes + 8)
        self.cache: torch.Tensor = torch.empty((slots, row_bytes), dtype=torch.uint8)
        self.tags: torch.Tensor = torch.full((slots,), -1, dtype=torch.int64)
        self.misses: int = 0
        self.table: int = ext.add_table(self.fds, self.bases, shard_size, num_rows, row_bytes, self.cache, self.tags,
                                        self.direct)

    def read(self, ids: torch.Tensor, out: torch.Tensor) -> None:
        """The rows ids (int64 [n], repeats allowed) into out (uint8 [>= n, row_bytes])."""
        self.misses = self.ext.read_rows(self.table, ids.contiguous(), out, THREADS, ROWS_PER_THREAD, GIL_ROWS)


class AsyncStage:
    """The rows of steps of up to max_ids ids for readers (one per plane), read on a thread of the extension.

    post(ids) and wait(outs) enqueue kernels on the current stream (capturable in CUDA graphs): post hands the step's
    ids (CUDA int64) to the thread, wait waits for their rows and copies them into outs (per plane, CUDA uint8 [n *
    row_bytes] in the order of the ids). The thread shares each reader's row cache, under a lock.
    """

    def __init__(self, readers: list[RowReader], max_ids: int) -> None:
        """readers: one per plane of the table."""
        self.ext: Any = readers[0].ext
        self.max_ids: int = max_ids
        self.stage: int = self.ext.add_stage([r.table for r in readers], max_ids, THREADS, ROWS_PER_THREAD,
                                             ASYNC_POLL_US)

    def post(self, ids: torch.Tensor) -> None:
        """Hand the step's ids (CUDA int64, at most max_ids) to the thread, in stream order."""
        self.ext.stage_post(self.stage, ids.contiguous().view(-1))

    def wait(self, outs: list[torch.Tensor]) -> None:
        """Wait for the rows of the last post and copy them into outs (CUDA uint8, one per plane), in stream order."""
        self.ext.stage_wait(self.stage, outs)
