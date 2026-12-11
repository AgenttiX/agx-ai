# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: ARG002  (vLLM's interface of the PLE embeddings)
"""agx-ai: Qwen4-35B-A3B's PLE n-gram table read from the checkpoint file, for a GPU that shares 32 GB of RAM.

The table of the PLE layer (~160M rows of 128 values, 41 GB in BF16) does not fit in the RAM of the ThinkPad L14
next to the model; vLLM keeps it on the GPU or in pinned RAM. Each token reads only 16 rows of it (one per n-gram
head), at hashed, random places, so this backend keeps it in its safetensors file and reads the rows of each step
on the host: the ids go to the host (a small synchronization per step), the rows are read and copied to the GPU.

The rows are read with direct I/O (``O_DIRECT``, one or two 512-byte sectors per 256-byte row) from a pool of threads
into a direct-mapped cache of rows in the process (``AGX_QWEN4_PLE_CACHE_MIB``, 256 by default: ~1M rows, a 16k-token
context needs ~0.26M). Through a memory map, as at first, each missing row cost a page fault that read 128 KiB
(read-around) into the page cache, which Docker's memory limit counts: a replay of a 25k-token prompt took 48 s for
its rows and filled 2.9 GiB of page cache; with direct I/O and 8 threads, 2.5 s and no page cache
(vllm-l14/README.md). ``AGX_QWEN4_PLE_IO=mmap`` reads through the memory map (with ``MADV_RANDOM``) instead.

The checkpoint is a view without the table's file in its index (vLLM would otherwise read all 41 GB at every start),
and with that file linked as ``ple-table.safetensors`` (see quantize/qwen4_mtp_experts.py, ``--ple-file``). Selected
by ngram_embedding.py of the XPU implementation (vllm-intel-qwen4.patch). Without the file (``--load-format dummy``),
the rows are zeros.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import resource
import time
from typing import Any, ClassVar

import numpy as np
import torch
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbedding

from . import ocl
from .ple_table import TableFile

_TORCH_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

logger: logging.Logger = init_logger(__name__)

PLE_FILE = "ple-table.safetensors"
# "direct" (O_DIRECT reads into the row cache) or "mmap" (a memory map with MADV_RANDOM).
IO_MODE: str = os.environ.get("AGX_QWEN4_PLE_IO", "direct")
CACHE_MIB: int = int(os.environ.get("AGX_QWEN4_PLE_CACHE_MIB", "256"))
THREADS: int = int(os.environ.get("AGX_QWEN4_PLE_THREADS", "8"))
# Missing rows read by the calling thread alone; more are split between the threads (a decoding step of new text:
# 16 rows in 0.4 ms instead of 0.8 ms one after the other).
SERIAL_ROWS: int = int(os.environ.get("AGX_QWEN4_PLE_SERIAL_ROWS", "4"))
# A directory for a trace of the lookups (for the measurements of the README): per call, the rows (.npy) and a line
# of the times, the major page faults and the cache misses.
TRACE_DIR: str = os.environ.get("AGX_QWEN4_PLE_TRACE", "")


class Qwen4ExpPLEDiskEmbedding(Qwen4ExpPLEEmbedding):
    """The PLE table in its checkpoint file, looked up on the host (single GPU, no ETP)."""

    supports_prefetch: ClassVar[bool] = False

    def __init__(self, *args: Any, layer_index: int, split_parts: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # No parameter: the weight is not loaded by vLLM (the view's index does not list it), and a plain empty
        # tensor keeps the attributes that ple_layer.py logs.
        dtype = self.weight.dtype
        del self._parameters["weight"]
        self.weight: torch.Tensor = torch.empty((0, self.embedding_dim), dtype=dtype)
        self.shard_size: int = (self.org_vocab_size + split_parts - 1) // split_parts
        model = Path(get_current_vllm_config().model_config.model)
        path = Path(os.environ.get("AGX_QWEN4_PLE_FILE", str(model / PLE_FILE)))
        self.table: TableFile | None = None
        if path.exists():
            self.table = TableFile(path, layer_index, self.embedding_dim, mode=IO_MODE, cache_mib=CACHE_MIB,
                                   threads=THREADS, serial_rows=SERIAL_ROWS)
            if len(self.table.first) != split_parts:
                raise ValueError(f"{path}: {len(self.table.first)} PLE shards instead of {split_parts}")
            logger.info("PLE table of layer %d read from %s (%d rows, %s)", layer_index, path, self.table.num_rows,
                        f"direct I/O, a cache of {CACHE_MIB} MiB" if self.table.mode == "direct" else "memory map")
        else:
            logger.warning("No PLE table file %s: the n-gram embeddings are zeros", path)

    def allocate_embedding_weight(self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype) -> torch.Tensor:
        """No storage (replaced by an empty tensor in __init__)."""
        return torch.empty((0, embedding_dim), dtype=dtype, device="meta")

    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        """No prefetch."""
        raise RuntimeError("the disk PLE table does not prefetch")

    def finalize_prefetch(self, total_tokens: int) -> torch.Tensor:
        """No prefetch."""
        raise RuntimeError("the disk PLE table does not prefetch")

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        """The rows of input_ [T, H] (global row ids): [T, H, embedding_dim] in params_dtype on their device."""
        shape = (*input_.shape, self.embedding_dim)
        table = self.table
        if table is None:
            return torch.zeros(shape, dtype=self.params_dtype, device=input_.device)
        t0 = time.perf_counter()
        # Wait for the kernel of input_ first: with Level Zero's batched command lists, the copy alone read them
        # before they were written (out-of-range ids under the torch profiler).
        ocl.wait()
        ocl.step_tokens(input_.shape[0])  # one call per step: the only PLE layer
        ids = input_.cpu().numpy().reshape(-1)
        if ids.size and (ids.min() < 0 or ids.max() >= len(table.first) * self.shard_size):
            raise ValueError(f"PLE n-gram ids out of range: {ids.min()}..{ids.max()}")
        rows = table.first[ids // self.shard_size] + ids % self.shard_size
        t1 = time.perf_counter()
        faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt if TRACE_DIR else 0
        gathered = table.read(rows)
        t2 = time.perf_counter()
        if TRACE_DIR:
            faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt - faults
            self._trace(rows, t1 - t0, t2 - t1, faults, table.misses)
        host = torch.from_numpy(gathered).view(_TORCH_DTYPES[table.dtype])
        return host.to(input_.device).to(self.params_dtype).view(shape)

    def _trace(self, rows: np.ndarray, wait_s: float, gather_s: float, faults: int, misses: int) -> None:
        """Append the rows of a call and its times to the trace directory."""
        trace = Path(TRACE_DIR)
        n = getattr(self, "_trace_calls", 0)
        self._trace_calls: int = n + 1
        if n == 0:
            trace.mkdir(parents=True, exist_ok=True)
        np.save(trace / f"{n:07d}.npy", rows.astype(np.int64))
        with (trace / "calls.tsv").open("a") as f:
            f.write(f"{n}\t{len(rows)}\t{wait_s * 1e3:.3f}\t{gather_s * 1e3:.3f}\t{faults}\t{misses}\n")
