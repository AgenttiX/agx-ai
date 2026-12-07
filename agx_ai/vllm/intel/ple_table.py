"""agx-ai: rows of Qwen4's PLE n-gram table read from its safetensors file (no vLLM imports; see qwen4_ple.py).

Direct I/O (``O_DIRECT``, one or two 512-byte sectors per row) from a pool of threads into a direct-mapped cache of
rows in the process, or a memory map with ``MADV_RANDOM`` where the file system has no direct I/O.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import mmap
import os
from pathlib import Path
import re
import struct
from typing import Any

import numpy as np

logger: logging.Logger = logging.getLogger(__name__)

# The storage type of the rows by the safetensors dtype (the values are viewed as the real dtype by the caller).
_DTYPES: dict[str, type[np.unsignedinteger[Any]]] = {"BF16": np.uint16, "F16": np.uint16, "F32": np.uint32}
_SECTOR = 512


class TableFile:
    """The PLE table of one layer in a safetensors file: rows read through a memory map or with direct I/O."""

    def __init__(self, path: Path, layer_index: int, embedding_dim: int, *, mode: str = "direct",
                 cache_mib: int = 256, threads: int = 8, serial_rows: int = 4) -> None:
        """Read the header of path; mode "direct" (falls back to "mmap" without O_DIRECT) or "mmap"."""
        with path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header: dict[str, Any] = json.loads(f.read(n))
        header.pop("__metadata__", None)
        pattern = re.compile(rf"\.layers\.{layer_index}\..*ngram_embedding\.shard_(\d+)\.weight$")
        shards: dict[int, dict[str, Any]] = {}
        for name, info in header.items():
            m = pattern.search(name)
            if m:
                shards[int(m.group(1))] = info
        if not shards:
            raise ValueError(f"{path} has no PLE table of layer {layer_index}")
        dtypes = {info["dtype"] for info in shards.values()}
        if len(dtypes) != 1 or (dtype := dtypes.pop()) not in _DTYPES:
            raise ValueError(f"unsupported PLE table dtypes {dtypes} in {path}")
        self.np_dtype: type[np.unsignedinteger[Any]] = _DTYPES[dtype]
        # The safetensors dtype of the rows: "BF16", "F16" or "F32".
        self.dtype: str = dtype
        self.embedding_dim: int = embedding_dim
        self.row_bytes: int = embedding_dim * np.dtype(self.np_dtype).itemsize
        # Every tensor of the file is a whole number of rows, so that the data section is one array of rows.
        self.data_start: int = 8 + n
        total = max(info["data_offsets"][1] for info in header.values())
        if total % self.row_bytes or any(info["data_offsets"][0] % self.row_bytes for info in header.values()):
            raise ValueError(f"the tensors of {path} are not whole rows of {embedding_dim} values")
        self.num_rows: int = total // self.row_bytes
        # The first row of each checkpoint shard i (``...layers.{layer_index}...ngram_embedding.shard_{i}.weight``).
        self.first: np.ndarray = np.zeros(max(shards) + 1, dtype=np.int64)
        for i, info in shards.items():
            if info["shape"][1:] != [embedding_dim]:
                raise ValueError(f"PLE shard {i} of {path} has the shape {info['shape']}")
            self.first[i] = info["data_offsets"][0] // self.row_bytes
        self.path: Path = path
        self.mode: str = mode
        self.threads: int = max(1, threads)
        self.serial_rows: int = serial_rows
        self.fd: int = -1
        self.rows: np.ndarray | None = None
        self.map: mmap.mmap | None = None
        self.pool: ThreadPoolExecutor | None = None
        if self.mode == "direct":
            try:
                self.fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            except OSError as e:
                logger.warning("No direct I/O for %s (%s): reading the PLE table through a memory map", path, e)
                self.mode = "mmap"
        if self.mode == "direct":
            self.pool = ThreadPoolExecutor(self.threads, thread_name_prefix="ple-read")
            slots = max(1, (cache_mib << 20) // (self.row_bytes + 8))
            self.tags: np.ndarray = np.full(slots, -1, dtype=np.int64)
            self.cache: np.ndarray = np.zeros((slots, embedding_dim), dtype=self.np_dtype)
        else:
            with path.open("rb") as f:
                self.map = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
            # No read-around: a fault reads its 4 KiB page instead of 128 KiB of rows that are not used.
            self.map.madvise(mmap.MADV_RANDOM)
            self.rows = np.frombuffer(self.map, dtype=self.np_dtype, count=self.num_rows * embedding_dim,
                                      offset=self.data_start).reshape(self.num_rows, embedding_dim)
        self.misses: int = 0

    def read(self, rows: np.ndarray) -> np.ndarray:
        """The rows [N] (row numbers of the file): [N, embedding_dim]."""
        if self.rows is not None:
            return np.ascontiguousarray(self.rows[rows])
        slot = rows % len(self.tags)
        hit = self.tags[slot] == rows
        out = np.empty((len(rows), self.embedding_dim), dtype=self.np_dtype)
        out[hit] = self.cache[slot[hit]]
        if hit.all():
            self.misses = 0
            return out
        miss = np.flatnonzero(~hit)
        want, inverse = np.unique(rows[miss], return_inverse=True)
        got = self._read_direct(want)
        out[miss] = got[inverse]
        self.tags[slot[miss]] = rows[miss]
        self.cache[slot[miss]] = got[inverse]
        self.misses = len(want)
        return out

    def _read_direct(self, rows: np.ndarray) -> np.ndarray:
        """Read rows with O_DIRECT, from the threads if there are more than serial_rows."""
        out = np.empty((len(rows), self.embedding_dim), dtype=self.np_dtype)
        offsets = (self.data_start + rows * self.row_bytes).tolist()
        n = len(offsets)
        if n <= self.serial_rows or self.pool is None:
            self._read_span(offsets, out, 0, n)
        else:
            k = -(-n // self.threads)
            list(self.pool.map(lambda lo: self._read_span(offsets, out, lo, min(lo + k, n)), range(0, n, k)))
        return out

    def _read_span(self, offsets: list[int], out: np.ndarray, lo: int, hi: int) -> None:
        """Read rows lo..hi into out, through a page-aligned buffer (O_DIRECT needs aligned memory)."""
        span = (self.row_bytes + 2 * _SECTOR - 1) // _SECTOR * _SECTOR
        buf = mmap.mmap(-1, span)
        view = memoryview(buf)
        flat = out.view(np.uint8).reshape(len(out), self.row_bytes)
        try:
            for i in range(lo, hi):
                pos = offsets[i]
                base = pos - pos % _SECTOR
                length = (pos + self.row_bytes - base + _SECTOR - 1) // _SECTOR * _SECTOR
                # At the end of the file, the read is shorter than the sectors.
                if os.preadv(self.fd, [view[:length]], base) < pos - base + self.row_bytes:
                    raise OSError(f"short read of the PLE table {self.path} at {base}")
                flat[i] = np.frombuffer(buf, dtype=np.uint8, count=self.row_bytes, offset=pos - base)
        finally:
            view.release()
            buf.close()
