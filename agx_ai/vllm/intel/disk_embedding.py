"""agx-ai: Qwen4's token embedding read by rows from its checkpoint file instead of being held in memory.

The embedding of Qwen4-35B-A3B is 248320 rows of 2048 BF16 values (0.95 GiB), of which a step needs one row per
token. With ``{"embedding_on_ssd": true}`` in vLLM's additional-config, vLLM does not load it; the rows of each call
are copied from a memory map of the checkpoint's file (``MADV_RANDOM``: a missing row reads its one or two 4 KiB
pages) by a host task on PyTorch's queue (``gather_rows`` in ocl.cpp), so that Python does not wait for the token ids:
the task runs when the kernels before it have written them, and the kernels after it wait for the rows. The rows in
use stay in the page cache, which the kernel can reclaim (and which counts as available memory), instead of 0.95 GiB
of the GPU's memory. The MTP drafter shares the target's embedding module (vLLM's ``maybe_share_target_embed``).
"""

from __future__ import annotations

import json
import mmap
import os
from pathlib import Path
import re
import struct
from typing import Any

import numpy as np
import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger

from . import ocl

logger: Any = init_logger(__name__)

_DTYPES: dict[str, torch.dtype] = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
# The language model's token embedding (not the vision tower's or the drafter's, which has none of its own).
_NAME = re.compile(r"(^|\.)(language_model\.)?embed_tokens\.weight$")


class _State:
    """Whether the embedding of the model being created is read from the SSD (vLLM's additional-config)."""

    on: bool | None = None
    model: str = ""


def enabled() -> bool:
    """Whether the token embedding is read from the checkpoint file (``embedding_on_ssd`` in additional-config)."""
    config = get_current_vllm_config_or_none()
    if config is not None and _State.on is None:
        extra = config.additional_config
        _State.on = bool(extra.get("embedding_on_ssd", False) if isinstance(extra, dict)
                         else getattr(extra, "embedding_on_ssd", False))
        _State.model = config.model_config.model
    return bool(_State.on)


def skip_weight(name: str) -> bool:
    """Whether vLLM's loader skips a tensor of the checkpoint, as this module reads it."""
    return bool(_State.on) and _NAME.search(name) is not None and "mtp" not in name and "visual" not in name


def _locate(model: Path) -> tuple[Path, int, str, list[int]]:
    """The file, the absolute offset, the dtype and the shape of the token embedding in the checkpoint."""
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    names = [k for k in index if skip_weight(k)]
    if len(names) != 1:
        raise ValueError(f"{model}: {len(names)} token embeddings in the index: {names}")
    path = model / index[names[0]]
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        info = json.loads(f.read(n))[names[0]]
    begin, _ = info["data_offsets"]
    return path, 8 + n + begin, info["dtype"], info["shape"]


class DiskTokenEmbedding(torch.nn.Module):
    """VocabParallelEmbedding (one GPU) whose rows are read from the checkpoint file on each call."""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        path, offset, dtype, shape = _locate(Path(_State.model))
        if shape[1] != embedding_dim or shape[0] < num_embeddings:
            raise ValueError(f"{path}: an embedding of shape {shape}, not ({num_embeddings}, {embedding_dim})")
        self.num_embeddings: int = shape[0]
        self.embedding_dim: int = embedding_dim
        self.dtype: torch.dtype = _DTYPES[dtype]
        self.row_bytes: int = embedding_dim * self.dtype.itemsize
        if self.row_bytes % 16:
            raise ValueError(f"rows of {self.row_bytes} bytes (rows.cl copies 16-byte words)")
        # A plain empty tensor for code that reads the attributes of the weight (its dtype); no storage.
        self.weight: torch.Tensor = torch.empty((0, embedding_dim), dtype=self.dtype)
        with path.open("rb") as f:
            self._map = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
        self._map.madvise(mmap.MADV_RANDOM)
        rows = np.frombuffer(self._map, dtype=np.uint8, count=self.num_embeddings * self.row_bytes, offset=offset)
        self._rows = rows  # keeps the address valid
        self._base: int = rows.ctypes.data
        self._ids: torch.Tensor | None = None
        self._out: torch.Tensor | None = None
        logger.info("Token embedding read from %s by rows (%d x %d %s, %.2f GiB not in memory)", path,
                    self.num_embeddings, embedding_dim, dtype, self.num_embeddings * self.row_bytes / 2**30)

    def _shared(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The shared buffers of the ids and the rows, for at least n tokens."""
        if self._ids is None or self._ids.numel() < n:
            ocl.wait()  # the old ones may still be in use
            size = max(n, 256)
            self._ids = ocl.ext().shared_memory(4 * size).view(torch.int32)
            self._out = ocl.ext().shared_memory(size * self.row_bytes)
        assert self._out is not None
        return self._ids, self._out

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """The rows of input_ids: [*input_ids.shape, embedding_dim] on input_ids' device."""
        n = input_ids.numel()
        out = torch.empty((n, self.embedding_dim), dtype=self.dtype, device=input_ids.device)
        if n:
            ids, rows = self._shared(n)
            flat = input_ids.reshape(-1)
            if flat.dtype != torch.int32:
                flat = flat.to(torch.int32)
            ocl.launch(ocl.kernel("rows.cl", "copy_ids"), [n], [1], [flat, ids])
            error = ocl.ext().gather_rows(self._base, self.num_embeddings, self.row_bytes, ids, n, rows)
            if error:
                raise RuntimeError(f"token ids out of range (0..{self.num_embeddings - 1}) in an earlier call")
            words = n * self.row_bytes // 16
            ocl.launch(ocl.kernel("rows.cl", "copy_words"), [(words + 255) // 256 * 256], [256], [rows, out, words])
        return out.view(*input_ids.shape, self.embedding_dim)

    def extra_repr(self) -> str:
        """For print(model)."""
        return f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, on the SSD"


def checkpoint_rows(model: str, ids: np.ndarray) -> np.ndarray:
    """The rows of ids read with plain file reads (for tests): [len(ids), row bytes] as uint8."""
    _State.model = model
    _State.on = True
    path, offset, dtype, shape = _locate(Path(model))
    row_bytes = shape[1] * _DTYPES[dtype].itemsize
    out = np.empty((len(ids), row_bytes), dtype=np.uint8)
    fd = os.open(path, os.O_RDONLY)
    try:
        for i, r in enumerate(ids):
            out[i] = np.frombuffer(os.pread(fd, row_bytes, offset + int(r) * row_bytes), dtype=np.uint8)
    finally:
        os.close(fd)
    return out
