# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: ARG002  (vLLM's interface of the PLE embeddings)
"""agx-ai: Qwen4-35B-A3B's PLE n-gram table read from the checkpoint file, for a GPU that shares 32 GB of RAM.

The table of the PLE layer (~160M rows of 128 values, 41 GB in BF16) does not fit in the RAM of the ThinkPad L14
next to the model; vLLM keeps it on the GPU or in pinned RAM. Each token reads only 16 rows of it (one per n-gram
head), so this backend keeps it in its safetensors file and reads the rows of each step through a memory map: the
page cache holds the rows in use, and the kernel can evict them. The ids go to the host (a small synchronization per
step), the rows are gathered there and copied to the GPU.

The checkpoint is a view without the table's file in its index (vLLM would otherwise read all 41 GB at every start),
and with that file linked as ``ple-table.safetensors`` (see quantize_qwen4_mtp_experts.py, ``--ple-file``). Selected
by ple_layer.py of the XPU (ROCm) implementation (vllm-intel.patch). Without the file (``--load-format dummy``), the
rows are zeros.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import struct
from typing import Any, ClassVar

import numpy as np
import torch
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEEmbedding

from . import ocl

logger: logging.Logger = init_logger(__name__)

PLE_FILE = "ple-table.safetensors"
_DTYPES = {"BF16": (np.uint16, torch.bfloat16), "F16": (np.uint16, torch.float16), "F32": (np.uint32, torch.float32)}


def table_rows(path: Path, layer_index: int, embedding_dim: int) -> tuple[np.memmap, np.ndarray, torch.dtype]:
    """The table of layer layer_index in a safetensors file as rows of one memory map.

    :return: the rows of all tensors of the file [rows, embedding_dim] (in the order of the file), the first row of
        each checkpoint shard i (``...layers.{layer_index}...ngram_embedding.shard_{i}.weight``), and the dtype
    """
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
    np_dtype, torch_dtype = _DTYPES[dtype]
    row_bytes = embedding_dim * np.dtype(np_dtype).itemsize
    # Every tensor of the file is a whole number of rows, so that the data section is one array of rows.
    data_start = 8 + n
    total = max(info["data_offsets"][1] for info in header.values())
    if total % row_bytes or any(info["data_offsets"][0] % row_bytes for info in header.values()):
        raise ValueError(f"the tensors of {path} are not whole rows of {embedding_dim} values")
    rows = np.memmap(path, dtype=np_dtype, mode="r", offset=data_start, shape=(total // row_bytes, embedding_dim))
    first = np.zeros(max(shards) + 1, dtype=np.int64)
    for i, info in shards.items():
        if info["shape"][1:] != [embedding_dim]:
            raise ValueError(f"PLE shard {i} of {path} has the shape {info['shape']}")
        first[i] = info["data_offsets"][0] // row_bytes
    return rows, first, torch_dtype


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
        self.rows: np.memmap | None = None
        self.first: np.ndarray = np.zeros(0, dtype=np.int64)
        self.table_dtype: torch.dtype = self.params_dtype
        if path.exists():
            self.rows, self.first, self.table_dtype = table_rows(path, layer_index, self.embedding_dim)
            if len(self.first) != split_parts:
                raise ValueError(f"{path}: {len(self.first)} PLE shards instead of {split_parts}")
            logger.info("PLE table of layer %d read from %s (%d rows)", layer_index, path, len(self.rows))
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
        if self.rows is None:
            return torch.zeros(shape, dtype=self.params_dtype, device=input_.device)
        # Wait for the kernel of input_ first: with Level Zero's batched command lists, the copy alone read them
        # before they were written (out-of-range ids under the torch profiler).
        ocl.wait()
        ids = input_.cpu().numpy().reshape(-1)
        if ids.size and (ids.min() < 0 or ids.max() >= len(self.first) * self.shard_size):
            raise ValueError(f"PLE n-gram ids out of range: {ids.min()}..{ids.max()}")
        rows = self.first[ids // self.shard_size] + ids % self.shard_size
        host = torch.from_numpy(np.ascontiguousarray(self.rows[rows])).view(self.table_dtype)
        return host.to(input_.device).to(self.params_dtype).view(shape)
