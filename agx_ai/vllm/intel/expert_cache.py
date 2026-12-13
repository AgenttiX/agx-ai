"""agx-ai: int4 MoE experts read from the checkpoint's files into a cache of whole experts (no vLLM imports).

For a model whose experts do not fit in the RAM that is free: the cache has a fixed number of slots, shared by all
layers, and the experts that a step needs and that are not in it are read from the SSD with direct I/O, without a
conversion of the checkpoint (compressed-tensors int4, one tensor per expert and projection). See xpu_experts.py for
the part on the GPU, and vllm-l14/README.md for the measurements.
"""

from __future__ import annotations

import ctypes
import errno
import json
import logging
import os
from pathlib import Path
import re
import struct
from typing import Any

import numpy as np

logger: logging.Logger = logging.getLogger(__name__)

_NAME = re.compile(r"(?:^|\.)(mtp\.)?layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight_(packed|scale)$")
# The tensors of an expert, in the order of Span.offset in expert_cache.cpp.
_TENSORS = tuple((proj, kind) for kind in ("packed", "scale") for proj in ("gate", "up", "down"))
# The cache itself (vllm-intel/expert_cache.cpp), built in the image.
LIBRARY: str = os.environ.get("AGX_EXPERT_CACHE_LIB", "/usr/local/lib/libexpert_cache.so")


def is_expert_weight(name: str) -> bool:
    """Whether a tensor of the checkpoint is one that the cache reads by itself."""
    return _NAME.search(name) is not None


class ExpertFiles:
    """Where the experts of each layer are in the safetensors files of a checkpoint.

    The layers of the MTP drafter follow those of the model (mtp.layers.0 is layer num_layers).
    """

    def __init__(self, model: Path, num_layers: int) -> None:
        """Read the headers of the files that the checkpoint's index lists for the experts."""
        index: dict[str, str] = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
        files = sorted({file for name, file in index.items() if is_expert_weight(name)})
        if not files:
            raise ValueError(f"{model} has no int4 experts (compressed-tensors, one tensor per expert)")
        # Per expert, numbered over all layers: the file, the offset and the size of each tensor.
        found: dict[tuple[int, int], dict[int, tuple[int, int, int]]] = {}
        shapes: dict[tuple[str, str], tuple[str, list[int]]] = {}
        self.model: Path = model
        self.direct: bool = True
        for file in files:
            path = model / file
            with path.open("rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header: dict[str, Any] = json.loads(f.read(n))
            fd = self._open(path)
            for name, info in header.items():
                m = _NAME.search(name)
                if not m or index.get(name) != file:
                    continue
                layer = int(m.group(2)) + (num_layers if m.group(1) else 0)
                proj, kind = m.group(4), m.group(5)
                lo, hi = info["data_offsets"]
                found.setdefault((layer, int(m.group(3))), {})[_TENSORS.index((proj, kind))] = (fd, 8 + n + lo, hi - lo)
                if shapes.setdefault((proj, kind), (info["dtype"], info["shape"])) != (info["dtype"], info["shape"]):
                    raise ValueError(f"{name} is {info['dtype']} {info['shape']}, unlike the other experts")
        self.shapes: dict[tuple[str, str], list[int]] = {key: shape for key, (_, shape) in shapes.items()}
        for (proj, kind), (dtype, _) in shapes.items():
            if dtype not in (("I32",) if kind == "packed" else ("BF16", "F16")):
                raise ValueError(f"unsupported dtype {dtype} of the experts' {proj}_proj.weight_{kind}")
        scale_dtypes = {dtype for (_, kind), (dtype, _) in shapes.items() if kind == "scale"}
        if len(shapes) != len(_TENSORS) or len(scale_dtypes) != 1:
            raise ValueError(f"unexpected tensors of the experts in {model}: {sorted(shapes)}, {scale_dtypes}")
        self.bf16_scales: bool = scale_dtypes == {"BF16"}
        self.num_layers: int = 1 + max(layer for layer, _ in found)
        self.num_experts: int = 1 + max(expert for _, expert in found)
        # The table of Span in expert_cache.cpp: expert, file, start, size and the offsets of the six tensors.
        self.spans: np.ndarray = np.array(self._spans(found), dtype=np.int64)

    def _open(self, path: Path) -> int:
        if self.direct:
            try:
                return os.open(path, os.O_RDONLY | os.O_DIRECT)
            except OSError as e:
                logger.warning("No direct I/O for %s (%s): the experts also fill the page cache", path, e)
                self.direct = False
        return os.open(path, os.O_RDONLY)

    def _spans(self, found: dict[tuple[int, int], dict[int, tuple[int, int, int]]]) -> list[list[int]]:
        """The contiguous parts of the files with each expert's tensors, sorted by expert."""
        out: list[list[int]] = []
        for expert in range(self.num_layers * self.num_experts):
            tensors = found.get(divmod(expert, self.num_experts), {})
            if len(tensors) != len(_TENSORS):
                raise ValueError(f"expert {expert % self.num_experts} of layer {expert // self.num_experts} has only "
                                 f"{len(tensors)} tensors")
            first = len(out)
            for t, (fd, start, size) in sorted(tensors.items(), key=lambda item: item[1]):
                if len(out) > first and out[-1][1] == fd and out[-1][2] + out[-1][3] == start:
                    out[-1][4 + t] = out[-1][3]
                    out[-1][3] += size
                else:
                    out.append([expert, fd, start, size] + [-1] * len(_TENSORS))
                    out[-1][4 + t] = 0
        return out


class ExpertCache:
    """The cache of vllm-intel/expert_cache.cpp in the arrays of the caller.

    w13 [S, 2I, K / 8] and w2 [S, K, I / 8] int32, s13 [S, 2I, K / G] and s2 [S, K, I / G] fp16: gate and up, and down.
    """

    def __init__(self, files: ExpertFiles, w13: np.ndarray, w2: np.ndarray, s13: np.ndarray, s2: np.ndarray,
                 threads: int = 8) -> None:
        """Start with an empty cache of len(w13) experts."""
        self.files: ExpertFiles = files
        self.slots: int = len(w13)
        if self.slots < 3 * files.num_experts:
            raise ValueError(f"a cache of {self.slots} experts is smaller than three layers ({3 * files.num_experts})")
        half = w13.shape[1] // 2
        tensors = (w13[:, :half], w13[:, half:], w2, s13[:, :half], s13[:, half:], s2)
        for (proj, kind), tensor in zip(_TENSORS, tensors, strict=True):
            if list(tensor.shape[1:]) != files.shapes[proj, kind] or not tensor[0].flags.c_contiguous:
                raise ValueError(f"the cache's {proj} {kind} is {tensor.shape[1:]}, not {files.shapes[proj, kind]}")
        self._arrays: tuple[np.ndarray, ...] = tensors  # the threads write to them
        n = len(tensors)
        self.lib: ctypes.CDLL = ctypes.CDLL(LIBRARY)
        self.lib.expert_cache_new.restype = ctypes.c_void_p
        self.lib.expert_cache_slots.restype = ctypes.POINTER(ctypes.c_int32)
        # The address for expert_cache_serve(), which the launcher of the kernels calls (ocl.cpp).
        self.handle: int = self.lib.expert_cache_new(
            _pointer(files.spans), ctypes.c_int64(len(files.spans)), ctypes.c_int64(files.num_layers),
            ctypes.c_int64(files.num_experts), ctypes.c_int64(self.slots),
            (ctypes.c_void_p * n)(*(t.ctypes.data for t in tensors)),
            (ctypes.c_int64 * n)(*(t.strides[0] for t in tensors)),
            (ctypes.c_int64 * n)(*(t[0].nbytes for t in tensors)), int(files.bf16_scales), threads)

    def close(self) -> None:
        """Stop the threads."""
        if self.handle:
            self.lib.expert_cache_free(ctypes.c_void_p(self.handle))
            self.handle = 0

    def serve(self, layer: int, routing: np.ndarray, *, cold: bool = False,
              ahead: np.ndarray | None = None) -> np.ndarray:
        """The slots of a layer's experts (int32), which are then in the cache (see expert_cache.cpp)."""
        slots = np.empty_like(routing)
        error = self.lib.expert_cache_serve(
            ctypes.c_void_p(self.handle), ctypes.c_int64(layer), _pointer(routing), ctypes.c_int64(routing.size),
            _pointer(slots), int(cold), None if ahead is None else _pointer(ahead),
            ctypes.c_int64(0 if ahead is None else ahead.size))
        check(error)
        return slots

    def slot_of(self) -> np.ndarray:
        """The slot of each expert [layers, experts], -1 if it is not in the cache."""
        table = self.lib.expert_cache_slots(ctypes.c_void_p(self.handle))
        shape = (self.files.num_layers, self.files.num_experts)
        return np.ctypeslib.as_array(table, shape=shape).copy()

    def stats(self) -> tuple[int, int, int, float]:
        """Experts used, not in the cache and read ahead, and the seconds waited since the last call."""
        out = np.zeros(4, dtype=np.int64)
        self.lib.expert_cache_stats(ctypes.c_void_p(self.handle), _pointer(out))
        return int(out[0]), int(out[1]), int(out[2]), float(out[3]) / 1e6

    def timing(self) -> dict[str, float]:
        """Profiling counters since the last call.

        The host tasks, and the seconds in them, in reading the files (summed over the threads), in copying into the
        slots and in the queue of reads, and the parts of files read.
        """
        out = np.zeros(6, dtype=np.int64)
        self.lib.expert_cache_timing(ctypes.c_void_p(self.handle), _pointer(out))
        names = ("tasks", "serve_s", "read_s", "copy_s", "queue_s", "reads")
        return {k: float(v) / (1e6 if k.endswith("_s") else 1) for k, v in zip(names, out, strict=True)}


def check(error: int) -> None:
    """Raise the error of expert_cache_serve()."""
    if error == errno.ENOBUFS:
        raise RuntimeError("the cache of experts is too small")
    if error:
        raise OSError(error, f"reading the experts: {os.strerror(error)}")


def _pointer(a: np.ndarray) -> ctypes.c_void_p:
    """The address of an array (contiguous)."""
    return ctypes.c_void_p(a.ctypes.data)
