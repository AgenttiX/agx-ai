#!/usr/bin/env python3
"""Convert the QAT version of Gemma 4 E4B to an OpenVINO IR for OpenVINO Model Server (OVMS).

There is no OpenVINO version of the QAT model (google/gemma-4-E4B-it-qat-q4_0-unquantized), and exporting it with
optimum-intel would need more RAM than a 32 GB laptop has. QAT does not change the architecture, only the weights,
so this script takes the FP16 IR of the original model (OpenVINO/gemma-4-E4B-it-fp16-ov), replaces every weight
constant with the QAT weight, and compresses the language model to symmetric INT4 (as the Q4_0 that the QAT targets)
with a group size of 64, and the embeddings and the vision encoder to INT8 as in the official INT4 model. On the iGPU
of the ThinkPad L14 Gen 5, the group size of Q4_0 (32) answered no better (74-79/80 arithmetic questions vs 79/80)
and generated 8 % slower, and asymmetric INT4 20 % slower (see openvino-l14-e4b/README.md).

The linear layers and the embeddings of the IR are named after their PyTorch weights, and the other weights (the
norms and the layer scalars) are found by the names of the operations that use them (see weight_names.py). As these
names depend on the export, each replaced constant is checked against the original checkpoint (google/gemma-4-E4B-it),
from which the FP16 IR was exported, and the conversion fails if a tensor that the QAT changed is not replaced (the QAT
did not change the vision encoder except its projection to the language model, whose activation clipping values are
attributes in the IR). By default, only parts of the original checkpoint are read with HTTP range requests: the small
tensors (norms, scalars) completely, and 8 rows of each large one (240 MB in ~3500 requests, ~30 s, instead of 16 GB).
With --verify, the whole checkpoint is downloaded and every value is checked.

The model files are downloaded to the Hugging Face cache. The conversion is skipped if the output directory already
contains a conversion of the same revisions with the same settings and library versions.
Usage: python -m agx_ai.openvino.convert_gemma4_qat OUTPUT_DIR --fp16-revision COMMIT --qat-revision COMMIT
    --base-revision COMMIT [--mode int4_sym|int4_asym] [--group-size 64] [--verify]
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import importlib.metadata
import json
import multiprocessing
from pathlib import Path
import random
import shutil
import struct
import time
from typing import Any, Protocol
import urllib.request

from huggingface_hub import get_hf_file_metadata, hf_hub_url, snapshot_download
import nncf
import numpy as np
import openvino as ov
from openvino import opset13 as ops
from safetensors import safe_open
import torch

from agx_ai.openvino.export import convert_once
from agx_ai.openvino.weight_names import checkpoint_key, consumer_key

FP16_REPO = "OpenVINO/gemma-4-E4B-it-fp16-ov"
QAT_REPO = "google/gemma-4-E4B-it-qat-q4_0-unquantized"
BASE_REPO = "google/gemma-4-E4B-it"
CHECKPOINT = "model.safetensors"
LANGUAGE_MODEL = "openvino_language_model"
# The other models of the IR, compressed to INT8 as in OpenVINO/gemma-4-E4B-it-int4-ov.
INT8_MODELS = ("openvino_text_embeddings_model", "openvino_text_embeddings_per_layer_model",
               "openvino_vision_embeddings_model")
# The embedding tables (in the LM head too, as it is tied to them), which are compressed to INT8 per row by this script.
EMBEDDINGS = ("model.language_model.embed_tokens.weight", "model.language_model.embed_tokens_per_layer.weight")
# The checkpoint tensors of the models of the IR. The audio tower is not in the IR.
CONVERTED_PREFIXES = ("model.language_model.", "model.vision_tower.", "model.embed_vision.")
FLOAT_TYPES = (ov.Type.f16, ov.Type.f32)
# The number of elements of the chunks of large tensors that are compared.
CHUNK = 1 << 26
# Without --verify, the tensors of the original checkpoint up to this size are read completely, and of the larger ones
# the first, middle and last row and this many other rows (chosen by a random generator seeded with the tensor name).
SMALL_TENSOR = 1 << 20
SAMPLED_ROWS = 5
# The number of attempts of each range request.
READ_ATTEMPTS = 4
SAFETENSORS_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

# A part of a tensor: the index of its first row (0 for a scalar), and the values of whole rows.
Part = tuple[int, torch.Tensor]


class Reference(Protocol):
    """The original checkpoint, or parts of it."""

    keys: set[str]

    def parts(self, key: str) -> Iterable[Part]:
        """The parts of the tensor that are compared."""
        ...


class Checkpoint:
    """The tensors of a safetensors file as float32 NumPy arrays, read on demand (the file is memory-mapped)."""

    def __init__(self, path: Path) -> None:
        self.file: Any = safe_open(path, framework="pt")
        self.keys: set[str] = set(self.file.keys())

    def get(self, key: str, dtype: torch.dtype) -> np.ndarray:
        """The tensor as an array of the type (the large embedding tables would need 11 GB as float32)."""
        return self.file.get_tensor(key).to(dtype).numpy()

    def parts(self, key: str) -> Iterator[Part]:
        """The whole tensor in chunks of rows, for large tensors that would not fit in the RAM at once."""
        tensor = self.file.get_slice(key)
        shape = tensor.get_shape()
        if int(np.prod(shape)) <= CHUNK:
            yield 0, self.file.get_tensor(key)
            return
        rows = max(1, CHUNK // int(np.prod(shape[1:])))
        for start in range(0, shape[0], rows):
            yield start, tensor[start:start + rows]

    def rows(self, key: str, start: int, count: int) -> torch.Tensor:
        """Rows of the tensor (the whole tensor for a scalar)."""
        tensor = self.file.get_slice(key)
        return tensor[start:start + count] if tensor.get_shape() else self.file.get_tensor(key)


class SampledReference:
    """Parts of a safetensors file on Hugging Face, read with HTTP range requests (see SMALL_TENSOR)."""

    def __init__(self, repo: str, revision: str, keys: set[str]) -> None:
        # The download URL is resolved once, as HfFileSystem took ~0.5 s per request and did not run them in parallel.
        url = get_hf_file_metadata(hf_hub_url(repo, CHECKPOINT, revision=revision)).location

        def fetch(request: urllib.request.Request) -> bytes:
            # A failed name lookup among the thousands of requests once failed the conversion, so they are retried.
            for attempt in range(READ_ATTEMPTS - 1):
                try:
                    with urllib.request.urlopen(request, timeout=60) as response:
                        return response.read()
                except OSError:
                    time.sleep(2 ** attempt)
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()

        def read(start: int, end: int) -> bytes:
            data = fetch(urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"}))
            if len(data) != end - start:
                raise ValueError(f"Expected {end - start} bytes from {repo}, got {len(data)}")
            return data

        header_size: int = struct.unpack("<Q", read(0, 8))[0]
        header = json.loads(read(8, 8 + header_size))
        header.pop("__metadata__", None)
        self.keys: set[str] = set(header)
        ranges: list[tuple[str, int, int, int, int]] = []  # (key, first row, row count, start byte, end byte)
        for key in sorted(keys & self.keys):
            entry = header[key]
            shape, (begin, end) = entry["shape"], entry["data_offsets"]
            begin, end = begin + 8 + header_size, end + 8 + header_size
            if int(np.prod(shape)) <= SMALL_TENSOR:
                ranges.append((key, 0, shape[0] if shape else 1, begin, end))
                continue
            row_bytes = (end - begin) // shape[0]
            rows = {0, shape[0] // 2, shape[0] - 1}
            rows |= set(random.Random(key).sample(range(shape[0]), min(SAMPLED_ROWS, shape[0])))
            ranges += [(key, row, 1, begin + row * row_bytes, begin + (row + 1) * row_bytes) for row in sorted(rows)]
        with ThreadPoolExecutor(max_workers=16) as executor:
            data = list(executor.map(lambda r: read(r[3], r[4]), ranges))
        # The parts are kept as bytes, as this object is passed to the processes of convert_model, and PyTorch would
        # share each tensor through a file descriptor ("Too many open files" in the container).
        self._dtypes: dict[str, str] = {key: header[key]["dtype"] for key in keys & self.keys}
        self._shapes: dict[str, list[int]] = {key: header[key]["shape"] for key in keys & self.keys}
        self._parts: dict[str, list[tuple[int, int, bytes]]] = {}
        for (key, row, count, _, _), raw in zip(ranges, data, strict=True):
            self._parts.setdefault(key, []).append((row, count, raw))
        print(f"Read {sum(len(raw) for raw in data) / 1e6:.0f} MB of {repo} in {len(ranges)} requests", flush=True)

    def parts(self, key: str) -> list[Part]:
        """The parts that were read."""
        shape = self._shapes[key]
        dtype = SAFETENSORS_DTYPES[self._dtypes[key]]
        return [(row, torch.frombuffer(bytearray(raw), dtype=dtype).reshape([count, *shape[1:]] if shape else []))
                for row, count, raw in self._parts[key]]


class LocalReference:
    """The whole checkpoint, downloaded (--verify)."""

    def __init__(self, revision: str) -> None:
        self.checkpoint: Checkpoint = Checkpoint(
            Path(snapshot_download(BASE_REPO, revision=revision, allow_patterns=[CHECKPOINT])) / CHECKPOINT)
        self.keys: set[str] = self.checkpoint.keys

    def parts(self, key: str) -> Iterator[Part]:
        """The whole tensor in chunks."""
        return self.checkpoint.parts(key)


def matches(values: np.ndarray, shape: list[int], parts: Iterable[Part], dtype: torch.dtype) -> bool:
    """Whether the flat values of a constant are equal to the parts of a tensor of the shape (in the type)."""
    row_size = int(np.prod(shape[1:])) if shape else 1
    checked = 0
    for row, part in parts:
        expected = part.to(dtype).numpy().ravel()
        start = row * row_size
        if not np.array_equal(values[start:start + expected.size], expected):
            return False
        checked += expected.size
    return checked > 0


def consumer_names(node: Any) -> list[str]:
    """The names of the operations that use the output of a constant, past a Convert (from FP16)."""
    targets = [target.get_node() for target in node.output(0).get_target_inputs()]
    if len(targets) == 1 and targets[0].get_type_name() == "Convert":
        targets = [target.get_node() for target in targets[0].output(0).get_target_inputs()]
    return [target.get_friendly_name() for target in targets]


def weight_key(node: Any) -> str | None:
    """The checkpoint tensor of a weight constant, or None for a constant that is not a weight."""
    if key := checkpoint_key(node.get_friendly_name()):
        return key
    keys = {consumer_key(name) for name in consumer_names(node)} - {None}
    if len(keys) > 1:
        raise ValueError(f"{node.get_friendly_name()} is used by several weights: {keys}")
    return keys.pop() if keys else None


def swap_weights(model: Any, qat: Checkpoint, reference: Reference, used: set[str]) -> None:
    """Replace the weight constants of the model with the QAT weights, in place."""
    for node in model.get_ordered_ops():
        if node.get_type_name() != "Constant" or node.get_output_element_type(0) not in FLOAT_TYPES:
            continue
        key = weight_key(node)
        if key is None:
            continue
        name = node.get_friendly_name()
        if key not in qat.keys or key not in reference.keys:
            raise KeyError(f"{name}: {key} is not in both checkpoints")
        shape = list(node.get_output_shape(0))
        element_type = node.get_output_element_type(0)
        dtype = torch.float16 if element_type == ov.Type.f16 else torch.float32
        qat_shape = list(qat.file.get_slice(key).get_shape())
        values = node.get_data().reshape(-1)
        if values.size != int(np.prod(qat_shape)) or not matches(values, qat_shape, reference.parts(key), dtype):
            raise ValueError(f"{name} does not have the values of {key} in {BASE_REPO}")
        if key in EMBEDDINGS and element_type == ov.Type.f16:
            new_node = int8_rows(qat, key, shape, name)
        else:
            new_node = ops.constant(qat.get(key, dtype).reshape(shape), element_type, name=name)
        node.output(0).replace(new_node.output(0))
        used.add(key)


def int8_rows(qat: Checkpoint, key: str, shape: list[int], name: str) -> Any:
    """The QAT tensor compressed to asymmetric INT8 per row, as NNCF does, as an FP16 decompression subgraph.

    The tensor is compressed in chunks of rows, as NNCF would need over 11 GB of RAM for the per-layer embeddings.
    """
    rows = shape[0]
    values = np.empty((rows, int(np.prod(shape[1:]))), dtype=np.uint8)
    scales = np.empty((rows, 1), dtype=np.float16)
    zero_points = np.empty((rows, 1), dtype=np.uint8)
    for start, chunk in qat.parts(key):
        weights = chunk.to(torch.float32).reshape(chunk.shape[0], -1)
        low, high = weights.amin(dim=1, keepdim=True), weights.amax(dim=1, keepdim=True)
        scale = ((high - low) / 255).clamp(min=torch.finfo(torch.float16).tiny).to(torch.float16).to(torch.float32)
        zero_point = torch.round(-low / scale).clamp(0, 255)
        end = start + chunk.shape[0]
        values[start:end] = torch.round(weights / scale + zero_point).clamp(0, 255).to(torch.uint8).numpy()
        scales[start:end] = scale.to(torch.float16).numpy()
        zero_points[start:end] = zero_point.to(torch.uint8).numpy()
    weight = ops.convert(ops.constant(values.reshape([rows, *shape[1:]]), name=name), ov.Type.f16)
    broadcast = [rows] + [1] * (len(shape) - 1)
    zero_point = ops.convert(ops.constant(zero_points.reshape(broadcast), name=f"{name}/zero_point"), ov.Type.f16)
    scale = ops.constant(scales.reshape(broadcast), name=f"{name}/scale")
    return ops.multiply(ops.subtract(weight, zero_point), scale)


def changed_keys(qat: Checkpoint, reference: Reference, keys: set[str]) -> set[str]:
    """The tensors that the QAT changed (in the compared parts)."""
    changed = set()
    for key in keys:
        for row, part in reference.parts(key):
            if not torch.equal(qat.rows(key, row, part.shape[0] if part.dim() else 1), part):
                changed.add(key)
                break
    return changed


def convert_model(name: str, fp16: Path, output: Path, revisions: dict[str, str], mode: nncf.CompressWeightsMode,
                  group_size: int, sampled: SampledReference | None) -> set[str]:
    """Convert one model of the IR to the output directory. Returns the checkpoint tensors that were used.

    The parts of the original checkpoint are given, or with --verify (None) the whole checkpoint is read.
    """
    print(f"Converting {name}", flush=True)
    qat = Checkpoint(Path(snapshot_download(QAT_REPO, revision=revisions[QAT_REPO], allow_patterns=[CHECKPOINT]))
                     / CHECKPOINT)
    reference: Reference = sampled if sampled is not None else LocalReference(revisions[BASE_REPO])
    model = ov.Core().read_model(fp16 / f"{name}.xml")
    used: set[str] = set()
    swap_weights(model, qat, reference, used)
    if name == LANGUAGE_MODEL:
        # The LM head (the embeddings) is already compressed to INT8.
        model = nncf.compress_weights(model, mode=mode, group_size=group_size, ratio=1.0)
    else:
        model = nncf.compress_weights(model, mode=nncf.CompressWeightsMode.INT8_ASYM)
    ov.save_model(model, output / f"{name}.xml", compress_to_fp16=False)
    return used


def convert(output: Path, revisions: dict[str, str], mode: nncf.CompressWeightsMode, group_size: int,
            verify: bool) -> None:
    """Write the converted model to the output directory."""
    fp16 = Path(snapshot_download(FP16_REPO, revision=revisions[FP16_REPO]))
    qat = Checkpoint(Path(snapshot_download(QAT_REPO, revision=revisions[QAT_REPO], allow_patterns=[CHECKPOINT]))
                     / CHECKPOINT)
    converted = {key for key in qat.keys if key.startswith(CONVERTED_PREFIXES)}
    sampled = None if verify else SampledReference(BASE_REPO, revisions[BASE_REPO], converted)
    reference: Reference = sampled if sampled is not None else LocalReference(revisions[BASE_REPO])
    if missing := sorted(converted - reference.keys):
        raise KeyError(f"{len(missing)} QAT tensors are not in {BASE_REPO}: {missing[:20]}")
    changed = changed_keys(qat, reference, converted)

    for path in fp16.iterdir():
        if path.is_file() and not path.name.startswith(".") and not path.name.startswith(
                (LANGUAGE_MODEL, *INT8_MODELS)):
            shutil.copyfile(path, output / path.name)

    used: set[str] = set()
    # Each model is converted in a new process, so that its memory is freed before the next one.
    for name in (*INT8_MODELS, LANGUAGE_MODEL):
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as executor:
            used |= executor.submit(convert_model, name, fp16, output, revisions, mode, group_size, sampled).result()

    print(f"Replaced {len(used)} weights, {len(changed)} of them changed by the QAT", flush=True)
    if missing := sorted(changed - used):
        raise ValueError(f"{len(missing)} tensors changed by the QAT are not in the IR: {missing[:20]}")


def main() -> None:
    """Convert the model unless an up-to-date conversion exists."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="Directory of the converted model")
    parser.add_argument("--fp16-revision", required=True, help=f"Commit of {FP16_REPO}")
    parser.add_argument("--qat-revision", required=True, help=f"Commit of {QAT_REPO}")
    parser.add_argument("--base-revision", required=True, help=f"Commit of {BASE_REPO}")
    parser.add_argument("--mode", choices=("int4_sym", "int4_asym"), default="int4_sym",
                        help="Compression of the language model (Q4_0 of the QAT is symmetric)")
    parser.add_argument("--group-size", type=int, default=64, help="Group size of the INT4 weights")
    parser.add_argument("--verify", action="store_true",
                        help=f"Download the whole {BASE_REPO} (16 GB) and check every value of the replaced weights")
    args = parser.parse_args()
    revisions = {FP16_REPO: args.fp16_revision, QAT_REPO: args.qat_revision, BASE_REPO: args.base_revision}
    info = {
        "repos": revisions,
        "weights": {"mode": args.mode, "group_size": args.group_size, "ratio": 1.0, "others": "int8_asym"},
        "versions": {name: importlib.metadata.version(name) for name in ("nncf", "openvino")},
    }
    mode = nncf.CompressWeightsMode(args.mode)
    # The checks do not change the result, so --verify is not in the information of the conversion.
    convert_once(args.output, info, lambda tmp: convert(tmp, revisions, mode, args.group_size, args.verify))


if __name__ == "__main__":
    main()
