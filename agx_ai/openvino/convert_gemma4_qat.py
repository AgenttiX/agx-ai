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
norms and the layer scalars) are found by the names of the operations that use them (see weight_names.py). Each
replaced constant is checked against the original checkpoint (google/gemma-4-E4B-it), from which the FP16 IR was
exported, and the conversion fails if a tensor that the QAT changed is not replaced. The QAT did not change the vision
encoder (except its projection to the language model), whose activation clipping values are attributes in the IR.

The model files are downloaded to the Hugging Face cache. The conversion is skipped if the output directory already
contains a conversion of the same revisions with the same settings and library versions.
Usage: python -m agx_ai.openvino.convert_gemma4_qat OUTPUT_DIR --fp16-revision COMMIT --qat-revision COMMIT
    --base-revision COMMIT [--mode int4_sym|int4_asym] [--group-size 64]
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import multiprocessing
from pathlib import Path
import shutil
from typing import Any

from huggingface_hub import snapshot_download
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


class Checkpoint:
    """The tensors of a safetensors file as float32 NumPy arrays, read on demand (the file is memory-mapped)."""

    def __init__(self, path: Path) -> None:
        self.file: Any = safe_open(path, framework="pt")
        self.keys: set[str] = set(self.file.keys())

    def get(self, key: str, dtype: torch.dtype) -> np.ndarray:
        """The tensor as an array of the type (the large embedding tables would need 11 GB as float32)."""
        return self.file.get_tensor(key).to(dtype).numpy()

    def chunks(self, key: str) -> Iterator[torch.Tensor]:
        """The tensor in chunks of rows, for comparing large tensors without reading them at once."""
        tensor = self.file.get_slice(key)
        shape = tensor.get_shape()
        if int(np.prod(shape)) <= CHUNK:
            yield self.file.get_tensor(key)
            return
        rows = max(1, CHUNK // int(np.prod(shape[1:])))
        for start in range(0, shape[0], rows):
            yield tensor[start:start + rows]

    def equal(self, other: Checkpoint, key: str) -> bool:
        """Whether the tensor is the same in both checkpoints."""
        return all(torch.equal(a, b) for a, b in zip(self.chunks(key), other.chunks(key), strict=True))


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


def swap_weights(model: Any, qat: Checkpoint, base: Checkpoint, used: set[str]) -> None:
    """Replace the weight constants of the model with the QAT weights, in place."""
    for node in model.get_ordered_ops():
        if node.get_type_name() != "Constant" or node.get_output_element_type(0) not in FLOAT_TYPES:
            continue
        key = weight_key(node)
        if key is None:
            continue
        name = node.get_friendly_name()
        if key not in qat.keys or key not in base.keys:
            raise KeyError(f"{name}: {key} is not in both checkpoints")
        shape = list(node.get_output_shape(0))
        element_type = node.get_output_element_type(0)
        dtype = np.float16 if element_type == ov.Type.f16 else np.float32
        data = node.get_data().reshape(-1)
        start = 0
        for chunk in base.chunks(key):
            values = chunk.to(torch.float16 if dtype == np.float16 else torch.float32).numpy().ravel()
            if not np.array_equal(data[start:start + values.size], values):
                break
            start += values.size
        if start != data.size:
            raise ValueError(f"{name} does not have the values of {key} in {BASE_REPO}")
        if key in EMBEDDINGS and element_type == ov.Type.f16:
            new_node = int8_rows(qat, key, shape, name)
        else:
            new_node = ops.constant(
                qat.get(key, torch.float16 if dtype == np.float16 else torch.float32).reshape(shape), element_type,
                name=name)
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
    start = 0
    for chunk in qat.chunks(key):
        weights = chunk.to(torch.float32).reshape(chunk.shape[0], -1)
        low, high = weights.amin(dim=1, keepdim=True), weights.amax(dim=1, keepdim=True)
        scale = ((high - low) / 255).clamp(min=torch.finfo(torch.float16).tiny).to(torch.float16).to(torch.float32)
        zero_point = torch.round(-low / scale).clamp(0, 255)
        end = start + chunk.shape[0]
        values[start:end] = torch.round(weights / scale + zero_point).clamp(0, 255).to(torch.uint8).numpy()
        scales[start:end] = scale.to(torch.float16).numpy()
        zero_points[start:end] = zero_point.to(torch.uint8).numpy()
        start = end
    weight = ops.convert(ops.constant(values.reshape([rows, *shape[1:]]), name=name), ov.Type.f16)
    broadcast = [rows] + [1] * (len(shape) - 1)
    zero_point = ops.convert(ops.constant(zero_points.reshape(broadcast), name=f"{name}/zero_point"), ov.Type.f16)
    scale = ops.constant(scales.reshape(broadcast), name=f"{name}/scale")
    return ops.multiply(ops.subtract(weight, zero_point), scale)


def changed_keys(qat: Checkpoint, base: Checkpoint, keys: set[str]) -> set[str]:
    """The tensors that the QAT changed."""
    return {key for key in keys if not qat.equal(base, key)}


def convert_model(name: str, fp16: Path, output: Path, revisions: dict[str, str], mode: nncf.CompressWeightsMode,
                  group_size: int) -> set[str]:
    """Convert one model of the IR to the output directory. Returns the checkpoint tensors that were used."""
    print(f"Converting {name}", flush=True)
    qat = Checkpoint(Path(snapshot_download(QAT_REPO, revision=revisions[QAT_REPO], allow_patterns=[CHECKPOINT]))
                     / CHECKPOINT)
    base = Checkpoint(Path(snapshot_download(BASE_REPO, revision=revisions[BASE_REPO], allow_patterns=[CHECKPOINT]))
                      / CHECKPOINT)
    model = ov.Core().read_model(fp16 / f"{name}.xml")
    used: set[str] = set()
    swap_weights(model, qat, base, used)
    if name == LANGUAGE_MODEL:
        # The LM head (the embeddings) is already compressed to INT8.
        model = nncf.compress_weights(model, mode=mode, group_size=group_size, ratio=1.0)
    else:
        model = nncf.compress_weights(model, mode=nncf.CompressWeightsMode.INT8_ASYM)
    ov.save_model(model, output / f"{name}.xml", compress_to_fp16=False)
    return used


def convert(output: Path, revisions: dict[str, str], mode: nncf.CompressWeightsMode, group_size: int) -> None:
    """Write the converted model to the output directory."""
    fp16 = Path(snapshot_download(FP16_REPO, revision=revisions[FP16_REPO]))
    qat = Checkpoint(Path(snapshot_download(QAT_REPO, revision=revisions[QAT_REPO], allow_patterns=[CHECKPOINT]))
                     / CHECKPOINT)
    base = Checkpoint(Path(snapshot_download(BASE_REPO, revision=revisions[BASE_REPO], allow_patterns=[CHECKPOINT]))
                      / CHECKPOINT)
    changed = changed_keys(qat, base, {key for key in qat.keys if key.startswith(CONVERTED_PREFIXES)})

    for path in fp16.iterdir():
        if path.is_file() and not path.name.startswith(".") and not path.name.startswith(
                (LANGUAGE_MODEL, *INT8_MODELS)):
            shutil.copyfile(path, output / path.name)

    used: set[str] = set()
    # Each model is converted in a new process, so that its memory is freed before the next one.
    for name in (*INT8_MODELS, LANGUAGE_MODEL):
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as executor:
            used |= executor.submit(convert_model, name, fp16, output, revisions, mode, group_size).result()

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
    args = parser.parse_args()
    revisions = {FP16_REPO: args.fp16_revision, QAT_REPO: args.qat_revision, BASE_REPO: args.base_revision}
    info = {
        "repos": revisions,
        "weights": {"mode": args.mode, "group_size": args.group_size, "ratio": 1.0, "others": "int8_asym"},
        "versions": {name: importlib.metadata.version(name) for name in ("nncf", "openvino")},
    }
    mode = nncf.CompressWeightsMode(args.mode)
    convert_once(args.output, info, lambda tmp: convert(tmp, revisions, mode, args.group_size))


if __name__ == "__main__":
    main()
