#!/usr/bin/env python3
"""Recompress the language model of an OpenVINO IR from optimum-intel to symmetric INT4 for OVMS.

The OpenVINO INT4 models on Hugging Face (e.g. OpenVINO/Qwen3.5-9B-int4-ov) have asymmetric INT4 weights. With the
symmetric INT4 weights of the same group size (128), Qwen3.5-9B processed long prompts 10-35 % faster on the iGPU of
the ThinkPad L14 Gen 5 (Meteor Lake) and generated as fast, but answered slightly worse and less reliably with OVMS
2026.5, so it is not used yet (see openvino-l14/README.md).
This script takes the FP16 language model of the FP16 version of the model (e.g. OpenVINO/Qwen3.5-9B-fp16-ov),
compresses its weights with NNCF to symmetric INT4 (data-free; the embeddings and the LM head to INT8 as by default),
and combines it with the other files of the INT4 version (tokenizers, embeddings, vision encoder, configuration).

The model files are downloaded to the Hugging Face cache. The conversion is skipped if the output directory already
contains a conversion of the same revisions with the same settings and library versions.
Usage: python -m agx_ai.openvino.convert_int4_sym OUTPUT_DIR --int4-repo REPO --int4-revision COMMIT
    --fp16-repo REPO --fp16-revision COMMIT [--group-size 128]
"""

import argparse
import importlib.metadata
from pathlib import Path
import shutil

from huggingface_hub import snapshot_download
import nncf
import openvino as ov

from agx_ai.openvino.export import convert_once

LANGUAGE_MODEL = "openvino_language_model"


def convert(output: Path, repos: dict[str, str], int4_repo: str, fp16_repo: str, group_size: int) -> None:
    """Write the model with the INT4_SYM language model to the output directory."""
    # Everything except the language model of the INT4 model. Only the language model of the FP16 model.
    int4 = Path(snapshot_download(int4_repo, revision=repos[int4_repo], ignore_patterns=[f"{LANGUAGE_MODEL}.*"]))
    fp16 = Path(snapshot_download(fp16_repo, revision=repos[fp16_repo], allow_patterns=[f"{LANGUAGE_MODEL}.*"]))
    for path in int4.iterdir():
        if path.is_file() and not path.name.startswith("."):
            # The files in the cache are symlinks to the blobs, so the targets are copied.
            shutil.copyfile(path, output / path.name)

    model = ov.Core().read_model(fp16 / f"{LANGUAGE_MODEL}.xml")
    model = nncf.compress_weights(model, mode=nncf.CompressWeightsMode.INT4_SYM, group_size=group_size, ratio=1.0)
    ov.save_model(model, output / f"{LANGUAGE_MODEL}.xml", compress_to_fp16=False)


def main() -> None:
    """Convert the model unless an up-to-date conversion exists."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="Directory of the converted model")
    parser.add_argument("--int4-repo", required=True, help="The INT4 model, e.g. OpenVINO/Qwen3.5-9B-int4-ov")
    parser.add_argument("--int4-revision", required=True, help="Commit of the INT4 model")
    parser.add_argument("--fp16-repo", required=True, help="The FP16 model, e.g. OpenVINO/Qwen3.5-9B-fp16-ov")
    parser.add_argument("--fp16-revision", required=True, help="Commit of the FP16 model")
    parser.add_argument("--group-size", type=int, default=128, help="Group size of the INT4 weights (-1: per channel)")
    args = parser.parse_args()

    repos = {args.int4_repo: args.int4_revision, args.fp16_repo: args.fp16_revision}
    info = {
        "repos": repos,
        "weights": {"mode": "int4_sym", "group_size": args.group_size, "ratio": 1.0},
        "versions": {name: importlib.metadata.version(name) for name in ("nncf", "openvino")},
    }
    convert_once(args.output, info,
                 lambda tmp: convert(tmp, repos, args.int4_repo, args.fp16_repo, args.group_size))


if __name__ == "__main__":
    main()
