#!/usr/bin/env python3
r"""Convert a Gemma 4 checkpoint of ../repack_gemma4_qat.py from W4A16 to W4A8 for vLLM's CPU backend on Arm.

vLLM's arm64 CPU build has no kernel for int4 weights with 16-bit activations (`cpu_gemm_wna16` is compiled only
for x86, RISC-V and POWER). Its only int4 kernel on Arm is Dynamic4bitLinearKernel: PyTorch's
`_dyn_quant_matmul_4bit`, which runs KleidiAI's i8mm kernels and quantizes the activations to int8 per token on the
fly (like llama.cpp's Q4_0 kernels on the CPU). vLLM selects it for compressed-tensors' W4A8 int scheme, which stores
the int4 weights unpacked, one value per int8.

This keeps the int4 values and the fp16 scales (bit-exact from Google's QAT Q4_0 GGUF), only unpacking them, and
marks the linear layers and the lm_head as W4A8 (dynamic int8 activations per token). The embeddings stay
pack-quantized (they are only looked up, see ../../../vllm-frame/vllm-cpu.patch). The other files are symlinked. The
lm_head can come from another checkpoint (--lm-head-from), as int8 lm_heads cannot run on the CPU either.

Included as a command in the image of ../../../vllm-frame; or run it in the vLLM CPU image (torch, safetensors) from
this directory:
    podman run --rm -v ~/.cache/vllm-models:/models -v "$PWD":/src:ro --entrypoint python3 \
        docker.io/vllm/vllm-openai-cpu:v0.34.0 /src/convert_w4a8.py \
        --src /models/gemma-4-E4B-it-qat-q4_0-ct-embed8-head8 \
        --lm-head-from /models/gemma-4-E4B-it-qat-q4_0-ct-embed4-head4 \
        --out /models/gemma-4-E4B-it-qat-q4_0-ct-w4a8-embed8
"""

import argparse
import json
from pathlib import Path
import re
from typing import Any

# The script runs in the vLLM image, which has these packages; the development environment does not have them.
from safetensors import safe_open  # pyrefly: ignore[missing-import]
from safetensors.torch import save_file  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]

SHARD_BYTES = 1 << 30
EMBEDDING: re.Pattern[str] = re.compile(r"embed_tokens(_per_layer)?$")
# Dynamic int8 activations per token, as compressed-tensors' W4A8 int scheme expects
INPUT_ACTIVATIONS = {
    "actorder": None, "block_structure": None, "dynamic": True, "group_size": None, "num_bits": 8,
    "observer": None, "observer_kwargs": {}, "strategy": "token", "symmetric": True, "type": "int",
}


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """int32-packed int4 values (8 per int32, offset by 8, as compressed-tensors packs them) -> int8 in -8..7."""
    shifts = torch.arange(8, dtype=torch.int32) * 4
    q = (packed.unsqueeze(-1) >> shifts) & 15
    return (q.reshape(packed.shape[0], -1) - 8).to(torch.int8)


def convert_files(srcs: list[Path], out: Path, prefix: str, linear_modules: set[str]) -> int:
    """Convert the quantized linear layers of safetensors files into shards; returns the number of shards."""
    shard: dict[str, torch.Tensor] = {}
    size = n_shards = 0

    def flush() -> None:
        nonlocal shard, size, n_shards
        if shard:
            save_file(shard, out / f"{prefix}-{n_shards:05d}.safetensors", metadata={"format": "pt"})
            n_shards += 1
            shard, size = {}, 0

    for src in srcs:
        with safe_open(str(src), framework="pt") as f:
            for src_name in f.keys():  # noqa: SIM118 - safe_open has no __iter__
                module, _, param = src_name.rpartition(".")
                name, t = src_name, f.get_tensor(src_name)
                if module in linear_modules:
                    if param == "weight_shape":
                        continue  # the W4A8 scheme has no such parameter
                    if param == "weight_packed":  # the W4A8 scheme loads the unpacked values as "weight"
                        t, name = unpack_int4(t), f"{module}.weight"
                shard[name] = t
                size += t.numel() * t.element_size()
                if size >= SHARD_BYTES:
                    flush()
    flush()
    return n_shards


def w4a8_group(group: dict[str, Any]) -> dict[str, Any]:
    """A W4A16 config group as W4A8: the same int4 weights, dynamic int8 activations per token, unpacked."""
    assert group["weights"]["num_bits"] == 4, group
    assert group["weights"]["symmetric"], group
    return {**group, "format": "int-quantized", "input_activations": INPUT_ACTIVATIONS}


def main() -> None:
    """Convert the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, type=Path,
                        help="checkpoint of repack_gemma4_qat.py or quantize_gemma4_ct_embedding.py")
    parser.add_argument("--lm-head-from", type=Path, help="checkpoint whose int4 lm_head to use (default --src)")
    parser.add_argument("--out", required=True, type=Path, help="output model directory")
    args = parser.parse_args()
    head_src = args.lm_head_from or args.src
    args.out.mkdir(parents=True, exist_ok=True)

    # model.safetensors, or the shards model-00001.safetensors, ... of repack_gemma4_qat.py since 2026-11-28
    model_files = sorted(args.src.glob("model*.safetensors"))
    linear: set[str] = set()
    for p in model_files:
        with safe_open(str(p), framework="pt") as f:
            linear |= {n.rpartition(".")[0] for n in f.keys() if n.endswith(".weight_packed")}  # noqa: SIM118
    # The embeddings stay pack-quantized. quantize_gemma4_ct_embedding.py writes them and the lm_head into
    # model.safetensors, repack_gemma4_qat.py into files of their own.
    linear = {m for m in linear if not EMBEDDING.search(m)}
    print(f"{len(linear)} quantized linear layers", flush=True)
    convert_files(model_files, args.out, "model", linear)
    if (head_src / "lm_head.safetensors").exists():
        convert_files([head_src / "lm_head.safetensors"], args.out, "lm_head", {"lm_head"})

    # Not the index of the source: vLLM would load only the files that it lists. Without one, it loads all files.
    skip = {*(p.name for p in model_files), "model.safetensors.index.json", "lm_head.safetensors", "config.json"}
    for p in args.src.iterdir():
        if p.name not in skip:
            target = args.out / p.name
            target.unlink(missing_ok=True)
            target.symlink_to(Path("..") / p.resolve().parent.name / p.name)

    config = json.loads((args.src / "config.json").read_text())
    head_config = json.loads((head_src / "config.json").read_text())
    groups = config["quantization_config"]["config_groups"]
    groups["group_0"] = w4a8_group(groups["group_0"])
    groups["group_lm_head"] = w4a8_group(head_config["quantization_config"]["config_groups"]["group_lm_head"])
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
