#!/usr/bin/env python3
"""Quantize the embedding and the lm_head of Google's compressed-tensors QAT checkpoint of Gemma 4, so that it fits.

`google/gemma-4-31B-it-qat-w4a16-ct` has all linear weights of the language model in int4 (group size 32, the grid of
Google's quantization-aware training), but the embedding and the lm_head in BF16: 2.6 GiB each, 20.6 GiB on the GPU
in total, which leaves no room for a KV cache in 21 GB. This script copies the checkpoint and quantizes the two with
round-to-nearest (--embed-bits, --lm-head-bits; group size 32 for int4 and 128 for int8), with the functions of
repack/gemma4_qat.py. For Gemma 4 E2B/E4B, --ple-bits quantizes their per-layer embedding the same way (4.4/5.3 GiB
in BF16), which vLLM creates on the GPU before it offloads it to RAM, so that it fits on a 4 GB GPU.
--embed-bits 16 keeps the embedding as it is, for configurations with the embedding in RAM.
The embedding and the lm_head stay untied, because vLLM cannot use a quantized embedding as the lm_head. All other
tensors (the int4 linear weights, the norms and the vision tower) are copied unchanged. A tensor that is already
quantized (e.g. the int8 lm_head of a checkpoint built by repack/gemma4_qat.py, given as a directory with --repo) is
copied unchanged too.

Included as the command quantize_gemma4_ct_embedding.py in the vLLM image of ../../../vllm, which has torch,
safetensors, huggingface_hub and compressed-tensors (see its README.md). In other images, run it from the root of
this repository with ``python3 -m agx_ai.vllm.quantize.gemma4_ct_embedding``.
"""

import argparse
import json
from pathlib import Path

# The script runs in the vLLM image, which has these packages; the development environment does not have them.
from huggingface_hub import snapshot_download  # pyrefly: ignore[missing-import]
from safetensors import safe_open  # pyrefly: ignore[missing-import]
from safetensors.torch import save_file  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]

from agx_ai.vllm.repack import gemma4_qat as repack

REPO = "google/gemma-4-31B-it-qat-w4a16-ct"
EMBED = "model.language_model.embed_tokens"
# The per-layer embedding of Gemma 4 E2B/E4B (262144 x 35 or 42 layers x 256), only in those models.
PLE = "model.language_model.embed_tokens_per_layer"


def main() -> None:
    """Build the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="output model directory")
    parser.add_argument(
        "--repo", default=REPO, help="compressed-tensors checkpoint, a repository or a directory (default %(default)s)"
    )
    parser.add_argument("--embed-bits", type=int, default=4, choices=[4, 8, 16],
                        help="16 = keep, for an embedding in RAM (cpu-offload-params); default %(default)s")
    parser.add_argument("--lm-head-bits", type=int, default=8, choices=[4, 8])
    parser.add_argument("--ple-bits", type=int, default=16, choices=[4, 8, 16],
                        help="per-layer embedding of E2B/E4B (16 = keep; default %(default)s)")
    args = parser.parse_args()

    src = Path(args.repo) if Path(args.repo).is_dir() else Path(snapshot_download(args.repo))
    weights = sorted(src.glob("*.safetensors"))
    tensors: dict[str, torch.Tensor] = {}
    for path in weights:
        with safe_open(path, framework="pt") as f:
            names = list(f.keys())
            # The lm_head is tied to the embedding in the original model, but stored separately in some checkpoints.
            head_source = "lm_head.weight" if "lm_head.weight" in names else EMBED + ".weight"
            has_quantized_head = any(n.startswith("lm_head.weight_") for n in names)
            for name in names:
                t = f.get_tensor(name)
                if name == head_source and not has_quantized_head:
                    tensors.update(repack.packed("lm_head", *repack.quant_sym(t, args.lm_head_bits), args.lm_head_bits))
                if name == EMBED + ".weight" and args.embed_bits != 16:
                    tensors.update(repack.packed(EMBED, *repack.quant_sym(t, args.embed_bits), args.embed_bits))
                elif name == PLE + ".weight" and args.ple_bits != 16:
                    # In chunks of rows, as quantizing (FP32) and packing (int32) the whole tensor at once would
                    # need ~9 GiB each for E2B, more than the RAM of the WSL 2 VM of a 32 GB laptop.
                    parts = [repack.packed(PLE, *repack.quant_sym(c, args.ple_bits), args.ple_bits)
                             for c in t.split(8192)]
                    tensors.update({
                        f"{PLE}.weight_packed": torch.cat([d[f"{PLE}.weight_packed"] for d in parts]),
                        f"{PLE}.weight_scale": torch.cat([d[f"{PLE}.weight_scale"] for d in parts]),
                        f"{PLE}.weight_shape": torch.tensor(list(t.shape), dtype=torch.int64),
                    })
                    del parts
                elif name != "lm_head.weight":
                    tensors[name] = t
                print(name, flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.out / "model.safetensors", metadata={"format": "pt"})
    for p in src.iterdir():
        if p.suffix in (".json", ".jinja", ".txt", ".model") and p.name != "model.safetensors.index.json":
            (args.out / p.name).write_bytes(p.read_bytes())

    config = json.loads((src / "config.json").read_text())
    config["tie_word_embeddings"] = config["text_config"]["tie_word_embeddings"] = False
    q = config["quantization_config"]
    if args.embed_bits != 16:
        q["config_groups"]["group_embed"] = repack.group_args(
            args.embed_bits, repack.group_size(args.embed_bits), [f"re:.*{EMBED.rsplit('.', 1)[1]}$"]
        )
    q["config_groups"]["group_lm_head"] = repack.group_args(
        args.lm_head_bits, repack.group_size(args.lm_head_bits), ["re:.*lm_head$"]
    )
    if args.ple_bits != 16:
        q["config_groups"]["group_ple"] = repack.group_args(
            args.ple_bits, repack.group_size(args.ple_bits), [f"re:.*{PLE.rsplit('.', 1)[1]}$"]
        )
    q["ignore"] = [n for n in q.get("ignore", []) if n != "lm_head"]
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    size = sum(t.numel() * t.element_size() for t in tensors.values()) / 2**30
    print(f"Wrote {args.out}: {size:.2f} GiB")


if __name__ == "__main__":
    main()
