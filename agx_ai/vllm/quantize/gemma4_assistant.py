#!/usr/bin/env python3
"""Quantize Google's QAT assistant (MTP drafter) of Gemma 4 to int4, so that it needs a quarter of the VRAM.

``google/gemma-4-*-it-qat-q4_0-unquantized-assistant`` has the weights of the drafter in BF16 (0.8-0.9 GB), but they
were trained for ggml's Q4_0: int4 with a scale per 32 weights, d = max / -8 (max: the value of the largest
magnitude, with its sign) and q = trunc(x / d + 8.5) - 8. This script applies that rounding to all linear layers, and
writes them in compressed-tensors' int4 format like repack/gemma4_qat.py. Half of the drafter is its embedding, which
it shares with its lm_head: as vLLM replaces the drafter's embedding by the target's, only the lm_head is written,
untied, in int4 (Q4_0 too) or int8 (--lm-head-bits 8, group size 128).

--draft-vocab FILE:N keeps only the lm_head's rows of the first N token ids of FILE (draft_vocab.py, most frequent
first), for the patched Gemma 4 drafter of ../../../vllm/v0.34.patch: less VRAM and faster drafting. The target verifies
every drafted token, so the output is the same; a token outside the subset is just never drafted.

The drafters of E2B and E4B choose 32 of 2048 groups of tokens (masked_embedding, use_ordered_embeddings) and multiply
only their ~4096 rows of the lm_head, which must not be packed for that. So a quantized lm_head turns the groups off;
--lm-head-bits 16 keeps the original lm_head and the groups, and only quantizes the layers.

Included as the command quantize_gemma4_assistant.py in the vLLM image of ../../../vllm. In other images, run it from
the root of this repository with ``python3 -m agx_ai.vllm.quantize.gemma4_assistant``.
"""

import argparse
import json
from pathlib import Path
import re

# The script runs in the vLLM image, which has these packages; the development environment does not have them.
from huggingface_hub import snapshot_download  # pyrefly: ignore[missing-import]
from safetensors import safe_open  # pyrefly: ignore[missing-import]
from safetensors.torch import save_file  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]

from agx_ai.vllm.repack import gemma4_qat as repack

REPO = "google/gemma-4-31B-it-qat-q4_0-unquantized-assistant"
EMBED = "model.embed_tokens.weight"
LINEAR: re.Pattern[str] = re.compile(r"(_proj|pre_projection|post_projection)\.weight$")
GROUP = 32


def q4_0(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round a matrix like ggml's Q4_0 -> (int8 values in -8..7, fp16 scales per 32 columns)."""
    rows, cols = w.shape
    b = w.float().reshape(rows, cols // GROUP, GROUP)
    d = b.gather(-1, b.abs().argmax(dim=-1, keepdim=True)) / -8
    inverse = torch.where(d == 0, torch.zeros_like(d), 1 / d)
    q = torch.clamp(torch.trunc(b * inverse + 8.5), max=15) - 8
    return q.reshape(rows, cols).to(torch.int8), d.squeeze(-1).to(torch.float16)


def main() -> None:
    """Build the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="output model directory")
    parser.add_argument("--repo", default=REPO, help="repository or directory (default %(default)s)")
    parser.add_argument("--lm-head-bits", type=int, default=4, choices=[4, 8, 16])
    parser.add_argument("--draft-vocab", help="FILE:N: draft from the first N token ids of the file only")
    args = parser.parse_args()
    if args.draft_vocab and args.lm_head_bits == 16:
        parser.error("--draft-vocab needs a quantized lm_head")
    ids = None
    if args.draft_vocab:
        path, _, count = args.draft_vocab.rpartition(":")
        lines = [line.split()[0] for line in Path(path).read_text().splitlines() if line.strip() and line[0] != "#"]
        ids = torch.tensor(sorted({int(x) for x in lines[:int(count)]}), dtype=torch.long)
        ids = ids[:len(ids) // 64 * 64]  # Marlin packs rows in blocks of 64

    src = Path(args.repo) if Path(args.repo).is_dir() else Path(snapshot_download(args.repo))
    tensors: dict[str, torch.Tensor] = {}
    errors = []
    with safe_open(src / "model.safetensors", framework="pt") as f:
        for name in f.keys():  # noqa: SIM118 - not a dictionary
            t = f.get_tensor(name)
            if name == EMBED and args.lm_head_bits == 16:
                tensors[name] = t
            elif name.startswith("masked_embedding.") and args.lm_head_bits != 16:
                continue
            elif name == EMBED:
                if ids is not None:
                    tensors["draft_token_ids"] = ids
                    t = t[ids]
                q, s = q4_0(t) if args.lm_head_bits == 4 else repack.quant_sym(t, args.lm_head_bits)
                tensors.update(repack.packed("lm_head", q, s, args.lm_head_bits))
            elif LINEAR.search(name):
                q, s = q4_0(t)
                back = q.float().reshape(t.shape[0], -1, GROUP) * s.float()[..., None]
                errors.append(((back.reshape(t.shape) - t.float()).norm() / t.float().norm()).item())
                tensors.update(repack.packed(name.removesuffix(".weight"), q, s, 4))
            else:
                tensors[name] = t
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.out / "model.safetensors", metadata={"format": "pt"})
    for p in src.iterdir():
        if p.suffix in (".json", ".jinja") and p.name != "config.json":
            (args.out / p.name).write_bytes(p.read_bytes())
    config = json.loads((src / "config.json").read_text())
    config["tie_word_embeddings"] = args.lm_head_bits == 16
    if args.lm_head_bits != 16 and "use_ordered_embeddings" in config:
        config["use_ordered_embeddings"] = False
    if ids is not None:
        config["draft_vocab_size"] = len(ids)
    if "text_config" in config:
        config["text_config"]["tie_word_embeddings"] = args.lm_head_bits == 16
    groups = {"group_0": repack.group_args(4, GROUP, [r"re:.*layers\..*_proj$", "re:.*(pre|post)_projection$"])}
    if args.lm_head_bits != 16:
        groups["group_lm_head"] = repack.group_args(
            args.lm_head_bits, repack.group_size(args.lm_head_bits), ["re:.*lm_head$"]
        )
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "config_groups": groups,
        "ignore": ["lm_head"] if args.lm_head_bits == 16 else [],
        "kv_cache_scheme": None,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    size = sum(t.numel() * t.element_size() for t in tensors.values()) / 2**20
    print(f"Wrote {args.out}: {size:.0f} MiB, relative rounding error of the linear layers "
          f"{min(errors):.3f}-{max(errors):.3f}")


if __name__ == "__main__":
    main()
