#!/usr/bin/env python3
r"""Quantize a Qwen3.5/3.6 MoE checkpoint (e.g. Qwen3.6-35B-A3B) to int4 with group size 32 for the dp4a kernels.

The dp4a kernels of ../../../vllm/v0.34.patch (`VLLM_DP4A_W4A8=1`, for GPUs without usable tensor cores, e.g. Pascal)
take symmetric int4 weights with one scale per 32 values (llama.cpp's q4_0 layout). This script writes that as a
compressed-tensors "pack-quantized" checkpoint, without calibration:

- int4, group size 32: the routed experts (also those of the MTP layer), the attention, Gated DeltaNet and
  shared-expert projections, the MTP fc, the lm_head and the token embedding,
- unquantized: the router gates, the shared-expert gates, the small in_proj_a/in_proj_b of the Gated DeltaNet layers,
  the norms, convolutions and the vision tower.

The scale of each group is the one with the smallest squared error (`quant_sym(..., "mse")` of
repack/gemma4_qat.py: absmax / d for a range of d, then a least-squares refit), which is cheap on a GPU.

The official checkpoints store the experts of a layer as fused 3D tensors (`mlp.experts.gate_up_proj` of shape
[experts, 2 x intermediate, hidden], gate first, and `mlp.experts.down_proj`), which llm-compressor's model_free_ptq
(quantize/qwen35_moe_w4a16.py) does not split. They are written per expert (`mlp.experts.<e>.gate_proj`, ...), the
layout of vLLM's compressed-tensors MoE loader.

The BF16 checkpoint is downloaded one shard at a time and each shard is deleted once it is quantized, so the disk
needs only the output (~20 GB for 35B-A3B) and two shards, not the 72 GB of the BF16 checkpoint. The next shard is
downloaded while the current one is quantized.

Runs in the vLLM image of ../../../vllm-t480 (torch, safetensors, huggingface_hub, compressed-tensors), with this
repository mounted:

    docker run --rm --gpus all -v ~/.cache/vllm-models:/models -v $PWD:/work -w /work -e PYTHONPATH=/work \
        --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-pascal:latest -m agx_ai.vllm.quantize.qwen35_moe_dp4a \
        Qwen/Qwen3.6-35B-A3B /models/Qwen3.6-35B-A3B-int4-g32
"""

import argparse
import json
from pathlib import Path
import queue
import re
import shutil
import threading

# The module runs in a vLLM image; the development environment does not have these packages.
from huggingface_hub import hf_hub_download, list_repo_files  # pyrefly: ignore[missing-import]
from safetensors import safe_open  # pyrefly: ignore[missing-import]
from safetensors.torch import save_file  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]

from agx_ai.vllm.repack.gemma4_qat import group_args, packed, quant_sym

# 2D weights quantized to int4 (the module name is the tensor name without ".weight")
LINEAR: re.Pattern[str] = re.compile(
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.shared_expert\.(gate|up|down)_proj|^mtp\.fc|^lm_head|embed_tokens)\.weight$"
)
# Fused 3D expert tensors: [experts, out, in]
EXPERTS: re.Pattern[str] = re.compile(r"mlp\.experts\.(gate_up_proj|down_proj)$")
# Modules that vLLM must not treat as quantized (they match the "Linear" target otherwise)
IGNORE: list[str] = [
    "re:.*visual.*", r"re:.*mlp\.gate$", r"re:.*shared_expert_gate$", r"re:.*in_proj_a$", r"re:.*in_proj_b$",
    r"re:.*in_proj_ba$",
]
# Rows per quantization call on the GPU (x the input features in fp32 and a few temporaries)
CHUNK_ELEMENTS: int = 1 << 23


def quantize(name: str, w: torch.Tensor, device: str) -> dict[str, torch.Tensor]:
    """The pack-quantized tensors (int4, group 32) of the 2D weight w of module name, quantized in row chunks."""
    rows = max(1, CHUNK_ELEMENTS // w.shape[1])
    qs, ss = [], []
    for a in range(0, w.shape[0], rows):
        q, s = quant_sym(w[a : a + rows].to(device), 4, "mse")
        qs.append(q.cpu())
        ss.append(s.cpu())
    return packed(name, torch.cat(qs), torch.cat(ss), 4)


def convert_shard(path: Path, device: str) -> dict[str, torch.Tensor]:
    """All tensors of a BF16 shard, with the int4 ones quantized and the experts split."""
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt") as f:
        for key in f.keys():  # noqa: SIM118 - safe_open has no __iter__
            t = f.get_tensor(key)
            if LINEAR.search(key):
                out.update(quantize(key.removesuffix(".weight"), t, device))
            elif m := EXPERTS.search(key):
                base = key[: m.start()] + "mlp.experts"
                for e in range(t.shape[0]):
                    if m.group(1) == "gate_up_proj":
                        inter = t.shape[1] // 2
                        out.update(quantize(f"{base}.{e}.gate_proj", t[e, :inter], device))
                        out.update(quantize(f"{base}.{e}.up_proj", t[e, inter:], device))
                    else:
                        out.update(quantize(f"{base}.{e}.down_proj", t[e], device))
            else:
                out[key] = t
    return out


def main() -> None:
    """Quantize the checkpoint given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo", help="Hugging Face model id of the BF16 checkpoint")
    parser.add_argument("output", type=Path, help="output directory")
    parser.add_argument("--revision", help="revision of the repository")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    out: Path = args.output
    tmp = out / ".download"
    tmp.mkdir(parents=True, exist_ok=True)

    files = list_repo_files(args.repo, revision=args.revision)
    shards = sorted(f for f in files if f.endswith(".safetensors"))
    for f in files:
        if not f.endswith(".safetensors") and f not in (".gitattributes", "model.safetensors.index.json"):
            shutil.copyfile(hf_hub_download(args.repo, f, revision=args.revision, local_dir=tmp), out / f)

    # Download the shards in a thread, at most one ahead of the quantization
    ready: queue.Queue[Path] = queue.Queue(maxsize=1)

    def download() -> None:
        for shard in shards:
            if not (out / shard).exists():
                ready.put(Path(hf_hub_download(args.repo, shard, revision=args.revision, local_dir=tmp)))

    threading.Thread(target=download, daemon=True).start()
    for shard in shards:
        if (out / shard).exists():  # done in an earlier run
            print(f"{shard}: exists", flush=True)
            continue
        path = ready.get()
        assert path.name == shard, (path, shard)
        tensors = convert_shard(path, args.device)
        save_file(tensors, out / (shard + ".part"), metadata={"format": "pt"})
        (out / (shard + ".part")).rename(out / shard)
        path.unlink()
        print(f"{shard}: {len(tensors)} tensors", flush=True)

    weight_map: dict[str, str] = {}
    for shard in shards:
        with safe_open(str(out / shard), framework="pt") as f:
            weight_map.update(dict.fromkeys(f.keys(), shard))
    sizes = {shard: (out / shard).stat().st_size for shard in shards}
    index = {"metadata": {"total_size": sum(sizes.values())}, "weight_map": dict(sorted(weight_map.items()))}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

    config = json.loads((out / "config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": group_args(4, 32, ["Linear"]),
            # The lm_head and the embedding are no Linear modules in vLLM.
            "group_lm_head": group_args(4, 32, [r"re:.*lm_head$"]),
            "group_embed": group_args(4, 32, [r"re:.*embed_tokens$"]),
        },
        "ignore": IGNORE,
        "kv_cache_scheme": None,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    shutil.rmtree(tmp)
    print(f"Wrote {out}: {len(shards)} shards, {sum(sizes.values()) / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
