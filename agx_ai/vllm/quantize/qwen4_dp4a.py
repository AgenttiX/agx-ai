#!/usr/bin/env python3
r"""Quantize Qwen4-35B-A3B (the official FP8 checkpoint) to int4 with group size 32 for the dp4a kernels.

The dp4a kernels of ../../../vllm/v0.34.patch (`VLLM_DP4A_W4A8=1`, for GPUs without usable tensor cores, e.g. the
T550) take symmetric int4 weights with one scale per 32 values (llama.cpp's q4_0 layout). This writes that as a
compressed-tensors "pack-quantized" checkpoint without calibration, from `Qwen/Qwen4-35B-A3B-FP8`, whose routed
experts are FP8 (blocks of 128 x 128, `weight_scale_inv`) and whose other linear layers are BF16:

- int4, group size 32, the scale with the smallest squared error (`quant_sym(..., "mse")`): the routed experts
  (dequantized from FP8; also those of the MTP layer), the attention, Gated DeltaNet and shared-expert projections,
  the MTP's fc_embedding and fc_hidden, the hyper-connection projections (vLLM's FP16 GEMMs of their BF16 weights
  took ~12 % of a prefill on the T550, vllm-t550/changelog.md#prefill-on-turing; ../../../vllm/v0.34.patch passes the
  quantization config to them), the lm_head and the token embedding,
- unchanged (BF16): the router gates, the shared-expert gates, the small in_proj_a/in_proj_b of the Gated DeltaNet
  layers, the QSA indexer's projection (it selects the attended blocks), the hyper-connections' norms, the PLE layer's
  projections, the norms, convolutions and the vision tower,
- unchanged (FP8): the PLE n-gram table (20.5 GB, 128 shards and one global scale), which vLLM reads from these
  files with `engram-config: {"disk_offload": true}` (`ple_embedding_dtype: float8_e4m3fn` in the config).

vLLM v0.34.0 has the architecture as `qwen4_exp` (Qwen3.8-Flash-Next), but not the `qwen4_moe` config of the
checkpoint (newer vLLM renames it at load), so the config is renamed here the same way.

The FP8 checkpoint (60 GB) is read from the Hugging Face cache, downloaded there first if missing (the next shard
while the current one is converted). Runs in the vLLM image (torch, safetensors, huggingface_hub), with this
repository and the cache mounted, into the Docker volume of the models (~41 GB, of which 20.5 GB the n-gram table,
which vLLM reads at random, too slow over the 9P bind mounts of Windows):

    uvx --from huggingface_hub hf download Qwen/Qwen4-35B-A3B-FP8
    docker run --rm --gpus all -v vllm-t550-models:/models-vol -v ~/.cache/huggingface:/root/.cache/huggingface \
        -v $PWD:/work -w /work -e PYTHONPATH=/work -e HF_HUB_OFFLINE=1 --entrypoint python3 \
        ghcr.io/agenttix/agx-ai/vllm:v0.34 -m agx_ai.vllm.quantize.qwen4_dp4a /models-vol/Qwen4-35B-A3B-int4-g32
"""

import argparse
import json
from pathlib import Path
import queue
import re
import shutil
import threading

# The module runs in a vLLM image; the development environment does not have these packages.
from huggingface_hub import constants, hf_hub_download, list_repo_files, snapshot_download  # pyrefly: ignore[missing-import]
from safetensors import safe_open  # pyrefly: ignore[missing-import]
from safetensors.torch import save_file  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]

from agx_ai.vllm.quantize.qwen35_moe_dp4a import quantize
from agx_ai.vllm.repack.gemma4_qat import group_args

# 2D weights quantized to int4 (the module name is the tensor name without ".weight")
LINEAR: re.Pattern[str] = re.compile(
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.shared_expert\.(gate|up|down)_proj|mlp\.experts\.\d+\.(gate|up|down)_proj"
    r"|^mtp\.fc_(embedding|hidden)|^lm_head|embed_tokens"
    r"|hyper_connection(_mixer)?\.(input_mix_weight_down|input_mix_weight_up|block_inject_weight))\.weight$"
)
# Modules that vLLM must not treat as quantized (they match the "Linear" target otherwise)
IGNORE: list[str] = [
    "re:.*visual.*", r"re:.*mlp\.gate$", r"re:.*shared_expert_gate$", r"re:.*in_proj_a$", r"re:.*in_proj_b$",
    r"re:.*in_proj_ba$", r"re:.*index_qk_proj$", r"re:.*ple\..*",
]
FP8_BLOCK: int = 128


def dequantize_fp8(w: torch.Tensor, scale_inv: torch.Tensor, device: str) -> torch.Tensor:
    """The FP32 weight of an FP8 weight with one scale per block of 128 x 128."""
    w = w.to(device).float()
    s = scale_inv.to(device).float()
    s = s.repeat_interleave(FP8_BLOCK, 0)[: w.shape[0]].repeat_interleave(FP8_BLOCK, 1)[:, : w.shape[1]]
    return w * s


def convert_tensors(
    tensors: dict[str, torch.Tensor], pending: dict[str, torch.Tensor], device: str
) -> dict[str, torch.Tensor]:
    """The converted tensors of one shard; FP8 weights whose scale is not here yet wait in pending."""
    pending.update(tensors)
    out: dict[str, torch.Tensor] = {}
    for key in list(pending):
        if key.endswith(".weight_scale_inv"):
            continue
        t = pending[key]
        if t.dtype == torch.float8_e4m3fn and "ngram_embedding" not in key:
            scale_key = key + "_scale_inv"
            if scale_key not in pending:
                continue  # in a later shard
            t = dequantize_fp8(t, pending.pop(scale_key), device)
        del pending[key]
        if LINEAR.search(key):
            out.update(quantize(key.removesuffix(".weight"), t, device))
        else:
            out[key] = t
    return out


def main() -> None:
    """Quantize the checkpoint given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="output directory")
    parser.add_argument("--repo", default="Qwen/Qwen4-35B-A3B-FP8", help="Hugging Face model id of the FP8 checkpoint")
    parser.add_argument("--revision", help="revision of the repository")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    out: Path = args.output
    out.mkdir(parents=True, exist_ok=True)

    if constants.HF_HUB_OFFLINE:  # the files of the complete snapshot in the cache
        snap = Path(snapshot_download(args.repo, revision=args.revision, local_files_only=True))
        files = [p.relative_to(snap).as_posix() for p in snap.rglob("*") if p.is_file()]
    else:
        files = list_repo_files(args.repo, revision=args.revision)
    shards = sorted(f for f in files if f.endswith(".safetensors"))
    for f in files:
        if not f.endswith(".safetensors") and f not in (".gitattributes", "model.safetensors.index.json"):
            (out / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(hf_hub_download(args.repo, f, revision=args.revision), out / f)

    # Download the shards in a thread, at most one ahead of the conversion
    ready: queue.Queue[Path] = queue.Queue(maxsize=1)

    def download() -> None:
        for shard in shards:
            if not (out / shard).exists():
                ready.put(Path(hf_hub_download(args.repo, shard, revision=args.revision)))

    threading.Thread(target=download, daemon=True).start()
    pending: dict[str, torch.Tensor] = {}
    for shard in shards:
        if (out / shard).exists():  # done in an earlier run (no weight and its scale are in different shards)
            print(f"{shard}: exists", flush=True)
            continue
        path = ready.get()
        assert path.name == shard, (path, shard)
        with safe_open(str(path), framework="pt") as f:
            tensors = convert_tensors({k: f.get_tensor(k) for k in f.keys()}, pending, args.device)  # noqa: SIM118
        save_file(tensors, out / (shard + ".part"), metadata={"format": "pt"})
        (out / (shard + ".part")).rename(out / shard)
        print(f"{shard}: {len(tensors)} tensors, {len(pending)} waiting for a scale", flush=True)
    assert not pending, sorted(pending)[:10]

    weight_map: dict[str, str] = {}
    for shard in shards:
        with safe_open(str(out / shard), framework="pt") as f:
            weight_map.update(dict.fromkeys(f.keys(), shard))
    sizes = {shard: (out / shard).stat().st_size for shard in shards}
    index = {"metadata": {"total_size": sum(sizes.values())}, "weight_map": dict(sorted(weight_map.items()))}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

    config = json.loads((out / "config.json").read_text())
    # As vLLM's adapter for qwen4_moe configs (transformers_utils/config.py of newer vLLM)
    config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    config["model_type"] = "qwen4_exp"
    for section in ("text", "vision"):
        if f"{section}_config" in config:
            config[f"{section}_config"]["model_type"] = f"qwen4_exp_{section}"
    config["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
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
    print(f"Wrote {out}: {len(shards)} shards, {sum(sizes.values()) / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
