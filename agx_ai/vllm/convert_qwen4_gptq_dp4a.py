#!/usr/bin/env python3
r"""Convert processreap/Qwen4-35B-A3B-W4A16 (GPTQ int4, group 128) to group 32 for the dp4a kernels.

The dp4a kernels of ../../vllm/v0.34.patch (`VLLM_DP4A_W4A8=1`, for GPUs without usable tensor cores, e.g. Pascal)
take symmetric int4 weights with one scale per 32 values. The GPTQ checkpoint is symmetric int4 with one scale per
128 values and static activation order (contiguous groups, no g_idx), so each scale is repeated for the four groups of
32 values it covers: the integer values and therefore the weights are exactly the same (lossless). Only the scales are
converted from BF16 to FP16 (the dtype of the dp4a kernels; the script reports any scale below FP16's normal range).

The checkpoint keeps the lm_head, the token embedding and the hyper-connection projections in BF16; they are quantized
here to int4 with group size 32 (round-to-nearest with the scale of least squared error per group, as in
quantize/qwen35_moe_dp4a.py), so that the lm_head takes 0.27 instead of 0.95 GiB on the GPU, the hyper-connections
0.18 instead of 0.65 GiB, and the embedding 0.27 GiB of pinned RAM. vLLM's Qwen4Exp creates the hyper-connection
projections without a quantization config; ../../vllm/v0.34.patch passes it to them. Likewise the PLE layer's key and
value projections (40 MiB in FP16 -> 11 MiB) and the QSA indexer's projections (25 -> 7 MiB; vLLM then fuses each
with its layer's q/k/v projection), which the GPTQ checkpoint leaves unquantized (since 2026-12-11, for the VRAM of the
MX150; ``--update`` quantizes them in an output directory converted before). The hyper-connections lose a little quality
this way, which quantize/qwen4_hc_gptq.py regains with calibrated values for the output of this script.

The n-gram (PLE) table of the first shard (41 GB in BF16) is converted to FP16 in place (the same size, so only the
dtypes in the header change), as vLLM reads its rows from the file (`engram-config: {"disk_offload": true}`) and
serves them as stored, which must be the model's dtype (FP16 on GPUs without BF16). The MTP drafter
(model_mtp.safetensors, BF16) is left out; ``--mtp`` adds it to an existing output directory instead: its 256 experts
(packed 3-D tensors) split per expert and quantized to int4 with group size 32 like the lm_head (for the dp4a CPU MoE),
its projections likewise, and its router, the indexer's projection, the norms and its own hyper-connection mixer in
FP16.

The configuration is changed to vLLM v0.34.0's Qwen4Exp (Qwen3.8-Flash-Next), which has the same architecture with
other sizes: architectures `Qwen4ExpForConditionalGeneration`, model types `qwen4_exp`/`qwen4_exp_text`. The
tokenizer is the checkpoint's transformers-compatible one (tokenizer-compat/), so no remote code is needed.

The shards are downloaded one at a time and deleted once converted, so the disk needs the output (~62 GB with the
PLE table) and one input shard (20 GB); the PLE shard is converted in place. Runs in the vLLM image of
../../vllm-t480, with this repository mounted:

    docker run --rm --gpus all -v ~/.cache/vllm-models:/models -v $PWD:/work -w /work -e PYTHONPATH=/work \
        --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-pascal:latest -m agx_ai.vllm.convert_qwen4_gptq_dp4a \
        processreap/Qwen4-35B-A3B-W4A16 /models/Qwen4-35B-A3B-int4-g32

With ``--ple-table DIR``, the n-gram table is taken from the checkpoint in DIR, which quantize/qwen4_dp4a.py made (FP8,
20.5 instead of 41 GB), instead of the PLE shard, which then is not downloaded: GPTQ does not change the table. Its
files are hard-linked if DIR is on the same file system. ``--keep REGEX`` leaves the matching modules in BF16. With
``HF_HUB_OFFLINE=1``, the shards are read from the Hugging Face cache (and kept there), on Windows better from a copy of
it in a Docker volume (agx_ai/utils/hf_volume.py). For the T550 (21 GB):

    uvx --from huggingface_hub hf download processreap/Qwen4-35B-A3B-W4A16 --exclude "model-00001-*" "model_mtp*"
    docker run --rm --gpus all -m 12g -v vllm-t550-models:/models-vol -v ~/.cache/huggingface:/root/.cache/huggingface \
        -v $PWD:/work -w /work -e PYTHONPATH=/work -e HF_HUB_OFFLINE=1 --entrypoint python3 \
        ghcr.io/agenttix/agx-ai/vllm:v0.35 -m agx_ai.vllm.convert_qwen4_gptq_dp4a processreap/Qwen4-35B-A3B-W4A16 \
        /models-vol/Qwen4-35B-A3B-gptq-int4-g32 --ple-table /models-vol/Qwen4-35B-A3B-int4-g32 \
        --keep "indexer|\.ple\."
"""

import argparse
from collections.abc import Iterator
import json
import os
from pathlib import Path
import re
import shutil
import struct

# The module runs in a vLLM image; the development environment does not have these packages.
from huggingface_hub import (  # pyrefly: ignore[missing-import]
    constants,
    hf_hub_download,
    list_repo_files,
)
from safetensors import safe_open  # pyrefly: ignore[missing-import]
from safetensors.torch import save_file  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]

from agx_ai.vllm.repack.gemma4_qat import group_args, packed, quant_sym

GROUP_IN: int = 128
GROUP_OUT: int = 32
# BF16 weights quantized to int4 here (the module name is the tensor name without ".weight"): the lm_head, the token
# embedding and the hyper-connection projections (0.65 GiB in BF16, which do not fit on a 2 GB GPU)
QUANTIZE: re.Pattern[str] = re.compile(
    r"(^lm_head|embed_tokens|hyper_connection(_mixer)?\.(input_mix_weight_down|input_mix_weight_up|block_inject_weight)"
    r"|^model\.language_model\.layers\.\d+\.(ple\.(key|value)_proj|self_attn\.indexer\.index_qk_proj))\.weight$"
)
# The modules of QUANTIZE that the GPTQ checkpoint's quantization config ignores (the rest are no Linear modules)
QUANTIZE_IGNORED: re.Pattern[str] = re.compile(
    r"hyper_connection|^model\.language_model\.layers\.\d+\.(ple\.(key|value)_proj|self_attn\.indexer\.index_qk_proj)$"
)
# The shard with the PLE table, which is copied unchanged
PLE_SHARD: str = "model-00001-of-00003.safetensors"
# The MTP drafter, and its modules kept in FP16: as in the main model, and the drafter's own hyper-connection mixer,
# which vLLM creates without a quantization config
NGRAM: str = ".ngram_embedding."  # in the names of the n-gram table's tensors
MTP_SHARD: str = "model_mtp.safetensors"
MTP_OUT: str = "converted-mtp.safetensors"
MTP_KEEP: re.Pattern[str] = re.compile(
    r"(norm|mlp\.gate|shared_expert_gate|indexer\.index_qk_proj)$|^mtp\.hyper_connection_mixer\."
)
# Output shards of at most this size, so that the RAM holds only one
OUT_SHARD_BYTES: int = 4 << 30
# Rows per quantization call (x the input features in fp32 and a few temporaries)
CHUNK_ELEMENTS: int = 1 << 23
FP16_MIN_NORMAL: float = 2.0**-14


def quantize(name: str, w: torch.Tensor, device: str) -> dict[str, torch.Tensor]:
    """The pack-quantized tensors (int4, group 32) of the 2D weight w of module name, quantized in row chunks."""
    rows = max(1, CHUNK_ELEMENTS // w.shape[1])
    qs, ss = [], []
    for a in range(0, w.shape[0], rows):
        q, s = quant_sym(w[a : a + rows].to(device), 4, "mse")
        qs.append(q.cpu())
        ss.append(s.cpu())
    return packed(name, torch.cat(qs), torch.cat(ss), 4)


def regroup_scale(s: torch.Tensor) -> tuple[torch.Tensor, int]:
    """The group-32 FP16 scales of group-128 scales, and the number of them below FP16's normal range."""
    s32 = s.float().repeat_interleave(GROUP_IN // GROUP_OUT, dim=1)
    tiny = int(((s32.abs() < FP16_MIN_NORMAL) & (s32 != 0)).sum())
    return s32.to(torch.float16).contiguous(), tiny


def convert_shard(
    path: Path, device: str, stats: dict[str, int], keep: re.Pattern[str] | None = None
) -> Iterator[dict[str, torch.Tensor]]:
    """Yield the converted tensors of a shard in groups of at most OUT_SHARD_BYTES (keep: modules left in BF16)."""
    out: dict[str, torch.Tensor] = {}
    size = 0
    with safe_open(str(path), framework="pt") as f:
        for key in f.keys():  # noqa: SIM118 - safe_open has no __iter__
            if key.startswith("mtp."):
                continue
            t = f.get_tensor(key)
            if QUANTIZE.search(key) and not (keep and keep.search(key.removesuffix(".weight"))):
                new = quantize(key.removesuffix(".weight"), t, device)
                stats["quantized"] += 1
            elif key.endswith(".weight_scale"):
                s, tiny = regroup_scale(t)
                new = {key: s}
                stats["regrouped"] += 1
                stats["tiny_scales"] += tiny
            else:
                new = {key: t}
            for k, v in new.items():
                out[k] = v.contiguous()
                size += v.numel() * v.element_size()
            if size >= OUT_SHARD_BYTES:
                yield out
                out, size = {}, 0
    if out:
        yield out


def convert_mtp(path: Path, device: str) -> dict[str, torch.Tensor]:
    """The converted tensors of the MTP drafter's shard (see the module's docstring)."""
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt") as f:
        for key in f.keys():  # noqa: SIM118 - safe_open has no __iter__
            t = f.get_tensor(key)
            if key.endswith("mlp.experts.gate_up_proj"):
                # [experts, 2 x intermediate, hidden]: the gate projection first, then the up projection
                prefix = key.removesuffix("gate_up_proj")
                inter = t.shape[1] // 2
                parts = {"gate_proj": t[:, :inter], "up_proj": t[:, inter:]}
            elif key.endswith("mlp.experts.down_proj"):
                prefix = key.removesuffix("down_proj")
                parts = {"down_proj": t}
            elif t.ndim != 2 or MTP_KEEP.search(key.removesuffix(".weight")):
                out[key] = t.to(torch.float16) if t.dtype == torch.bfloat16 else t
                continue
            else:
                out.update(quantize(key.removesuffix(".weight"), t, device))
                continue
            for proj, w in parts.items():
                for e in range(w.shape[0]):
                    out.update(quantize(f"{prefix}{e}.{proj}", w[e], device))
    return {k: v.contiguous() for k, v in out.items()}


def bf16_to_fp16_in_place(path: Path, chunk: int = 1 << 26) -> dict[str, float]:
    """Convert the BF16 tensors of a safetensors file to FP16 in place; values beyond FP16's range are clamped.

    Both are 2 bytes per value, so the data offsets stay and only the header's dtypes change (padded with spaces to its
    old length). The header is written last; returns the number of tensors, of clamped and of subnormal values, and the
    largest magnitude.
    """
    stats = {"tensors": 0, "clamped": 0, "subnormal": 0, "max": 0.0}
    with path.open("r+b") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        for name, info in header.items():
            if name == "__metadata__" or info["dtype"] != "BF16":
                continue
            start, end = info["data_offsets"]
            count = (end - start) // 2
            for a in range(0, count, chunk):
                k = min(chunk, count - a)
                f.seek(8 + n + start + 2 * a)
                x = torch.frombuffer(bytearray(f.read(2 * k)), dtype=torch.bfloat16).float()
                ax = x.abs()
                stats["max"] = max(stats["max"], float(ax.max()))
                stats["clamped"] += int((ax > 65504).sum())
                stats["subnormal"] += int(((ax < FP16_MIN_NORMAL) & (ax > 0)).sum())
                f.seek(8 + n + start + 2 * a)
                f.write(x.clamp(-65504, 65504).to(torch.float16).numpy().tobytes())
            info["dtype"] = "F16"
            stats["tensors"] += 1
        new = json.dumps(header, separators=(",", ":")).encode()
        assert len(new) <= n, (len(new), n)
        f.seek(8)
        f.write(new + b" " * (n - len(new)))
    return stats


def link_ple_table(source: Path, out: Path) -> list[str]:
    """The n-gram table of the checkpoint in source as files ple-*.safetensors in out; returns their names.

    Files with nothing else are hard-linked (or copied between file systems), of the others only the table's tensors
    are written, as vLLM would load the rest too.
    """
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    names = []
    for i, file in enumerate(sorted({f for k, f in index.items() if NGRAM in k}), start=1):
        name = f"ple-{i:05d}.safetensors"
        names.append(name)
        if (out / name).exists():
            continue
        with safe_open(str(source / file), framework="pt") as f:
            keys = list(f.keys())
            table = [k for k in keys if NGRAM in k]
            if len(table) < len(keys):
                save_file({k: f.get_tensor(k) for k in table}, out / (name + ".part"), metadata={"format": "pt"})
                (out / (name + ".part")).rename(out / name)
                continue
        try:
            os.link(source / file, out / name)
        except OSError:
            shutil.copyfile(source / file, out / (name + ".part"))
            (out / (name + ".part")).rename(out / name)
    assert names, f"no n-gram table in {source}"
    return names


def write_config(
    out: Path, source: Path, mtp: bool = False, keep: re.Pattern[str] | None = None, ple_dtype: str | None = None
) -> None:
    """The checkpoint's config.json for vLLM v0.34.0's Qwen4Exp with the group-32 quantization config.

    From the GPTQ checkpoint's config.json (source); with mtp, the MTP drafter's unquantized modules stay ignored, as
    those matching keep. ple_dtype: the dtype of the n-gram table, if not the model's.
    """
    config = json.loads(source.read_text())
    config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    config["model_type"] = "qwen4_exp"
    config["text_config"]["model_type"] = "qwen4_exp_text"
    config["vision_config"]["model_type"] = "qwen4_exp"
    q = config["quantization_config"]
    assert q["config_groups"]["group_0"]["weights"]["group_size"] == GROUP_IN, q["config_groups"]
    assert q["config_groups"]["group_0"]["weights"]["actorder"] in (None, "static"), q["config_groups"]
    q["config_groups"] = {
        "group_0": group_args(4, GROUP_OUT, ["Linear"]),
        # The lm_head and the embedding are no Linear modules in vLLM.
        "group_lm_head": group_args(4, GROUP_OUT, [r"re:.*lm_head$"]),
        "group_embed": group_args(4, GROUP_OUT, [r"re:.*embed_tokens$"]),
    }
    q["ignore"] = [
        name for name in q["ignore"]
        if (not QUANTIZE_IGNORED.search(name) or (keep and keep.search(name)))
        and (not name.startswith("mtp.") or (mtp and MTP_KEEP.search(name)))
    ]
    if ple_dtype is not None:
        config["text_config"]["ple_embedding_dtype"] = ple_dtype
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def update(out: Path, device: str) -> None:
    """Quantize the weights of QUANTIZE that an output directory converted before still has in BF16, shard by shard."""
    index_path = out / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    # Not the MTP drafter, whose modules convert_mtp chose (its own hyper-connection mixer stays FP16)
    todo = sorted({f for k, f in index["weight_map"].items() if QUANTIZE.search(k) and not k.startswith("mtp.")})
    for name in todo:
        path = out / name
        with safe_open(str(path), framework="pt") as f:
            keys = [k for k in f.keys() if QUANTIZE.search(k) and not k.startswith("mtp.")]  # noqa: SIM118
            if not keys:
                continue
            tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        for key in keys:
            del index["weight_map"][key]
            new = quantize(key.removesuffix(".weight"), tensors.pop(key), device)
            tensors.update({k: v.contiguous() for k, v in new.items()})
            index["weight_map"].update(dict.fromkeys(new, name))
        save_file(tensors, out / (name + ".part"), metadata={"format": "pt"})
        (out / (name + ".part")).rename(path)
        print(f"{name}: quantized {len(keys)} weights", flush=True)
    config_path = out / "config.json"
    config = json.loads(config_path.read_text())
    q = config["quantization_config"]
    q["ignore"] = [n for n in q["ignore"] if n.startswith("mtp.") or not QUANTIZE_IGNORED.search(n)]
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    index["weight_map"] = dict(sorted(index["weight_map"].items()))
    index["metadata"]["total_size"] = sum(p.stat().st_size for p in out.glob("*.safetensors"))
    index_path.write_text(json.dumps(index, indent=2) + "\n")


def main() -> None:
    """Convert the checkpoint given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo", help="Hugging Face model id of the GPTQ checkpoint")
    parser.add_argument("output", type=Path, help="output directory")
    parser.add_argument("--revision", help="revision of the repository")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mtp", action="store_true", help="add the MTP drafter to an existing output directory")
    parser.add_argument("--update", action="store_true",
                        help="quantize the weights that an existing output directory has in BF16 (repo is not used)")
    parser.add_argument("--ple-table", type=Path, metavar="DIR", help="take the FP8 n-gram table from this checkpoint")
    parser.add_argument("--keep", type=re.compile, metavar="REGEX", help="modules to leave in BF16")
    args = parser.parse_args()
    out: Path = args.output
    if args.update:
        update(out, args.device)
        return
    tmp = out / ".download"
    tmp.mkdir(parents=True, exist_ok=True)

    if args.mtp:
        source = Path(hf_hub_download(args.repo, "config.json", revision=args.revision, local_dir=tmp))
        path = Path(hf_hub_download(args.repo, MTP_SHARD, revision=args.revision, local_dir=tmp))
        tensors = convert_mtp(path, args.device)
        save_file(tensors, out / (MTP_OUT + ".part"), metadata={"format": "pt"})
        (out / (MTP_OUT + ".part")).rename(out / MTP_OUT)
        write_config(out, source, mtp=True)
        index = json.loads((out / "model.safetensors.index.json").read_text())
        index["weight_map"].update(dict.fromkeys(tensors, MTP_OUT))
        index["weight_map"] = dict(sorted(index["weight_map"].items()))
        index["metadata"]["total_size"] = sum(p.stat().st_size for p in out.glob("*.safetensors"))
        (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
        shutil.rmtree(tmp)
        size = sum(t.numel() * t.element_size() for t in tensors.values())
        print(f"Wrote {MTP_OUT}: {len(tensors)} tensors, {size / 2**20:.0f} MiB", flush=True)
        return

    cached = bool(constants.HF_HUB_OFFLINE)

    def fetch(name: str) -> Path:
        """The file of the repository: from the cache with HF_HUB_OFFLINE, else downloaded into tmp."""
        return Path(hf_hub_download(args.repo, name, revision=args.revision, local_dir=None if cached else tmp))

    if cached:
        snap = fetch("config.json").parent  # (snapshot_download refuses one without the PLE shard)
        files = [p.relative_to(snap).as_posix() for p in snap.rglob("*") if p.is_file()]
    else:
        files = list_repo_files(args.repo, revision=args.revision)
    for f in files:
        if f.startswith("tokenizer-compat/") or f in (
            "config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json",
            "video_preprocessor_config.json", "LICENSE",
        ):
            shutil.copyfile(fetch(f), out / Path(f).name)
    write_config(out, out / "config.json", keep=args.keep, ple_dtype="float8_e4m3fn" if args.ple_table else None)

    stats = {"quantized": 0, "regrouped": 0, "tiny_scales": 0}
    shards = sorted(f for f in files if re.fullmatch(r"model-\d+-of-\d+\.safetensors", f) and f != PLE_SHARD)
    count = int(shards[0].rsplit("-", 1)[1].removesuffix(".safetensors")) - 1 if shards else 1
    if len(shards) != count:  # e.g. broken links in a copied cache
        parser.error(f"{len(shards)} of the {count} shards besides {PLE_SHARD} found")
    n = 0
    for shard in shards:
        done = out / f".{shard}.done"
        if done.exists():  # converted in an earlier run
            n = int(done.read_text())
            print(f"{shard}: done", flush=True)
            continue
        path = fetch(shard)
        for tensors in convert_shard(path, args.device, stats, args.keep):
            n += 1
            name = f"converted-{n:05d}.safetensors"
            save_file(tensors, out / (name + ".part"), metadata={"format": "pt"})
            (out / (name + ".part")).rename(out / name)
            print(f"{shard} -> {name}: {len(tensors)} tensors", flush=True)
        if not cached:
            path.unlink()
        done.write_text(str(n))
    if args.ple_table:
        print(f"The n-gram table of {args.ple_table}: {len(link_ple_table(args.ple_table, out))} files", flush=True)
    elif not (out / PLE_SHARD).exists():
        path = Path(hf_hub_download(args.repo, PLE_SHARD, revision=args.revision, local_dir=tmp))
        print(f"{PLE_SHARD} to FP16: {bf16_to_fp16_in_place(path)}", flush=True)
        path.rename(out / PLE_SHARD)
    print(f"Regrouped {stats['regrouped']} scales ({stats['tiny_scales']} below FP16's normal range), "
          f"quantized {stats['quantized']} BF16 weights", flush=True)

    weight_map: dict[str, str] = {}
    total = 0
    for p in sorted(out.glob("*.safetensors")):
        with safe_open(str(p), framework="pt") as f:
            weight_map.update(dict.fromkeys(f.keys(), p.name))
        total += p.stat().st_size
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    for p in out.glob(".*.done"):
        p.unlink()
    shutil.rmtree(tmp)
    print(f"Wrote {out}: {total / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
