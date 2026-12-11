r"""Quantize the MTP experts of a compressed-tensors W4A16 Qwen4-35B-A3B checkpoint to int4, for vLLM on a 24 GB GPU.

processreap/Qwen4-35B-A3B-W4A16 (GPTQ, int4 experts) copies the MTP head unchanged from the original checkpoint: its
256 experts are BF16 tensors in the packed 3-D layout of transformers (``mtp.layers.0.mlp.experts.gate_up_proj``
[256, 1024, 2048] and ``down_proj`` [256, 2048, 512], 1.6 GB). The quantization config does not list them as
ignored, so vLLM gives the drafter's experts the int4 method of the main model and fails to load the BF16 tensors;
and in BF16 they would take 1.6 GB of VRAM. This writes them per expert in the layout of the main model's experts
(``experts.N.{gate,up,down}_proj.weight_packed`` / ``weight_scale`` / ``weight_shape``, int4 symmetric, group
size 128, pack-quantized), with round-to-nearest and, per group, the clipping ratio of the scale that minimizes the
squared error (as llm-compressor's MSE observer does). The other MTP tensors are copied unchanged (the config already
lists them as ignored).

The output is a checkpoint directory of absolute symlinks into the Hugging Face cache, with a new
``model_mtp.safetensors`` and index, so it takes only ~0.45 GB. Mount the cache at the same path in the container.
Runs in a vLLM image (torch and safetensors), from the root of the repository:

    docker run --rm -v ~/.cache:/home/mika/.cache -v $PWD:/work -w /work --entrypoint python3 \
        ghcr.io/agenttix/agx-ai/vllm-qwen4:latest -m agx_ai.vllm.quantize.qwen4_mtp_experts \
        processreap/Qwen4-35B-A3B-W4A16 /home/mika/.cache/vllm-models/Qwen4-35B-A3B-W4A16-mtp-int4

``--lm-head-int8`` also quantizes the lm_head to int8, and ``--hc-bits 8`` the mixing projections of the
hyper-connections (0.64 GB in BF16, -0.31 GiB of VRAM; ~4 % slower generation, as Marlin is slower than cuBLAS on
these small matrices, so only the 262144-token variant uses it). Both need ``../../../vllm-rtx3090-qwen4/qwen4.patch``.
``--hc-bits 4`` loads too, but changed the answers far beyond the noise (mean KLD 0.71).

For vLLM on an iGPU that shares 32 GB of RAM (../../../vllm-l14), ``--lm-head-int4`` quantizes the lm_head to int4
(groups of 128) instead, and ``--ple-file`` leaves the PLE n-gram table (41 GB in BF16, the only tensors of its shard)
out of the index and links its file as ``ple-table.safetensors``, which vllm-intel reads through a memory map
(agx_ai/vllm/intel/qwen4_ple.py) instead of loading it.

``--mtp-from Qwen/Qwen4-35B-A3B`` takes the BF16 MTP head from the original checkpoint instead of the W4A16 one's
copy, e.g. after Qwen's update of the MTP weights of 2026-12-07 (the main model unchanged); only its shards with the
``mtp.*`` tensors (00031-00033) need to be downloaded.

``--verify`` first checks the packing against an expert of the main model: unpacking and repacking it must give the
same int32 words.
"""

import argparse
import json
import os
from pathlib import Path
import re

from safetensors import safe_open  # pyrefly: ignore[missing-import]
from safetensors.torch import save_file  # pyrefly: ignore[missing-import]

# The module runs in a vLLM image; the development environment does not have torch.
import torch  # pyrefly: ignore[missing-import]

INDEX = "model.safetensors.index.json"
CONFIG = "config.json"
MTP_FILE = "model_mtp.safetensors"
PLE_FILE = "ple-table.safetensors"
GROUP_SIZE = 128
# The new shard of the quantized mixing projections of the hyper-connections (--hc-bits).
HC_FILE = "model-hc.safetensors"
# The mixing projections of the hyper-connections (BF16 in the checkpoint, 0.64 GB on the GPU): the low-rank down and
# up projections and the injection projection, which vLLM merges with the down projection.
HC_PATTERN: re.Pattern[str] = re.compile(
    r"hyper_connection(_mixer)?\.(input_mix_weight_down|input_mix_weight_up|block_inject_weight)$"
)
# The target of their config group: vLLM's packing of the merged down and injection projection also lists a padding
# component, and a merged layer matches a group only if all its components do.
HC_TARGET = (
    r"re:.*hyper_connection(_mixer)?\.(input_mix_weight_down|input_mix_weight_up|block_inject_weight|_input_mix_padding)$"
)
# Clipping ratios of the scale tried per group (1 = the group's absolute maximum maps to the largest level).
CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)


def hf_snapshot(model: str) -> Path:
    """The local directory of a model: a path as is, or the newest snapshot of a model id in the Hugging Face cache.

    :param model: a directory or a Hugging Face model id (``org/name``), which must already be downloaded
    :return: the directory
    """
    path = Path(model).expanduser()
    if path.is_dir():
        return path
    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    snapshots = cache / f"models--{model.replace('/', '--')}" / "snapshots"
    return max(snapshots.iterdir(), key=lambda p: p.stat().st_mtime)


def pack_int(q: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Pack signed integers of shape [rows, cols] into int32 words [rows, cols * bits / 32] as compressed-tensors does.

    The values are offset by 2^(bits - 1) to unsigned values, and value i of each word goes to bits i x bits and up.

    :param q: the values in [-2^(bits - 1), 2^(bits - 1) - 1] (any integer dtype)
    :param bits: 4 or 8
    :return: the packed words
    """
    per_word = 32 // bits
    u = (q.to(torch.int64) + (1 << (bits - 1))).reshape(q.shape[0], -1, per_word)
    shifts = torch.arange(0, 32, bits, dtype=torch.int64)
    words = (u << shifts).sum(dim=-1)
    # Two's complement of the 32-bit words.
    words = torch.where(words >= 2**31, words - 2**32, words)
    return words.to(torch.int32)


def unpack_int(words: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """The inverse of :func:`pack_int`.

    :param words: the packed int32 words
    :param bits: 4 or 8
    :return: the values [rows, cols] as int8
    """
    w = words.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(0, 32, bits, dtype=torch.int64)
    u = (w.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)
    return (u - (1 << (bits - 1))).reshape(words.shape[0], -1).to(torch.int8)


def quantize(w: torch.Tensor, bits: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize matrices [..., out, in] symmetrically with one scale per group of 128 inputs.

    For int4, the clipping ratio of the scale that minimizes the squared error is chosen per group; for int8, the
    group's absolute maximum maps to the largest level.

    :param w: the weights
    :param bits: 4 or 8
    :return: the values [..., out, in] (int8) and the scales [..., out, in / 128] (BF16)
    """
    qmax = (1 << (bits - 1)) - 1
    g = w.float().reshape(*w.shape[:-1], -1, GROUP_SIZE)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    best_q = best_scale = best_err = None
    for ratio in CLIP_RATIOS if bits == 4 else (1.0,):
        # The scale is rounded to BF16 first, as it is stored and used in BF16. compressed-tensors divides the range
        # by qmax + 0.5 (7.5 for int4); for int8 by qmax, so that the maximum is not clipped.
        scale = (amax * ratio / (qmax + 0.5 if bits == 4 else qmax)).to(torch.bfloat16).float()
        q = (g / scale).round().clamp(-qmax - 1, qmax)
        err = ((q * scale - g) ** 2).sum(dim=-1, keepdim=True)
        if best_err is None:
            best_q, best_scale, best_err = q, scale, err
        else:
            better = err < best_err
            best_q = torch.where(better, q, best_q)
            best_scale = torch.where(better, scale, best_scale)
            best_err = torch.minimum(err, best_err)
    assert best_q is not None
    assert best_scale is not None
    return best_q.reshape(w.shape).to(torch.int8), best_scale.squeeze(-1).to(torch.bfloat16)


def relative_error(w: torch.Tensor, q: torch.Tensor, scale: torch.Tensor) -> tuple[float, float]:
    """The squared error of the dequantized weights and the squared norm of the weights.

    :param w: the weights [..., out, in]
    :param q: their quantized values
    :param scale: their scales
    :return: the sums of the squared errors and of the squared weights
    """
    deq = (q.float().reshape(*q.shape[:-1], -1, GROUP_SIZE) * scale.float().unsqueeze(-1)).reshape(w.shape)
    return ((deq - w.float()) ** 2).sum().item(), (w.float() ** 2).sum().item()


def quantized_tensors(name: str, w: torch.Tensor, bits: int) -> tuple[dict[str, torch.Tensor], float, float]:
    """The compressed-tensors tensors of a quantized matrix (pack-quantized, symmetric, groups of 128).

    :param name: the module name (without ``.weight``)
    :param w: the weights [out, in]
    :param bits: 4 or 8
    :return: the tensors by name, and the squared error and squared norm of the weights
    """
    q, scale = quantize(w, bits=bits)
    err, ref = relative_error(w, q, scale)
    return {
        f"{name}.weight_packed": pack_int(q, bits=bits),
        f"{name}.weight_scale": scale,
        f"{name}.weight_shape": torch.tensor(list(w.shape), dtype=torch.int64),
    }, err, ref


def config_group(targets: list[str], bits: int) -> dict:
    """A config group of compressed-tensors for symmetric integer weights in groups of 128.

    :param targets: the module names or ``re:`` patterns
    :param bits: 4 or 8
    :return: the group
    """
    return {
        "format": "pack-quantized",
        "input_activations": None,
        "output_activations": None,
        "targets": targets,
        "weights": {
            "actorder": None, "dynamic": False, "group_size": GROUP_SIZE, "num_bits": bits, "observer": "minmax",
            "strategy": "group", "symmetric": True, "type": "int",
        },
    }


def verify_packing(snapshot: Path, index: dict) -> None:
    """Check that unpacking and repacking an expert of the main model gives the same words.

    :param snapshot: the checkpoint directory
    :param index: its safetensors index
    """
    # The first expert tensor in a shard that exists (e.g. while the others are still downloading).
    name = next(
        n for n, file in sorted(index["weight_map"].items())
        if re.search(r"mlp\.experts\.\d+\.gate_proj\.weight_packed$", n) and (snapshot / file).exists()
    )
    with safe_open(snapshot / index["weight_map"][name], "pt") as f:
        words = f.get_tensor(name)
    assert torch.equal(pack_int(unpack_int(words)), words), "the packing differs from the checkpoint's"
    print(f"Packing verified on {name} {tuple(words.shape)}")


def mtp_tensors(snapshot: Path, mtp_from: str | None) -> list[tuple[str, torch.Tensor]]:
    """The BF16 tensors of the MTP head: those of the W4A16 checkpoint, or those of another checkpoint.

    :param snapshot: the W4A16 checkpoint directory (the MTP head in its ``model_mtp.safetensors``)
    :param mtp_from: another checkpoint with the same MTP tensor names (e.g. ``Qwen/Qwen4-35B-A3B``, whose MTP head
        was updated on 2026-12-07); only the shards that hold its ``mtp.*`` tensors need to be downloaded
    :return: the tensors by name, in the order of the W4A16 checkpoint
    """
    with safe_open(snapshot / MTP_FILE, "pt") as f:
        names = list(f.keys())
        if mtp_from is None:
            return [(name, f.get_tensor(name)) for name in names]
    source = hf_snapshot(mtp_from)
    weight_map = json.loads((source / INDEX).read_text())["weight_map"]
    source_names = {n for n in weight_map if n.startswith("mtp.")}
    if source_names != set(names):
        raise SystemExit(f"the MTP tensors of {mtp_from} differ: {sorted(source_names ^ set(names))[:5]}")
    tensors = []
    for name in names:
        with safe_open(source / weight_map[name], "pt") as f:
            tensors.append((name, f.get_tensor(name).to(torch.bfloat16)))
    return tensors


def main() -> None:
    """Write the checkpoint directory with the int4 MTP experts."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="the W4A16 checkpoint: a directory or a model id in the Hugging Face cache")
    parser.add_argument("output", type=Path, help="the new checkpoint directory")
    parser.add_argument("--verify", action="store_true", help="check the packing against the main model's experts")
    head = parser.add_mutually_exclusive_group()
    head.add_argument("--lm-head-int8", action="store_true",
                      help="also quantize the lm_head to int8 (group size 128): 0.5 instead of 1 GB of VRAM; "
                           "needs the lm_head patch of ../../../vllm-rtx3090-qwen4/qwen4.patch")
    head.add_argument("--lm-head-int4", action="store_true",
                      help="also quantize the lm_head to int4 (group size 128, the best clipping per group): 0.27 GB")
    parser.add_argument("--ple-file", action="store_true",
                        help=f"leave the PLE table's shard out of the index and link it as {PLE_FILE} (vllm-intel)")
    parser.add_argument("--hc-bits", type=int, choices=(4, 8),
                        help="also quantize the mixing projections of the hyper-connections (0.64 GB in BF16) to this "
                             "many bits (groups of 128); needs the hyper-connection patch of qwen4.patch, which also "
                             "skips the BF16 originals that stay in the linked shards")
    parser.add_argument("--mtp-from", metavar="MODEL",
                        help="take the BF16 MTP head from this checkpoint (a directory or a downloaded model id, e.g. "
                             "Qwen/Qwen4-35B-A3B after its MTP update) instead of the W4A16 checkpoint's copy")
    args = parser.parse_args()

    snapshot = hf_snapshot(args.model)
    index = json.loads((snapshot / INDEX).read_text())
    if args.verify:
        verify_packing(snapshot, index)

    out: dict[str, torch.Tensor] = {}
    sq_err = sq_ref = 0.0
    mtp = dict(mtp_tensors(snapshot, args.mtp_from))
    for name, tensor in mtp.items():
        if args.hc_bits and HC_PATTERN.search(name.removesuffix(".weight")):
            continue  # quantized below with those of the main model
        if name.endswith("mlp.experts.gate_up_proj"):
            # [experts, 2 x intermediate, hidden]: the gate projection first, then the up projection.
            prefix = name.removesuffix("gate_up_proj")
            inter = tensor.shape[1] // 2
            parts = {"gate_proj": tensor[:, :inter], "up_proj": tensor[:, inter:]}
        elif name.endswith("mlp.experts.down_proj"):
            prefix = name.removesuffix("down_proj")
            parts = {"down_proj": tensor}
        else:
            out[name] = tensor
            continue
        for proj, w in parts.items():
            q, scale = quantize(w)
            err, ref = relative_error(w, q, scale)
            sq_err += err
            sq_ref += ref
            for e in range(w.shape[0]):
                base = f"{prefix}{e}.{proj}"
                out[f"{base}.weight_packed"] = pack_int(q[e])
                out[f"{base}.weight_scale"] = scale[e].contiguous()
                out[f"{base}.weight_shape"] = torch.tensor(list(w.shape[1:]), dtype=torch.int64)
    print(f"MTP experts: relative error of the weights {(sq_err / sq_ref) ** 0.5:.4f}")

    config = json.loads((snapshot / CONFIG).read_text())
    filtered_shards: dict[str, dict[str, torch.Tensor]] = {}
    if args.lm_head_int8 or args.lm_head_int4:
        bits = 8 if args.lm_head_int8 else 4
        name = "lm_head.weight"
        with safe_open(snapshot / index["weight_map"][name], "pt") as f:
            w = f.get_tensor(name)
        tensors, err, ref = quantized_tensors("lm_head", w, bits=bits)
        print(f"lm_head: int{bits}, relative error of the weights {(err / ref) ** 0.5:.4f}")
        out.update(tensors)
        # vLLM reads all tensors of each shard, not only those in the index, so the shard of the BF16 lm_head is
        # replaced by a copy without it (the other tensors of that shard are small).
        lm_head_shard = index["weight_map"].pop(name)
        with safe_open(snapshot / lm_head_shard, "pt") as f:
            filtered_shards[lm_head_shard] = {k: f.get_tensor(k) for k in f.keys() if k != name}  # noqa: SIM118
        quant = config["quantization_config"]
        quant["ignore"] = [x for x in quant["ignore"] if x != "lm_head"]
        quant["config_groups"]["group_lm_head"] = config_group(["re:.*lm_head$"], bits=bits)
    hc_out: dict[str, torch.Tensor] = {}
    if args.hc_bits:
        sq_err = sq_ref = 0.0
        names = [n for n in index["weight_map"] if n.endswith(".weight") and HC_PATTERN.search(n[: -len(".weight")])]
        by_file: dict[str, list[str]] = {}
        for name in names:
            by_file.setdefault(index["weight_map"][name], []).append(name)
        for file, file_names in sorted(by_file.items()):
            with safe_open(snapshot / file, "pt") as f:
                for name in file_names:
                    # The MTP head's own from --mtp-from, if given.
                    w = mtp[name] if name in mtp else f.get_tensor(name)
                    tensors, err, ref = quantized_tensors(name.removesuffix(".weight"), w, args.hc_bits)
                    hc_out.update(tensors)
                    sq_err += err
                    sq_ref += ref
                    # The BF16 tensor stays in its shard (the MTP shard is rewritten above): qwen4.patch skips it.
                    del index["weight_map"][name]
        error = (sq_err / sq_ref) ** 0.5
        print(f"Hyper-connections: {len(names)} projections, relative error of the weights {error:.4f}")
        quant = config["quantization_config"]
        quant["ignore"] = [x for x in quant["ignore"] if not HC_PATTERN.search(x)]
        quant["config_groups"]["group_hyper_connection"] = config_group([HC_TARGET], args.hc_bits)
    ple_shards: set[str] = set()
    if args.ple_file:
        ple_shards = {f for n, f in index["weight_map"].items() if "ngram_embedding.shard_" in n}
        others = {n for n, f in index["weight_map"].items() if f in ple_shards and "ngram_embedding.shard_" not in n}
        if len(ple_shards) != 1 or others:
            raise SystemExit(f"the PLE table is not alone in one shard: {sorted(ple_shards)}, {sorted(others)[:5]}")
        index["weight_map"] = {n: f for n, f in index["weight_map"].items() if f not in ple_shards}

    args.output.mkdir(parents=True, exist_ok=True)
    for entry in snapshot.iterdir():
        if entry.name in (INDEX, MTP_FILE, CONFIG, HC_FILE, *filtered_shards):
            continue
        if entry.name in ple_shards:
            link = args.output / PLE_FILE
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(entry.resolve())
            continue
        link = args.output / entry.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(entry.resolve())
    save_file(out, str(args.output / MTP_FILE), metadata={"format": "pt"})
    (args.output / HC_FILE).unlink(missing_ok=True)
    if hc_out:
        save_file(hc_out, str(args.output / HC_FILE), metadata={"format": "pt"})
    for shard, tensors in filtered_shards.items():
        (args.output / shard).unlink(missing_ok=True)
        save_file(tensors, str(args.output / shard), metadata={"format": "pt"})
    (args.output / CONFIG).unlink(missing_ok=True)
    (args.output / CONFIG).write_text(json.dumps(config, indent=2))
    weight_map = {k: v for k, v in index["weight_map"].items() if v != MTP_FILE}
    weight_map.update(dict.fromkeys(out, MTP_FILE))
    weight_map.update(dict.fromkeys(hc_out, HC_FILE))
    total = sum(t.numel() * t.element_size() for t in out.values())
    print(f"Wrote {len(out)} tensors ({total / 1e9:.2f} GB) to {args.output}")
    (args.output / INDEX).write_text(json.dumps({"metadata": index.get("metadata", {}), "weight_map": weight_map}))


if __name__ == "__main__":
    main()
