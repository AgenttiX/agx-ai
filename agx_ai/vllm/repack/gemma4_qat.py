#!/usr/bin/env python3
"""Build a vLLM checkpoint of Gemma 4 26B-A4B or E4B QAT that is bit-exact with Google's Q4_0.

Google's quantization-aware training (QAT) targets ggml's Q4_0: int4 with an fp16 scale per block of 32 weights,
symmetric. That is the same format as compressed-tensors' int4 "pack-quantized" with group size 32, which vLLM runs
with its exllama and gfx906 W4A16 MoE kernels. The checkpoint is built from Google's two QAT repositories:
- every linear weight of the language model (attention, dense MLP and experts) from the Q4_0 GGUF
  `google/gemma-4-26B-A4B-it-qat-q4_0-gguf`, converted without any rounding,
- the norms, routers, embedding and vision tower from `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`, in fp16.
  Only these ~2.5 GB of the 52 GB repository are downloaded, with HTTP range requests.
The embedding and the lm_head are untied, because vLLM cannot use a quantized embedding as the lm_head. Both are
quantized with round-to-nearest (--embed-bits, --lm-head-bits; group size 32 for int4 and 128 for int8), as the
fp16 versions (1.4 GiB each) do not fit. The vision tower stays fp16. Checkpoints built before 2026-10-29 lack its
linear weights; --vision-only adds them to such a checkpoint as a separate file, which vLLM loads with the others.

E4B (--model e4b) also has per-layer embeddings (262144 x 10752, 5.6 GB in fp16), which are quantized like the
embedding (or with --per-layer-embed-bits), and the per-layer input gates and projections, which are Q4_0 in the GGUF.
--rounding mse chooses the scale of each group of the embeddings and the lm_head by the smallest squared error.
Its audio tower and its per-layer model projection stay fp16. The embeddings are downloaded and quantized in row
chunks, so that the per-layer embeddings fit in the RAM of a 16 GB machine.

The ready-made int4 checkpoints of this model on Hugging Face (e.g. cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4) are not
on Google's grid: their quantizer chose other scales, so only 60-70 % of the int4 values are the same (see
../../../vllm-radeon-vii/README.md).

Included as the command repack_gemma4_qat.py in the vLLM image of ../../../vllm, which has torch, numpy, safetensors,
huggingface_hub and compressed-tensors (see its README.md).
"""

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import re
import struct
from typing import Any

# The script runs in the vLLM image, which has these packages; the development environment does not have them.
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32  # pyrefly: ignore[missing-import]
from huggingface_hub import hf_hub_download, hf_hub_url, snapshot_download  # pyrefly: ignore[missing-import]
import numpy as np
import requests
from safetensors.torch import save_file  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]

# Google's QAT repositories per model: (GGUF repository, GGUF file, unquantized repository)
MODELS = {
    "26b-a4b": ("google/gemma-4-26B-A4B-it-qat-q4_0-gguf", "gemma-4-26B_q4_0-it.gguf",
                "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"),
    "e4b": ("google/gemma-4-E4B-it-qat-q4_0-gguf", "gemma-4-E4B_q4_0-it.gguf",
            "google/gemma-4-E4B-it-qat-q4_0-unquantized"),
}
PREFIX = "model.language_model."
GGML_Q4_0 = 2

# GGUF tensor -> HF module, per layer
LINEAR = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "inp_gate": "per_layer_input_gate",  # E4B
    "proj": "per_layer_projection",  # E4B
}
# HF tensors that come from the GGUF instead (only those of the language model: the vision tower has the same names)
FROM_GGUF: re.Pattern[str] = re.compile(
    rf"^{re.escape(PREFIX)}layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj|experts|per_layer_input_gate"
    r"|per_layer_projection)\."
)
# The vision tower's linear weights, which checkpoints built before 2026-10-29 lack: the pattern above matched them too.
VISION_LINEAR: re.Pattern[str] = re.compile(
    r"^model\.vision_tower\..*\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\."
)
VISION_FILE = "vision.safetensors"
# Embeddings that are quantized in row chunks (the per-layer one only in E4B)
EMBEDDINGS = (PREFIX + "embed_tokens.weight", PREFIX + "embed_tokens_per_layer.weight")
CHUNK_ROWS = 8192
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def read_gguf(path: Path) -> dict[str, tuple[list[int], int, np.ndarray]]:
    """Minimal GGUF reader: tensor name -> (dims, ggml type, raw bytes of a Q4_0 tensor)."""
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    buf = memoryview(mm)
    pos = 4

    def rd(fmt: str) -> Any:
        nonlocal pos
        v = struct.unpack_from("<" + fmt, buf, pos)
        pos += struct.calcsize("<" + fmt)
        return v[0]

    def rstr() -> str:
        nonlocal pos
        n = rd("Q")
        s = bytes(buf[pos : pos + n]).decode()
        pos += n
        return s

    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def rval(t: int) -> Any:
        if t == 8:
            return rstr()
        if t == 9:
            at, n = rd("I"), rd("Q")
            return [rval(at) for _ in range(n)]
        return rd(scalar[t])

    assert bytes(buf[:4]) == b"GGUF"
    rd("I")  # version
    n_tensors, n_kv = rd("Q"), rd("Q")
    alignment = 32
    for _ in range(n_kv):
        key = rstr()
        value = rval(rd("I"))
        if key == "general.alignment":
            alignment = int(value)
    infos = []
    for _ in range(n_tensors):
        name = rstr()
        dims = [rd("Q") for _ in range(rd("I"))]
        infos.append((name, dims, rd("I"), rd("Q")))
    base = (pos + alignment - 1) // alignment * alignment
    out = {}
    for name, dims, ggml_type, offset in infos:
        nbytes = int(np.prod(dims)) // 32 * 18 if ggml_type == GGML_Q4_0 else 0
        out[name] = (dims, ggml_type, mm[base + offset : base + offset + nbytes])
    return out


class RemoteSafetensors:
    """The tensors of a safetensors repository on Hugging Face, read with HTTP range requests."""

    def __init__(self, repo: str) -> None:
        self.repo: str = repo
        self.session: requests.Session = requests.Session()
        try:
            index = json.loads(Path(hf_hub_download(repo, "model.safetensors.index.json")).read_text())
            weight_map: dict[str, str] = index["weight_map"]
        except Exception:  # noqa: BLE001 - a single-file checkpoint (E4B) has no index
            weight_map = {}
        self.headers: dict[str, tuple[str, int, dict[str, Any]]] = {}  # shard -> (url, data offset, header)
        self.shard_of: dict[str, str] = {}
        for shard in sorted(set(weight_map.values())) or ["model.safetensors"]:
            url = hf_hub_url(repo, shard)
            n = struct.unpack("<Q", self.get(url, 0, 8))[0]
            header = json.loads(self.get(url, 8, 8 + n))
            header.pop("__metadata__", None)
            self.headers[shard] = (url, 8 + n, header)
            self.shard_of.update(dict.fromkeys(header, shard))

    def get(self, url: str, start: int, end: int) -> bytes:
        """Bytes [start, end) of a file."""
        r = self.session.get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=600)
        r.raise_for_status()
        assert len(r.content) == end - start
        return r.content

    def tensor(self, name: str, rows: tuple[int, int] | None = None) -> torch.Tensor:
        """A tensor (or rows [a, b) of a 2D tensor) in fp16."""
        url, base, header = self.headers[self.shard_of[name]]
        info = header[name]
        start, end = info["data_offsets"]
        shape = list(info["shape"])
        if rows is not None:
            row_bytes = (end - start) // shape[0]
            start, end = start + rows[0] * row_bytes, start + rows[1] * row_bytes
            shape[0] = rows[1] - rows[0]
        t = torch.frombuffer(bytearray(self.get(url, base + start, base + end)), dtype=DTYPES[info["dtype"]])
        return t.reshape(shape).to(torch.float16)

    def shape(self, name: str) -> list[int]:
        """The shape of a tensor."""
        return list(self.headers[self.shard_of[name]][2][name]["shape"])


def fetch_tensors(remote: RemoteSafetensors, keep: Callable[[str], bool]) -> dict[str, torch.Tensor]:
    """The tensors whose names satisfy keep(name), in fp16."""
    out = {name: remote.tensor(name) for name in remote.shard_of if keep(name)}
    print(f"{remote.repo}: {len(out)} tensors", flush=True)
    return out


def fetch_quantized(
    remote: RemoteSafetensors, name: str, module: str, bits: int, rounding: str = "rtn"
) -> dict[str, torch.Tensor]:
    """A 2D tensor quantized in row chunks (bits 16 = fp16), as the tensors of the module."""
    n_rows = remote.shape(name)[0]
    out: dict[str, torch.Tensor] = {}
    for a in range(0, n_rows, CHUNK_ROWS):
        b = min(a + CHUNK_ROWS, n_rows)
        t = remote.tensor(name, (a, b))
        # The groups are within rows, so quantizing and packing by rows gives the same tensors as at once.
        chunk = {f"{module}.weight": t} if bits == 16 else packed(module, *quant_sym(t, bits, rounding), bits)
        for k, v in chunk.items():
            if k.endswith("weight_shape"):
                out[k] = torch.tensor(remote.shape(name), dtype=torch.int64)
                continue
            if k not in out:  # filled in place instead of concatenated, to need the memory only once
                out[k] = torch.empty((n_rows, *v.shape[1:]), dtype=v.dtype)
            out[k][a:b] = v
    print(f"{name} -> {module} ({bits} bits)", flush=True)
    return out


def q4_0_to_int(raw: np.ndarray, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Q4_0 blocks of a [rows, cols] matrix -> (int8 values in -8..7, fp16 scales [rows, cols / 32])."""
    blocks = np.asarray(raw).reshape(rows, cols // 32, 18)
    scales = blocks[:, :, :2].copy().view(np.float16)[..., 0]
    qs = blocks[:, :, 2:]
    # Within a block, the low nibbles hold elements 0-15 and the high nibbles elements 16-31.
    q = np.concatenate([qs & 15, qs >> 4], axis=-1).astype(np.int8) - 8
    return torch.from_numpy(q.reshape(rows, cols)), torch.from_numpy(scales.copy())


def group_size(bits: int) -> int:
    """Quantization group size of the embedding and the lm_head: finer for int4."""
    return 32 if bits == 4 else 128


def quant_sym(w: torch.Tensor, bits: int, rounding: str = "rtn") -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric quantization of the embedding and the lm_head.

    rtn: round-to-nearest with absmax scales. mse: the scale of each group that minimizes its squared error, from
    absmax / d for d between qmax and 1.25 (qmax + 1) (clipping the outliers, and using -2^(bits-1) for a negative
    absmax, like ggml's Q4_0), followed by a least-squares refit of the scale to the chosen integers.
    """
    group = group_size(bits)
    out_f, in_f = w.shape
    qmax = 2 ** (bits - 1) - 1
    b = w.float().reshape(out_f, in_f // group, group)
    amax = b.abs().amax(dim=-1, keepdim=True)
    amax = torch.where(amax == 0, torch.ones_like(amax), amax)

    def fit(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = s.half().float()
        q = torch.clamp(torch.round(b / s), -qmax - 1, qmax)
        return s, q, (b - q * s).square().sum(dim=-1, keepdim=True)

    s, q, err = fit(amax / qmax)
    if rounding == "mse":
        for d in torch.linspace(qmax, 1.25 * (qmax + 1), 24)[1:].tolist():
            s2, q2, err2 = fit(amax / d)
            better = err2 < err
            s, q, err = torch.where(better, s2, s), torch.where(better, q2, q), torch.where(better, err2, err)
        # The least-squares scale for the chosen integers, and the integers for that scale
        qq = q.square().sum(dim=-1, keepdim=True)
        ls = torch.where(qq > 0, (b * q).sum(dim=-1, keepdim=True) / qq.clamp(min=1), s)
        s2, q2, err2 = fit(torch.where(ls > 0, ls, s))
        better = err2 < err
        s, q = torch.where(better, s2, s), torch.where(better, q2, q)
    return q.reshape(out_f, in_f).to(torch.int8), s.squeeze(-1).to(torch.float16)


def packed(name: str, q: torch.Tensor, s: torch.Tensor, bits: int) -> dict[str, torch.Tensor]:
    """The compressed-tensors pack-quantized tensors of a module from its integer values and scales."""
    return {
        f"{name}.weight_packed": pack_to_int32(q, bits),
        f"{name}.weight_scale": s,
        f"{name}.weight_shape": torch.tensor(list(q.shape), dtype=torch.int64),
    }


def group_args(bits: int, group: int, targets: list[str]) -> dict[str, Any]:
    """A config group of the compressed-tensors quantization config: symmetric int weights, no activations."""
    return {
        "format": "pack-quantized",
        "input_activations": None,
        "output_activations": None,
        "targets": targets,
        "weights": {
            "actorder": None,
            "block_structure": None,
            "dynamic": False,
            "group_size": group,
            "num_bits": bits,
            "observer": "minmax",
            "observer_kwargs": {},
            "strategy": "group",
            "symmetric": True,
            "type": "int",
        },
    }


def main() -> None:
    """Build the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="output model directory")
    parser.add_argument("--model", default="26b-a4b", choices=list(MODELS))
    parser.add_argument("--lm-head-bits", type=int, default=4, choices=[4, 8])
    parser.add_argument("--embed-bits", type=int, default=4, choices=[4, 8, 16], help="16 = keep fp16")
    parser.add_argument("--shard-gib", type=float, default=2.0,
                        help="write the checkpoint in shards of about this size, so that the RAM holds only one shard "
                        "(~10 GiB of RAM in total instead of ~30 GiB)")
    parser.add_argument("--per-layer-embed-bits", type=int, choices=[4, 8, 16],
                        help="E4B's per-layer embeddings (default: --embed-bits)")
    parser.add_argument("--rounding", default="rtn", choices=["rtn", "mse"],
                        help="of the embeddings and the lm_head: round-to-nearest with absmax scales, or the scales "
                             "with the smallest squared error")
    parser.add_argument("--vision-only", action="store_true",
                        help=f"only add the vision tower's linear weights to an existing checkpoint ({VISION_FILE})")
    args = parser.parse_args()
    gguf_repo, gguf_file, hf_repo = MODELS[args.model]
    remote = RemoteSafetensors(hf_repo)

    if args.vision_only:
        tensors = fetch_tensors(remote, lambda n: bool(VISION_LINEAR.search(n)))
        save_file(tensors, args.out / VISION_FILE, metadata={"format": "pt"})
        print(f"Wrote {args.out / VISION_FILE}: {len(tensors)} tensors")
        return

    gguf = read_gguf(Path(hf_hub_download(gguf_repo, gguf_file)))
    args.out.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    shard_files: list[str] = []
    total_bytes = 0

    def flush(force: bool = False) -> None:
        """Write the tensors collected so far as the next shard once they reach --shard-gib."""
        nonlocal tensors, total_bytes
        nbytes = sum(t.numel() * t.element_size() for t in tensors.values())
        if not tensors or (not force and nbytes < args.shard_gib * 2**30):
            return
        shard = f"model-{len(shard_files) + 1:05d}.safetensors"
        save_file(tensors, args.out / shard, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tensors, shard))
        shard_files.append(shard)
        total_bytes += nbytes
        tensors = {}

    # Linear weights of the language model from the GGUF
    n_layers = 1 + max(int(m.group(1)) for n in gguf if (m := re.match(r"blk\.(\d+)\.", n)))
    for i in range(n_layers):
        layer = f"{PREFIX}layers.{i}."
        for g, hf in LINEAR.items():
            name = f"blk.{i}.{g}.weight"
            if name not in gguf:  # the full-attention layers have no attn_v (attention_k_eq_v)
                continue
            (cols, rows), ggml_type, raw = gguf[name]
            assert ggml_type == GGML_Q4_0, name
            tensors.update(packed(layer + hf, *q4_0_to_int(raw, rows, cols), 4))
        if f"blk.{i}.ffn_gate_up_exps.weight" not in gguf:  # E4B has no experts
            print(f"GGUF layer {i}", flush=True)
            continue
        (cols, rows2, n_exp), ggml_type, raw = gguf[f"blk.{i}.ffn_gate_up_exps.weight"]
        assert ggml_type == GGML_Q4_0
        q, s = q4_0_to_int(raw, n_exp * rows2, cols)
        inter = rows2 // 2  # each expert's rows are [gate; up]
        for e in range(n_exp):
            r = e * rows2
            tensors.update(packed(f"{layer}experts.{e}.gate_proj", q[r : r + inter], s[r : r + inter], 4))
            tensors.update(packed(f"{layer}experts.{e}.up_proj", q[r + inter : r + rows2], s[r + inter : r + rows2], 4))
        (cols, rows, n_exp), ggml_type, raw = gguf[f"blk.{i}.ffn_down_exps.weight"]
        assert ggml_type == GGML_Q4_0
        q, s = q4_0_to_int(raw, n_exp * rows, cols)
        for e in range(n_exp):
            r = e * rows
            tensors.update(packed(f"{layer}experts.{e}.down_proj", q[r : r + rows], s[r : r + rows], 4))
        print(f"GGUF layer {i}", flush=True)
        flush()

    # Everything else from the unquantized QAT checkpoint
    tensors.update(fetch_tensors(remote, lambda n: not FROM_GGUF.search(n) and n not in EMBEDDINGS))
    flush(force=True)
    # The embeddings and the lm_head in files of their own, so that only one of them is in memory at a time. They are
    # listed in the index too: with an index, vLLM loads only the files that it lists.
    per_layer_bits = args.per_layer_embed_bits or args.embed_bits
    embeds = [(n, n.removesuffix(".weight"), bits)
              for n, bits in zip(EMBEDDINGS, (args.embed_bits, per_layer_bits), strict=True) if n in remote.shard_of]
    for name, module, bits in [*embeds, (EMBEDDINGS[0], "lm_head", args.lm_head_bits)]:
        part = fetch_quantized(remote, name, module, bits, args.rounding)
        file = f"{module.rsplit('.', 1)[-1]}.safetensors"
        save_file(part, args.out / file, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(part, file))
        total_bytes += sum(t.numel() * t.element_size() for t in part.values())
        del part
    index = {"metadata": {"total_size": total_bytes}, "weight_map": dict(sorted(weight_map.items()))}
    (args.out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

    src = Path(snapshot_download(hf_repo, allow_patterns=["*.json", "*.jinja", "*.model", "*.txt"]))
    for p in src.iterdir():
        if p.is_file() and p.name not in ("config.json", "model.safetensors.index.json"):
            (args.out / p.name).write_bytes(p.read_bytes())
    config = json.loads((src / "config.json").read_text())
    config["dtype"] = config["text_config"]["dtype"] = "float16"  # gfx906 has no native bf16
    config["tie_word_embeddings"] = config["text_config"]["tie_word_embeddings"] = False
    groups = {
        "group_0": group_args(4, 32, ["Linear"]),
        "group_lm_head": group_args(args.lm_head_bits, group_size(args.lm_head_bits), ["re:.*lm_head$"]),
    }
    if args.embed_bits == per_layer_bits != 16:
        groups["group_embed"] = group_args(args.embed_bits, group_size(args.embed_bits),
                                           ["re:.*embed_tokens$", "re:.*embed_tokens_per_layer$"])
    else:
        if args.embed_bits != 16:
            groups["group_embed"] = group_args(args.embed_bits, group_size(args.embed_bits), ["re:.*embed_tokens$"])
        if per_layer_bits != 16:
            groups["group_embed_per_layer"] = group_args(per_layer_bits, group_size(per_layer_bits),
                                                         ["re:.*embed_tokens_per_layer$"])
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "config_groups": groups,
        "ignore": ["re:.*vision_tower.*", "re:.*embed_vision.*", "re:.*router.*", "re:.*audio_tower.*",
                   "re:.*embed_audio.*", "re:.*per_layer_model_projection.*"],
        "kv_cache_scheme": None,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote {args.out}: {len(shard_files)} shards and {len(embeds) + 1} embedding files, "
          f"{total_bytes / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
