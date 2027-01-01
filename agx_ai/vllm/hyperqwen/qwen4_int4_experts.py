"""Swap the routed experts of HyperQwen's Qwen4-35B-A3B checkpoint for int4 ones from a compressed-tensors checkpoint.

HyperQwen's ``qwen4/scripts/int4_experts.py`` (https://github.com/syv-ai/HyperQwen, Apache-2.0) does this from a
GPTQ checkpoint (``qweight``/``qzeros``/``scales``). This is the same conversion from compressed-tensors'
``pack-quantized`` format, e.g. processreap/Qwen4-35B-A3B-W4A16 (4 bits, symmetric, group size 128, no ``g_idx``),
which ``../../../vllm-rtx3090/qwen4.md`` serves. Per expert projection:

  weight       = weight_packed   int32 [out, in/8]: value k of a row at bits 4*(k%8), stored as q+8 (uint4b8)
  weight_scale = weight_scale    bf16 [out, in/group_size]

which is ModelOpt's INT4_PB_WO layout as HyperQwen's loader takes it (the GPTQ ``qweight`` is the transpose of the
same packing). Every other tensor and file of SRC is kept: shards without routed experts, the n-gram table, the GDN
sidecar and the MTP layer (its experts stay in their format) are hardlinked. DST must not exist yet and must be on
SRC's filesystem; a run that fails removes it. Run it in the HyperQwen Qwen4 image (torch, safetensors):

    python qwen4_int4_experts.py SRC CT DST
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any

from safetensors import safe_open  # pyrefly: ignore[missing-import]
from safetensors.torch import save_file  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]

# The routed experts of the target only: mtp.layers.0.mlp.experts keeps its own format.
EXPERT: re.Pattern[str] = re.compile(
    r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.(\w+)$"
)
REWRITTEN = {"config.json", "hf_quant_config.json", "model.safetensors.index.json"}


class Shards:
    """Lazy access to the tensors of a sharded safetensors checkpoint."""

    def __init__(self, d: Path) -> None:
        self.d: Path = d
        self.map: dict[str, str] = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
        self.h: dict[str, Any] = {}

    def get(self, k: str) -> torch.Tensor:
        """The tensor ``k``."""
        f = self.map[k]
        if f not in self.h:
            self.h[f] = safe_open(self.d / f, "pt")
        return self.h[f].get_tensor(k)


def ct_group_size(d: Path) -> int:
    """The group size of the int4 Linear layers of a compressed-tensors checkpoint, after checking the format."""
    cfg = json.loads((d / "config.json").read_text())
    q = cfg.get("quantization_config") or cfg.get("text_config", {}).get("quantization_config") or {}
    if q.get("format") != "pack-quantized":
        raise SystemExit(f"need a compressed-tensors pack-quantized checkpoint, got format {q.get('format')!r}")
    for g in q.get("config_groups", {}).values():
        w = g.get("weights") or {}
        if "Linear" in g.get("targets", []):
            if w.get("num_bits") != 4 or not w.get("symmetric") or w.get("strategy") != "group":
                raise SystemExit(f"need 4-bit symmetric group quantization of the Linear layers, got {w}")
            if w.get("actorder") not in (None, "static", "weight"):
                raise SystemExit(f"actorder {w.get('actorder')!r} reorders the groups")
            if w.get("group_size") not in (32, 64, 128):  # what Marlin's MoE kernel takes
                raise SystemExit(f"group_size {w.get('group_size')}: Marlin takes 32, 64 or 128")
            return int(w["group_size"])
    raise SystemExit("no config group targets the Linear layers")


def main() -> None:
    """Convert SRC into DST with the experts of CT."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="HyperQwen's checkpoint (NVFP4 experts)")
    ap.add_argument("ct", help="the compressed-tensors checkpoint with int4 experts")
    ap.add_argument("dst", help="the new checkpoint (must not exist)")
    a = ap.parse_args()
    src_dir, ct_dir, dst_dir = Path(a.src), Path(a.ct), Path(a.dst)

    def load_json(name: str) -> Any:
        path = src_dir / name
        return json.loads(path.read_text()) if path.exists() else None

    def save_json(obj: Any, name: str) -> None:
        (dst_dir / name).write_text(json.dumps(obj, indent=2))

    hq, cfg = load_json("hf_quant_config.json"), load_json("config.json")
    cq = cfg.get("quantization_config") or cfg.get("text_config", {}).get("quantization_config") or {}
    qmaps = [
        m
        for m in (
            (hq.get("quantization") or hq).get("quantized_layers") if hq else None,
            (cq.get("quantization") or cq).get("quantized_layers"),
        )
        if m is not None
    ]
    if not qmaps:
        raise SystemExit("SRC declares no quantized_layers in hf_quant_config.json or config.json")
    gs = ct_group_size(ct_dir)
    src, ct = Shards(src_dir), Shards(ct_dir)
    projections = {
        (m.group(1), int(m.group(3)), m.group(4)): f
        for k, f in src.map.items()
        if (m := EXPERT.match(k)) and m.group(5) == "weight"
    }
    if not projections:
        raise SystemExit("no routed expert weights (model.language_model.layers.N.mlp.experts.E.*_proj.weight) in SRC")
    missing = [
        f"{lay}.{e}.{p}_proj.{t}"
        for lay, e, p in projections
        for t in ("weight_packed", "weight_scale", "weight_shape")
        if f"{lay}.{e}.{p}_proj.{t}" not in ct.map
    ]
    if missing:
        raise SystemExit(f"CT lacks {len(missing)} expert tensors, e.g. {missing[:3]}")
    if any(k.endswith("g_idx") for k in ct.map):
        raise SystemExit("CT has g_idx tensors (act-order)")
    dst_dir.mkdir()  # fails if DST exists: no stale files, no writing over SRC

    def int4_expert(base: str, out: int, inp: int) -> tuple[torch.Tensor, torch.Tensor]:
        wp, sc, shape = (ct.get(f"{base}.{s}") for s in ("weight_packed", "weight_scale", "weight_shape"))
        if (
            shape.tolist() != [out, inp]
            or wp.dtype != torch.int32
            or tuple(wp.shape) != (out, inp // 8)
            or tuple(sc.shape) != (out, inp // gs)
        ):
            raise SystemExit(
                f"{base}: weight_packed {tuple(wp.shape)} / weight_scale {tuple(sc.shape)} / shape "
                f"{shape.tolist()} do not match [{out}, {inp}] at group {gs}"
            )
        return wp.contiguous(), sc.contiguous().to(torch.bfloat16)

    def convert() -> tuple[dict[str, str], set[str]]:
        weight_map = dict(src.map)
        by_file: dict[str, list[str]] = {}
        for k, f in src.map.items():
            by_file.setdefault(f, []).append(k)
        for f in sorted(by_file):
            experts = sorted(p for p, pf in projections.items() if pf == f)
            others = [k for k in by_file[f] if not EXPERT.match(k)]
            for k in by_file[f]:
                if EXPERT.match(k):
                    del weight_map[k]
            if not experts and len(others) == len(by_file[f]):
                (dst_dir / f).hardlink_to(src_dir / f)
                continue
            out = {k: src.get(k) for k in others}
            for layer, e, proj in experts:
                base = f"{layer}.{e}.{proj}_proj"
                w = src.get(f"{base}.weight")
                if w.dtype != torch.uint8:
                    raise SystemExit(f"{base}.weight is {w.dtype}: SRC's experts must be NVFP4 (uint8)")
                o, i2 = w.shape
                out[f"{base}.weight"], out[f"{base}.weight_scale"] = int4_expert(base, o, i2 * 2)
                weight_map[f"{base}.weight"] = weight_map[f"{base}.weight_scale"] = f
            if out:
                save_file(out, str(dst_dir / f), metadata={"format": "pt"})
            print(f"{f}: {len(experts)} expert projections -> INT4_PB_WO g{gs}", flush=True)
        return weight_map, set(by_file)

    try:
        weight_map, shard_files = convert()
    except BaseException:
        shutil.rmtree(dst_dir)
        raise
    layers = {layer for layer, _, _ in projections}

    for s in src_dir.iterdir():
        if s.name in REWRITTEN or s.name in shard_files:
            continue
        if s.is_dir():
            shutil.copytree(s, dst_dir / s.name, copy_function=os.link)
        else:
            (dst_dir / s.name).hardlink_to(s)

    for ql in qmaps:
        for layer in layers:
            for k in [k for k in ql if k.startswith(layer + ".")]:
                del ql[k]
            ql[layer] = {"quant_algo": "INT4_PB_WO", "group_size": gs}
    if hq is not None:
        save_json(hq, "hf_quant_config.json")
    save_json(cfg, "config.json")
    index = load_json("model.safetensors.index.json")
    index["weight_map"] = dict(sorted(weight_map.items()))
    index.get("metadata", {}).pop("total_size", None)
    save_json(index, "model.safetensors.index.json")
    print(f"{len(layers)} MoE layers INT4_PB_WO g{gs} -> {dst_dir}")


if __name__ == "__main__":
    main()
