"""Choose the experts of the Radeon VII's worker and write where they are in the checkpoint (vllm-rtx3090-nemochonk).

The worker (``rvii_experts/worker.hip``) keeps the next ``--per-block`` experts of each block after the ``--hot`` ones
that the RTX 3090 keeps, by the ranking of ``--rankings`` (the same file and NEMOCHONK_HOT as the vLLM container's). One
line per expert: ``block expert shard offset_w1 offset_s1 offset_w2 offset_s2``. Only the standard library is needed.
"""

import argparse
from collections.abc import Iterable
import json
from pathlib import Path
import struct

#: The MoE blocks: the model's 28 (by their order in the checkpoint) and the MTP drafter's
MOE_BLOCKS: int = 29


def moe_prefixes(checkpoint: Path) -> list[str]:
    """The names of the experts of each MoE block in the checkpoint, without the expert's number."""
    weight_map = read_weight_map(checkpoint)
    pattern: str = json.loads((checkpoint / "params.json").read_text())["hybrid_layer_pattern"]
    # The checkpoint's layer number of each MoE block (the experts are stored under their block's mixer's number or
    # their own): those that have experts, in order
    layers = sorted({int(name.split(".")[1]) for name in weight_map
                     if name.startswith("layers.") and ".experts.0.w1.weight" in name})
    if len(layers) != pattern.count("E"):
        raise SystemExit(f"{len(layers)} layers with experts, {pattern.count('E')} MoE blocks in the pattern")
    return [f"layers.{layer}.experts" for layer in layers] + ["mtp_layers.0.experts"]


def read_weight_map(checkpoint: Path) -> dict[str, str]:
    """The shard of each tensor."""
    return json.loads((checkpoint / "consolidated.safetensors.index.json").read_text())["weight_map"]


def index_lines(checkpoint: Path, experts: Iterable[tuple[int, int]]) -> list[str]:
    """The worker's index for these (block, expert): one line per expert with its place in the checkpoint."""
    weight_map, prefixes = read_weight_map(checkpoint), moe_prefixes(checkpoint)
    headers: dict[str, tuple[int, dict]] = {}
    lines = []
    for block, expert in experts:
        offsets = []
        shard = ""
        for part in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
            name = f"{prefixes[block]}.{expert}.{part}"
            shard = weight_map[name]
            if shard not in headers:
                with (checkpoint / shard).open("rb") as f:
                    size = struct.unpack("<Q", f.read(8))[0]
                    headers[shard] = (8 + size, json.loads(f.read(size)))
            start, header = headers[shard]
            offsets.append(start + header[name]["data_offsets"][0])
        path = (checkpoint / shard).resolve()
        lines.append(f"{block} {expert} {path} {' '.join(map(str, offsets))}")
    return lines


def main() -> None:
    """Write the index."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--hot", type=int, required=True)
    parser.add_argument("--per-block", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rankings = {int(b): e for b, e in json.loads(args.rankings.read_text()).items()}
    lines = index_lines(args.checkpoint, [
        (block, expert) for block in range(MOE_BLOCKS)
        for expert in rankings.get(block, list(range(512)))[args.hot:args.hot + args.per_block]])
    args.out.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} experts, {args.per_block} per block after the {args.hot} of the RTX 3090")


if __name__ == "__main__":
    main()
