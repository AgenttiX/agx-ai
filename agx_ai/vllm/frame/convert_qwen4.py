#!/usr/bin/env python3
r"""Convert processreap/Qwen4-35B-A3B-W4A16 for vLLM's CPU backend on the Steam Frame (../../../vllm-frame/qwen4).

The checkpoint's int4 weights are GPTQ, symmetric, in groups of 128 (compressed-tensors pack-quantized). Like
convert_w4a8.py, this keeps the int4 values and the scales exactly, but repeats each scale for groups of 32, the only
group size of KleidiAI's micro-kernels of ../../../vllm-frame/vulkan_gemm and of its Vulkan shaders:

- The linear layers that stay in the memory (attention, Gated DeltaNet and shared-expert projections) become
  compressed-tensors' W4A8 scheme (unpacked int4 values, dynamic int8 activations per token).
- The routed experts (18.4 GB of the 20 GB) are packed for KleidiAI's kernel (`_dyn_quant_pack_4bit_weight`) into one
  file per layer, `experts/layer_NN.bin`, which the model memory-maps from the SSD: expert `e` is at
  `e * EXPERT_BYTES`, its gate and up projections (1024 x 2048) followed by its down projection (2048 x 512), each page
  aligned. Only the experts in use are read into the page cache.
- The n-gram (PLE) table (41 GB in BF16) and the token embedding are not copied: the model memory-maps them from the
  checkpoint's files in the Hugging Face cache (`frame_files.json`).
- The lm_head and the low-rank projections of the hyper-connections are stored in int8 (groups of 32, as Q8_0;
  `weight_q` and `weight_s`), for qwen4_ops.cpp's matmul_i8: PyTorch's BF16 products are slow on the CPU, and int4
  lost quality (README.md).
- Everything else (BF16) is copied as it is, and so are the tokenizer and the other small files. The MTP drafter is
  left out.

Run it in the image of ../../../vllm-frame (torch with KleidiAI):
    podman run --rm -v ~/.cache/huggingface/hub:/hub:ro -v ~/.cache/vllm-models:/models --entrypoint convert_qwen4.py \
        ghcr.io/agenttix/agx-ai/vllm-frame:latest \
        --src /hub/models--processreap--Qwen4-35B-A3B-W4A16/snapshots/<rev> --out /models/Qwen4-35B-A3B-W4A8-frame
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil

# The script runs in the vLLM image, which has these packages; the development environment does not have them.
from safetensors import safe_open  # pyrefly: ignore[missing-import]
from safetensors.torch import save_file  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]

SHARD_BYTES = 1 << 30
GROUP = 32
HIDDEN = 2048
MOE_INTERMEDIATE = 512
GATE_UP_BYTES = 1187840  # _dyn_quant_pack_4bit_weight of 1024 x 2048 in groups of 32
DOWN_BYTES = 606208  # 2048 x 512
EXPERT_BYTES = GATE_UP_BYTES + DOWN_BYTES  # 438 pages of 4 KiB
EXPERT: re.Pattern[str] = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj$")
PLE: re.Pattern[str] = re.compile(r"\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$")
EMBED = "model.language_model.embed_tokens.weight"
# The BF16 weights stored in int8: the lm_head and the low-rank projections of the hyper-connections
INT8: re.Pattern[str] = re.compile(r"^lm_head\.weight$|hyper_connection(_mixer)?\.input_mix_weight_(down|up)\.weight$")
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


def kleidiai_pack(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """int8 values in -8..7 [N, K] and scales [N, K / 32] -> KleidiAI's packed bytes.

    The same packing as vLLM's Dynamic4bitLinearKernel.
    """
    n, k = q.shape
    u = (q.to(torch.int32) + 8).to(torch.uint8)
    packed = (u[:, 1::2] << 4 | u[:, ::2]).contiguous()
    return torch.ops.aten._dyn_quant_pack_4bit_weight(packed,  # noqa: SLF001 - PyTorch's op for KleidiAI
                                                      scale.to(torch.bfloat16), None, GROUP, k, n)


def pack_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] -> int8 values [N, K] and float32 scales [N, K / 32] (symmetric groups of 32, as Q8_0).

    In chunks of rows, which bounds the temporary memory.
    """
    qs, ss = [], []
    for i in range(0, weight.shape[0], 8192):
        w = weight[i : i + 8192].float()
        n, k = w.shape
        w = w.view(n, k // GROUP, GROUP)
        scale = w.abs().amax(-1) / 127
        qs.append(torch.round(w / scale.clamp_min(1e-30).unsqueeze(-1)).clamp(-127, 127).to(torch.int8).view(n, k))
        ss.append(scale)
    return torch.cat(qs), torch.cat(ss)


def regroup(scale: torch.Tensor, k: int) -> torch.Tensor:
    """Scales of groups of 128 (or any multiple of 32) -> the same scales for each group of 32."""
    return scale.repeat_interleave(k // GROUP // scale.shape[1], dim=1).contiguous()


class Writer:
    """Safetensors shards of at most SHARD_BYTES."""

    def __init__(self, out: Path) -> None:
        self.out: Path = out
        self.shard: dict[str, torch.Tensor] = {}
        self.size: int = 0
        self.n: int = 0

    def add(self, name: str, t: torch.Tensor) -> None:
        """Add a tensor, and write the shard when it is full."""
        self.shard[name] = t.contiguous()
        self.size += t.numel() * t.element_size()
        if self.size >= SHARD_BYTES:
            self.flush()

    def flush(self) -> None:
        """Write the shard (if it has tensors)."""
        if self.shard:
            save_file(self.shard, self.out / f"model-{self.n:05d}.safetensors", metadata={"format": "pt"})
            self.n += 1
            self.shard, self.size = {}, 0


def main() -> None:
    """Convert the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, type=Path, help="snapshot of processreap/Qwen4-35B-A3B-W4A16")
    parser.add_argument("--out", required=True, type=Path, help="output model directory")
    parser.add_argument("--layers", type=int, help="convert only the first N layers (for tests)")
    args = parser.parse_args()
    out: Path = args.out
    (out / "experts").mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = json.loads((args.src / "model.safetensors.index.json").read_text())["weight_map"]
    num_layers = args.layers or 40
    layer_re = re.compile(r"\.layers\.(\d+)\.")

    def wanted(name: str) -> bool:
        m = layer_re.search(name)
        return not name.startswith(("mtp.", "model.visual.")) and (m is None or int(m.group(1)) < num_layers)

    # The n-gram table's file is only linked, not read.
    files = sorted({f for n, f in weight_map.items() if wanted(n) and not PLE.search(n)})
    expert_fds = {
        layer: os.open(out / "experts" / f"layer_{layer:02d}.bin", os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        for layer in range(num_layers)
    }
    for fd in expert_fds.values():
        os.ftruncate(fd, 256 * EXPERT_BYTES)
    pending: dict[tuple[int, int], dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    writer = Writer(out)
    done_experts = 0
    handles = {}

    def tensor(name: str) -> torch.Tensor:
        """A tensor from whichever file holds it (a module's tensors can be in two files)."""
        file = weight_map[name]
        if file not in handles:
            handles[file] = safe_open(str(args.src / file), framework="pt")
        return handles[file].get_tensor(name)

    for file in files:
        with safe_open(str(args.src / file), framework="pt") as f:
            names = [n for n in f.keys() if wanted(n)]  # noqa: SIM118 - safe_open has no __iter__
            # The quantized modules (their weight_packed may be in another file than their weight_scale)
            modules = {n.rpartition(".")[0] for n in weight_map if n.endswith(".weight_packed")}
            for name in names:
                module, _, param = name.rpartition(".")
                if PLE.search(name) or name == EMBED or param == "weight_shape":
                    continue
                if module not in modules:
                    if INT8.search(name):
                        # int8 in groups of 32 (as good as BF16 in the comparisons with transformers, README.md)
                        q, scale = pack_int8(f.get_tensor(name))
                        writer.add(f"{module}.weight_q", q)
                        writer.add(f"{module}.weight_s", scale)
                    else:
                        writer.add(name, f.get_tensor(name))
                    continue
                if param != "weight_packed":
                    continue
                q = unpack_int4(f.get_tensor(name))
                scale = regroup(tensor(f"{module}.weight_scale"), q.shape[1])
                m = EXPERT.match(module)
                if m is None:
                    writer.add(f"{module}.weight", q)
                    writer.add(f"{module}.weight_scale", scale)
                    continue
                layer, expert, proj = int(m.group(1)), int(m.group(2)), m.group(3)
                parts = pending.setdefault((layer, expert), {})
                parts[proj] = (q, scale)
                if len(parts) < 3:
                    continue
                del pending[(layer, expert)]
                gate_up = kleidiai_pack(torch.cat([parts["gate"][0], parts["up"][0]]),
                                        torch.cat([parts["gate"][1], parts["up"][1]]))
                down = kleidiai_pack(*parts["down"])
                assert gate_up.numel() == GATE_UP_BYTES, gate_up.shape
                assert down.numel() == DOWN_BYTES, down.shape
                os.pwrite(expert_fds[layer], gate_up.numpy().tobytes() + down.numpy().tobytes(),
                          expert * EXPERT_BYTES)
                done_experts += 1
                if done_experts % 1024 == 0:
                    print(f"{done_experts} experts packed", flush=True)
        print(f"{file} done", flush=True)
    writer.flush()
    for fd in expert_fds.values():
        os.close(fd)
    assert not pending, f"incomplete experts: {sorted(pending)[:5]}"
    assert done_experts == num_layers * 256, done_experts

    # The PLE table and the token embedding stay in the checkpoint's files, which the model finds in the Hugging Face
    # cache by their repository, revision and file name.
    ple_files = {weight_map[n] for n in weight_map if PLE.search(n)}
    assert len(ple_files) == 1, ple_files
    repo_dir = args.src.parent.parent  # .../models--<owner>--<name>/snapshots/<revision>
    repo = repo_dir.name.removeprefix("models--").replace("--", "/", 1)
    source = {"repo": repo, "revision": args.src.name}

    # The small files (tokenizer, configurations) are copied, so that the model directory needs no other mounts.
    for p in args.src.iterdir():
        if p.suffix != ".safetensors" and p.name not in ("model.safetensors.index.json", "config.json"):
            target = out / p.name
            if target.is_symlink() or target.is_file():
                target.unlink()
            if p.is_dir():
                shutil.copytree(p.resolve(), target, dirs_exist_ok=True)
            else:
                shutil.copyfile(p.resolve(), target)

    config = json.loads((args.src / "config.json").read_text())
    group = config["quantization_config"]["config_groups"]["group_0"]
    assert group["weights"]["num_bits"] == 4, group
    assert group["weights"]["symmetric"], group
    group["weights"]["group_size"] = GROUP
    group["format"] = "int-quantized"
    group["input_activations"] = INPUT_ACTIVATIONS
    config["quantization_config"]["format"] = "int-quantized"
    config["language_model_only"] = True
    text = config["text_config"]
    if args.layers:
        text["num_hidden_layers"] = num_layers
        text["layer_types"] = text["layer_types"][:num_layers]
    # The names of vLLM 0.34's and transformers 5.22's implementation (qwen4_exp); the checkpoint has qwen4_moe's.
    config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    config["model_type"] = "qwen4_exp"
    text["model_type"] = "qwen4_exp_text"
    config["vision_config"]["model_type"] = "qwen4_exp_vision"
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    files = {
        "experts": "experts/layer_{layer:02d}.bin",
        "expert_bytes": EXPERT_BYTES,
        "gate_up_bytes": GATE_UP_BYTES,
        "ple": {**source, "file": ple_files.pop()},
        "embed": {**source, "file": weight_map[EMBED]},
    }
    (out / "frame_files.json").write_text(json.dumps(files, indent=2) + "\n")
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
