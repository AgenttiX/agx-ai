r"""Reference for the CPU version of Qwen4: transformers' Qwen4Exp with the first N layers of processreap's checkpoint.

The int4 weights are dequantized (the experts lazily, per call); the n-gram table is memory-mapped. For each prompt
token, it saves the log-probability of the next token and the top tokens to a .pt file, which compare_reference.py
compares with vLLM's prompt logprobs (../changelog.md#qwen4-35b-a3b-2026-12-06). FRAME_QWEN4_DEBUG_NO_PLE=1 zeroes the
n-gram embeddings, as it does in the model.

Run it in the image, with the config of a model directory of convert_qwen4.py with as many layers (`--layers 4`):
    podman run --rm -v ~/.cache:/cache -v "$PWD":/t --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-frame:latest \\
        /t/reference.py /cache/huggingface/hub/models--processreap--Qwen4-35B-A3B-W4A16/snapshots/<rev> 4 \\
        /t/tokens.json /t/ref4.pt /cache/vllm-models/q4-test4
"""

import json
import mmap
import os
from pathlib import Path
import struct
import sys

from safetensors import safe_open  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]
from torch import nn  # pyrefly: ignore[missing-import]
from transformers.models.qwen4_exp import modeling_qwen4_exp  # pyrefly: ignore[missing-import]
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig  # pyrefly: ignore[missing-import]

NO_PLE = os.environ.get("FRAME_QWEN4_DEBUG_NO_PLE") == "1"


class Checkpoint:
    """The tensors of the checkpoint, the int4 ones dequantized to BF16."""

    def __init__(self, snapshot: Path) -> None:
        self.snapshot = snapshot
        self.index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}

    def get(self, name: str) -> torch.Tensor:
        """A tensor as stored."""
        f = self.index[name]
        if f not in self.files:
            self.files[f] = safe_open(str(self.snapshot / f), framework="pt")
        return self.files[f].get_tensor(name)

    def dequantized(self, module: str) -> torch.Tensor:
        """The weight of a pack-quantized int4 linear layer in BF16."""
        packed = self.get(f"{module}.weight_packed")
        scale = self.get(f"{module}.weight_scale")
        shifts = torch.arange(8, dtype=torch.int32) * 4
        q = ((packed.unsqueeze(-1) >> shifts) & 15).reshape(packed.shape[0], -1).float() - 8
        g = q.shape[1] // scale.shape[1]
        return (q.view(q.shape[0], -1, g) * scale.float().unsqueeze(-1)).view(q.shape).to(torch.bfloat16)


class LazyExperts(nn.Module):
    """The routed experts of a layer, dequantized when they are used."""

    def __init__(self, ckpt: Checkpoint, layer: int) -> None:
        super().__init__()
        self.ckpt, self.layer = ckpt, layer

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        """The forward of transformers' Qwen4ExpTextExperts."""
        out = torch.zeros_like(hidden_states)
        for e in torch.unique(top_k_index).tolist():
            pre = f"model.language_model.layers.{self.layer}.mlp.experts.{e}"
            gate_up = torch.cat([self.ckpt.dequantized(f"{pre}.gate_proj"), self.ckpt.dequantized(f"{pre}.up_proj")])
            down = self.ckpt.dequantized(f"{pre}.down_proj")
            tok, pos = torch.where(top_k_index == e)
            gate, up = nn.functional.linear(hidden_states[tok], gate_up).chunk(2, dim=-1)
            y = nn.functional.linear(nn.functional.silu(gate) * up, down)
            out.index_add_(0, tok, (y * top_k_weights[tok, pos, None]).to(out.dtype))
        return out


class MmapTable(nn.Module):
    """The n-gram table, memory-mapped from its shards in the checkpoint."""

    def __init__(self, ckpt: Checkpoint, prefix: str) -> None:
        super().__init__()
        self.weight = torch.empty(0, device="meta")
        if NO_PLE:
            return
        path = ckpt.snapshot / ckpt.index[f"{prefix}.shard_0.weight"]
        with path.open("rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        shards = sorted((int(k.rsplit("shard_", 1)[1].split(".")[0]), v) for k, v in header.items()
                        if k.startswith(prefix + ".shard_"))
        self.rows = shards[0][1]["shape"][0]
        self.bases = torch.tensor([8 + n + v["data_offsets"][0] for _, v in shards])
        self.fh = path.open("rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.data = torch.frombuffer(self.mm, dtype=torch.uint8)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """The rows of the ids."""
        if NO_PLE:
            return torch.zeros(*ids.shape, 128, dtype=torch.bfloat16)
        flat = ids.flatten()
        start = self.bases[flat // self.rows] + (flat % self.rows) * 256
        rows = self.data[(start.unsqueeze(1) + torch.arange(256)).flatten()].view(torch.bfloat16)
        return rows.view(*ids.shape, 128)


def load(ckpt: Checkpoint, num_layers: int, config_dir: Path) -> nn.Module:
    """Load transformers' model with the first layers and the checkpoint's weights."""
    config = Qwen4ExpConfig.from_pretrained(config_dir)
    text = config.text_config
    text.num_hidden_layers = num_layers
    text.layer_types = text.layer_types[:num_layers]
    text._attn_implementation = "sdpa"  # noqa: SLF001
    with torch.device("meta"):
        model = modeling_qwen4_exp.Qwen4ExpForCausalLM(text)
    for i, layer in enumerate(model.model.layers):
        layer.mlp.experts = LazyExperts(ckpt, i)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = MmapTable(
                ckpt, f"model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding")
    model = model.to_empty(device="cpu").to(torch.bfloat16)
    for i, layer in enumerate(model.model.layers):
        if layer.ple is not None:  # int64 buffers
            e = layer.ple.ple_embedding
            pre = f"model.language_model.layers.{i}.ple.ple_embedding"
            e.layer_multipliers = ckpt.get(f"{pre}.layer_multipliers")
            e.ngram_heads_vocab_sizes = ckpt.get(f"{pre}.ngram_heads_vocab_sizes")
            e.ngram_heads_offsets = ckpt.get(f"{pre}.ngram_heads_offsets")
    state = {}
    for name in model.state_dict():
        if "ngram_embedding" in name or "ple_embedding.layer_multipliers" in name or "ngram_heads" in name:
            continue
        src = name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name
        if src in ckpt.index:
            state[name] = ckpt.get(src)
        elif src.endswith(".weight") and src[:-7] + ".weight_packed" in ckpt.index:
            state[name] = ckpt.dequantized(src[:-7])
    missing, _ = model.load_state_dict(state, strict=False)
    print("not loaded:", [m for m in missing if "ngram" not in m and "rotary" not in m][:20])
    return model.eval()


def main() -> None:
    """Compute and save the reference."""
    snapshot, num_layers, tokens_path, out_path = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    ckpt = Checkpoint(snapshot)
    model = load(ckpt, num_layers, Path(sys.argv[5]) if len(sys.argv) > 5 else snapshot)
    ids = torch.tensor(json.loads(Path(tokens_path).read_text()))[None]
    with torch.no_grad():
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        lp_next, top1 = [], []
        # in chunks: the log-softmax of all positions at once takes too much memory
        for i in range(0, hidden.shape[0], 256):
            lp = torch.log_softmax(model.lm_head(hidden[i : i + 256]).float(), -1)
            nxt = ids[0, i + 1 : i + 257]
            lp_next.append(lp[: nxt.shape[0]].gather(1, nxt.unsqueeze(1)).squeeze(1))
            top1.append(lp.argmax(-1))
    torch.save({"lp_next": torch.cat(lp_next), "top1": torch.cat(top1)}, out_path)
    print("saved", tuple(hidden.shape))


if __name__ == "__main__":
    main()
