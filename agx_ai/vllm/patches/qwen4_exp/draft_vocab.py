# SPDX-License-Identifier: Apache-2.0
"""agx-ai: the MTP drafter's logits over a subset of the vocabulary (QWEN4_DRAFT_VOCAB).

The drafter picks each drafted token by the argmax of its logits (draft_sample_method greedy), and shares the
target's lm_head: 248320 rows of int8 (0.5 GB), read once per drafted token, ~0.6 ms each on the RTX 3090, i.e.
~15 % of a decode step with 3 drafted tokens. The target verifies every drafted token, so drafting from the most
frequent tokens only does not change the output; a token outside the subset is just never drafted.

The subset's rows of the checkpoint's int8 lm_head (compressed-tensors pack-quantized, symmetric, groups of 128)
are read from the checkpoint once at load and kept as int8 with their scales (~64 MiB for 32768 tokens).
``draft_logits`` computes them with a Triton GEMV and scatters them into full-vocabulary logits of -inf.
"""

import json
import os
from pathlib import Path
from typing import Any

from safetensors import safe_open
import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger: Any = init_logger(__name__)

ENV = "QWEN4_DRAFT_VOCAB"


@triton.jit
def _draft_logits_kernel(
    x_ptr, w_ptr, s_ptr, out_ptr, M, stride_x,
    V: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr, BLOCK_V: tl.constexpr, STAGES: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = tl.arange(0, 16)
    v = pid * BLOCK_V + tl.arange(0, BLOCK_V)
    kk = tl.arange(0, GROUP)
    acc = tl.zeros((16, BLOCK_V), tl.float32)
    for g in tl.range(0, K // GROUP, num_stages=STAGES):
        k = g * GROUP + kk
        w = tl.load(w_ptr + v[:, None] * K + k[None, :], v[:, None] < V, other=0)
        x = tl.load(x_ptr + rows[:, None] * stride_x + k[None, :], rows[:, None] < M, other=0.0)
        part = tl.dot(x, tl.trans(w.to(x.dtype)))
        s = tl.load(s_ptr + v * (K // GROUP) + g, v < V, other=0.0).to(tl.float32)
        acc += part * s[None, :]
    tl.store(out_ptr + rows[:, None] * V + v[None, :], acc, (rows[:, None] < M) & (v[None, :] < V))


class DraftVocabHead:
    """The int8 rows of the draft vocabulary and their indices in the full vocabulary."""

    def __init__(self, model_dir: str, ids: torch.Tensor, vocab_size: int, device: torch.device) -> None:
        index = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text())["weight_map"]
        shard = Path(model_dir) / index["lm_head.weight_packed"]
        with safe_open(str(shard), framework="pt") as f:
            packed = f.get_tensor("lm_head.weight_packed")
            scale = f.get_tensor("lm_head.weight_scale")
        rows = packed.shape[0]
        if rows != vocab_size or packed.dtype != torch.int32:
            raise ValueError(f"{ENV}: unexpected lm_head.weight_packed {tuple(packed.shape)} {packed.dtype}")
        k = packed.shape[1] * 4
        group = k // scale.shape[1]
        ids = ids.to(torch.long)
        # pack-quantized int8: 4 values per int32, little-endian, stored with an offset of 128.
        w = (packed[ids].contiguous().view(torch.uint8).to(torch.int16) - 128).to(torch.int8)
        self.weight: torch.Tensor = w.view(len(ids), k).to(device)
        self.scale: torch.Tensor = scale[ids].to(device=device, dtype=torch.bfloat16).contiguous()
        self.ids: torch.Tensor = ids.to(device)
        self.vocab_size: int = vocab_size
        self.k: int = k
        self.group: int = group
        logger.info("%s: drafting from %d of %d tokens (%.1f MiB of int8 rows, groups of %d)", ENV, len(ids),
                    vocab_size, self.weight.numel() / 2**20, group)

    def logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The logits over the whole vocabulary, -inf for the tokens that are not in the draft vocabulary."""
        m = hidden_states.shape[0]
        if m > 16:
            sub = torch.cat([self.logits_sub(hidden_states[i:i + 16]) for i in range(0, m, 16)])
        else:
            sub = self.logits_sub(hidden_states)
        out = torch.full((m, self.vocab_size), float("-inf"), dtype=torch.float32, device=hidden_states.device)
        out.index_copy_(1, self.ids, sub)
        return out

    def logits_sub(self, x: torch.Tensor, block_v: int = 64, stages: int = 3, num_warps: int = 4) -> torch.Tensor:
        """The logits of the draft vocabulary for at most 16 tokens."""
        m = x.shape[0]
        v = self.weight.shape[0]
        out = torch.empty((m, v), dtype=torch.float32, device=x.device)
        _draft_logits_kernel[(triton.cdiv(v, block_v),)](
            x, self.weight, self.scale, out, m, x.stride(0),
            V=v, K=self.k, GROUP=self.group, BLOCK_V=block_v, STAGES=stages, num_warps=num_warps,
        )
        return out


def load_draft_vocab_head(model_dir: str, vocab_size: int, device: torch.device) -> DraftVocabHead | None:
    """The head of QWEN4_DRAFT_VOCAB, or None if it is not set.

    The variable names a file of token ids, one per line, optionally with ``:N`` for the first N.
    """
    spec = os.environ.get(ENV, "")
    if not spec:
        return None
    path, _, count = spec.partition(":")
    ids = [int(line.split()[0]) for line in Path(path).read_text().splitlines() if line.strip()
           and not line.startswith("#")]
    if count:
        ids = ids[:int(count)]
    t = torch.tensor(sorted(set(ids)), dtype=torch.long)
    if t.numel() == 0 or t[0] < 0 or t[-1] >= vocab_size:
        raise ValueError(f"{ENV}: token ids out of range in {path}")
    return DraftVocabHead(model_dir, t, vocab_size, device)
