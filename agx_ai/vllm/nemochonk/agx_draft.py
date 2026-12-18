"""MTP drafting from the most frequent tokens only (NEMOCHONK_DRAFT_VOCAB), instead of the whole vocabulary.

The MTP head drafts 3 tokens per step, and each of them took the argmax over all 262144 rows of the lm_head (1.5 GiB in
BF16, ~1.7 ms each on the RTX 3090). The target verifies every drafted token, so drafting from a subset does not change
the output: a token outside it is just never drafted. The subset's rows are copied once (BF16, ~200 MiB for 32768
tokens), and the other logits are -inf.

``NEMOCHONK_DRAFT_VOCAB=path:N``: the first N token ids of the file (one per line, the most frequent first, from
``agx_ai.vllm.draft_vocab``); default ``/opt/nemochonk/draft_vocab.txt:32768``; empty: the whole vocabulary.
"""

import functools
import os
from pathlib import Path

import torch

_SPEC: str = os.environ.get("NEMOCHONK_DRAFT_VOCAB", "/opt/nemochonk/draft_vocab.txt:32768")


@functools.cache
def token_ids() -> list[int] | None:
    """The drafted token ids, or None for the whole vocabulary."""
    if not _SPEC:
        return None
    path, _, count = _SPEC.partition(":")
    if not Path(path).exists():
        return None
    ids = [int(line.split()[0]) for line in Path(path).read_text().splitlines() if line.strip() and line[0] != "#"]
    return ids[:int(count)] if count else ids


class DraftHead:
    """The lm_head rows of the drafted tokens (BF16), and their ids."""

    def __init__(self, weight: torch.Tensor, ids: torch.Tensor, vocab: int) -> None:
        self.ids: torch.Tensor = ids
        self.weight: torch.Tensor = weight.contiguous()
        self.vocab: int = vocab

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """FP32 logits ``[tokens, vocab]``: those of the drafted tokens, -inf for the others."""
        out = torch.full((hidden.shape[0], self.vocab), float("-inf"), dtype=torch.float32, device=hidden.device)
        out[:, self.ids] = torch.nn.functional.linear(hidden, self.weight).float()
        return out


def draft_logits(module: torch.nn.Module, lm_head: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor | None:
    """The drafter's logits from the subset, or None to use the whole lm_head."""
    head = getattr(module, "agx_draft_head", None)
    if head is None:
        ids = token_ids()
        if ids is None or torch.cuda.is_current_stream_capturing():
            return None
        rows = torch.tensor(ids, dtype=torch.long, device=lm_head.weight.device)
        if getattr(lm_head, "agx_q", None) is not None:  # the lm_head in int8 (agx_int8.py): the subset's rows in BF16
            sub = lm_head.agx_q[rows].float().view(len(ids), -1, 128) * lm_head.agx_scale[rows].unsqueeze(-1)
            head = DraftHead(sub.view(len(ids), -1).bfloat16(), rows, lm_head.agx_q.shape[0])
        else:
            head = DraftHead(lm_head.weight[rows], rows, lm_head.weight.shape[0])
        module.agx_draft_head = head
    return head.logits(hidden)
