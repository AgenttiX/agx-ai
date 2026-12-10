# SPDX-License-Identifier: Apache-2.0
"""agx-ai: the logits of Qwen4's MTP drafter over a part of the vocabulary, on XPU (QWEN4_DRAFT_VOCAB).

The drafter takes the argmax of its logits for each drafted token and shares the target's lm_head: 248320 rows of
int4, 0.25 GB read per drafted token. The target verifies every drafted token, so drafting only from the most frequent
tokens does not change the output; the other tokens are just never drafted. The list and the method are those of the
RTX 3090 (../../../vllm-rtx3090-qwen4/draft_vocab.txt, ../draft_vocab.py).

``QWEN4_DRAFT_VOCAB`` is a file of token ids, the most frequent first, one per line; ``path:N`` takes the first N, and
an empty value drafts from the whole vocabulary. The rows are copied from the target's lm_head at the first use, in
the format of w4a8.cl (xpu_w4a8.py).
"""

import logging
import os
from pathlib import Path
from typing import Any

import torch
from vllm.logger import init_logger

from . import xpu_w4a8

logger: logging.Logger = init_logger(__name__)
ENV = "QWEN4_DRAFT_VOCAB"


def read_ids(spec: str, vocab_size: int) -> list[int]:
    """The sorted token ids of a ``path`` or ``path:N``: an even number of them, as the GEMV computes 2 rows at once."""
    path, _, count = spec.partition(":")
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    ids = [int(line.split()[0]) for line in lines if line.strip() and not line.startswith("#")]
    ids = list(dict.fromkeys(ids[:int(count)] if count else ids))
    ids = sorted(ids[:len(ids) // 2 * 2])
    if not ids or ids[0] < 0 or ids[-1] >= vocab_size:
        raise ValueError(f"{ENV}: no token ids or ids out of range in {path}")
    return ids


class DraftHead:
    """The lm_head's rows of the draft vocabulary."""

    def __init__(self, ids: list[int], wq: torch.Tensor, wd: torch.Tensor) -> None:
        self.vocab_size: int = wq.shape[0]
        self.ids: torch.Tensor = torch.tensor(ids, dtype=torch.int64, device=wq.device)
        self.wq: torch.Tensor = wq.index_select(0, self.ids)
        self.wd: torch.Tensor = wd.index_select(0, self.ids)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """The logits of x [M, K] over the whole vocabulary: -inf for the tokens that are not in the subset."""
        out = torch.full((x.shape[0], self.vocab_size), float("-inf"), dtype=x.dtype, device=x.device)
        return out.index_copy_(1, self.ids, xpu_w4a8.linear_impl(x, self.wq, self.wd))


def draft_logits(model: Any, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """The drafter's logits from the subset, or None to use the whole lm_head (Qwen4ExpMTP.compute_logits)."""
    head = getattr(model, "agx_draft_head", None)
    if head is None:
        head = False
        spec = os.environ.get(ENV, "")
        wq, wd = getattr(model.lm_head, "weight_packed", None), getattr(model.lm_head, "weight_scale", None)
        if spec and isinstance(wq, torch.Tensor) and isinstance(wd, torch.Tensor) and wq.dim() == 3:
            head = DraftHead(read_ids(spec, wq.shape[0]), wq.data, wd.data)
            logger.info("%s: drafting from %d of %d tokens", ENV, len(head.ids), head.vocab_size)
        elif spec:
            logger.warning("%s: the lm_head is not in the format of w4a8.cl; drafting from the whole vocabulary", ENV)
        model.agx_draft_head = head
    return head.logits(hidden_states) if head else None
