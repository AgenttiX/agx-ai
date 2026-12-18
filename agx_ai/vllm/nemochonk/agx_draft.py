"""MTP drafting from the most frequent tokens only (NEMOCHONK_DRAFT_VOCAB), instead of the whole vocabulary.

The MTP head drafts 3 tokens per step, and each of them took the argmax over all 262144 rows of the lm_head (1.5 GiB in
BF16, ~1.7 ms each on the RTX 3090). The target verifies every drafted token, so drafting from a subset does not change
the output: a token outside it is just never drafted. The subset's rows are copied once (BF16, ~200 MiB for 32768
tokens), and the other logits are -inf.

``NEMOCHONK_DRAFT_VOCAB=path:N``: the first N token ids of the file (one per line, the most frequent first, from
``agx_ai.vllm.draft_vocab``); default ``/opt/nemochonk/draft_vocab.txt:32768``; empty: the whole vocabulary.

With tensor parallelism, the lm_head is split by vocabulary: each GPU computes the logits of the drafted tokens in its
part (padded to the same number on all GPUs), and an all-gather joins them.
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

    def __init__(self, weight: torch.Tensor, ids: torch.Tensor, vocab: int, ranks: int = 1) -> None:
        #: The ids of the logits after the all-gather (``vocab`` for the padding, a column that is dropped)
        self.ids: torch.Tensor = ids
        self.weight: torch.Tensor = weight.contiguous()
        self.vocab: int = vocab
        self.ranks: int = ranks

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """FP32 logits ``[tokens, vocab]``: those of the drafted tokens, -inf for the others."""
        values = torch.nn.functional.linear(hidden, self.weight).float()
        if self.ranks == 1:
            out = torch.full((hidden.shape[0], self.vocab), float("-inf"), dtype=torch.float32, device=hidden.device)
            out[:, self.ids] = values
            return out
        from vllm.distributed import tensor_model_parallel_all_gather  # noqa: PLC0415

        values = tensor_model_parallel_all_gather(values, dim=-1)
        out = torch.full((hidden.shape[0], self.vocab + 1), float("-inf"), dtype=torch.float32, device=hidden.device)
        out[:, self.ids] = values
        return out[:, :self.vocab]


def rows_of(lm_head: torch.nn.Module, rows: torch.Tensor) -> torch.Tensor:
    """The BF16 rows of the lm_head (in this GPU's part), also when it is in int8 (agx_int8.py)."""
    if getattr(lm_head, "agx_q", None) is not None:
        return (lm_head.agx_q[rows].float().view(len(rows), -1, 128) * lm_head.agx_scale[rows].unsqueeze(-1)) \
            .view(len(rows), -1).bfloat16()
    return lm_head.weight[rows]


def sharded_head(lm_head: torch.nn.Module, ids: list[int], vocab: int) -> DraftHead:
    """The DraftHead of this GPU for an lm_head split by vocabulary (rows [r * part, (r + 1) * part) on GPU r)."""
    ranks, rank = lm_head.tp_size, lm_head.tp_rank
    part = lm_head.num_embeddings_per_partition
    per_rank = [[i for i in ids if r * part <= i < (r + 1) * part] for r in range(ranks)]
    width = max(len(own) for own in per_rank)
    device = lm_head.agx_q.device if getattr(lm_head, "agx_q", None) is not None else lm_head.weight.device
    rows = torch.tensor([i - rank * part for i in per_rank[rank]], dtype=torch.long, device=device)
    weight = torch.zeros((width, lm_head.embedding_dim), dtype=torch.bfloat16, device=device)
    weight[:len(rows)] = rows_of(lm_head, rows)
    targets = torch.tensor([i for own in per_rank for i in own + [vocab] * (width - len(own))], dtype=torch.long,
                           device=device)
    return DraftHead(weight, targets, vocab, ranks)


def draft_logits(module: torch.nn.Module, lm_head: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor | None:
    """The drafter's logits from the subset, or None to use the whole lm_head."""
    head = getattr(module, "agx_draft_head", None)
    if head is None:
        ids = token_ids()
        if ids is None or torch.cuda.is_current_stream_capturing():
            return None
        if getattr(lm_head, "tp_size", 1) > 1:
            head = sharded_head(lm_head, ids, module.logits_processor.org_vocab_size)
        else:
            rows = torch.tensor(ids, dtype=torch.long, device=lm_head.weight.device)
            # the lm_head in int8 (agx_int8.py): the subset's rows in BF16
            vocab = lm_head.agx_q.shape[0] if getattr(lm_head, "agx_q", None) is not None else lm_head.weight.shape[0]
            head = DraftHead(rows_of(lm_head, rows), rows, vocab)
        module.agx_draft_head = head
    return head.logits(hidden)
