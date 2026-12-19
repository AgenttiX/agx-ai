"""MTP drafting from the most frequent tokens only (NEMOCHONK_DRAFT_VOCAB), instead of the whole vocabulary.

The MTP head drafts 3 tokens per step, and each of them took the argmax over all 262144 rows of the lm_head (1.5 GiB in
BF16, ~1.7 ms each on the RTX 3090). The target verifies every drafted token, so drafting from a subset does not change
the output: a token outside it is just never drafted. The subset's rows are copied once (BF16, ~200 MiB for 32768
tokens), and the other logits are -inf.

``NEMOCHONK_DRAFT_VOCAB=path:N``: the first N token ids of the file (one per line, the most frequent first, from
``agx_ai.vllm.draft_vocab``); default ``/opt/nemochonk/draft_vocab.txt:32768``; empty: the whole vocabulary.

With tensor parallelism, the lm_head is split by vocabulary, and the frequent tokens are mostly in the first GPU's
part. With the lm_head in int8 (agx_int8.py), the GPUs exchange their drafted rows once and each keeps every second of
them in int8: each computes half of the drafted logits with the int8 kernel (16384 x 3072 int8 instead of ~30000 x 3072
BF16 padded on both GPUs, which took 395 µs per draft on an RTX A4000), and an all-gather joins them. Without int8, each
GPU computes the drafted tokens of its own part in BF16, padded to the same number on all GPUs.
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

    def __init__(self, weight: torch.Tensor | None, ids: torch.Tensor, vocab: int, ranks: int = 1,
                 int8: tuple[torch.Tensor, torch.Tensor] | None = None) -> None:
        #: The ids of the logits after the all-gather (``vocab`` for the padding, a column that is dropped)
        self.ids: torch.Tensor = ids
        #: BF16 rows, or None with int8 rows and their scales (agx_int8.py)
        self.weight: torch.Tensor | None = weight.contiguous() if weight is not None else None
        self.int8: tuple[torch.Tensor, torch.Tensor] | None = int8
        self.vocab: int = vocab
        self.ranks: int = ranks

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """FP32 logits ``[tokens, vocab]``: those of the drafted tokens, -inf for the others."""
        if self.int8 is not None:
            from vllm.models.mistral.mistral_large5.nvidia import agx_int8  # noqa: PLC0415  # pyrefly: ignore[missing-import]

            values = agx_int8.linear(hidden, *self.int8, out_dtype=torch.float32)
        else:
            assert self.weight is not None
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
    if getattr(lm_head, "agx_q", None) is not None:
        return balanced_head(lm_head, per_rank, width, vocab)
    device = lm_head.weight.device
    rows = torch.tensor([i - rank * part for i in per_rank[rank]], dtype=torch.long, device=device)
    weight = torch.zeros((width, lm_head.embedding_dim), dtype=torch.bfloat16, device=device)
    weight[:len(rows)] = rows_of(lm_head, rows)
    targets = torch.tensor([i for own in per_rank for i in own + [vocab] * (width - len(own))], dtype=torch.long,
                           device=device)
    return DraftHead(weight, targets, vocab, ranks)


def balanced_head(lm_head: torch.nn.Module, per_rank: list[list[int]], width: int, vocab: int) -> DraftHead:
    """The DraftHead of this GPU with every ranks-th drafted token's int8 row (from any GPU's part of the lm_head).

    Collective: all GPUs call it together (at the drafter's first eager step).
    """
    from vllm.distributed import tensor_model_parallel_all_gather  # noqa: PLC0415

    ranks, rank = lm_head.tp_size, lm_head.tp_rank
    part = lm_head.num_embeddings_per_partition
    q_all, scale_all = lm_head.agx_q, lm_head.agx_scale
    own = torch.tensor([i - rank * part for i in per_rank[rank]], dtype=torch.long, device=q_all.device)
    q = torch.zeros((width, q_all.shape[1]), dtype=torch.int8, device=q_all.device)
    scale = torch.zeros((width, scale_all.shape[1]), dtype=torch.float32, device=q_all.device)
    q[:len(own)] = q_all[own]
    scale[:len(own)] = scale_all[own]
    # The drafted rows of all GPUs, in the order of `full` (each GPU's padded to width)
    q = tensor_model_parallel_all_gather(q, dim=0)
    scale = tensor_model_parallel_all_gather(scale, dim=0)
    mine, share, targets = balanced_split(per_rank, width, rank, vocab)
    picked = torch.tensor(mine, dtype=torch.long, device=q.device)
    q_mine = torch.zeros((share, q.shape[1]), dtype=torch.int8, device=q.device)
    scale_mine = torch.zeros((share, scale.shape[1]), dtype=torch.float32, device=q.device)
    q_mine[:len(mine)] = q[picked]
    scale_mine[:len(mine)] = scale[picked]
    return DraftHead(None, torch.tensor(targets, dtype=torch.long, device=q.device), vocab, ranks,
                     int8=(q_mine.contiguous(), scale_mine.contiguous()))


def balanced_split(per_rank: list[list[int]], width: int, rank: int, vocab: int) -> tuple[list[int], int, list[int]]:
    """The rows that a GPU keeps of the gathered drafted rows, and the token ids of the gathered logits.

    Args:
        per_rank: the drafted token ids in each GPU's part of the lm_head
        width: the rows per GPU in the gathered rows (each GPU's padded to it)
        rank: this GPU
        vocab: the id of the padding (a column that is dropped)

    Returns:
        the positions of this GPU's rows in the gathered rows (every ranks-th real one), the rows per GPU after the
        split (padded), and the token id of each column of the all-gathered logits (``vocab`` for the padding)
    """
    ranks = len(per_rank)
    full = [i for own in per_rank for i in own + [-1] * (width - len(own))]
    real = [p for p, i in enumerate(full) if i >= 0]
    share = -(-len(real) // ranks)
    targets: list[int] = []
    for r in range(ranks):
        theirs = [full[p] for p in real[r::ranks]]
        targets += theirs + [vocab] * (share - len(theirs))
    return real[rank::ranks], share, targets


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
            if getattr(lm_head, "agx_q", None) is not None:  # the lm_head in int8 (agx_int8.py): the subset's rows too
                head = DraftHead(None, rows, lm_head.agx_q.shape[0],
                                 int8=(lm_head.agx_q[rows], lm_head.agx_scale[rows]))
            else:
                head = DraftHead(lm_head.weight[rows], rows, lm_head.weight.shape[0])
        module.agx_draft_head = head
    return head.logits(hidden)
