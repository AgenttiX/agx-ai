"""Draft tokens by the number of requests, so that the decode steps stay within the CUDA graphs.

Part of the image of ``vllm-rtx3090-hyperqwen-qwen4`` (as ``vllm/v1/core/sched/step_budget.py``, with the hooks of
``hyperqwen-rvii.patch``). With speculative decoding, each request of a decode step takes 1 + k tokens, its last token
and its k drafts. HyperQwen chooses k for every step by how the drafts of its requests were accepted
(``hq_spec_adapt.py``), up to the same maximum for any number of requests. The steps of several requests can then be
larger than the CUDA graphs, and would run without one.

``AGX_SPEC_STEP_TOKENS=<n>`` sets the most tokens of a decode step. The maximum of k is then n // requests - 1 (at
least 1, and at most the drafter's own): with 16 tokens and up to 6 drafts, 6 for one or two requests, 4 for three and 3
for four. Below that maximum, the acceptance decides as before. Only requests that draft in the step count: one that is
still reading its prompt does not take drafts from the others. The CUDA graphs are captured for the same shapes.
Unset or 0: no limit.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import os
from typing import Protocol


class _Request(Protocol):
    """What is used of vLLM's request."""

    num_computed_tokens: int
    num_prompt_tokens: int


def step_tokens() -> int:
    """The most tokens of a decode step from the environment, or 0 for no limit."""
    value = os.environ.get("AGX_SPEC_STEP_TOKENS", "").strip() or "0"
    if not value.isdecimal() or int(value) == 1:
        raise ValueError(f"AGX_SPEC_STEP_TOKENS={value!r}: want 0 (no limit) or at least 2 (a token and its draft)")
    return int(value)


def draft_limit(n_requests: int, most: int, budget: int) -> int:
    """The most draft tokens of each request in a decode step of ``n_requests``.

    :param n_requests: the requests that draft in the step
    :param most: the most draft tokens of a request in any step
    :param budget: the most tokens of a step (0: no limit)
    """
    if budget <= 0 or n_requests <= 0:
        return most
    return max(1, min(most, budget // n_requests - 1))


def max_requests(query_len: int, max_num_seqs: int, budget: int) -> int:
    """The most requests with ``query_len`` tokens each in a decode step, for the shapes of the CUDA graphs."""
    if budget <= 0:
        return max_num_seqs
    return min(max_num_seqs, budget // query_len)


def count_drafting(scheduled: Mapping[str, int], requests: Mapping[str, _Request]) -> int:
    """The requests of a step that have read their prompt after it, and thus draft tokens in it.

    :param scheduled: the step's tokens by request ID
    :param requests: the scheduler's requests by ID, whose computed tokens do not include the step yet
    """
    return sum(
        requests[r].num_computed_tokens + n >= requests[r].num_prompt_tokens if r in requests else True
        for r, n in scheduled.items()
    )


def step_limit(scheduled: Mapping[str, int], requests: Mapping[str, _Request], most: int, budget: int) -> int:
    """The most draft tokens of each request in the step that is being scheduled (see ``count_drafting``)."""
    return draft_limit(count_drafting(scheduled, requests), most, budget) if budget > 0 else most


def graph_query_lens(query_lens: Iterable[int], max_num_seqs: int, budget: int) -> dict[int, int]:
    """The query lengths (1 + drafts) of the decode graphs, each with the most requests that a step has of it."""
    limits = {q: max_requests(q, max_num_seqs, budget) for q in query_lens}
    return {q: n for q, n in limits.items() if n > 0}
