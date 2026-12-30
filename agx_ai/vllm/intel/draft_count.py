# SPDX-License-Identifier: Apache-2.0
"""agx-ai: how many tokens to draft in the next step, by the latest acceptance.

Without XPU graphs, each step may have another number of drafted tokens at no cost. More drafts pay off where nearly all
of them are accepted (edits of copied text) and make chats slower, as each one makes the step longer. vLLM's dynamic
speculative decoding chooses the number by the batch size only, and its adaptive verification needs CUDA graphs for its
cost curves and still drafts all tokens. With this setting of the model's config file, the scheduler (vllm-intel*.patch)
asks this module while one request runs; several requests at once get the smallest number::

    additional-config: {"xpu_drafts": "1-4:0.2"}

``LEAST-MOST:COST`` (without it: always ``num_speculative_tokens``, the default): between LEAST and MOST
drafted tokens, each of which makes a step longer by COST times a step without drafts. MOST is the
``num_speculative_tokens`` of the ``speculative-config``. It chooses the number with the most expected tokens per time.
MOST should be at most 7: the GEMV of w4a8.cl takes up to 8 rows, i.e. 7 drafts and the token before them, and more
rows go to the slower GEMM for prompts. More drafts may also need a larger KV cache.
The environment variable ``VLLM_XPU_DRAFTS`` takes precedence, for tests.
"""

import os
import re
from typing import Final

#: The weight of the newest step in the averages.
RATE: Final[float] = 1 / 12
#: The acceptance of each draft, given that those before it were accepted, at the start of an answer: that of chats.
START: Final[float] = 0.6


def parse(text: str) -> tuple[int, int, float] | None:
    """Read ``LEAST-MOST:COST`` -> (least, most, cost), or None if it is empty."""
    if not text:
        return None
    match = re.fullmatch(r"(\d+)-(\d+):(\d*\.?\d+)", text)
    if match is None:
        raise ValueError(f"xpu_drafts has to be LEAST-MOST:COST, such as 1-4:0.2, not {text!r}")
    least, most, cost = int(match[1]), int(match[2]), float(match[3])
    if not 1 <= least < most:
        raise ValueError(f"xpu_drafts needs 1 <= LEAST < MOST, not {text!r}")
    return least, most, cost


class DraftCount:
    """Chooses the number of drafts for one request at a time."""

    def __init__(self, least: int, most: int, cost: float) -> None:
        self.least: int = least
        self.most: int = most
        self.cost: float = cost
        self.request: str = ""
        #: The average acceptance of each draft in the steps where those before it were accepted.
        self.accept: list[float] = [START] * most

    def update(self, request: str, drafted: int, accepted: int) -> None:
        """Count the result of a step."""
        if request != self.request:
            self.request = request
            self.accept = [START] * self.most
        if drafted <= 0:
            return
        for i in range(self.most):
            if i < drafted:
                if i > accepted:  # not reached: tells nothing about this draft
                    break
                result = float(i < accepted)
            elif accepted == drafted:  # not drafted, but it could have been accepted: like the draft before it
                result = self.accept[i - 1]
            else:
                break
            self.accept[i] += RATE * (result - self.accept[i])

    def next(self, request: str) -> int:
        """Choose the number of drafts for the next step of a request."""
        if request != self.request:
            self.update(request, 0, 0)
        best, best_rate = self.least, 0.0
        tokens = survival = 1.0
        for n, accept in enumerate(self.accept, start=1):
            survival *= accept
            tokens += survival
            rate = tokens / (1 + self.cost * n)
            if n >= self.least and rate > best_rate:
                best, best_rate = n, rate
        return best


def make(most: int, additional_config: object = None) -> DraftCount | None:
    """Create the choice for the scheduler, if it is set.

    :param most: num_speculative_tokens
    :param additional_config: vLLM's additional_config with the key xpu_drafts
    """
    setting = additional_config.get("xpu_drafts", "") if isinstance(additional_config, dict) else ""
    choice = parse(os.environ.get("VLLM_XPU_DRAFTS") or str(setting))
    if choice is None or most <= 0:
        return None
    if choice[1] != most:
        raise ValueError(f"xpu_drafts needs num_speculative_tokens ({most}) as its larger number")
    return DraftCount(*choice)
