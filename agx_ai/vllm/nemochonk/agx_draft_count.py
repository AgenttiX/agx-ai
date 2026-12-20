"""How many tokens the MTP head drafts in the next step, by the latest acceptance (``NEMOCHONK_DRAFTS=2,3``).

A third drafted token makes a step ~16 % longer on the two RTX A4000, as the experts of one more token have to be
computed. It is worth it where nearly all drafts are accepted (edits of copied code), and not in chat. vLLM's dynamic
speculative decoding can change the number of drafts from step to step, but chooses it by the batch size only. With
``NEMOCHONK_DRAFTS``, the scheduler asks this module instead (nemochonk.patch) while one request runs. Several requests
at once always get the smaller number.

Environment:
- ``NEMOCHONK_DRAFTS=few,many``: the two numbers of drafts (empty: always ``num_speculative_tokens``). ``many`` has to
  be ``num_speculative_tokens``. ``cudagraph_capture_sizes`` needs ``many`` + 1, and ``few`` + 1 times the numbers of
  requests.
- ``NEMOCHONK_DRAFT_COST``: the time of the additional drafts as a share of the shorter step (default 0.16).
"""

import os

#: The weight of a step in the averages
RATE: float = 1 / 16
#: The averages at the start of an answer: those of chat
START: tuple[float, float] = (0.6, 0.35)


def choices() -> tuple[int, int] | None:
    """The two numbers of drafts, or None if the number does not change."""
    few, _, many = os.environ.get("NEMOCHONK_DRAFTS", "").partition(",")
    return (int(few), int(many)) if few and many else None


class DraftCount:
    """Chooses between two numbers of drafts for one request at a time."""

    def __init__(self, few: int, many: int, cost: float | None = None) -> None:
        if not 2 <= few < many:
            raise ValueError("NEMOCHONK_DRAFTS needs two numbers of drafts, 2 or more, the smaller one first")
        self.few: int = few
        self.many: int = many
        self.cost: float = float(os.environ.get("NEMOCHONK_DRAFT_COST", "0.16")) if cost is None else cost
        self.request: str = ""
        #: The averages of whether at least one and at least two drafts were accepted
        self.one: float = START[0]
        self.two: float = START[1]

    def update(self, request: str, drafted: int, accepted: int) -> None:
        """Count the result of a step."""
        if request != self.request:
            self.request = request
            self.one, self.two = START
        if drafted >= 2:
            self.one += RATE * ((accepted >= 1) - self.one)
            self.two += RATE * ((accepted >= 2) - self.two)

    def next(self, request: str) -> int:
        """The number of drafts for the next step of a request."""
        if request != self.request or self.one <= 0:
            return self.few
        # Each further draft is accepted as often as the second one after the first one
        again = self.two / self.one
        tokens = 1 + self.one + sum(self.two * again ** i for i in range(self.few - 1))
        gain = sum(self.two * again ** (i - 1) for i in range(self.few, self.many))
        return self.many if gain > self.cost * tokens else self.few


def make() -> DraftCount | None:
    """The choice for the scheduler, if there is one."""
    both = choices()
    return DraftCount(*both) if both else None
