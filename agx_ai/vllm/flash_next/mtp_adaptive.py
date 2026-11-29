# SPDX-License-Identifier: Apache-2.0
"""agx-ai: the adaptive MTP depth of the scheduler (QWEN38_MTP_ADAPTIVE=1, mtp-adaptive.patch).

Copied by vllm-rtx3090-flash-next/Dockerfile to vllm/v1/core/sched/agx_mtp_adaptive.py, which the patched
scheduler.py imports. See vllm-rtx3090-flash-next/README.md (BF16 decode requests and the adaptive MTP depth).
"""

import logging
import os
import time

from vllm.logger import init_logger

logger: logging.Logger = init_logger(__name__)


class AdaptiveDepth:
    """The MTP depth chosen per step from the drafts' recent acceptance and the measured step times.

    Keeps an exponential average of the conditional acceptance of each draft position (accepted, given that the
    previous ones were) and of the time of a step with K drafts (the time between two outputs of decode steps), and
    chooses the K that maximizes the expected tokens per second, (1 + sum_k prod_{i <= k} a_i) / T(K). The times of
    depths not measured yet are extrapolated from the measured ones (at least QWEN38_MTP_COST, default 0.1, of a
    step's time per draft), and acceptances of positions beyond the drafted ones drift towards the last observed
    one, so that a high acceptance tries more drafts again. QWEN38_MTP_MIN (default 1) bounds K from below,
    num_speculative_tokens (MTP_DEPTH) from above.
    """

    def __init__(self, k_max: int) -> None:
        self.k_max: int = k_max
        self.k_min: int = max(1, min(k_max, int(os.environ.get("QWEN38_MTP_MIN", "1"))))
        self.cost: float = float(os.environ.get("QWEN38_MTP_COST", "0.1"))
        self.alpha: float = float(os.environ.get("QWEN38_MTP_ALPHA", "0.15"))
        self.acc: list[float] = [0.6] * k_max
        self.time: list[float | None] = [None] * (k_max + 1)  # seconds per step with K drafts
        self.last_k: int = min(k_max, max(self.k_min, 3))
        self._t_prev: float | None = None
        self.steps: int = 0
        self.k_sum: int = 0
        self.tokens: int = 0

    def observe(self, drafts: int, accepted: int) -> None:
        """A verify step with `drafts` drafts, of which the first `accepted` were accepted."""
        now = time.monotonic()
        dt = None if self._t_prev is None else now - self._t_prev
        self._t_prev = now
        if drafts <= 0:
            return
        if dt is not None and 0.0 < dt < 0.3:  # (not after a pause or a prefill)
            t = self.time[drafts]
            self.time[drafts] = dt if t is None else t + 0.1 * (dt - t)
        a = self.alpha
        for i in range(min(accepted, drafts)):
            self.acc[i] += a * (1.0 - self.acc[i])
        if accepted < drafts:
            self.acc[accepted] -= a * self.acc[accepted]
        last = self.acc[min(accepted, drafts - 1)]
        for i in range(drafts, self.k_max):
            self.acc[i] += 0.5 * a * (last - self.acc[i])
        self.steps += 1
        self.k_sum += drafts
        self.tokens += accepted + 1
        if self.steps % 2000 == 0:
            logger.info("Adaptive MTP depth: %.2f drafts and %.2f tokens per step in the last 2000 steps; "
                        "conditional acceptance per position %s; ms per step by depth %s", self.k_sum / 2000,
                        self.tokens / 2000, " ".join(f"{v:.2f}" for v in self.acc),
                        " ".join("-" if t is None else f"{1000 * t:.1f}" for t in self.time[1:]))
            self.k_sum = self.tokens = 0

    def _step_time(self, k: int) -> float:
        known = [(j, t) for j, t in enumerate(self.time) if t is not None and j > 0]
        if self.time[k] is not None:
            return self.time[k]  # type: ignore[return-value]
        if not known:
            return 1.0 + self.cost * k
        base = min(t for _, t in known)
        slope = self.cost * base
        if len(known) >= 2:  # the measured slope, if steeper
            (j0, t0), (j1, t1) = min(known), max(known)
            slope = max(slope, (t1 - t0) / (j1 - j0))
        j, t = min(known, key=lambda jt: abs(jt[0] - k))
        return max(base * 0.5, t + slope * (k - j))

    def choose(self) -> int:
        """The number of drafts of the next step: the one with the most expected tokens per second."""
        best_k, best, expect, surv = self.k_min, -1.0, 1.0, 1.0
        for k in range(1, self.k_max + 1):
            surv *= self.acc[k - 1]
            expect += surv
            if k >= self.k_min:
                v = expect / self._step_time(k)
                if v > best:
                    best_k, best = k, v
        self.last_k = best_k
        return best_k
