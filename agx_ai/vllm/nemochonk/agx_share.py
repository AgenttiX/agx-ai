"""Who computes a prompt chunk's cold experts: the CPU, the Radeon VII, or the GPU after a copy (agx_offload.py).

All should finish together. The GPU's time is that of the copies and that of its other work on the block (the mixer,
the hot experts), which grows with the chunk's tokens; the CPU's grows with its experts and their (token, expert)
pairs, the Radeon VII's with its batches of 16 tokens of an expert. The constants of the GPU and the CPU were measured
on two RTX A4000 with 8 threads of a Zen 2 CPU each (552 blocks, 96 to 7744 tokens; median error 8 % for the GPU and
15 % for the CPU). For other machines and loads, all are corrected by the measured times.
"""

from typing import NamedTuple

import numpy as np

#: ms of the GPU: fixed, per streamed expert, per token of the chunk
GPU_MS: tuple[float, float, float] = (2.0, 0.097, 0.0043)
#: ms of the CPU: fixed, per expert, per pair, while the GPU copies
CPU_MS: tuple[float, float, float] = (0.13, 0.048, 0.019)
#: ms of the Radeon VII: fixed, per batch, per token of the chunk (the copies of the inputs and the outputs)
RADEON_MS: tuple[float, float, float] = (1.0, 0.0145, 0.00055)
#: Tokens per batch of the Radeon VII (rvii_prompt.h)
BATCH: int = 16
#: The others should be ready a little earlier than the GPU: each ms that they are late is lost, each ms that they are
#: early only about half
MARGIN: float = 0.85
#: The weight of a block in the corrections, and the limits of a block's ratio (the first blocks compile kernels)
RATE: float = 0.1
OUTLIER: tuple[float, float] = (0.5, 2.0)
LIMITS: tuple[float, float] = (0.1, 10.0)


class Shares(NamedTuple):
    """The places of the cold experts that each one computes."""

    cpu: np.ndarray
    radeon: np.ndarray
    streamed: np.ndarray


class Split:
    """Splits the cold experts of prompt chunks."""

    def __init__(self) -> None:
        #: The times as multiples of GPU_MS, CPU_MS and RADEON_MS
        self.gpu: float = 1.0
        self.cpu: float = 1.0
        self.radeon: float = 1.0
        #: The expected times of the latest block, without the corrections
        self.expected: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def choose(self, tokens: int, counts: np.ndarray, there: np.ndarray | None = None) -> Shares:
        """Split the cold experts of a chunk's block.

        The Radeon VII gets as many of its experts as it can compute in time, the CPU the least used of the others.

        Args:
            tokens: the chunk's tokens
            counts: the tokens of each cold expert, the least used first
            there: whether each of them is on the Radeon VII (None: it does not compute)
        """
        mine = np.nonzero(there)[0] if there is not None else np.zeros(0, dtype=np.int64)
        batches = np.concatenate(([0], np.cumsum(-(-counts[mine] // BATCH))))
        low, high = 0, len(mine)
        n = high  # mostly, it has the time for all of them
        while True:
            shares, gpu, cpu = self._others(tokens, counts, mine[:n])
            radeon = RADEON_MS[0] + RADEON_MS[1] * float(batches[n]) + RADEON_MS[2] * tokens
            if n == 0 or radeon * self.radeon <= gpu * self.gpu * MARGIN:
                low = n
            else:
                high = n - 1
            if low >= high and n == low:
                break
            n = (low + high + 1) // 2
        self.expected = gpu, cpu, radeon
        return shares

    def _others(self, tokens: int, counts: np.ndarray, radeon: np.ndarray) -> tuple[Shares, float, float]:
        """Split the experts that the Radeon VII does not compute, and the expected times of the GPU and the CPU."""
        rest = np.delete(np.arange(len(counts)), radeon)
        n = np.arange(len(rest) + 1)
        cpu = CPU_MS[0] + CPU_MS[1] * n + CPU_MS[2] * np.concatenate(([0], np.cumsum(counts[rest])))
        gpu = GPU_MS[0] + GPU_MS[1] * n[::-1] + GPU_MS[2] * tokens
        share = max(int(np.searchsorted(cpu * self.cpu > gpu * self.gpu * MARGIN, True)) - 1, 0)
        return Shares(rest[:share], radeon, rest[share:]), float(gpu[share]), float(cpu[share])

    def update(self, gpu_ms: float, cpu_ms: float | None = None, radeon_ms: float | None = None) -> None:
        """Count the latest block: the times until each one was ready (None: it had no experts)."""
        gpu, cpu, radeon = self.expected
        self.gpu = corrected(self.gpu, gpu_ms / gpu)
        if cpu_ms is not None:
            self.cpu = corrected(self.cpu, cpu_ms / cpu)
        if radeon_ms is not None:
            self.radeon = corrected(self.radeon, radeon_ms / radeon)
        else:  # not measured: back towards the constants, so that it gets work again after a neighbour's
            self.radeon += RATE * (1 - self.radeon)


def fill_batches(experts: np.ndarray, slots: np.ndarray, pairs: np.ndarray, weights: np.ndarray, offsets: np.ndarray,
                 top_k: int, empty: int, out: tuple[np.ndarray, np.ndarray, np.ndarray]) -> int:
    """Write the batches of the Radeon VII's experts: the pairs of each expert fill its batches one after another.

    Args:
        experts: the experts
        slots: where each of them is on the Radeon VII
        pairs: the chunk's (token, expert) pairs sorted by expert, as token * top_k + k
        weights: the weight of each pair, in the order of the tokens
        offsets: where the pairs of each of the block's experts start in pairs
        top_k: the experts per token
        empty: the token of the places without a pair, which get the weight 0
        out: the slot ``[batches]``, the tokens and the weights ``[batches, BATCH]`` of the batches

    Returns:
        The number of batches.
    """
    counts = offsets[experts + 1] - offsets[experts]
    per_expert = -(-counts // BATCH)
    batches = int(per_expert.sum())
    rank = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    place = np.repeat((np.cumsum(per_expert) - per_expert) * BATCH, counts) + rank
    index = pairs[np.repeat(offsets[experts], counts) + rank]
    out[0][:batches] = np.repeat(slots, per_expert)
    token, weight = (part[:batches].reshape(-1) for part in out[1:])  # views
    token[:], weight[:] = empty, 0
    token[place], weight[place] = index // top_k, weights[index]
    return batches


def corrected(scale: float, measured: float) -> float:
    """A correction moved towards a block's measured one."""
    ratio = min(max(measured / scale, OUTLIER[0]), OUTLIER[1])
    return min(max(scale * (1 + RATE * (ratio - 1)), LIMITS[0]), LIMITS[1])
