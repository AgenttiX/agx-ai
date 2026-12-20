"""How many of a prompt chunk's cold experts the CPU computes while the GPU streams the others (agx_offload.py).

Both should finish together. The GPU's time is that of the copies and that of its other work on the block (the mixer,
the hot experts), which grows with the chunk's tokens; the CPU's grows with its experts and their (token, expert) pairs.
The constants were measured on two RTX A4000 with 8 threads of a Zen 2 CPU each (552 blocks, 96 to 7744 tokens;
median error 8 % for the GPU and 15 % for the CPU). For other machines and loads, both are corrected by the
measured times.
"""

import numpy as np

#: ms of the GPU: fixed, per streamed expert, per token of the chunk
GPU_MS: tuple[float, float, float] = (2.0, 0.097, 0.0043)
#: ms of the CPU: fixed, per expert, per pair, while the GPU copies
CPU_MS: tuple[float, float, float] = (0.13, 0.048, 0.019)
#: The CPU should be ready a little earlier: each ms that it is late is lost, each ms that it is early only about half
MARGIN: float = 0.85
#: The weight of a block in the corrections, and the limits of a block's ratio (the first blocks compile kernels)
RATE: float = 0.1
OUTLIER: tuple[float, float] = (0.5, 2.0)
#: The CPU's correction if it was ready first: its time is not known then, so look for the limit slowly
EARLY: float = 0.998
LIMITS: tuple[float, float] = (0.1, 10.0)


class CpuShare:
    """Splits the cold experts of prompt chunks between the CPU and the GPU."""

    def __init__(self) -> None:
        #: The times as multiples of GPU_MS and CPU_MS
        self.gpu: float = 1.0
        self.cpu: float = 1.0
        #: The expected times of the latest block, without the corrections
        self.expected: tuple[float, float] = (0.0, 0.0)

    def choose(self, tokens: int, counts: np.ndarray) -> int:
        """How many of the cold experts of a chunk's block the CPU computes.

        Args:
            tokens: the chunk's tokens
            counts: the tokens of each cold expert, the least used first
        """
        n = np.arange(len(counts) + 1)
        cpu = CPU_MS[0] + CPU_MS[1] * n + CPU_MS[2] * np.concatenate(([0], np.cumsum(counts)))
        gpu = GPU_MS[0] + GPU_MS[1] * n[::-1] + GPU_MS[2] * tokens
        share = max(int(np.searchsorted(cpu * self.cpu > gpu * self.gpu * MARGIN, True)) - 1, 0)
        self.expected = float(gpu[share]), float(cpu[share])
        return share

    def update(self, gpu_ms: float, late_ms: float) -> None:
        """Count the latest block: the GPU's time, and how long it then waited for the CPU (0: not at all)."""
        gpu, cpu = self.expected
        self.gpu = corrected(self.gpu, gpu_ms / gpu)
        if late_ms > 0 or cpu * self.cpu > gpu_ms:
            self.cpu = corrected(self.cpu, (gpu_ms + late_ms) / cpu)
        else:
            self.cpu = max(self.cpu * EARLY, LIMITS[0])


def corrected(scale: float, measured: float) -> float:
    """A correction moved towards a block's measured one."""
    ratio = min(max(measured / scale, OUTLIER[0]), OUTLIER[1])
    return min(max(scale * (1 + RATE * (ratio - 1)), LIMITS[0]), LIMITS[1])
