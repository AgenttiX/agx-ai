r"""Checks of Mistral 5 Nano's own kernels for several requests, in the image without the model.

- The VRAM's copy of the K/V (``agx_ampere.Mirror``): its rows are those of the RAM, also if two blocks of a step have
  the same frame.
- The indexer's decode scores (``agx_indexer.step_scores``): those of the CUDA kernel, and the same positions, for
  steps of 1-5 requests.

Takes a few seconds and ~200 MiB of VRAM, so it also runs next to a server:

    docker run --rm --gpus '"device=0"' --memory 8g -e NEMOCHONK_KV_RAM=1 --entrypoint python3 \\
        ghcr.io/agenttix/agx-ai/vllm-nemochonk -m vllm.models.mistral.mistral_large5.nvidia.check_kernels
"""

import ctypes
import sys
from typing import Any

import torch
from vllm.models.mistral.mistral_large5.nvidia import agx_ampere, agx_indexer  # pyrefly: ignore[missing-import]
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import (  # pyrefly: ignore[missing-import]
    FP8_ROW_BYTES,
    write_fp8_rows,
)

BLOCK: int = 1344
BLOCKS: int = 200
DEVICE: str = "cuda"


class Cache:
    """A layer's K/V rows in the RAM with their copy in the VRAM, and which rows are in use."""

    def __init__(self) -> None:
        stub = torch.zeros((BLOCKS, BLOCK, agx_ampere.KV_RAM_STUB_BYTES), dtype=torch.uint8, device=DEVICE)
        self.rows: torch.Tensor = agx_ampere.host_kv(stub, FP8_ROW_BYTES)
        self.mirror: Any = agx_ampere.mirror(self.rows)
        assert self.mirror is not None, "NEMOCHONK_KV_VRAM is 0"
        self.frames: int = self.mirror.tags.shape[0]
        self.used: torch.Tensor = torch.zeros((BLOCKS, BLOCK), dtype=torch.bool, device=DEVICE)

    def write(self, *parts: tuple[int, int, int]) -> None:
        """Write rows in one step: (block, first row, end) of each part. From its first row, a block is used anew."""
        for block, start, _ in parts:
            if start == 0:
                self.used[block] = False
        slots = torch.cat([torch.arange(b * BLOCK + i, b * BLOCK + j, device=DEVICE) for b, i, j in parts])
        k, v = (torch.randn((len(slots), 256), device=DEVICE, dtype=torch.bfloat16) for _ in range(2))
        write_fp8_rows(k, v, self.rows, slots)
        self.used[slots // BLOCK, slots % BLOCK] = True

    def wrong(self) -> int:
        """The rows in the VRAM that differ from those in the RAM."""
        return sum(int((self.mirror.rows[f][self.used[b]] != self.rows[b][self.used[b]]).any(-1).sum())
                   for f, b in enumerate(self.mirror.tags.tolist()) if b >= 0)


def check_mirror() -> bool:
    """Write blocks whose frames collide."""
    cache, whole, goes_on = Cache(), 0, 0
    for i in range(40):
        cache.write((4 + i, 0, BLOCK), (4 + i + cache.frames, 0, BLOCK), (150, 0, BLOCK))
        whole += cache.wrong()
    for i in range(40):
        block = 100 + i
        cache.write((block, 0, 700))
        cache.write((block, 700, BLOCK), (block - cache.frames, 0, 500))
        goes_on += cache.wrong()
    print(f"K/V in the VRAM: {whole} wrong rows with two new blocks in a frame, {goes_on} if one of them goes on")
    return whole + goes_on == 0


def check_indexer() -> bool:
    """Compare the decode scores of several requests with the CUDA kernel's."""
    pages, width = 2000, 512
    keys = torch.zeros((pages, 64 * 132), dtype=torch.uint8, device=DEVICE)
    keys[:, :64 * 128] = torch.randint(0, 256, (pages, 64 * 128), dtype=torch.uint8, device=DEVICE)
    keys[:, 64 * 128:] = (torch.rand((pages, 64), device=DEVICE) * 0.02).view(torch.uint8)
    keys = keys.view(torch.int8).view(pages, 64, 132)
    right = True
    for requests, tokens in ((1, 3), (1, 4), (2, 3), (3, 3), (4, 3), (4, 1), (5, 1)):
        n = requests * tokens
        q = torch.randn((n, 4, 128), device=DEVICE, dtype=torch.bfloat16)
        weights = torch.rand((n, 4), device=DEVICE)
        table = torch.stack([torch.randperm(pages, device=DEVICE)[:width] for _ in range(requests)]).int()
        table = table.repeat_interleave(tokens, 0).contiguous()
        lens = torch.randint(100, width * 64 - 8, (requests, 1), device=DEVICE) + torch.arange(tokens, device=DEVICE)
        lens = lens.flatten().int().contiguous()
        ours, reference = (torch.zeros((n, width * 64), device=DEVICE) for _ in range(2))
        agx_indexer.step_scores(q, weights, keys, table, lens, ours, tokens)
        p = agx_ampere.pointer
        agx_ampere.check(agx_ampere.library().nemo_score(
            p(q), p(weights), p(keys), ctypes.c_size_t(keys.stride(0)), p(table), ctypes.c_size_t(table.stride(0)),
            p(lens), n, 1, p(reference), width * 64, agx_ampere.stream()))
        seen = torch.arange(width * 64, device=DEVICE)[None] < lens[:, None]
        error = (((ours - reference).abs() * seen).max() / (reference * seen).max()).item()
        picked = [torch.full((n, 2048), -1, dtype=torch.int32, device=DEVICE) for _ in range(2)]
        agx_indexer.topk(ours, lens, picked[0])
        agx_indexer.topk(reference, lens, picked[1])
        same = int((picked[0] == picked[1]).all(1).sum())
        print(f"Indexer, {requests} requests x {tokens} tokens: error {error:.1e}, the same positions for {same}/{n}")
        right &= error < 1e-6 and same == n
    return right


if __name__ == "__main__":
    torch.manual_seed(0)
    results = [check_mirror(), check_indexer()]
    sys.exit(0 if all(results) else 1)
