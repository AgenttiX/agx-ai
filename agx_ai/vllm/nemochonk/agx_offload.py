"""The routed experts of Mistral 5 Nano split between the RTX 3090, the CPU and the RAM (the fast path of agx_experts).

- The most used experts of each block (``NEMOCHONK_HOT``) are in the VRAM, in the layout of Humming's MXFP4 kernels. The
  others are in pinned RAM, in the layout of the CPU kernel (``experts/expert_kernel.h``). ``NEMOCHONK_HOT_BLOCKS``
  gives each block a number of its own (a list of BLOCKS numbers separated by commas), e.g. more for the first blocks,
  whose routers spread the tokens over more experts. Few different numbers are better than many: with 21, the first
  prompts of a start were 3-7 % slower (probably the first use of Humming's kernels, which it caches by a configuration
  that includes the number of experts), with three not.
  The Radeon VII's worker (``rvii_prepare.py``) assumes ``NEMOCHONK_HOT`` in all blocks.
- Decode steps (up to 16 tokens) send the cold experts' inputs to a CPU thread pool (``experts/server.cpp``) with a CUDA
  kernel, compute the hot ones, and add the CPU's result (``experts/bridge.cu``). Nothing of it needs Python, so CUDA
  graphs can replay it.
- Prompt chunks stream the cold experts that they use to the GPU, while the CPU computes the least used of them and the
  Radeon VII's worker, if it runs, those that it has (``experts/rvii_prompt.h``; ``NEMOCHONK_RVII_PREFILL=0``: none).
- With tensor parallelism (``vllm-rtx-a4000-mistral5``), each of the n GPUs owns every n-th expert of each block's
  ranking: the first ``NEMOCHONK_HOT`` of its own in its VRAM, the rest in its own pinned RAM with its own CPU server
  (``NEMOCHONK_CPUS`` per GPU, separated by ``;``). Each GPU adds its own experts' outputs, and an all-reduce sums them.
  In decode steps, the CPU servers take work from each other (``NEMOCHONK_STEAL=0`` turns it off), as the all-reduce
  waits for the slower one: the cold experts are in memory that all GPUs' processes map.
- In decode steps of up to 4 tokens, the GPU can compute up to ``NEMOCHONK_DIRECT=n`` (default 0) of its cold experts
  itself, read from the pinned RAM over PCIe by a CUDA kernel on a second stream, while the CPU computes the others:
  round(``NEMOCHONK_DIRECT_SHARE`` * cold experts of the step - ``NEMOCHONK_DIRECT_OFFSET``) of them.
- With DIMMs of different sizes, a part of the RAM is interleaved over fewer channels and read at less than half of the
  speed of the rest. ``NEMOCHONK_PLACE=1`` measures the places of the cold experts in the RAM at the start, and puts the
  most used ones in the fastest places. ``NEMOCHONK_PLACE_EXTRA=n`` allocates n GiB more on each GPU's process for the
  measurement, and gives the slowest places back.
- With ``NEMOCHONK_PREDICT=1`` (default 0), the CPU reads the next block's cold experts into its L3 caches while it
  waits for the request. The residual changes slowly from block to block, so the next block's router predicts them from
  this block's input (``experts/predict.cu``). The output does not depend on it. With one GPU, the server then has a
  board of its own for its lists of jobs per L3 cache (``experts/server.cpp``), and leaves out the Radeon VII's experts.
"""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import ctypes
import json
import logging
import mmap
import os
from pathlib import Path
import time
from typing import Any, NamedTuple

from humming.layer import HummingLayer, HummingMethod
import numpy as np
import torch
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.models.mistral.mistral_large5.nvidia import agx_int8, agx_push  # pyrefly: ignore[missing-import]
from vllm.models.mistral.mistral_large5.nvidia.agx_ampere import (  # pyrefly: ignore[missing-import]
    check,
    huge_pages,
    library,
    pointer,
    stream,
)
from vllm.models.mistral.mistral_large5.nvidia.agx_places import runs  # pyrefly: ignore[missing-import]
from vllm.models.mistral.mistral_large5.nvidia.agx_share import BATCH, Split, fill_batches  # pyrefly: ignore[missing-import]
from vllm.models.mistral.mistral_large5.nvidia.mlp import _clamped_relu2_kernel  # pyrefly: ignore[missing-import]

logger: logging.Logger = logging.getLogger("vllm.nemochonk")

LATENT: int = 768
HIDDEN: int = 4096
EXPERTS: int = 512
TOP_K: int = 10
#: MoE blocks: the model's 28 and the MTP drafter's
BLOCKS: int = 29
STEP_TOKENS: int = 16
#: The most tokens of a step in which the GPU computes cold experts from the RAM (bridge.cu)
DIRECT_TOKENS: int = 4
#: (token, expert) pairs per run of the experts in a prompt chunk: 8 KiB of VRAM each for the neurons
MAX_PAIRS: int = 12288
#: Experts per group streamed to the GPU, groups in the VRAM (one is filled while another one is used), experts per copy
#: and buffers for the copies
GROUP: int = 48
POOLS: int = 2
COPY: int = 12
COPIES: int = 3
#: Hot experts whose w2 a prompt chunk converts at a time
HOT_GROUP: int = 52
#: Not in Python's mmap: map the pages of a range now (Linux 5.14)
MADV_POPULATE_READ: int = 22
#: Slot of an expert that this GPU's CPU server computes, and of one that another GPU of the tensor parallel group owns
CPU: int = -1
OTHER: int = -2


#: Every how many steps a prompt gets a chunk while other requests generate (prefill-schedule-interval, set by
#: agx_experts.make_experts)
PROMPT_INTERVAL: int = 1

#: What a block does with the sum of its experts, or None if it cannot on the hot experts' stream
type Epilogue = Callable[[torch.Tensor], torch.Tensor | None]

#: Humming's kernels for the rows of a list of experts
COMPUTE: str = json.dumps({"gemm_type": "indexed"})


class Submitted(NamedTuple):
    """A decode step's experts between begin() and finish()."""

    block: int
    x: torch.Tensor
    weights: torch.Tensor
    #: The slots of the experts on this GPU, -1 for the others
    local: torch.Tensor
    #: Whether the GPU computes some of the cold experts from the RAM
    direct: bool
    #: The sums of the hot experts, computed on another stream since begin() (NEMOCHONK_HOT_EARLY), or None
    part: torch.Tensor | None = None
    #: The epilogue of the sum of all experts, computed on that stream too (NEMOCHONK_HOT_FINISH), or None
    result: torch.Tensor | None = None


class Chunk(NamedTuple):
    """A prompt chunk's experts between begin() and finish()."""

    block: int
    x: torch.Tensor
    #: The weights of the (token, expert) pairs
    weights: torch.Tensor
    #: The pairs sorted by expert, and where each expert's pairs start
    order: torch.Tensor
    offsets: np.ndarray
    #: The experts of the chunk in the VRAM, and those streamed from the RAM in groups
    hot: np.ndarray
    groups: list[np.ndarray]
    #: The tokens of the CPU's experts, and the sums of these experts, once it has finished
    pending: tuple[torch.Tensor, torch.Tensor] | None
    #: The experts that the Radeon VII computes
    radeon: np.ndarray | None
    #: The sum of the first hot experts, computed since begin() (NEMOCHONK_HOT_EARLY), or None
    part: torch.Tensor | None = None
    #: The groups whose outputs advance() has added to part, after those of all hot experts
    done: int = 0


def other_requests_generate() -> bool:
    """Whether the present step has decode tokens of other requests next to a prompt's chunk."""
    metadata = get_forward_context().attn_metadata
    return isinstance(metadata, dict) and any(
        getattr(m, "num_decodes", 0) > 0 and getattr(m, "num_prefills", 0) > 0 for m in metadata.values())


def cpu_list(spec: str) -> list[int]:
    """Parse a list of CPUs such as ``1-3,8``."""
    out: list[int] = []
    for part in spec.split(","):
        first, _, last = part.partition("-")
        out += range(int(first), int(last or first) + 1)
    return out


def shared_memory(size: int) -> tuple[mmap.mmap, int]:
    """Memory that other processes of the container can map (peer_memory), and its file descriptor.

    An anonymous file instead of one in /dev/shm: with ``ipc: host`` that is the host's, where a killed container would
    leave the experts behind.
    """
    fd = os.memfd_create("nemochonk-experts")
    os.ftruncate(fd, size)
    return mmap.mmap(fd, size, flags=mmap.MAP_SHARED), fd


def peer_memory(pid: int, fd: int, parts: list[tuple[int, int]]) -> mmap.mmap:
    """Map the shared_memory of another process.

    Only the pages of the parts (the first byte and the end of each) are mapped at once, so that the decode steps have
    no page faults. The others must not be touched, as that would allocate those that the other process has given back.
    """
    with Path(f"/proc/{pid}/fd/{fd}").open("r+b") as f:
        memory = mmap.mmap(f.fileno(), 0, flags=mmap.MAP_SHARED)
    for start, end in parts:
        memory.madvise(MADV_POPULATE_READ, start, end - start)
    return memory


def address_of(memory: mmap.mmap) -> int:
    """The address of a memory map."""
    return ctypes.addressof(ctypes.c_char.from_buffer(memory))


def cpu_siblings(cpus: list[int], root: Path = Path("/sys/devices/system/cpu")) -> set[int]:
    """These CPUs and those that share a core with them (SMT)."""
    out = set(cpus)
    for cpu in cpus:
        path = root / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        if path.exists():
            out.update(cpu_list(path.read_text().strip()))
    return out


def leave_cores(cpus: list[int]) -> None:
    """Keep this process's threads (and the ones that they start) off the cores of the expert threads.

    Those spin between the blocks. The scheduler often ran vLLM's main thread on the second hardware thread of one of
    these cores: a step took 9 % longer (README.md).
    """
    others = os.sched_getaffinity(0) - cpu_siblings(cpus)
    if len(others) < 4:  # too few cores for both
        return
    for task in Path("/proc/self/task").iterdir():
        with contextlib.suppress(OSError):  # a thread that has just ended
            os.sched_setaffinity(int(task.name), others)


class RadeonPrompts:
    """The Radeon VII's part of prompt chunks: the segment that its worker shares (``experts/rvii_prompt.h``)."""

    def __init__(self, lib: ctypes.CDLL, server: ctypes.c_void_p) -> None:
        self.lib: ctypes.CDLL = lib
        self.server: ctypes.c_void_p = server
        layout = (ctypes.c_size_t * 9)()
        lib.nemo_prompt_layout(layout)
        self.bytes: int = layout[0]
        self.offsets: list[int] = layout[1:7]
        self.max_tokens: int = layout[7]
        self.max_batches: int = layout[8]
        self.base: int = 0
        self.slots: np.ndarray = np.full((BLOCKS, EXPERTS), -1, dtype=np.int32)
        #: For the copy of x, next to the GPU's other work
        self.stream: torch.cuda.Stream = torch.cuda.Stream()

    def _part(self, index: int, dtype: torch.dtype, *shape: int) -> torch.Tensor:
        """A part of the segment."""
        size = int(np.prod(shape)) * dtype.itemsize
        memory = (ctypes.c_char * size).from_address(self.base + self.offsets[index])
        return torch.frombuffer(memory, dtype=dtype).view(shape)

    def begin(self, tokens: int) -> np.ndarray | None:
        """The slots of all experts on the Radeon VII, which keep them until finish(), or None if it cannot compute."""
        if tokens > self.max_tokens:
            return None
        base = self.lib.nemo_prompt_begin(self.server, self.slots.ctypes.data_as(ctypes.c_void_p))
        if not base:
            return None
        if not self.base:  # the server maps it once
            check(self.lib.nemo_pin(pointer(base), ctypes.c_size_t(self.bytes)))
            self.base = base
            rows = (self.max_batches, BATCH)
            self.slot: np.ndarray = self._part(0, torch.int32, self.max_batches).numpy()
            self.token: np.ndarray = self._part(1, torch.int32, *rows).numpy()
            self.weight: np.ndarray = self._part(2, torch.float32, *rows).numpy()
            self.x: torch.Tensor = self._part(3, torch.float16, self.max_tokens, LATENT)
            self.y: torch.Tensor = self._part(4, torch.float32, self.max_tokens, LATENT)
            self.number: torch.Tensor = self._part(5, torch.int64, 1)
        return self.slots

    def release(self) -> None:
        """Let the worker replace experts again, without having sent anything after begin()."""
        self.lib.nemo_prompt_cancel(self.server)

    def send(self, block: int, experts: np.ndarray, x: torch.Tensor, pairs: np.ndarray, weights: np.ndarray,
             offsets: np.ndarray) -> None:
        """Let the worker compute some experts of a chunk.

        Args:
            block: the MoE block
            experts: its experts
            x: the inputs of the chunk's tokens
            pairs: the chunk's pairs sorted by expert (token * TOP_K + k)
            weights: the weight of each pair (in the order of the tokens)
            offsets: where each expert's pairs start
        """
        batches = fill_batches(experts, self.slots[block, experts], pairs, weights, offsets, TOP_K, self.max_tokens,
                               (self.slot, self.token, self.weight))
        number = self.lib.nemo_prompt_send(self.server, x.shape[0], batches)
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):  # the number after x
            self.x[:x.shape[0]].copy_(x.to(torch.float16), non_blocking=True)
            self.number.copy_(torch.full((1,), number, dtype=torch.int64, device=x.device), non_blocking=True)

    def finish(self) -> float:
        """Wait until y is complete. Returns the time (of time.perf_counter), or 0 if the worker has failed."""
        return self.lib.nemo_prompt_wait(self.server)


class Weights:
    """One of the two matrices of some experts in the VRAM in Humming's layout, and Humming's GEMM with it."""

    def __init__(self, experts: int, n: int, k: int) -> None:
        self.experts: int = experts
        layer: Any = HummingLayer(shape_n=n, shape_k=k, weight_config={"quant_method": "mxfp4"}, num_experts=experts,
                                  torch_dtype=torch.bfloat16).cuda()
        layer.weight_scale.data.fill_(127)
        layer.transform(allow_inplace=True)
        self.layer: Any = layer
        self.tuning: list = HummingMethod.get_default_tuning_configs(layer, gemm_type="indexed")
        self.tuning_str: str = json.dumps(self.tuning)

    def pointers(self, slot: int) -> list[ctypes.c_void_p]:
        """The addresses of the weights and the scales of a slot."""
        return [pointer(t.data_ptr() + slot * t[0].numel() * t.element_size())
                for t in (self.layer.weight, self.layer.weight_scale)]

    def gemm(self, x: torch.Tensor, ids: torch.Tensor, aligned: dict[int, Any], per_row: bool) -> torch.Tensor:
        """BF16 ``[tokens * k, n]`` for the experts in slots ids ``[tokens, k]`` (-1: none, the row is left undefined).

        x has a row per token, or with per_row one per pair. aligned caches the blocks of the same ids.
        """
        rows = ids.numel()
        block = next(c["block_shape"][0] for low, high, c in self.tuning if low < rows <= high)
        if block not in aligned:
            aligned[block] = moe_align_block_size(ids, block, self.experts, ignore_invalid_experts=True)
        sorted_ids, expert_ids, padded = aligned[block]
        out = torch.empty((rows, self.layer.shape_n), dtype=torch.bfloat16, device=x.device)
        self.layer(inputs=x, outputs=out, sorted_ids=sorted_ids, expert_ids=expert_ids, num_tokens_padded=padded,
                   top_k=1 if per_row else ids.shape[1], valid_shape_m=rows, compute_config=COMPUTE,
                   tuning_config=self.tuning_str)
        return out


class Pool:
    """Some experts in the VRAM in Humming's layout."""

    def __init__(self, experts: int) -> None:
        self.first: Weights = Weights(experts, HIDDEN, LATENT)
        self.second: Weights = Weights(experts, LATENT, HIDDEN)

    def pointers(self, slot: int) -> list[ctypes.c_void_p]:
        """The addresses of w1, s1, w2 and s2 of a slot."""
        return self.first.pointers(slot) + self.second.pointers(slot)


def hot_counts(default: int, spec: str) -> list[int]:
    """The hot experts of each block: default, or those of spec (BLOCKS numbers separated by commas)."""
    if not spec.strip():
        return [default] * BLOCKS
    counts = [int(n) for n in spec.split(",")]
    if len(counts) != BLOCKS or min(counts) < 1:  # the placement (NEMOCHONK_ADAPT) needs a pool in each block
        raise ValueError(f"NEMOCHONK_HOT_BLOCKS needs {BLOCKS} numbers of at least 1, got {spec!r}")
    return counts


class Hot:
    """The most used experts of a block: w1 in Humming's layout, w2 in that of the RAM (one row per neuron).

    The kernel of the decode steps (``experts/hot.cu``) reads only the rows of w2 of the nonzero neurons. Prompt chunks
    convert w2 for Humming's kernel, some experts at a time.
    """

    def __init__(self, experts: int, expert_bytes: int) -> None:
        self.first: Weights = Weights(experts, HIDDEN, LATENT)
        self.second: torch.Tensor = torch.empty((experts, expert_bytes // 2), dtype=torch.uint8, device="cuda")


def activate(h: torch.Tensor) -> None:
    """The fork's clamped squared ReLU in place: 100 MB less at the peak of a prompt (MAX_PAIRS pairs)."""
    block = 1024
    kernel: Any = _clamped_relu2_kernel
    kernel[(-(-h.numel() // block),)](h, h, h.numel(), 16.0, 1.0 / 16.0, BLOCK_SIZE=block, launch_pdl=False,
                                      num_warps=4)


def run_experts(first: Weights, second: Weights, x: torch.Tensor, ids: torch.Tensor,
                ids2: torch.Tensor) -> torch.Tensor:
    """The outputs ``[pairs, 768]`` of one expert per row of x: slots ids ``[pairs, 1]`` in first, ids2 in second."""
    aligned: dict[int, Any] = {}
    h = first.gemm(x, ids, aligned, True)
    activate(h)
    return second.gemm(h, ids2, aligned if ids2 is ids and first.experts == second.experts else {}, True)


def layout_tables() -> tuple[torch.Tensor, torch.Tensor]:
    """Order of Humming's weights in blocks of 16 inputs x 64 outputs (n * 16 + k), and of its scales in 64 outputs."""
    n, k = LATENT, 256
    index = torch.arange(n * k).view(n, k)
    scale_index = torch.arange(n * (k // 32)).view(n, k // 32)
    order, scale_order = torch.zeros(n * k, dtype=torch.long), torch.zeros(n * (k // 32), dtype=torch.long)
    for digit in range(5):
        v = (index >> (4 * digit)) & 15
        layer: Any = HummingLayer(shape_n=n, shape_k=k, weight_config={"quant_method": "mxfp4"}, num_experts=1,
                                  torch_dtype=torch.bfloat16).cuda()
        layer.load_from_tensors({
            "weight": (v[:, ::2] | (v[:, 1::2] << 4)).to(torch.uint8)[None],
            "weight_scale": (((scale_index >> (4 * digit)) & 15) + 100).to(torch.uint8)[None],
        })
        layer.transform()
        raw = layer.weight.data.contiguous().view(torch.uint8).flatten().cpu().long()
        order += torch.stack((raw & 15, raw >> 4), dim=-1).flatten() << (4 * digit)
        raw = layer.weight_scale.data.contiguous().view(torch.uint8).flatten().cpu().long()
        scale_order += (raw - 100) << (4 * digit)
    place = torch.arange(n * k)
    table = (order[:1024] // k) * 16 + order[:1024] % k
    expected = ((place % (n * 16)) // 1024 * 64 + table[place % 1024] // 16) * k + place // (n * 16) * 16 \
        + table[place % 1024] % 16
    scale_place = torch.arange(n * (k // 32))
    scale_table = scale_order[:64] // (k // 32)
    scale_expected = (scale_place % n // 64 * 64 + scale_table[scale_place % 64]) * (k // 32) + scale_place // n
    if not torch.equal(order, expected) or not torch.equal(scale_order, scale_expected):
        raise RuntimeError("Humming's MXFP4 layout has changed: adapt convert_weights_kernel in bridge.cu")
    return table.to(torch.uint16).cuda(), scale_table.to(torch.uint16).cuda()


class Offload:
    """The experts of all blocks, the CPU server and the buffers for streaming."""

    def __init__(self, tensors: dict[int, list[list[np.ndarray]]], rankings: dict[int, list[int]],
                 routers: dict[int, tuple[Any, torch.Tensor | None]]) -> None:
        """Load the experts from the checkpoint and start the CPU server.

        Args:
            tensors: the checkpoint's w1, s1, w2 and s2 of each expert of each block
            rankings: the experts of each block, the most used first
            routers: the target model's routers by block, and the biases of their scores
        """
        start = time.monotonic()
        self.lib: ctypes.CDLL = library()
        self.bytes: int = self.lib.nemo_expert_bytes()
        self.hot: int = int(os.environ.get("NEMOCHONK_HOT", "96"))
        #: The hot experts of each block (NEMOCHONK_HOT, or NEMOCHONK_HOT_BLOCKS)
        self.hots: list[int] = hot_counts(self.hot, os.environ.get("NEMOCHONK_HOT_BLOCKS", ""))
        self.rank: int = get_tensor_model_parallel_rank()
        self.ranks: int = get_tensor_model_parallel_world_size()
        # The experts of this GPU: every ranks-th of each ranking, so that the GPUs get equally used ones
        rankings = {b: ranking[self.rank::self.ranks] for b, ranking in rankings.items()}
        self.split: Split | None = Split() if os.environ.get("NEMOCHONK_CPU_PREFILL", "1") == "1" else None
        self.chunk_start: float = 0.0  # of the work on a prompt chunk's block
        self.table: torch.Tensor
        self.scale_table: torch.Tensor
        self.table, self.scale_table = layout_tables()
        self.adapt: bool = os.environ.get("NEMOCHONK_ADAPT", "1") == "1"
        self.place: bool = os.environ.get("NEMOCHONK_PLACE", "0") == "1"
        self.steal: bool = self.ranks > 1 and os.environ.get("NEMOCHONK_STEAL", "1") == "1"
        # With ADAPT, the hot experts are in the RAM too, as they can become cold ones
        if self.place:  # the most used cold experts of all blocks first, the hot ones last
            ranks = range(max(map(len, rankings.values())))
            cold = [(b, rankings[b][i]) for i in ranks for b in sorted(tensors) if self.hots[b] <= i < len(rankings[b])]
            if self.adapt:
                cold += [(b, rankings[b][i]) for i in ranks for b in sorted(tensors) if i < min(self.hots[b],
                                                                                              len(rankings[b]))]
        else:  # in the order that the Radeon VII's worker expects (experts/layout.h)
            cold = [(b, e) for b in sorted(tensors) for e in sorted(rankings[b][0 if self.adapt else self.hots[b]:])]
        extra = int(float(os.environ.get("NEMOCHONK_PLACE_EXTRA", "0")) * 2**30 / self.bytes) if self.place else 0
        arena_bytes = max(1, len(cold) + extra) * self.bytes
        fd = -1
        self.arena: mmap.mmap | None = None
        if self.steal:
            self.arena, fd = shared_memory(arena_bytes)
        elif self.place:
            self.arena = mmap.mmap(-1, arena_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        if self.arena is not None:
            if huge_pages():
                self.arena.madvise(mmap.MADV_HUGEPAGE)
            base = address_of(self.arena)
        else:  # shared memory, for the Radeon VII's worker
            base = self.lib.nemo_arena(ctypes.c_size_t(arena_bytes))
            if not base:
                raise RuntimeError(f"No memory for the experts ({arena_bytes / 2**30:.1f} GiB)")
        self.address: np.ndarray = np.zeros((BLOCKS, EXPERTS), dtype=np.uint64)
        places = self._places(len(cold), extra, base, fd)
        for i, (b, e) in zip(places, cold, strict=True):
            self.address[b, e] = base + i * self.bytes
        self._read([tensors[b][e] for b, e in cold], [int(self.address[b, e]) for b, e in cold])
        for first, end in runs(places):
            check(self.lib.nemo_pin(pointer(base + first * self.bytes), ctypes.c_size_t((end - first) * self.bytes)))
        if self.arena is None and len(cold) == BLOCKS * EXPERTS and self.lib.nemo_share_arena():
            logger.warning("The experts are not shared: those of the Radeon VII will not follow the usage")

        # Streaming: copies to the raw buffers on one stream, conversions to the staging pools on another one, both
        # during the GPU's other work on the main stream.
        self.raw: list[torch.Tensor] = [torch.empty(COPY * self.bytes, dtype=torch.uint8, device="cuda")
                                        for _ in range(COPIES)]
        self.converted: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(COPIES)]
        self.next_raw: int = 0
        self.staging: list[Pool] = [Pool(GROUP) for _ in range(POOLS)]
        self.ready: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(POOLS)]
        self.used: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(POOLS)]
        self.hot_second: Weights = Weights(HOT_GROUP, LATENT, HIDDEN)
        self.copy_stream: torch.cuda.Stream = torch.cuda.Stream()
        self.convert_stream: torch.cuda.Stream = torch.cuda.Stream()

        self.slots: torch.Tensor = torch.full((BLOCKS, EXPERTS), CPU if self.ranks == 1 else OTHER, dtype=torch.int32)
        for b, ranking in rankings.items():
            self.slots[b, torch.tensor(ranking[self.hots[b]:], dtype=torch.long)] = CPU
        self.pools: dict[int, Hot] = {}
        staged = torch.empty(COPY * self.bytes, dtype=torch.uint8, pin_memory=True)
        for b in sorted(tensors):
            hot = rankings[b][:self.hots[b]]
            self.slots[b, torch.tensor(hot, dtype=torch.long)] = torch.arange(len(hot), dtype=torch.int32)
            if not hot:
                continue
            pool = self.pools[b] = Hot(len(hot), self.bytes)
            for at in range(0, len(hot), COPY):
                part = hot[at:at + COPY]
                self._read([tensors[b][e] for e in part],
                           [staged.data_ptr() + i * self.bytes for i in range(len(part))])
                self.raw[0].copy_(staged)
                # w1 converted (w2 too, into a staging pool that nothing uses yet), w2 as it is
                check(self.lib.nemo_convert(pointer(self.raw[0]), *pool.first.pointers(at),
                                            *self.staging[0].second.pointers(0), pointer(self.table),
                                            pointer(self.scale_table), len(part), stream()))
                pool.second[at:at + len(part)] = self.raw[0].view(COPY, 2, -1)[:len(part), 1]
            torch.cuda.synchronize()
        self.host_slots: np.ndarray = self.slots.numpy().copy()
        self.slots = self.slots.cuda()

        self.shared: torch.Tensor = torch.zeros(self.lib.nemo_shared_bytes(), dtype=torch.uint8, pin_memory=True)
        self.counter: torch.Tensor = torch.zeros(1, dtype=torch.int64, device="cuda")
        spec = os.environ.get("NEMOCHONK_CPUS", "1-16").split(";")
        cpus = cpu_list(spec[self.rank % len(spec)])
        leave_cores([c for part in spec[:self.ranks] for c in cpu_list(part)])
        self.server: ctypes.c_void_p = ctypes.c_void_p(self.lib.nemo_server_start(
            pointer(self.shared), self.address.ctypes.data_as(ctypes.c_void_p), (ctypes.c_int * len(cpus))(*cpus),
            len(cpus)))
        self.radeon: RadeonPrompts | None = None
        if self.split and self.arena is None and os.environ.get("NEMOCHONK_RVII_PREFILL", "1") == "1":
            self.radeon = RadeonPrompts(self.lib, self.server)
        predict = os.environ.get("NEMOCHONK_PREDICT", "0") == "1"
        if self.steal:
            self._share({(b, e): int(i) for i, (b, e) in zip(places, cold, strict=True)}, fd)
        elif predict and self.ranks == 1:  # a board of its own, for the lists per L3 cache
            self.board: mmap.mmap = mmap.mmap(-1, -(-self.lib.nemo_board_bytes() // mmap.PAGESIZE) * mmap.PAGESIZE)
            self.lib.nemo_server_share(self.server, (ctypes.c_void_p * 1)(address_of(self.board)), 1, 0)
        # The cold experts that the GPU computes from the RAM in decode steps
        self.direct: int = int(os.environ.get("NEMOCHONK_DIRECT", "0"))
        self.direct_share: float = float(os.environ.get("NEMOCHONK_DIRECT_SHARE", "0.35"))
        self.direct_offset: float = float(os.environ.get("NEMOCHONK_DIRECT_OFFSET", "0.5"))
        self.direct_work: torch.Tensor = torch.zeros(self.lib.nemo_direct_bytes(), dtype=torch.uint8, device="cuda")
        self.direct_stream: torch.cuda.Stream = torch.cuda.Stream()
        # This GPU's process has pinned only its own experts, which are the only ones that it computes
        self.gpu_address: torch.Tensor = torch.from_numpy(self.address.astype(np.int64)).cuda()
        self.usage: np.ndarray = np.zeros((BLOCKS, EXPERTS), dtype=np.int64)
        #: The (token, expert) pairs of the decode steps, counted by the GPU
        self.decode_usage: torch.Tensor = torch.zeros((BLOCKS, EXPERTS), dtype=torch.int32, device="cuda")
        self.usage_path: str = os.environ.get("NEMOCHONK_USAGE", "") if self.rank == 0 else ""
        #: The steps from a chunk of the present prompt to the next one at most
        self.gap: int = 1
        self.predict_stream: torch.cuda.Stream = torch.cuda.Stream()
        self.predicting: bool = False
        #: The hot experts of a decode step's block start with the CPU's, next to the block's mixer: the mixer's small
        #: kernels and all-reduces leave the memory's bandwidth idle (../../../vllm-rtx-a4000-mistral5/changelog.md)
        self.hot_early: bool = os.environ.get("NEMOCHONK_HOT_EARLY", "0") == "1"
        #: ... and the sum with the CPU's experts, its all-reduce and the block's epilogue too
        self.hot_finish: bool = os.environ.get("NEMOCHONK_HOT_FINISH", "1") == "1"
        self.hot_stream: torch.cuda.Stream = torch.cuda.Stream()
        self.memory_every: float = float(os.environ.get("NEMOCHONK_MEMORY", "0"))
        self.memory_at: float = 0.0
        #: Each block's router and the biases of its scores, if the next block's experts are predicted
        self.routers: dict[int, tuple[Any, torch.Tensor | None]] = (
            routers if predict and (self.steal or self.ranks == 1) else {})
        self.placement: ctypes.c_void_p | None = (self._start_placement(rankings) if self.adapt and any(self.hots)
                                                   else None)
        logger.warning("Experts of GPU %d of %d: %s per block on the GPU, %d (%.1f GiB) in RAM, CPU threads %s, "
                       "loaded in %.0f s", self.rank, self.ranks,
                       self.hot if len(set(self.hots)) == 1 else ",".join(map(str, self.hots)), len(cold),
                       len(cold) * self.bytes / 2**30,
                       cpus,
                       time.monotonic() - start)

    def _places(self, n: int, extra: int, base: int, fd: int) -> list[int]:
        """Choose n of the n + extra places for experts in the arena, the fastest ones first (with NEMOCHONK_PLACE=1).

        Args:
            n: the number of experts
            extra: the places that are given back, the slowest ones
            base: the address of the arena
            fd: its file descriptor, or -1 if it is private memory
        """
        if not self.place:
            return list(range(n))
        assert self.arena is not None
        speeds = np.zeros(n + extra, dtype=np.float32)
        # One GPU's process after another, on the cores of all of them
        cpus = [c for spec in os.environ.get("NEMOCHONK_CPUS", "1-16").split(";")[:self.ranks] for c in cpu_list(spec)]
        for rank in range(self.ranks):
            if rank == self.rank:
                self.lib.nemo_slot_speeds(pointer(base), n + extra, (ctypes.c_int * len(cpus))(*cpus), len(cpus),
                                          speeds.ctypes.data_as(ctypes.c_void_p))
            if self.ranks > 1:
                get_tp_group().barrier()
        order = np.argsort(-speeds, kind="stable").tolist()
        places = order[:n]
        logger.warning("The RAM of the experts of GPU %d reads at %s GB/s (the 10 %%, 25 %%, 50 %%, 75 %% and 90 %% "
                       "quantiles of the places, the %d slowest given back)", self.rank,
                       ", ".join(f"{q:.0f}" for q in np.quantile(speeds[places], [0.1, 0.25, 0.5, 0.75, 0.9])), extra)
        for first, end in runs(order[n:]):
            if fd < 0:
                self.arena.madvise(mmap.MADV_DONTNEED, first * self.bytes, (end - first) * self.bytes)
            elif ctypes.CDLL(None, use_errno=True).fallocate(  # punch a hole, keep the size
                    fd, 3, ctypes.c_long(first * self.bytes), ctypes.c_long((end - first) * self.bytes)):
                raise OSError(ctypes.get_errno(), "Cannot give back the slow places of the experts")
        return places

    def _share(self, cold: dict[tuple[int, int], int], fd: int) -> None:
        """Let the CPU servers of all GPUs take work from each other.

        Args:
            cold: the place of each cold expert (block, expert) of this GPU in its arena
            fd: the file descriptor of the arena
        """
        group = get_tp_group()
        # The boards of the jobs, one after another, in the memory of the first GPU's process
        board_bytes = -(-self.lib.nemo_board_bytes() // mmap.PAGESIZE) * mmap.PAGESIZE
        boards, boards_fd = shared_memory(self.ranks * board_bytes) if self.rank == 0 else (None, -1)
        everyone: list[Any] = [None] * self.ranks
        torch.distributed.all_gather_object(everyone, (os.getpid(), fd, boards_fd, cold), group=group.cpu_group)
        if boards is None:
            boards = peer_memory(everyone[0][0], everyone[0][2], [(0, self.ranks * board_bytes)])
        self.peers: list[mmap.mmap] = [boards]
        for rank, (pid, peer_fd, _, places) in enumerate(everyone):
            if rank == self.rank or not places:
                continue
            memory = peer_memory(pid, peer_fd,
                                 [(i * self.bytes, j * self.bytes) for i, j in runs(list(places.values()))])
            self.peers.append(memory)
            base = address_of(memory)
            for (b, e), i in places.items():
                self.address[b, e] = base + i * self.bytes
        pointers = (ctypes.c_void_p * self.ranks)(*(address_of(boards) + i * board_bytes for i in range(self.ranks)))
        self.lib.nemo_server_share(self.server, pointers, self.ranks, self.rank)
        # Nobody closes its files or sends a request before all have mapped them.
        group.barrier()
        os.close(fd)
        if boards_fd >= 0:
            os.close(boards_fd)

    def _start_placement(self, rankings: dict[int, list[int]]) -> ctypes.c_void_p | None:
        """Let the experts in the VRAM and on the Radeon VII follow the usage (``experts/placement.cu``)."""
        prior = np.zeros((BLOCKS, EXPERTS), dtype=np.float32)
        places = np.zeros((BLOCKS, 4), dtype=np.int64)
        sizes = (0, 0)
        for b, ranking in rankings.items():
            # About the corpus's shares of the pairs: half of them for the first 104 experts
            prior[b, ranking] = np.exp(-np.arange(len(ranking)) / 150)
            first, second = self.pools[b].first.layer, self.pools[b].second
            places[b] = [t.data_ptr() for t in (first.weight, first.weight_scale, second, self.slots[b])]
            sizes = tuple(t[0].numel() * t.element_size() for t in (first.weight, first.weight_scale))
        return ctypes.c_void_p(self.lib.nemo_place_start(
            self.server, self.address.ctypes.data_as(ctypes.c_void_p),
            self.host_slots.ctypes.data_as(ctypes.c_void_p), prior.ctypes.data_as(ctypes.c_void_p),
            places.ctypes.data_as(ctypes.c_void_p), pointer(self.decode_usage), pointer(self.table),
            pointer(self.scale_table), *(ctypes.c_size_t(size) for size in sizes))) or None

    def after_step(self) -> None:
        """Called after each step, outside CUDA graphs: put the new hot experts that have arrived in their places."""
        if self.placement is not None:
            check(self.lib.nemo_place_step(self.placement, stream()))
        if self.memory_every and time.monotonic() >= self.memory_at:
            self._log_memory()

    def _log_memory(self) -> None:
        """NEMOCHONK_MEMORY=s: PyTorch's peaks of the VRAM every s seconds, and what the GPU has in use.

        The peaks since the last time: allocated, and reserved by PyTorch's cache, to see how much of the peak is the
        cache's.
        """
        free, total = torch.cuda.mem_get_info()
        # Now: the segments of the CUDA graphs' pools and the others, and how much of each is in use
        sizes = np.zeros((2, 2))
        for segment in torch.cuda.memory_snapshot():
            graph = int(tuple(segment.get("segment_pool_id", (0, 0))) != (0, 0))
            sizes[graph] += segment["total_size"], segment["active_size"]
        logger.warning("VRAM of GPU %d: peak %.0f MiB allocated, %.0f MiB reserved (now %.0f: %.0f MiB of it in use, "
                       "and the CUDA graphs' pools %.0f MiB, %.0f of it in use); %.0f MiB in use on the GPU", self.rank,
                       torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20,
                       torch.cuda.memory_reserved() / 2**20, sizes[0, 1] / 2**20, sizes[1, 0] / 2**20,
                       sizes[1, 1] / 2**20, (total - free) / 2**20)
        torch.cuda.reset_peak_memory_stats()
        self.memory_at = time.monotonic() + self.memory_every

    def _read(self, sources: list[list[np.ndarray]], targets: list[int]) -> None:
        src = np.array([part.ctypes.data for expert in sources for part in expert], dtype=np.uint64)
        dst = np.array(targets, dtype=np.uint64)
        self.lib.nemo_load(src.ctypes.data_as(ctypes.c_void_p), dst.ctypes.data_as(ctypes.c_void_p), len(dst), 32)

    def forward(self, block: int, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """The weighted sum ``[tokens, 768]`` of the experts ids ``[tokens, 10]`` for the BF16 inputs x."""
        return self.finish(self.begin(block, x, weights, ids))

    def begin(self, block: int, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor,
              epilogue: Epilogue | None = None) -> Submitted | Chunk:
        """Start the cold experts: the CPU's, and the copies of the others. One block at a time, until finish().

        epilogue: what the block does with the sum of a decode step (finished()).
        """
        if x.shape[0] > STEP_TOKENS:
            return self._begin_chunk(block, x, weights, ids)
        return self._submit(block, x, weights, ids, epilogue)

    def predict(self, block: int, router_input: torch.Tensor) -> None:
        """After begin() of a decode step: tell the CPU server which cold experts the next block probably needs."""
        if block + 1 not in self.routers or block not in self.routers or router_input.shape[0] > STEP_TOKENS:
            return
        gate, bias = self.routers[block + 1]
        # Next to the block's other work. The GPU never waits for it: if the next request comes first, or the input's
        # memory is used again, the prediction is only useless.
        self.predict_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.predict_stream):
            logits = agx_int8.route(gate, router_input, side=True).contiguous()
            check(self.lib.nemo_predict(pointer(logits), None if bias is None else pointer(bias),
                                        pointer(self.slots[block + 1]), logits.shape[0], block, block + 1,
                                        pointer(self.counter), pointer(self.shared), stream()))
        self.predicting = True

    def finished(self, sent: Submitted | Chunk) -> torch.Tensor | None:
        """The result of begin()'s epilogue if it was computed next to the mixer, else None: finish() has the sum."""
        if isinstance(sent, Chunk) or sent.result is None:
            return None
        torch.cuda.current_stream().wait_stream(self.hot_stream)
        return sent.result

    def finish(self, sent: Submitted | Chunk) -> torch.Tensor:
        """The weighted sum ``[tokens, 768]`` of all experts."""
        out = self._finish_step(sent) if isinstance(sent, Submitted) else self._finish_chunk(sent)
        out = out.to(sent.x.dtype)  # before the all-reduce: half of the bytes of a prompt chunk
        if self.ranks > 1:  # each GPU has added its own experts
            out = tensor_model_parallel_all_reduce(out)
        return out

    def advance(self, sent: Submitted | Chunk) -> Submitted | Chunk:
        """Between begin() and finish() of a prompt chunk: compute the hot experts and the first streamed ones.

        For the time in which the GPU would otherwise wait for an all-reduce. The next group is copied meanwhile.
        """
        if isinstance(sent, Submitted):
            return sent
        out = self._finish_hot(sent)
        self._run_streamed(sent, sent.groups[:1], min(POOLS, len(sent.groups)), out)
        if len(sent.groups) > POOLS:
            self._stream_group(sent.block, sent.groups[POOLS], 0)
        return sent._replace(part=out, done=1)

    def _submit(self, block: int, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor,
                epilogue: Epilogue | None = None) -> Submitted:
        """Send a decode step's cold experts to the CPU server."""
        tokens = x.shape[0]
        if self.predicting:  # the last block's prediction, finished long ago: CUDA graphs need all streams joined
            torch.cuda.current_stream().wait_stream(self.predict_stream)
            self.predicting = False
        x, weights, ids = x.contiguous(), weights.contiguous(), ids.contiguous()
        local = torch.empty_like(ids)
        direct = self.direct > 0 and tokens <= DIRECT_TOKENS
        check(self.lib.nemo_submit(pointer(x), pointer(ids), pointer(weights), pointer(self.slots[block]),
                                   pointer(local), tokens, block, pointer(self.shared), pointer(self.counter),
                                   pointer(self.decode_usage), pointer(self.direct_work) if direct else None,
                                   self.direct, ctypes.c_float(self.direct_share), ctypes.c_float(self.direct_offset),
                                   stream()))
        if direct:  # next to the GPU's other work until finish()
            self.direct_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.direct_stream):
                check(self.lib.nemo_direct(pointer(x), tokens, pointer(self.gpu_address[block]),
                                           pointer(self.direct_work), self.direct, stream()))
        sent = Submitted(block, x, weights, local, direct)
        if self.hot_early:  # next to the mixer until finish()
            self.hot_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.hot_stream):
                sent = sent._replace(part=self._hot(block, x, local))
                if epilogue is not None and self.hot_finish and not direct:
                    sent = sent._replace(result=self._result(sent, epilogue))
        return sent

    def _result(self, sent: Submitted, epilogue: Epilogue) -> torch.Tensor | None:
        """Wait for the CPU's experts, add all, and compute the block's epilogue of the sum, on the hot experts' stream.

        The CPU has often finished before the GPU has computed the block's mixer and shared experts. The GPUs' sums are
        added up through an inbox of their own, as the main stream has all-reduces meanwhile.
        """
        side = agx_push.INSTALLED.side if agx_push.INSTALLED is not None else None
        if self.ranks > 1 and (side is None or not side.takes(tuple(sent.x.shape), sent.x.dtype)):
            return None
        out = self._sum(sent)
        if side is not None and self.ranks > 1:
            out = side.all_reduce(out)
        return epilogue(out)

    def _hot(self, block: int, x: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        """The sums of the hot experts of a decode step's block, per pair and slice of neurons (hot.cu)."""
        tokens = x.shape[0]
        part = torch.empty(self.lib.nemo_hot_bytes(tokens), dtype=torch.uint8, device=x.device)
        if block in self.pools:
            pool = self.pools[block]
            h = pool.first.gemm(x, local, {}, False)
            check(self.lib.nemo_hot(pointer(pool.second), pointer(h), pointer(local), pointer(part), tokens, stream()))
        return part

    def _finish_step(self, sent: Submitted) -> torch.Tensor:
        """Compute the hot experts of a decode step, then wait for the cold ones and add them."""
        if sent.part is None:
            sent = sent._replace(part=self._hot(sent.block, sent.x, sent.local))
        else:
            torch.cuda.current_stream().wait_stream(self.hot_stream)
        if sent.direct:
            torch.cuda.current_stream().wait_stream(self.direct_stream)
        return self._sum(sent)

    def _sum(self, sent: Submitted) -> torch.Tensor:
        """Wait for the cold experts of a decode step, and add them to the hot ones."""
        assert sent.part is not None
        out = torch.empty_like(sent.x)
        check(self.lib.nemo_finish(pointer(sent.part), pointer(sent.local), pointer(sent.weights), pointer(out),
                                   sent.x.shape[0], sent.block, pointer(self.shared), pointer(self.counter),
                                   pointer(self.direct_work) if sent.direct else None, stream()))
        return out

    def _begin_chunk(self, block: int, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor) -> Chunk:
        """Sort a prompt chunk's pairs (not in CUDA graphs), and start the CPU's experts and the first copies."""
        # The pairs sorted by expert, those without an expert (padding) last
        flat = torch.where(ids >= 0, ids, EXPERTS).flatten()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=EXPERTS + 1)[:EXPERTS].cpu().numpy()
        if self.usage_path:
            self._count(block, counts)
        if self.placement is not None:
            pairs = counts.astype(np.int64)
            if block == 0:
                self.gap = PROMPT_INTERVAL if other_requests_generate() else 1
            self.lib.nemo_place_chunk(self.placement, block, pairs.ctypes.data_as(ctypes.c_void_p), self.gap)
        offsets = np.concatenate(([0], np.cumsum(counts)))
        flat_weights = weights.flatten()
        used = np.nonzero(counts)[0]
        cold = used[self.host_slots[block, used] == CPU]
        cold = cold[np.argsort(counts[cold])]  # the least used first: the CPU's share
        self.chunk_start = time.perf_counter()
        slots = self.radeon.begin(x.shape[0]) if self.radeon else None
        pending = radeon = None
        cpu = its = cold[:0]
        if self.split:
            cpu, its, streamed = self.split.choose(x.shape[0], counts[cold],
                                                   None if slots is None else slots[block, cold] >= 0)
            cpu, its, cold = cold[cpu], cold[its], cold[streamed]
        groups = [cold[at:at + GROUP] for at in range(0, len(cold), GROUP)]
        hot = used[self.host_slots[block, used] >= 0]
        chunk = Chunk(block, x, flat_weights, order, offsets, hot, groups, None, None)
        early = self.hot_early and block in self.pools
        if early:  # the GPU has nothing to do since the counts were read, until the block's mixer is launched
            part = torch.zeros((x.shape[0], LATENT), dtype=torch.float32, device=x.device)
            self._run_hot(chunk, 0, part)
            chunk = chunk._replace(part=part)
        for pool, group in enumerate(groups[:POOLS]):
            self._stream_group(block, group, pool)
        if len(cpu) or len(its):
            # Not after the hot experts: all of these were ready when the counts were
            with torch.cuda.stream(self.hot_stream if early else torch.cuda.current_stream()):
                pairs, host_weights = order.cpu().numpy(), flat_weights.float().cpu().numpy()
                if self.radeon and len(its):
                    self.radeon.send(block, its, x, pairs, host_weights, offsets)
                    radeon = its
                if len(cpu):
                    pending = self._start_cpu(block, cpu, x, pairs, host_weights, offsets)
            if early and pending is not None:
                pending[0].record_stream(torch.cuda.current_stream())
        if self.radeon and slots is not None and radeon is None:
            self.radeon.release()
        return chunk._replace(pending=pending, radeon=radeon)

    def _run_hot(self, chunk: Chunk, at: int, out: torch.Tensor) -> None:
        """Add the outputs of the experts in the slots from at on (HOT_GROUP of them) to out."""
        hot_slots = self.host_slots[chunk.block, chunk.hot]
        mine = (hot_slots >= at) & (hot_slots < at + HOT_GROUP)
        if not mine.any():
            return
        pool = self.pools[chunk.block]
        count = min(HOT_GROUP, pool.second.shape[0] - at)
        check(self.lib.nemo_convert(pointer(pool.second[at:]), None, None, *self.hot_second.pointers(0),
                                    pointer(self.table), pointer(self.scale_table), count, stream()))
        self._run(pool.first, self.hot_second, at, chunk.hot[mine], hot_slots[mine], chunk, out)

    def _finish_hot(self, chunk: Chunk) -> torch.Tensor:
        """The sum of all hot experts of a prompt chunk in FP32, those after the first group computed now."""
        out = chunk.part
        if out is None:
            out = torch.zeros((chunk.x.shape[0], LATENT), dtype=torch.float32, device=chunk.x.device)
        for at in range(0 if chunk.part is None else HOT_GROUP, self.hots[chunk.block], HOT_GROUP):
            self._run_hot(chunk, at, out)
        return out

    def _finish_chunk(self, chunk: Chunk) -> torch.Tensor:
        """The experts of a prompt chunk, the sum in FP32."""
        x = chunk.x
        out = chunk.part if chunk.done and chunk.part is not None else self._finish_hot(chunk)
        main = torch.cuda.current_stream()
        self._run_streamed(chunk, chunk.groups, POOLS + chunk.done, out, chunk.done)
        if chunk.pending is None and chunk.radeon is None:
            return out
        # The GPU has nothing else to do until the others' parts are there, so waiting for all of them costs nothing.
        main.synchronize()
        ready = [time.perf_counter(), None, None]
        if chunk.pending is not None:
            ready[1] = self.lib.nemo_server_wait(self.server)
            rows, result = chunk.pending
            out.index_add_(0, rows, result.to(out.device, non_blocking=True))
        if self.radeon and chunk.radeon is not None:
            ready[2] = self.radeon.finish()
            if ready[2]:
                out += self.radeon.y[:x.shape[0]].to(out.device, non_blocking=True)
            else:  # the worker has failed: the GPU computes its experts too
                ready[2] = None
                groups = [chunk.radeon[at:at + GROUP] for at in range(0, len(chunk.radeon), GROUP)]
                self._run_streamed(chunk, groups, 0, out)
        if self.split:
            self.split.update(*((t - self.chunk_start) * 1e3 if t else None for t in ready))
        return out

    def _run_streamed(self, chunk: Chunk, groups: list[np.ndarray], begun: int, out: torch.Tensor,
                      first: int = 0) -> None:
        """Add the outputs of groups of experts from the RAM to out, from the group first on.

        Those before begun are being copied already.
        """
        main = torch.cuda.current_stream()
        for i, group in list(enumerate(groups))[first:]:
            pool = i % POOLS
            if i >= begun:
                self._stream_group(chunk.block, group, pool)
            main.wait_event(self.ready[pool])
            self._run(self.staging[pool].first, self.staging[pool].second, 0, group, np.arange(len(group)), chunk, out)
            self.used[pool].record(main)

    def _run(self, first: Weights, second: Weights, offset: int, experts: np.ndarray, slots: np.ndarray, chunk: Chunk,
             out: torch.Tensor) -> None:
        """Add the outputs of some experts to out, in runs of up to MAX_PAIRS pairs.

        The experts are in these slots of first, and offset slots earlier in second.
        """
        x, offsets = chunk.x, chunk.offsets
        counts = offsets[experts + 1] - offsets[experts]
        # The places of the experts' pairs in order
        starts = np.repeat(offsets[experts] - np.concatenate(([0], np.cumsum(counts)[:-1])), counts)
        places = torch.from_numpy(starts + np.arange(len(starts))).to(x.device, non_blocking=True)
        slot_ids = torch.from_numpy(np.repeat(slots, counts).astype(np.int32)).to(x.device, non_blocking=True)
        pairs = chunk.order[places]
        for at in range(0, len(starts), MAX_PAIRS):
            part = pairs[at:at + MAX_PAIRS]
            token = part // TOP_K
            ids = slot_ids[at:at + MAX_PAIRS].unsqueeze(1)
            y = run_experts(first, second, x[token], ids, ids - offset if offset else ids)
            out.index_add_(0, token, y.float() * chunk.weights[part].unsqueeze(1))

    def _stream_group(self, block: int, group: np.ndarray, pool: int) -> None:
        """Copy experts to a staging pool after its last use. ready[pool] is recorded when they are there."""
        self.convert_stream.wait_event(self.used[pool])
        for at in range(0, len(group), COPY):
            part = self.address[block, group[at:at + COPY]].copy()
            raw = self.next_raw
            self.next_raw = (raw + 1) % COPIES
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.converted[raw])
                check(self.lib.nemo_copy(pointer(self.raw[raw]), part.ctypes.data_as(ctypes.c_void_p), len(part),
                                          stream()))
                copied = self.copy_stream.record_event()
            with torch.cuda.stream(self.convert_stream):
                self.convert_stream.wait_event(copied)
                check(self.lib.nemo_convert(pointer(self.raw[raw]), *self.staging[pool].pointers(at),
                                            pointer(self.table), pointer(self.scale_table), len(part), stream()))
                self.converted[raw].record(self.convert_stream)
        self.ready[pool].record(self.convert_stream)

    def _start_cpu(self, block: int, experts: np.ndarray, x: torch.Tensor, pairs: np.ndarray, weights: np.ndarray,
                   offsets: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Let the CPU compute some experts of a prompt chunk. Returns the tokens that they have, and their sums."""
        index = np.concatenate([pairs[offsets[e]:offsets[e + 1]] for e in experts])
        # Only the tokens that these experts have: each CPU thread clears and adds up an output for all tokens that it
        # gets, and the least used experts have few of the chunk's.
        used, places = np.unique(index // TOP_K, return_inverse=True)
        rows = torch.from_numpy(used).to(x.device)
        host_x = torch.empty((len(used), LATENT), dtype=torch.float32, pin_memory=True)  # from PyTorch's cache
        host_x.copy_(x[rows])
        self._host = (  # kept until the CPU has finished
            self.address[block, experts].copy(),
            np.concatenate(([0], np.cumsum(offsets[experts + 1] - offsets[experts]))).astype(np.int32),
            places.astype(np.int32),
            weights[index],
            host_x.numpy(),
        )
        result = torch.empty((len(used), LATENT), dtype=torch.float32, pin_memory=True)
        self.lib.nemo_server_run(self.server, *(a.ctypes.data_as(ctypes.c_void_p) for a in self._host), pointer(result),
                                 len(experts), len(used))
        return rows, result

    def _count(self, block: int, counts: np.ndarray) -> None:
        """Count the experts of a prompt chunk, and write them and those of the decode steps (NEMOCHONK_USAGE)."""
        self.usage[block] += counts
        if block == 0:
            tmp = self.usage_path + ".tmp.npz"
            np.savez(tmp, prefill=self.usage, decode=self.decode_usage.cpu().numpy())
            Path(tmp).replace(self.usage_path)
