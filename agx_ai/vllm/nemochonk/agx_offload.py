"""The routed experts of Mistral 5 Nano split between the RTX 3090, the CPU and the RAM (the fast path of agx_experts).

- The most used experts of each block (``NEMOCHONK_HOT``) are in the VRAM, in the layout of Humming's MXFP4 kernels. The
  others are in pinned RAM, in the layout of the CPU kernel (``experts/expert_kernel.h``).
- Decode steps (up to 16 tokens) send the cold experts' inputs to a CPU thread pool (``experts/server.cpp``) with a CUDA
  kernel, compute the hot ones, and add the CPU's result (``experts/bridge.cu``). Nothing of it needs Python, so CUDA
  graphs can replay it.
- Prompt chunks stream the cold experts that they use to the GPU, while the CPU computes the least used of them.
- With tensor parallelism (``vllm-rtx-a4000-nemochonk``), each of the n GPUs owns every n-th expert of each block's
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
"""

from collections.abc import Callable
import ctypes
import json
import logging
import mmap
import os
from pathlib import Path
import time
from typing import Any

from humming.layer import HummingLayer, HummingMethod
import numpy as np
import torch
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
from vllm.models.mistral.mistral_large5.nvidia.agx_ampere import (  # pyrefly: ignore[missing-import]
    check,
    huge_pages,
    library,
    pointer,
    stream,
)
from vllm.models.mistral.mistral_large5.nvidia.agx_places import runs  # pyrefly: ignore[missing-import]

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
#: Experts per group streamed to the GPU, and per copy
GROUP: int = 48
COPY: int = 12
#: Not in Python's mmap: map the pages of a range now (Linux 5.14)
MADV_POPULATE_READ: int = 22
#: Slot of an expert that this GPU's CPU server computes, and of one that another GPU of the tensor parallel group owns
CPU: int = -1
OTHER: int = -2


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


class Pool:
    """Some experts in the VRAM, and Humming's kernels for them."""

    def __init__(self, experts: int) -> None:
        self.experts: int = experts
        self.layers: list[Any] = []
        self.tuning: list[list] = []
        for n, k in ((HIDDEN, LATENT), (LATENT, HIDDEN)):
            layer: Any = HummingLayer(shape_n=n, shape_k=k, weight_config={"quant_method": "mxfp4"},
                                      num_experts=experts, torch_dtype=torch.bfloat16).cuda()
            layer.weight_scale.data.fill_(127)
            layer.transform(allow_inplace=True)
            self.layers.append(layer)
            self.tuning.append(HummingMethod.get_default_tuning_configs(layer, gemm_type="indexed"))
        self.compute: str = json.dumps({"gemm_type": "indexed"})
        self.tuning_str: list[str] = [json.dumps(t) for t in self.tuning]

    def pointers(self, slot: int) -> list[ctypes.c_void_p]:
        """The addresses of w1, s1, w2 and s2 of a slot."""
        return [pointer(t.data_ptr() + slot * t[0].numel() * t.element_size())
                for layer in self.layers for t in (layer.weight, layer.weight_scale)]

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """The outputs ``[tokens, k, 768]`` of the experts in slots ids ``[tokens, k]`` (-1: none, left undefined)."""
        tokens, top_k = ids.shape
        rows = tokens * top_k
        aligned = {}
        h = x
        for i, layer in enumerate(self.layers):
            block = next(c["block_shape"][0] for low, high, c in self.tuning[i] if low < rows <= high)
            if block not in aligned:
                aligned[block] = moe_align_block_size(ids, block, self.experts, ignore_invalid_experts=True)
            sorted_ids, expert_ids, padded = aligned[block]
            out = torch.empty((rows, layer.shape_n), dtype=torch.bfloat16, device=x.device)
            layer(inputs=h, outputs=out, sorted_ids=sorted_ids, expert_ids=expert_ids, num_tokens_padded=padded,
                  top_k=top_k if i == 0 else 1, valid_shape_m=rows, compute_config=self.compute,
                  tuning_config=self.tuning_str[i])
            h = out if i else torch.ops.vllm.mistral_large5_clamped_relu2(out, 16.0)
        return h.view(tokens, top_k, LATENT)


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

    def __init__(self, tensors: dict[int, list[list[np.ndarray]]], rankings: dict[int, list[int]]) -> None:
        """Load the experts from the checkpoint and start the CPU server.

        Args:
            tensors: the checkpoint's w1, s1, w2 and s2 of each expert of each block
            rankings: the experts of each block, the most used first
        """
        start = time.monotonic()
        self.lib: ctypes.CDLL = library()
        self.bytes: int = self.lib.nemo_expert_bytes()
        self.hot: int = int(os.environ.get("NEMOCHONK_HOT", "96"))
        self.rank: int = get_tensor_model_parallel_rank()
        self.ranks: int = get_tensor_model_parallel_world_size()
        # The experts of this GPU: every ranks-th of each ranking, so that the GPUs get equally used ones
        rankings = {b: ranking[self.rank::self.ranks] for b, ranking in rankings.items()}
        self.cpu_share: bool = os.environ.get("NEMOCHONK_CPU_PREFILL", "1") == "1"
        self.table: torch.Tensor
        self.scale_table: torch.Tensor
        self.table, self.scale_table = layout_tables()
        # The most used cold experts of all blocks first
        cold = [(b, rankings[b][i]) for i in range(self.hot, max(map(len, rankings.values()))) for b in sorted(tensors)
                if i < len(rankings[b])]
        self.place: bool = os.environ.get("NEMOCHONK_PLACE", "0") == "1" and bool(cold)
        extra = int(float(os.environ.get("NEMOCHONK_PLACE_EXTRA", "0")) * 2**30 / self.bytes) if self.place else 0
        size = max(1, len(cold) + extra) * self.bytes
        self.steal: bool = self.ranks > 1 and os.environ.get("NEMOCHONK_STEAL", "1") == "1"
        fd = -1
        self.arena: mmap.mmap
        if self.steal:
            self.arena, fd = shared_memory(size)
        else:
            self.arena = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        if huge_pages():
            self.arena.madvise(mmap.MADV_HUGEPAGE)
        base = address_of(self.arena)
        self.address: np.ndarray = np.zeros((BLOCKS, EXPERTS), dtype=np.uint64)
        places = self._places(len(cold), extra, base, fd)
        for i, (b, e) in zip(places, cold, strict=True):
            self.address[b, e] = base + i * self.bytes
        self._read([tensors[b][e] for b, e in cold], [int(self.address[b, e]) for b, e in cold])
        for first, end in runs(places):
            check(self.lib.nemo_pin(pointer(base + first * self.bytes), ctypes.c_size_t((end - first) * self.bytes)))

        # Two sets of buffers for streaming: one is filled while the other one is used.
        self.raw: list[torch.Tensor] = [torch.empty(COPY * self.bytes, dtype=torch.uint8, device="cuda")
                                        for _ in range(2)]
        self.copied: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(2)]
        self.converted: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(2)]
        self.staging: Pool = Pool(GROUP)
        self.copy_stream: torch.cuda.Stream = torch.cuda.Stream()

        self.slots: torch.Tensor = torch.full((BLOCKS, EXPERTS), CPU if self.ranks == 1 else OTHER, dtype=torch.int32)
        for b, e in cold:
            self.slots[b, e] = CPU
        self.pools: dict[int, Pool] = {}
        staged = torch.empty(COPY * self.bytes, dtype=torch.uint8, pin_memory=True)
        for b in sorted(tensors):
            hot = rankings[b][:self.hot]
            self.slots[b, torch.tensor(hot, dtype=torch.long)] = torch.arange(len(hot), dtype=torch.int32)
            if not hot:
                continue
            pool = self.pools[b] = Pool(len(hot))
            for at in range(0, len(hot), COPY):
                part = hot[at:at + COPY]
                self._read([tensors[b][e] for e in part],
                           [staged.data_ptr() + i * self.bytes for i in range(len(part))])
                self.raw[0].copy_(staged)
                self._convert(self.raw[0], pool, at, len(part))
            torch.cuda.synchronize()
        self.host_slots: np.ndarray = self.slots.numpy().copy()
        self.slots = self.slots.cuda()

        self.shared: torch.Tensor = torch.zeros(self.lib.nemo_shared_bytes(), dtype=torch.uint8, pin_memory=True)
        self.counter: torch.Tensor = torch.zeros(1, dtype=torch.int64, device="cuda")
        spec = os.environ.get("NEMOCHONK_CPUS", "1-16").split(";")
        cpus = cpu_list(spec[self.rank % len(spec)])
        self.server: ctypes.c_void_p = ctypes.c_void_p(self.lib.nemo_server_start(
            pointer(self.shared), self.address.ctypes.data_as(ctypes.c_void_p), (ctypes.c_int * len(cpus))(*cpus),
            len(cpus)))
        if self.steal:
            self._share({(b, e): int(i) for i, (b, e) in zip(places, cold, strict=True)}, fd)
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
        logger.warning("Experts of GPU %d of %d: %d per block on the GPU, %d (%.1f GiB) in RAM, CPU threads %s, "
                       "loaded in %.0f s", self.rank, self.ranks, self.hot, len(cold), len(cold) * self.bytes / 2**30,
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

    def _read(self, sources: list[list[np.ndarray]], targets: list[int]) -> None:
        src = np.array([part.ctypes.data for expert in sources for part in expert], dtype=np.uint64)
        dst = np.array(targets, dtype=np.uint64)
        self.lib.nemo_load(src.ctypes.data_as(ctypes.c_void_p), dst.ctypes.data_as(ctypes.c_void_p), len(dst), 32)

    def _convert(self, raw: torch.Tensor, pool: Pool, slot: int, experts: int) -> None:
        check(self.lib.nemo_convert(pointer(raw), *pool.pointers(slot), pointer(self.table), pointer(self.scale_table),
                                     experts, stream()))

    def forward(self, block: int, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor,
                meanwhile: Callable[[], None] = lambda: None) -> torch.Tensor:
        """The weighted sum ``[tokens, 768]`` of the experts ids ``[tokens, 10]`` for the BF16 inputs x.

        meanwhile is called once, when the CPU and the copies of experts work and the GPU would only wait for them.
        """
        run = self.step if x.shape[0] <= STEP_TOKENS else self.chunk
        out = run(block, x, weights, ids, meanwhile)
        if self.ranks > 1:  # each GPU has added its own experts
            out = tensor_model_parallel_all_reduce(out)
        return out.to(x.dtype)

    def step(self, block: int, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor,
             meanwhile: Callable[[], None]) -> torch.Tensor:
        """A decode step."""
        tokens = x.shape[0]
        x, weights, ids = x.contiguous(), weights.contiguous(), ids.contiguous()
        local = torch.empty_like(ids)
        direct = self.direct > 0 and tokens <= DIRECT_TOKENS
        check(self.lib.nemo_submit(pointer(x), pointer(ids), pointer(weights), pointer(self.slots[block]),
                                   pointer(local), tokens, block, pointer(self.shared), pointer(self.counter),
                                   pointer(self.decode_usage), pointer(self.direct_work) if direct else None,
                                   self.direct, ctypes.c_float(self.direct_share), ctypes.c_float(self.direct_offset),
                                   stream()))
        current = torch.cuda.current_stream()
        if direct:  # next to the hot experts and meanwhile()
            self.direct_stream.wait_stream(current)
            with torch.cuda.stream(self.direct_stream):
                check(self.lib.nemo_direct(pointer(x), tokens, pointer(self.gpu_address[block]),
                                           pointer(self.direct_work), self.direct, stream()))
        out = torch.zeros_like(x)
        if block in self.pools:
            moe_fused_mul_sum(self.pools[block].forward(x, local), weights, outputs=out, topk_ids=local)
        meanwhile()
        if direct:
            current.wait_stream(self.direct_stream)
        check(self.lib.nemo_wait_add(pointer(out), tokens, block, pointer(self.shared), pointer(self.counter),
                                     pointer(self.direct_work) if direct else None, stream()))
        return out

    def chunk(self, block: int, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor,
              meanwhile: Callable[[], None]) -> torch.Tensor:
        """A prompt chunk (not in CUDA graphs), the sum in FP32."""
        # The pairs sorted by expert, those without an expert (padding) last
        flat = torch.where(ids >= 0, ids, EXPERTS).flatten()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=EXPERTS + 1)[:EXPERTS].cpu().numpy()
        if self.usage_path:
            self._count(block, counts)
        offsets = np.concatenate(([0], np.cumsum(counts)))
        out = torch.zeros((x.shape[0], LATENT), dtype=torch.float32, device=x.device)
        flat_weights = weights.flatten()
        used = np.nonzero(counts)[0]
        cold = used[self.host_slots[block, used] == CPU]
        cold = cold[np.argsort(counts[cold])]  # the least used first: the CPU's share
        share = self._cpu_share(counts[cold]) if self.cpu_share else 0
        pending = self._start_cpu(block, cold[:share], x, order, flat_weights, offsets) if share else None
        streamed = cold[share:]
        # The copies of the first group run during the hot experts.
        prepared = self._stream_group(block, streamed[:GROUP]) if len(streamed) else None
        hot = used[self.host_slots[block, used] >= 0]
        self._run(self.pools.get(block), hot, self.host_slots[block, hot], x, order, flat_weights, offsets, out)
        meanwhile()
        for at in range(0, len(streamed), GROUP):
            group = streamed[at:at + GROUP]
            if at:
                prepared = self._stream_group(block, group)
            assert prepared is not None
            self._run(self.staging, group, np.arange(len(group)), x, order, flat_weights, offsets, out)
        if pending is not None:
            self.lib.nemo_server_wait(self.server)
            out += pending.to(out.device, non_blocking=True)
        return out

    def _run(self, pool: Pool | None, experts: np.ndarray, slots: np.ndarray, x: torch.Tensor, order: torch.Tensor,
             weights: torch.Tensor, offsets: np.ndarray, out: torch.Tensor) -> None:
        """Add the outputs of some experts (in the pool's slots) to out, in runs of up to MAX_PAIRS pairs."""
        if pool is None or not len(experts):
            return
        counts = offsets[experts + 1] - offsets[experts]
        # The places of the experts' pairs in order
        starts = np.repeat(offsets[experts] - np.concatenate(([0], np.cumsum(counts)[:-1])), counts)
        places = torch.from_numpy(starts + np.arange(len(starts))).to(x.device, non_blocking=True)
        slot_ids = torch.from_numpy(np.repeat(slots, counts).astype(np.int32)).to(x.device, non_blocking=True)
        pairs = order[places]
        for at in range(0, len(starts), MAX_PAIRS):
            part = pairs[at:at + MAX_PAIRS]
            token = part // TOP_K
            y = pool.forward(x[token], slot_ids[at:at + MAX_PAIRS].unsqueeze(1)).squeeze(1)
            out.index_add_(0, token, y.float() * weights[part].unsqueeze(1))

    def _stream_group(self, block: int, group: np.ndarray) -> bool:
        """Copy experts to the staging pool. The conversion runs on the current stream, after its earlier work."""
        for i, at in enumerate(range(0, len(group), COPY)):
            part = self.address[block, group[at:at + COPY]].copy()
            buffer = i % 2
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.converted[buffer])
                check(self.lib.nemo_copy(pointer(self.raw[buffer]), part.ctypes.data_as(ctypes.c_void_p), len(part),
                                          stream()))
                self.copied[buffer].record(self.copy_stream)
            current = torch.cuda.current_stream()
            current.wait_event(self.copied[buffer])
            self._convert(self.raw[buffer], self.staging, at, len(part))
            self.converted[buffer].record(current)
        return True

    @staticmethod
    def _cpu_share(counts: np.ndarray) -> int:
        """How many of the cold experts (the least used first) the CPU computes while the GPU streams the others."""
        stream_ms = 0.15  # per expert
        cpu_ms = 0.04 + 0.022 * counts  # per expert and token
        total = np.cumsum(cpu_ms)
        remaining = stream_ms * (len(counts) - 1 - np.arange(len(counts)))
        return int(np.searchsorted(total > remaining, True))

    def _start_cpu(self, block: int, experts: np.ndarray, x: torch.Tensor, order: torch.Tensor, weights: torch.Tensor,
                   offsets: np.ndarray) -> torch.Tensor:
        pairs = order.cpu().numpy()
        host_weights = weights.cpu().numpy()
        index = np.concatenate([pairs[offsets[e]:offsets[e + 1]] for e in experts])
        self._host = (  # kept until the CPU has finished
            self.address[block, experts].copy(),
            np.concatenate(([0], np.cumsum(offsets[experts + 1] - offsets[experts]))).astype(np.int32),
            (index // TOP_K).astype(np.int32),
            host_weights[index].astype(np.float32),
            x.float().cpu().numpy(),
        )
        result = torch.empty((x.shape[0], LATENT), dtype=torch.float32, pin_memory=True)
        self.lib.nemo_server_run(self.server, *(a.ctypes.data_as(ctypes.c_void_p) for a in self._host), pointer(result),
                                 len(experts), x.shape[0])
        return result

    def _count(self, block: int, counts: np.ndarray) -> None:
        """Count the experts of a prompt chunk, and write them and those of the decode steps (NEMOCHONK_USAGE)."""
        self.usage[block] += counts
        if block == 0:
            tmp = self.usage_path + ".tmp.npz"
            np.savez(tmp, prefill=self.usage, decode=self.decode_usage.cpu().numpy())
            Path(tmp).replace(self.usage_path)
