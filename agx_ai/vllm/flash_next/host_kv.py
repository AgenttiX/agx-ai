"""K/V cache of the QSA attention layers in pinned RAM (agx-ai, Qwen3.8-Flash-Next).

Flash-Next's 12 attention layers (QSA) attend to only 2048 selected tokens per query (512 blocks of 4 tokens chosen
by the indexer), so a decode step reads only ~2 MB of K/V per layer and token, however long the context is. This
module moves those layers' K/V (int8, 1 KiB per token and layer) to pinned RAM, as Millie Runtime's "host K/V" does,
and leaves the rest of vLLM's KV cache pool (Gated DeltaNet states, the indexer's compressed keys, the indexer's
raw-key ring) in VRAM:

- **Two tiers of blocks** (scheduler): vLLM's hybrid KV cache shares one pool of block ids between the KV cache
  groups, and each id addresses one page in each of the pool's tensors. In Flash-Next, the group of the QSA layers
  holds both their K/V (a 3.2 MB page of 3200 tokens in each of 13 large tensors, which the Gated DeltaNet groups
  share) and the indexer's compressed keys (0.2 MB pages in 13 small tensors). Here the ids ``[0, G)`` are the device
  tier and ``[G, N)`` the host tier: the block pool keeps a free queue for each. The other groups (Gated DeltaNet,
  PLE convolution, the indexer's raw-key ring) allocate from the device tier; the QSA group too, as long as more
  than ``QWEN38_HOST_KV_RESERVE`` device blocks stay free, and from the host tier beyond that. So contexts that fit
  into the VRAM run as before, and the RAM extends them.
- **One address range per large tensor** (worker): each tensor that holds QSA K/V is a CUDA virtual address range
  whose first ``G`` pages are backed by VRAM and the next ``N - G`` by pinned RAM (CUDA VMM,
  ``CU_MEM_LOCATION_TYPE_HOST_NUMA``), so all of vLLM's views and kernels work unchanged; the GPU reads the host
  pages over PCIe. The small tensors stay in VRAM (the indexer scores all compressed keys in every step).
- **Decode** reads the selected rows over PCIe directly (zero copy, ~22 GB/s for 1 KiB rows).
- **Prefill** would read every selected row of every query over PCIe (~16 GB per layer for a chunk of 8192 tokens),
  so the blocks of the requests with many query tokens are copied first into a staging area of VRAM, which follows
  the host tier in each tensor's address range (``[N, N + S)``, the same VRAM mapped into all tensors, as the layers
  run one after another), and their block-table rows are redirected to it.

Configured by environment variables (both the scheduler and the worker read them):

- ``QWEN38_HOST_KV_BYTES``: bytes of pinned RAM for the QSA K/V pages of the host tier (0 = off).
  ``--kv-cache-memory-bytes`` sizes the device tier (all of its tensors' pages); the host tier's blocks also take
  their compressed-key pages in VRAM (~0.2 KB per token), and the staging area one QSA page per block of
  ``--max-model-len``.
- ``QWEN38_HOST_KV_RESERVE`` (40): device blocks kept free for the other groups (each request needs ~17 at a
  time: 4 per Gated DeltaNet and PLE group with MTP 3, and one for the ring).
- ``QWEN38_HOST_KV_STAGE_MIN`` (16): a request's blocks are staged when it has at least this many query tokens in
  the step.
"""

# ruff: noqa: PLC0415, PLW0603  (runs inside the runtime: lazy imports of torch and vLLM, module state)
from __future__ import annotations

import ctypes
import logging
import math
import os
from typing import Any, ClassVar

logger: logging.Logger = logging.getLogger("vllm.agx_host_kv")

HOST_KV_BYTES = int(float(os.environ.get("QWEN38_HOST_KV_BYTES", "0") or 0))
STAGE_MIN = int(os.environ.get("QWEN38_HOST_KV_STAGE_MIN", "16"))
RESERVE = int(os.environ.get("QWEN38_HOST_KV_RESERVE", "40"))
_GRANULE = 2 << 20  # CUDA VMM allocation granularity on this GPU (device and host)


def enabled() -> bool:
    """Whether host K/V is configured."""
    return HOST_KV_BYTES > 0


def block_alignment(page_size: int) -> int:
    """The number of blocks whose pages span a whole number of VMM granules."""
    return _GRANULE // math.gcd(page_size, _GRANULE)


def is_qsa_kv_layer(name: str) -> bool:
    """Whether a KV cache layer is the K/V of a QSA attention layer (of the model or its MTP layer)."""
    return name.endswith(".self_attn.attn")


def is_host_tier_group(group: Any) -> bool:
    """Whether a KV cache group holds QSA K/V, so that its blocks come from the host tier."""
    return any(is_qsa_kv_layer(n) for n in group.layer_names)


# ---------------------------------------------------------------------------------------------------------------------
# Scheduler side: sizing (get_kv_cache_configs) and the two-tier block pool.

def plan_blocks(page_size: int, host_tensors: int, device_blocks: int) -> tuple[int, int]:
    """(device blocks G, all blocks N) of the host K/V pool.

    G is aligned down to VMM granules, and N - G is the host blocks that QWEN38_HOST_KV_BYTES holds in
    ``host_tensors`` pages of ``page_size`` bytes each.
    """
    align = block_alignment(page_size)
    device = device_blocks // align * align
    host = HOST_KV_BYTES // (page_size * host_tensors) // align * align
    if device < align or host < align:
        raise ValueError(f"host K/V: too little memory for the tiers ({device} device, {host} host blocks)")
    return device, device + host


def plan_configs(device_configs: list[Any]) -> tuple[int, int, list[int]]:
    """The tiers for the KV cache configs computed for the VRAM alone: (G, N, pool bytes for N blocks per worker)."""
    cfg = device_configs[0]
    blocks = min(c.num_blocks for c in device_configs)
    host = [t for t in cfg.kv_cache_tensors if any(is_qsa_kv_layer(n) for n in t.shared_by)]
    if not host:
        raise ValueError("host K/V: no QSA K/V tensor in the KV cache config")
    page = host[0].size // cfg.num_blocks
    assert all(t.size // cfg.num_blocks == page for t in host), "host K/V: QSA K/V pages of different sizes"
    device, total = plan_blocks(page, len(host), blocks)
    memory = [sum(t.size // c.num_blocks for t in c.kv_cache_tensors) * total for c in device_configs]
    return device, total, memory


def configure_kv_cache_configs(kv_cache_configs: list[Any], device_blocks: int, total_blocks: int) -> None:
    """Fix the pool at N blocks and record the tier boundary on the KV cache configs.

    The configs are pickled to the workers and deep-copied for the scheduler, with the attributes.
    """
    for cfg in kv_cache_configs:
        if cfg.num_blocks != total_blocks:
            for tensor in cfg.kv_cache_tensors:
                tensor.size = tensor.size // cfg.num_blocks * total_blocks
            cfg.num_blocks = total_blocks
        cfg.agx_device_blocks = device_blocks
        cfg.agx_host_groups = [i for i, g in enumerate(cfg.kv_cache_groups) if is_host_tier_group(g)]
        if not cfg.agx_host_groups:
            raise ValueError("host K/V: no QSA group in the KV cache config")
    cfg = kv_cache_configs[0]
    host = [t for t in cfg.kv_cache_tensors if any(is_qsa_kv_layer(n) for n in t.shared_by)]
    page = host[0].size // total_blocks
    small = sum(t.size for t in cfg.kv_cache_tensors if t not in host) // total_blocks
    logger.info("Host K/V: %d of %d blocks (%.0f tokens each) in pinned RAM (groups %s): %.2f GiB of RAM; "
                "%d blocks in VRAM", total_blocks - device_blocks, total_blocks,
                cfg.kv_cache_groups[cfg.agx_host_groups[0]].kv_cache_spec.block_size, cfg.agx_host_groups,
                (total_blocks - device_blocks) * page * len(host) / 2**30, device_blocks)
    logger.info("Host K/V: VRAM %.2f GiB for the device tier, %.2f GiB for the host tier's small pages",
                device_blocks * (page * len(host) + small) / 2**30, (total_blocks - device_blocks) * small / 2**30)


def split_free_queue(pool: Any, device_blocks: int) -> None:
    """Give a fresh BlockPool a second free queue for the host tier (block ids >= device_blocks)."""
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue

    # The constructor has already popped the null block (id 0) from the single queue.
    pool.free_block_queue = FreeKVCacheBlockQueue(pool.blocks[1:device_blocks])
    pool.agx_host_queue = FreeKVCacheBlockQueue(pool.blocks[device_blocks:])
    pool.agx_device_blocks = device_blocks


def _spare_device(pool: Any, other_needs: int = 0) -> int:
    """Device blocks that the QSA group may take: those free beyond the reserve and the other groups' needs."""
    return max(0, pool.free_block_queue.num_free_blocks - RESERVE - other_needs)


def tiers_fit(pool: Any, host_group_needs: int, total_needs: int) -> bool:
    """Whether the blocks needed by the QSA group and by the other groups fit into the two tiers."""
    other = total_needs - host_group_needs
    if other > pool.free_block_queue.num_free_blocks:
        return False
    return host_group_needs <= pool.agx_host_queue.num_free_blocks + _spare_device(pool, other)


class HostTierView:
    """A block pool as seen by the QSA group's manager.

    New blocks come from the device tier while it has spare blocks, then from the host tier.
    """

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def __getattr__(self, name: str) -> Any:
        """Everything else is the pool's."""
        return getattr(self._pool, name)

    def get_new_blocks(self, num_blocks: int) -> list[Any]:
        """New blocks from the device tier's spare blocks, the rest from the host tier."""
        device = min(num_blocks, _spare_device(self._pool))
        blocks = self._pool.get_new_blocks(device) if device else []
        if num_blocks > device:
            blocks += self._pool.get_new_blocks(num_blocks - device, host=True)
        return blocks

    def get_num_free_blocks(self) -> int:
        """The free blocks of the host tier and the device tier's spare blocks."""
        return self._pool.agx_host_queue.num_free_blocks + _spare_device(self._pool)


# ---------------------------------------------------------------------------------------------------------------------
# Worker side: the tensors of the pool (CUDA VMM) and the staging of prefill blocks.

class _Loc(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _AllocFlags(ctypes.Structure):
    _fields_ = [("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte),
                ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]


class _Prop(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("requestedHandleTypes", ctypes.c_int), ("location", _Loc),
                ("win32HandleMetaData", ctypes.c_void_p), ("allocFlags", _AllocFlags)]


class _Access(ctypes.Structure):
    _fields_ = [("location", _Loc), ("flags", ctypes.c_int)]


_LOC_DEVICE, _LOC_HOST_NUMA = 1, 3
_cu: Any = None


def _check(result: int, what: str) -> None:
    if result:
        raise RuntimeError(f"host K/V: {what} failed (CUresult {result})")


def _driver() -> Any:
    global _cu
    if _cu is None:
        _cu = ctypes.CDLL("libcuda.so.1")
    return _cu


def _create(size: int, loc_type: int, loc_id: int) -> int:
    handle = ctypes.c_uint64()
    prop = _Prop(type=1, location=_Loc(loc_type, loc_id))  # CU_MEM_ALLOCATION_TYPE_PINNED
    _check(_driver().cuMemCreate(ctypes.byref(handle), ctypes.c_size_t(size), ctypes.byref(prop),
                                 ctypes.c_uint64(0)), f"cuMemCreate of {size >> 20} MiB (location {loc_type})")
    return handle.value


def _map(va: int, size: int, handle: int) -> None:
    _check(_driver().cuMemMap(ctypes.c_uint64(va), ctypes.c_size_t(size), ctypes.c_size_t(0),
                              ctypes.c_uint64(handle), ctypes.c_uint64(0)), "cuMemMap")


def _round_up(n: int) -> int:
    return -(-n // _GRANULE) * _GRANULE


class _Tensor:
    """One tensor of the pool: VRAM pages, host pages and the shared staging pages in one address range."""

    def __init__(self, va: int, size: int, page: int) -> None:
        self.va: int = va
        self.size: int = size
        self.page: int = page


class HostKV:
    """The worker's host K/V state: the pool tensors and the staging plan of the current step."""

    def __init__(self, num_blocks: int, device_blocks: int, stage_blocks: int, device_index: int) -> None:
        self.num_blocks: int = num_blocks
        self.device_blocks: int = device_blocks
        self.stage_blocks: int = stage_blocks
        self.device_index: int = device_index
        self.tensors: dict[int, _Tensor] = {}  # by the full tensor's data_ptr
        self._handles: list[int] = []  # never released (the pool lives as long as the process)
        self._stage_handle: int | None = None
        self._stage_size = 0
        self._plan_key: Any = None
        self._plan_table: Any = None
        self._plan: Any = None
        self.stats: list[int] = [0, 0, 0]  # staged steps, staged blocks, zero-copy steps

    def allocate(self, size: int, shared_by: list[str]) -> Any:
        """A tensor of ``size`` bytes for vLLM (N pages): in VRAM, or for QSA K/V backed as described above."""
        import torch

        if not any(is_qsa_kv_layer(n) for n in shared_by):
            return torch.zeros(size, dtype=torch.int8, device=f"cuda:{self.device_index}")
        page = size // self.num_blocks
        assert page * self.num_blocks == size
        dev = self.device_blocks * page
        host = size - dev
        stage = self.stage_blocks * page
        assert dev % _GRANULE == 0, "host K/V: tier boundary not granule-aligned"
        assert size % _GRANULE == 0, "host K/V: pool tensor not granule-aligned"
        stage_r = _round_up(stage)
        if self._stage_handle is None:
            self._stage_size = stage_r
            self._stage_handle = _create(stage_r, _LOC_DEVICE, self.device_index)
            self._handles.append(self._stage_handle)
        assert stage_r <= self._stage_size
        cu = _driver()
        va = ctypes.c_uint64()
        total = size + stage_r
        _check(cu.cuMemAddressReserve(ctypes.byref(va), ctypes.c_size_t(total), ctypes.c_size_t(0),
                                      ctypes.c_uint64(0), ctypes.c_uint64(0)), "cuMemAddressReserve")
        h_dev = _create(dev, _LOC_DEVICE, self.device_index)
        h_host = _create(host, _LOC_HOST_NUMA, 0)
        self._handles += [h_dev, h_host]
        _map(va.value, dev, h_dev)
        _map(va.value + dev, host, h_host)
        _map(va.value + size, stage_r, self._stage_handle)
        access = _Access(location=_Loc(_LOC_DEVICE, self.device_index), flags=3)  # read-write
        _check(cu.cuMemSetAccess(ctypes.c_uint64(va.value), ctypes.c_size_t(total), ctypes.byref(access),
                                 ctypes.c_size_t(1)), "cuMemSetAccess")

        class _CAI:
            __cuda_array_interface__: ClassVar[dict[str, Any]] = {
                "shape": (total,), "typestr": "|i1", "data": (va.value, False), "version": 3}

        full = torch.as_tensor(_CAI(), device=f"cuda:{self.device_index}")
        full[:size].zero_()
        self.tensors[full.data_ptr()] = _Tensor(va.value, size, page)
        return full[:size]

    def lookup(self, kv_cache: Any) -> _Tensor | None:
        """The pool tensor that a layer's K/V view belongs to, if it is a host K/V tensor."""
        return self.tensors.get(kv_cache.untyped_storage().data_ptr())

    def extended(self, kv_cache: Any) -> Any:
        """The view of a layer's K/V with the staging blocks after the N pool blocks."""
        import torch

        shape = (self.num_blocks + self.stage_blocks, *kv_cache.shape[1:])
        return torch.as_strided(kv_cache, shape, kv_cache.stride(), kv_cache.storage_offset())

    def plan(self, block_table: Any, token_to_req: Any, num_tokens: int, step: Any) -> Any:
        """The staging plan of this step (computed at the first QSA layer, reused by the others).

        ``step`` is the step's attention metadata (held until the next step, so it identifies the step).
        Returns (source block ids on the GPU, staged count, redirected block table) or None.
        """
        import torch

        if step is self._plan_key and self._plan_table is block_table:
            return self._plan
        self._plan_key = step
        self._plan_table = block_table
        self._plan = None
        rows = block_table.shape[0]
        counts = torch.bincount(token_to_req[:num_tokens].long(), minlength=rows)[:rows].cpu().tolist()
        order = sorted((r for r in range(rows) if counts[r] >= STAGE_MIN), key=lambda r: -counts[r])
        if not order:
            self.stats[2] += 1
            return None
        table = block_table.cpu()
        slot_of: dict[int, int] = {}
        staged_rows = []
        for r in order:
            ids = [b for b in set(table[r].tolist()) if b >= self.device_blocks and b not in slot_of]
            if len(slot_of) + len(ids) > self.stage_blocks:
                continue  # this request reads over PCIe
            for b in sorted(ids):
                slot_of[b] = self.num_blocks + len(slot_of)
            staged_rows.append(r)
        if not slot_of:
            self.stats[2] += 1
            return None
        new_table = table.clone()
        for r in staged_rows:
            new_table[r] = torch.tensor([slot_of.get(b, b) for b in table[r].tolist()], dtype=new_table.dtype)
        dev = block_table.device
        src = torch.tensor(sorted(slot_of, key=slot_of.__getitem__), dtype=torch.long).to(dev, non_blocking=True)
        self._plan = (src, len(slot_of), new_table.to(dev, non_blocking=True),
                      sorted(slot_of, key=slot_of.__getitem__))
        self.stats[0] += 1
        self.stats[1] += len(slot_of)
        if self.stats[0] % 64 == 1:
            logger.info("Host K/V: staged %d blocks (steps staged/zero-copy %d/%d)", len(slot_of),
                        self.stats[0], self.stats[2])
        return self._plan

    def stage(self, kv_ext: Any, scales: list[Any], plan: Any) -> None:
        """Copy a layer's planned host blocks (and their scales, which live in VRAM) to the staging blocks."""
        import torch

        src, count, _, src_ids = plan
        n = self.num_blocks
        info = self.lookup(kv_ext)
        assert info is not None
        raw = torch.as_strided(kv_ext, (n + self.stage_blocks, info.page), (info.page, 1),
                               kv_ext.storage_offset())
        # One copy per block (index_select refuses an output in its input's storage); the scales are small.
        for i, b in enumerate(src_ids):
            raw[n + i].copy_(raw[b], non_blocking=True)
        for s in scales:
            flat = s.view(s.shape[0], -1)
            flat[n:n + count] = flat.index_select(0, src)


_STATE: HostKV | None = None


def worker_init(kv_cache_config: Any, max_model_len: int, device: Any) -> HostKV | None:
    """Create the worker's host K/V state for a KV cache config (None if host K/V is off)."""
    global _STATE
    device_blocks = getattr(kv_cache_config, "agx_device_blocks", None)
    if not enabled() or device_blocks is None:
        return None
    block_size = max(kv_cache_config.kv_cache_groups[i].kv_cache_spec.block_size
                     for i in kv_cache_config.agx_host_groups)
    # Enough staging blocks for the longest request, and one more for an unaligned start.
    stage_blocks = -(-max_model_len // block_size) + 2
    _STATE = HostKV(kv_cache_config.num_blocks, device_blocks, stage_blocks, device.index or 0)
    logger.info("Host K/V: %d staging blocks of %d tokens in VRAM", stage_blocks, block_size)
    return _STATE


def state() -> HostKV | None:
    """The worker's host K/V state (None if off or not yet initialized)."""
    return _STATE
