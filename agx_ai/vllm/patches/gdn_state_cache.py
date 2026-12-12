# SPDX-License-Identifier: Apache-2.0
"""agx-ai patch: the running request's Gated DeltaNet states on the GPU while the KV cache is in host memory.

With ``additional-config: {"kv_cache_host": true}`` (v1/worker/gpu/attn_utils.py), the KV cache and the recurrent
states of hybrid models are in pinned host memory, which the GPU reads and writes over PCIe. A decode step of the
packed recurrent kernel reads and writes the whole state of each Gated DeltaNet layer: ~30 MB each way per token for
Qwen4-35B-A3B (30 layers of 32 x 128 x 128 FP16 values), most of the cost of the host KV cache over PCIe 3.0 x4.

This keeps a copy of the state of each layer in VRAM (1 MiB per layer for Qwen4), tagged with the block whose state
it holds. Inside the decode CUDA graph, ``fill`` copies the block's state from host memory only when the tag differs
(a new request, a block boundary of the prefix cache), and the decode kernel reads and writes the copy. The copy is
written back lazily by ``flush``, before anything else reads or writes the states in host memory:

- before the prefix cache's copy of the state to the next block (``preprocess_state`` of
  v1/worker/gpu/model_states/mamba_hybrid.py, at each block boundary);
- before the first step after ``add_request`` (a new or resumed request);
- before any step that is not a one-request decode (prefill chunks), in the Gated DeltaNet layer itself.

Only for one sequence at a time (``max-num-seqs: 1``) without speculative decoding, the packed recurrent decode
kernel, and the KV cache in host memory. Off with ``additional-config: {"gdn_state_cache": false}``.

The convolution states (``kind="conv"``, 2026-12-12) have a cache of their own, filled and written back the same way:
their decode kernel read and wrote 48 KB per layer over PCIe, 36 instead of ~5 us per layer on the MX150. Their block
view may be transposed, so each block's span is copied as it is stored, and the copy is viewed with the host's strides.
"""

import logging
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger: logging.Logger = init_logger(__name__)

_BLOCK = 4096


@triton.jit
def _fill_kernel(host_ptr, host_block_stride, idx_ptr, tag_ptr, shadow_ptr, n, BLOCK: tl.constexpr):
    idx = tl.load(idx_ptr).to(tl.int64)
    tag = tl.load(tag_ptr).to(tl.int64)
    if (idx > 0) & (idx != tag):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(host_ptr + idx * host_block_stride + offs, mask=mask)
        tl.store(shadow_ptr + offs, x, mask=mask)


@triton.jit
def _flush_kernel(
    host_addrs_ptr, host_block_strides_ptr, tags_ptr, cond_ptr, shadow_ptr, n, BLOCK: tl.constexpr
):
    layer = tl.program_id(1)
    tag = tl.load(tags_ptr + layer).to(tl.int64)
    cond = tl.load(cond_ptr)
    if (tag > 0) & (cond != 0):
        host = tl.load(host_addrs_ptr + layer).to(tl.pointer_type(shadow_ptr.dtype.element_ty))
        stride = tl.load(host_block_strides_ptr + layer)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(shadow_ptr + layer.to(tl.int64) * n + offs, mask=mask)
        tl.store(host + tag * stride + offs, x, mask=mask)


class _Cache:
    """The GPU copies of all layers' states: one row per layer, one tag per layer."""

    def __init__(self) -> None:
        self.layers: list[torch.Tensor] = []  # the host state views, [blocks, ...]
        self.shadow: torch.Tensor | None = None
        self.tags: torch.Tensor | None = None
        self.host_addrs: torch.Tensor | None = None
        self.host_block_strides: torch.Tensor | None = None
        self.one: torch.Tensor | None = None
        self.always: torch.Tensor | None = None
        self.pending_flush = False

    def register(self, state: torch.Tensor) -> int:
        """Add a layer's host state view; returns the layer's row."""
        assert self.shadow is None, "layers registered after the first use"
        assert _block_span(state) <= state.stride(0), "blocks must not overlap"
        if self.layers:
            assert state.shape[1:] == self.layers[0].shape[1:]
            assert state.stride()[1:] == self.layers[0].stride()[1:]
            assert state.dtype == self.layers[0].dtype
        self.layers.append(state)
        return len(self.layers) - 1

    def _init(self) -> None:
        if self.shadow is not None:
            return
        first = self.layers[0]
        device = first.device
        n = _block_span(first)
        self.shadow = torch.zeros((len(self.layers), n), dtype=first.dtype, device=device)
        self.tags = torch.full((len(self.layers),), -1, dtype=torch.int32, device=device)
        self.host_addrs = torch.tensor([s.data_ptr() for s in self.layers], dtype=torch.int64, device=device)
        self.host_block_strides = torch.tensor([s.stride(0) for s in self.layers], dtype=torch.int64, device=device)
        self.one = torch.ones(1, dtype=torch.int32, device=device)
        self.always = torch.ones(1, dtype=torch.bool, device=device)
        logger.info(
            "Gated DeltaNet state cache: %d layers %s, %.1f MiB on the GPU (kv_cache_host)",
            len(self.layers),
            tuple(first.shape[1:]),
            self.shadow.numel() * self.shadow.element_size() / 2**20,
        )

    def decode_state(self, layer: int, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare a one-request decode step of a layer (also inside CUDA graphs).

        Fills the layer's GPU copy from the host block ``idx[0]`` if it holds another block, and returns the state and
        index for the decode kernel.
        """
        self._init()
        assert self.shadow is not None
        assert self.tags is not None
        assert self.one is not None
        host = self.layers[layer]
        row = self.shadow[layer]
        n = row.numel()
        tag = self.tags[layer : layer + 1]
        _fill_kernel[(triton.cdiv(n, _BLOCK),)](
            host, host.stride(0), idx, tag, row, n, BLOCK=_BLOCK  # pyrefly: ignore[bad-argument-type]
        )
        tag.copy_(idx[:1])
        # The decode kernels skip state index 0 (the null block): a stride-0 view whose index 1 is the copy, with the
        # host's strides within a block.
        state = row.as_strided((2, *host.shape[1:]), (0, *host.stride()[1:]))
        return state, self.one

    def flush(self, cond: torch.Tensor | None = None) -> None:
        """Write the GPU copies back to their host blocks and invalidate them (not inside CUDA graphs).

        Only if ``cond`` (a GPU bool tensor of one element) is true, if given.
        """
        if self.shadow is None:
            return
        assert self.tags is not None
        assert self.always is not None
        if cond is None:
            cond = self.always
        n = self.shadow.shape[1]
        _flush_kernel[(triton.cdiv(n, _BLOCK), len(self.layers))](
            self.host_addrs, self.host_block_strides, self.tags, cond, self.shadow, n,
            BLOCK=_BLOCK,  # pyrefly: ignore[bad-argument-type]
        )
        self.tags.masked_fill_(cond, -1)


def _block_span(state: torch.Tensor) -> int:
    """The elements from the start of a block of ``state`` [blocks, ...] to its last element."""
    return 1 + sum((size - 1) * stride for size, stride in zip(state.shape[1:], state.stride()[1:], strict=True))


_caches: dict[str, _Cache] = {}


def enabled(vllm_config: Any) -> bool:
    """Whether to keep the Gated DeltaNet states on the GPU: the KV cache in host memory, one sequence, no drafts."""
    additional = vllm_config.additional_config
    if not isinstance(additional, dict) or not additional.get("kv_cache_host"):
        return False
    if not additional.get("gdn_state_cache", True):
        return False
    return vllm_config.scheduler_config.max_num_seqs == 1 and vllm_config.speculative_config is None


def register(state: torch.Tensor, kind: str = "ssm") -> int:
    """Register a layer's host state view (``bind_kv_cache``) of a kind ("ssm" or "conv"); returns its row."""
    return _caches.setdefault(kind, _Cache()).register(state)


def decode_state(layer: int, idx: torch.Tensor, kind: str = "ssm") -> tuple[torch.Tensor, torch.Tensor]:
    """The state and index for the decode kernel of a layer, see ``_Cache.decode_state``."""
    return _caches[kind].decode_state(layer, idx)


def flush(cond: torch.Tensor | None = None) -> None:
    """Write back and invalidate all GPU copies (if ``cond``); a no-op without registered layers."""
    for cache in _caches.values():
        cache.flush(cond)


def active() -> bool:
    """Whether any layer keeps its state on the GPU."""
    return bool(_caches)


def request_added() -> None:
    """A request was added or resumed: write back before the next step."""
    for cache in _caches.values():
        cache.pending_flush = True


def before_step(copy_cond: torch.Tensor | None) -> None:
    """Write back before each step's prefix-cache copy of the states (``preprocess_state``) where needed.

    That is, if a request was added, or where ``copy_cond`` (a GPU bool tensor) says that a state will be copied to
    another block.
    """
    for cache in _caches.values():
        if cache.pending_flush:
            cache.pending_flush = False
            cache.flush()
        elif copy_cond is not None:
            cache.flush(copy_cond)
