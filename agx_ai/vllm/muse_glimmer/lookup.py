"""DFlash2 drafts, or those from the request's own tokens where its last tokens occurred before.

An answer that repeats a part of its context (an edited file, a quote, a list with a fixed structure) is easier to guess
from the context than for the drafter. If the last ``MUSE_LOOKUP`` tokens (0: never) occurred before in the prompt or
the answer, the tokens that followed there replace the drafter's. The model verifies them like any drafts.
"""

from __future__ import annotations

import ctypes
from functools import cache
import os
from typing import Any

import torch
from vllm.v1.worker.gpu.spec_decode.dflash2.config import (  # pyrefly: ignore[missing-import]
    DFlash2SpeculatorConfig,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (  # pyrefly: ignore[missing-import]
    DFlash2Speculator,
)

from agx_ai.vllm.muse_glimmer import attn_q4

#: The shortest match whose continuation is used
MIN_MATCH: int = int(os.environ.get("MUSE_LOOKUP", "6"))


@cache
def library() -> ctypes.CDLL:
    """The compiled kernels."""
    lib = attn_q4.library()
    pointer, integer, long = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.muse_lookup.argtypes = [
        pointer, long, pointer, pointer, pointer, integer, pointer, integer, integer, pointer, long, pointer, integer,
        pointer,
    ]
    return lib


def look_up(
    tokens: torch.Tensor,
    lens: torch.Tensor,
    slots: torch.Tensor,
    drafts: torch.Tensor,
    min_match: int,
    logits: torch.Tensor | None = None,
    cached: torch.Tensor | None = None,
) -> torch.Tensor:
    """Replace the drafts [requests, steps] of the requests in the slots with the continuations of their matches.

    ``tokens`` [slots, length] and ``lens`` are the tokens of all slots. Returns the length of each match in the upper
    32 bits and its last position in the lower ones.
    """
    requests, steps = drafts.shape
    best = torch.zeros(requests, dtype=torch.int64, device=drafts.device)
    error = library().muse_lookup(
        tokens.data_ptr(), tokens.stride(0), slots.data_ptr(), lens.data_ptr(), best.data_ptr(), min_match,
        drafts.data_ptr(), requests, steps, None if logits is None else logits.data_ptr(),
        0 if logits is None else logits.shape[-1], None if cached is None else cached.data_ptr(),
        0 if cached is None else cached.shape[-1], torch.cuda.current_stream(drafts.device).cuda_stream,
    )
    if error:
        raise RuntimeError(f"the lookup kernels failed with the CUDA error {error}")
    return best


class LookupDFlash2Speculator(DFlash2Speculator):
    """vLLM's DFlash2 speculator with drafts from the context."""

    def __init__(self, vllm_config: Any, device: torch.device, req_states: Any) -> None:
        super().__init__(vllm_config, device)
        self.req_states: Any = req_states

    def propose(self, input_batch: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        """The drafts of a step."""
        drafts = super().propose(input_batch, *args, **kwargs)
        if MIN_MATCH <= 0 or kwargs.get("dummy_run") or kwargs.get("num_speculative_tokens") == 0:
            return drafts
        states = self.req_states
        cache_ = self.draft_logits
        if cache_ is not None and cache_.row_mapping is not None:
            raise NotImplementedError("drafts from the context need a draft logits cache that is not sharded")
        look_up(
            states.all_token_ids.gpu, states.total_len.gpu, input_batch.idx_mapping[:drafts.shape[0]].long(),
            drafts, MIN_MATCH, None if cache_ is None else cache_.values,
            None if cache_ is None else self.candidate_sampler.cached_candidate_ids,
        )
        return drafts


def register() -> None:
    """Let vLLM use the speculator for DFlash2 drafters."""
    DFlash2SpeculatorConfig.speculator_class = f"{__name__}.LookupDFlash2Speculator"
    # The tokens of the requests in the VRAM (4 MB for 1M tokens), not in RAM
    DFlash2SpeculatorConfig.prefer_dense_token_history = MIN_MATCH > 0
