# SPDX-License-Identifier: Apache-2.0
"""Speculative decoding in vLLM's standalone CPU model runner (agx-frame): Gemma 4's MTP drafter, or n-gram drafts.

The n-gram drafts (CPUNgramProposer) are for Qwen4-35B-A3B.

See ../../../vllm-frame/README.md.
On Arm, vLLM has no Triton and uses its standalone CPU model runner, which supports neither speculative decoding nor the
Triton kernels of the GPU runner's speculators and rejection sampler. This module is the CPU counterpart for Google's
Gemma 4 MTP drafter ("assistant" checkpoint): vllm-cpu.patch loads it in StandaloneCPUModelRunner.load_model and calls
it after each step. The Dockerfile installs it as vllm/v1/worker/cpu/frame_mtp.py.

The drafter is Q-only: its 4 layers read the K and V of the target's last sliding-window and full-attention layers
from the target's KV cache and write none of their own. Unlike the GPU speculator, which runs it over the whole target
batch (to keep the batch shape for CUDA graphs), it runs here only on the last accepted token of each request: the
target's hidden state there, the token sampled after it, and the same position and sequence length in all draft steps.
Each step takes the drafter's greedy token (its centroid-masked top token) and its backbone hidden state for the next
step. With FRAME_MTP_DRAFT_THRESHOLD, a request stops drafting (after FRAME_MTP_MIN_DRAFTS tokens) once the product of
the drafter's probabilities of its tokens, an estimate of the chance that all of them are accepted, falls below the
threshold (from the FRAME_MTP_LONG_FROM-th token on below FRAME_MTP_LONG_THRESHOLD); num_speculative_tokens is then
the maximum. With FRAME_MTP_NGRAM_CONFIDENCE, a request that copies from its context gets n-gram drafts instead.

The drafted tokens are verified by standard rejection sampling for a greedy (one-hot) draft distribution: a drafted
token d is accepted with the probability p(d) of the target's processed distribution (temperature, top-k, top-p), and
at the first rejection, the token is sampled from p without d, so the output has exactly the target's distribution.
With temperature 0, a draft is accepted if it is the target's argmax. Requests that ask for logprobs or structured
output get no drafts, and a batch that needs either is sampled from the first logits row of each request (all drafts
rejected), which is the same as sampling without drafts.
"""

from collections import defaultdict
import dataclasses
import json
import os
from pathlib import Path
from typing import Any

# The module runs in the vLLM image, which has these packages; the development environment does not have them.
import numpy as np  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]
from torch import nn  # pyrefly: ignore[missing-import]
from vllm.compilation.backends import set_model_tag  # pyrefly: ignore[missing-import]
from vllm.config import VllmConfig, get_layers_from_vllm_config, replace  # pyrefly: ignore[missing-import]
from vllm.forward_context import BatchDescriptor, set_forward_context  # pyrefly: ignore[missing-import]
from vllm.logger import init_logger  # pyrefly: ignore[missing-import]
from vllm.model_executor.layers.attention_layer_base import (  # pyrefly: ignore[missing-import]
    AttentionLayerBase,
)
from vllm.model_executor.model_loader import get_model  # pyrefly: ignore[missing-import]
from vllm.model_executor.model_loader.utils import get_draft_load_config  # pyrefly: ignore[missing-import]
from vllm.v1.worker.cpu.attn_utils import build_attn_metadata  # pyrefly: ignore[missing-import]
from vllm.v1.worker.cpu.gumbel import gumbel_sample  # pyrefly: ignore[missing-import]
from vllm.v1.worker.cpu.input_batch import get_num_sampled_and_rejected  # pyrefly: ignore[missing-import]
from vllm.v1.worker.cpu.sampler import SamplerOutput  # pyrefly: ignore[missing-import]

logger: Any = init_logger(__name__)

# Adaptive drafting (see the module docstring); 0 drafts num_speculative_tokens tokens in every step. 0.3 with 3 tokens
# at most: E4B chat 2-3 % faster, edits as fast; E2B with 2 tokens 2-5 % slower (2026-12-05). With up to 7 tokens and
# LONG_THRESHOLD 0.85 (vllm.container): E4B edits 21 % faster, chat 2 % slower; E2B edits 40 %, chat 4 % faster.
DRAFT_THRESHOLD: float = float(os.environ.get("FRAME_MTP_DRAFT_THRESHOLD", "0"))
MIN_DRAFTS: int = int(os.environ.get("FRAME_MTP_MIN_DRAFTS", "1"))
# A higher threshold from the LONG_FROM-th drafted token on: the verification of 1 + 3 tokens costs about as much as
# that of 1, of 5-8 tokens ~0.65 ms more per layer (KleidiAI's tiles of 4 rows), so longer drafts pay only when they
# are very likely to be accepted, as in edits.
LONG_THRESHOLD: float = float(os.environ.get("FRAME_MTP_LONG_THRESHOLD", str(DRAFT_THRESHOLD)))
LONG_FROM: int = int(os.environ.get("FRAME_MTP_LONG_FROM", "4"))
# No drafts from the LONG_FROM-th on for requests with more tokens of context than this (0: no limit): the attention
# of the 5-8 verified rows and of each drafted token costs more with the context. 24576 in vllm.container: E4B with up
# to 7 drafts was 8 % faster than with up to 3 at 16k, 6 % slower at 32k, 4 % at 47k; E2B the same at 8k (2026-12-06).
LONG_MAX_LEN: int = int(os.environ.get("FRAME_MTP_LONG_MAX_LEN", "0"))
# The most tokens that the drafter drafts (0: num_speculative_tokens); n-gram drafts can be longer
MAX_MTP_DRAFTS: int = int(os.environ.get("FRAME_MTP_MAX_DRAFTS", "0"))
# N-gram drafts instead of the drafter's while a request copies from its context, as in edits (0: off): as many tokens
# after the longest match (ngram_match, as CPUNgramProposer) as are all right with at least this estimated
# probability, if these are at least NGRAM_MIN_DRAFTS (12: p >= 0.944). The drafter does not run in these steps. 0.5 in
# vllm.container: edits 57 % (E4B) and 77 % (E2B) faster with copies of up to 31 tokens, chat the same (2026-12-23).
NGRAM_CONFIDENCE: float = float(os.environ.get("FRAME_MTP_NGRAM_CONFIDENCE", "0"))
NGRAM_MIN_DRAFTS: int = int(os.environ.get("FRAME_MTP_NGRAM_MIN_DRAFTS", "12"))


class CPUGemma4MTP:
    """Loads the Gemma 4 MTP drafter next to the target model and proposes draft tokens."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        self.vllm_config: Any = vllm_config
        self.device: Any = device
        spec_config = vllm_config.speculative_config
        assert spec_config is not None
        # (a method that vllm-cpu.patch adds)
        use_gemma4_mtp = getattr(spec_config, "use_gemma4_mtp", None)
        if use_gemma4_mtp is None or not use_gemma4_mtp():
            raise NotImplementedError(
                "The standalone CPU model runner supports speculative decoding only with Gemma 4's MTP drafter "
                "(agx_ai frame_mtp)."
            )
        self.speculative_config: Any = spec_config
        self.num_speculative_steps: int = spec_config.num_speculative_tokens
        self.model: nn.Module
        self.draft_attn_layer_names: set[str] = set()
        self.draft_attn_groups: list[list[Any]] = []
        self.centroids: torch.Tensor | None = None
        self.ngrams: dict[str, _NgramRequest] = {}
        # The runner's CPURequestState (set by vllm-cpu.patch)
        self.req_states: Any = None

    def load_model(self, target_model: nn.Module) -> None:
        """Load the drafter, share the target's KV cache and embedding with it."""
        target_layers = set(get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase))  # type: ignore[type-abstract]
        draft_config = self.speculative_config.draft_model_config
        draft_vllm_config = replace(self.vllm_config, model_config=draft_config)
        with set_model_tag("eagle_head"):
            self.model = get_model(
                vllm_config=draft_vllm_config,
                model_config=draft_config,
                load_config=get_draft_load_config(draft_vllm_config),
            )
        self._share_kv_cache(target_layers)
        language_model = (
            target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
        )
        target_embed = getattr(language_model.model, "embed_tokens", None)
        drafter: Any = self.model
        if target_embed is not None:
            del drafter.model.embed_tokens
            drafter.model.embed_tokens = target_embed
        masked: Any = drafter.masked_embedding
        if masked is not None:
            self.centroids = masked.centroids.weight.float()
            self.clusters = masked.token_ordering.view(masked.num_centroids, -1)
            self.num_top_centroids = masked.centroid_intermediate_top_k
        all_layers = get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase)  # type: ignore[type-abstract]
        self.draft_attn_layer_names = set(all_layers) - target_layers
        for name in self.draft_attn_layer_names:
            all_layers[name].is_draft_layer = True

    def _share_kv_cache(self, target_layers: set[str]) -> None:
        """Map each draft layer to the last target layer of its type that has its own KV cache.

        As Gemma4Speculator._setup_gemma4_kv_sharing.
        """
        draft_text_config = self.speculative_config.draft_model_config.hf_config.get_text_config()
        target_text_config = self.vllm_config.model_config.hf_config.get_text_config()
        target_types = getattr(target_text_config, "layer_types", [])
        num_layers = getattr(target_text_config, "num_hidden_layers", len(target_types))
        num_own = num_layers - getattr(target_text_config, "num_kv_shared_layers", 0)
        indices: dict[str, list[int]] = defaultdict(list)
        for idx, layer_type in enumerate(target_types[:num_own]):
            indices[layer_type].append(idx)
        prefix = "model.layers"
        for name in target_layers:
            if ".layers." in name:
                prefix = name.split(".layers.")[0] + ".layers"
                break
        context = self.vllm_config.compilation_config.static_forward_context
        draft_types = getattr(draft_text_config, "layer_types", [])
        for idx, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn.attn
            layer_type = draft_types[idx] if idx < len(draft_types) else "full_attention"
            target_name = f"{prefix}.{indices[layer_type][-1]}.self_attn.attn"
            attn.kv_sharing_target_layer_name = target_name
            target_attn = context[target_name]
            for scale in ("_k_scale", "_v_scale"):
                value = getattr(target_attn, scale).detach().clone()
                if isinstance(getattr(attn, scale), nn.Parameter):
                    value = nn.Parameter(value, requires_grad=False)
                setattr(attn, scale, value)
            for scale in ("_k_scale_float", "_v_scale_float"):
                setattr(attn, scale, getattr(target_attn, scale))
            logger.info("Gemma 4 MTP on the CPU: draft layer %d (%s) -> %s", idx, layer_type, target_name)

    def init_attn_groups(self, attn_groups: list[list[Any]]) -> None:
        """Keep only the attention groups of the draft layers (per KV cache group), for their metadata."""
        self.draft_attn_groups = [
            [g for g in groups if set(g.layer_names) & self.draft_attn_layer_names] for groups in attn_groups
        ]

    def top_tokens(self, hidden_states: torch.Tensor, with_probs: bool = False
                   ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The drafter's greedy tokens, as Gemma4MTP.get_top_tokens: the argmax over the tokens of the top centroids.

        With index_select: 0.4 instead of 1.8 ms per token on the X4 and A720 cores. With with_probs, also their
        probabilities in the softmax over these candidates (the other tokens' logits are not computed).
        """
        if self.centroids is None:
            if not with_probs:
                return self.model.get_top_tokens(hidden_states), None
            probs = self.model.compute_logits(hidden_states).float().softmax(dim=-1)
            p, tokens = probs.max(dim=-1)
            return tokens, p
        hidden = hidden_states.float()
        top = torch.topk(hidden @ self.centroids.t(), k=self.num_top_centroids, dim=-1).indices
        selected = self.clusters[top].reshape(hidden.shape[0], -1)
        rows = self.model._get_full_lm_head_weight().index_select(0, selected.reshape(-1))  # noqa: SLF001
        if hidden.shape[0] == 1:
            # A BF16 matrix-vector product: 0.2 instead of 0.5 ms (2026-12-03)
            logits = (rows @ hidden_states[0].to(rows.dtype)).unsqueeze(0)
        else:
            logits = torch.bmm(rows.view(hidden.shape[0], -1, hidden.shape[1]).float(), hidden.unsqueeze(-1))
            logits = logits.squeeze(-1)
        best = logits.argmax(dim=1, keepdim=True)
        tokens = selected.gather(1, best).squeeze(1)
        if not with_probs:
            return tokens, None
        logits = logits.float()
        return tokens, (logits.gather(1, best).squeeze(1) - torch.logsumexp(logits, dim=1)).exp()

    def _forward(self, input_ids: torch.Tensor, positions: torch.Tensor, hidden_states: torch.Tensor,
                 attn_metadata: dict[str, Any] | None) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = input_ids.shape[0]
        with set_forward_context(
            attn_metadata, self.vllm_config, num_tokens=num_tokens,
            batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
        ):
            return self.model(input_ids=input_ids, positions=positions, hidden_states=hidden_states)

    def copy_drafts(self, input_batch: Any, active: torch.Tensor, drafts: torch.Tensor) -> torch.Tensor:
        """Fill in the n-gram drafts of the requests that copy from their context (NGRAM_CONFIDENCE), and which do."""
        req_ids = list(input_batch.req_ids[: input_batch.num_reqs])
        for req_id in [r for r in self.ngrams if r not in req_ids]:
            del self.ngrams[req_id]
        copies = torch.zeros(len(req_ids), dtype=torch.bool)
        for i, req_id in enumerate(req_ids):
            if not bool(active[i]):
                continue
            r = int(input_batch.idx_mapping_np[i])
            tokens = self.req_states.all_token_ids[r, : int(self.req_states.total_len[r])].numpy()
            proposal, p = self.ngrams.setdefault(req_id, _NgramRequest()).propose(tokens, 2, 8, drafts.shape[1])
            d = confident_drafts(p, len(proposal), NGRAM_CONFIDENCE)
            if d >= NGRAM_MIN_DRAFTS:
                drafts[i, :d] = torch.from_numpy(proposal[:d].astype(np.int64))
                copies[i] = True
        return copies

    @torch.inference_mode()
    def dummy_run(self, num_reqs: int, hidden_size: int, dtype: torch.dtype) -> None:
        """Run the drafter without attention, for torch.compile's warm-up."""
        ids = torch.zeros(num_reqs, dtype=torch.int32, device=self.device)
        pos = torch.zeros(num_reqs, dtype=torch.int64, device=self.device)
        hidden = torch.zeros(num_reqs, hidden_size, dtype=dtype, device=self.device)
        draft_hidden, _ = self._forward(ids, pos, hidden, None)
        self.top_tokens(draft_hidden, DRAFT_THRESHOLD > 0)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: Any,
        hidden_states: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled_tokens: torch.Tensor,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: Any,
    ) -> torch.Tensor:
        """Draft tokens [num_reqs, num_speculative_steps], -1 for requests without a sampled token."""
        num_reqs = input_batch.num_reqs
        drafts = torch.full((num_reqs, self.num_speculative_steps), -1, dtype=torch.int64, device=self.device)
        active = num_sampled != 0
        if NGRAM_CONFIDENCE > 0:
            active = active & ~self.copy_drafts(input_batch, active, drafts)
            if not bool(active.any()):
                return drafts
        query_end = input_batch.query_start_loc[1 : num_reqs + 1].long()
        last = query_end - 1 - num_rejected.long()
        hidden = hidden_states[last]
        positions = input_batch.positions[last]
        input_ids = last_sampled_tokens[input_batch.idx_mapping, 0].to(torch.int32)
        seq_lens = (positions + 1).to(torch.int32)
        num_groups = len(kv_cache_config.kv_cache_groups)
        attn_metadata = build_attn_metadata(
            attn_groups=self.draft_attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_reqs,
            query_start_loc=torch.arange(num_reqs + 1, dtype=torch.int32, device=self.device),
            max_query_len=1,
            seq_lens=seq_lens,
            max_seq_len=int(seq_lens.max()),
            block_tables=block_tables,
            slot_mappings=torch.full((num_groups, num_reqs), -1, dtype=torch.int64, device=self.device),
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens,
            positions=positions,
            is_prefilling=torch.zeros(num_reqs, dtype=torch.bool),
            req_idx=input_batch.idx_mapping_np,
        )
        adaptive = DRAFT_THRESHOLD > 0
        # The estimated probability that all drafts so far are accepted, and which requests still draft
        confidence = torch.ones(num_reqs)
        long_ok = seq_lens <= LONG_MAX_LEN if LONG_MAX_LEN > 0 else None
        for step in range(min(self.num_speculative_steps, MAX_MTP_DRAFTS or self.num_speculative_steps)):
            if long_ok is not None and step + 1 == LONG_FROM:
                # before the drafter's step, which would be discarded
                active &= long_ok
                if not bool(active.any()):
                    break
            draft_hidden, hidden = self._forward(input_ids, positions, hidden, attn_metadata)
            tokens, probs = self.top_tokens(draft_hidden, adaptive)
            if probs is not None:
                confidence *= probs.float()
                if step >= MIN_DRAFTS:
                    active &= confidence >= (LONG_THRESHOLD if step + 1 >= LONG_FROM else DRAFT_THRESHOLD)
            drafts[:, step] = torch.where(active, tokens, drafts[:, step])
            if not bool(active.any()):
                break
            input_ids = tokens.to(torch.int32)
        return drafts


# The relative cost of a step over 1, 2, ... tokens (1 + the drafted ones) for CPUNgramProposer, comma-separated; by
# default Qwen4-35B-A3B's on the Steam Frame (medians of whole steps, from one proposal to the next, with random draft
# lengths in chats and edits, 2026-12-23: 115 ms for 1 token, 442 ms for 8 and 708 ms for 16)
NGRAM_STEP_COSTS: list[float] = [float(c) for c in os.environ.get(
    "FRAME_NGRAM_STEP_COSTS",
    "1,1.46,1.84,2.28,2.66,3.08,3.36,3.85,4.22,4.55,4.94,5.11,5.63,5.85,5.95,6.17").split(",")]
# The first estimate of the probability that a drafted token is accepted, and the weight of each new observation
NGRAM_PRIOR: float = float(os.environ.get("FRAME_NGRAM_PRIOR", "0.5"))
NGRAM_RATE: float = float(os.environ.get("FRAME_NGRAM_RATE", "0.1"))

# A test of the verification steps' quality (vllm-frame/qwen4/replay.py --drafts): for requests with
# trace_decode_token_ids (--enable-trace-replay), the n-gram proposer drafts the trace's next TRACE_DRAFTS tokens, all
# of them are accepted, and the top-20 log-probabilities of every logits row are appended to TRACE_DUMP as JSON lines
# ({"pos": the position of the row's input token, "lp": {token id: log-probability}}). Requests with logprobs get no
# drafts, so the replay asks for none and reads this file instead.
TRACE_DUMP: str = os.environ.get("FRAME_TRACE_DUMP", "")
TRACE_DRAFTS: int = int(os.environ.get("FRAME_TRACE_DRAFTS", "7"))
# the sampler's CPUTraceReplayState
_TRACE: dict[str, Any] = {}


def _trace(r: int) -> tuple[torch.Tensor, int, int] | None:
    """The trace of request index r, its length and the number of tokens generated so far, if it has one."""
    state = _TRACE.get("state")
    if state is None:
        return None
    n = int(state.trace_len[r])
    if n == 0:
        return None
    req_states = state.req_states
    return state.trace_token_ids[r], n, int(req_states.total_len[r] - req_states.prompt_len[r])


def trace_dump(logits: torch.Tensor, input_batch: Any, cu: np.ndarray | None = None) -> None:
    """Append the top-20 log-probabilities of each logits row to TRACE_DUMP, with the row's place in its step."""
    lp = torch.log_softmax(logits.float(), dim=-1)
    values, ids = lp.topk(20, dim=-1)
    pos = input_batch.positions[input_batch.logits_indices].tolist()
    rows = np.zeros(len(pos), dtype=np.int64) if cu is None else np.arange(len(pos)) - np.repeat(cu[:-1], np.diff(cu))
    with Path(TRACE_DUMP).open("a") as f:
        for p, k, v, i in zip(pos, rows.tolist(), values.tolist(), ids.tolist(), strict=True):
            f.write(json.dumps({"pos": p, "row": k, "lp": dict(zip(map(str, i), v, strict=True))}) + "\n")


if TRACE_DUMP:
    from vllm.v1.worker.cpu import sampler as _cpu_sampler  # pyrefly: ignore[missing-import]

    _add_trace = _cpu_sampler.CPUTraceReplayState.add_request
    _sample = _cpu_sampler.CPUSampler.__call__

    def _add_trace_request(self: Any, req_idx: int, sampling_params: Any) -> None:
        _TRACE["state"] = self
        _add_trace(self, req_idx, sampling_params)

    def _sample_and_dump(self: Any, logits: torch.Tensor, input_batch: Any) -> Any:
        trace_dump(logits, input_batch)
        return _sample(self, logits, input_batch)

    _cpu_sampler.CPUTraceReplayState.add_request = _add_trace_request
    _cpu_sampler.CPUSampler.__call__ = _sample_and_dump


def ngram_match(tokens: np.ndarray, min_n: int, max_n: int, expected: int) -> tuple[int, int]:
    """Where the longest earlier occurrence of the last n tokens (min_n to max_n) continues, and n; (0, 0) if none.

    Of several equally long ones, the one that continues nearest to the position `expected` (the latest one if it is
    negative). The candidates are filtered backwards from the last token: ~0.1-0.2 ms for 130000 tokens.
    """
    last = len(tokens) - 1
    # the ends of the matches of n tokens, before the last token, so that a continuation follows
    ends = np.flatnonzero(tokens[:-1] == tokens[-1])
    n = 1
    while ends.size and n < min(max_n, last):
        longer = ends[ends >= n]
        longer = longer[tokens[longer - n] == tokens[last - n]]
        if not longer.size:
            break
        ends = longer
        n += 1
    if not ends.size or n < min_n:
        return 0, 0
    end = ends[-1] if expected < 0 else ends[np.argmin(np.abs(ends + 1 - expected))]
    return int(end) + 1, n


@dataclasses.dataclass(slots=True)
class _NgramRequest:
    """A request's estimates of the acceptance probability per match length, and its last proposal.

    The proposal (from a match of n tokens) is checked against the output that follows it.
    """

    p: dict[int, float] = dataclasses.field(default_factory=dict)
    length: int = 0
    n: int = 0
    proposal: np.ndarray | None = None
    # where the last proposal was copied from (it moves on with the output in the steps without one)
    source: int = -1

    def update(self, tokens: np.ndarray) -> None:
        """The estimate p after checking the last proposal against the tokens that followed it."""
        if self.proposal is None:
            return
        new = tokens[self.length : self.length + len(self.proposal)]
        p = self.p.get(self.n, NGRAM_PRIOR)
        for proposed, actual in zip(self.proposal, new, strict=False):
            right = proposed == actual
            p += NGRAM_RATE * (float(right) - p)
            if not right:
                break
        self.p[self.n] = p

    def propose(self, tokens: np.ndarray, min_n: int, max_n: int, max_drafts: int) -> tuple[np.ndarray, float]:
        """The next proposal (up to max_drafts tokens) after the request's tokens, and its estimate p."""
        self.update(tokens)
        length = len(tokens)
        expected = self.source + length - self.length if self.source >= 0 else -1
        start, n = ngram_match(tokens, min_n, max_n, expected)
        proposal = tokens[start : start + max_drafts] if n else tokens[:0]
        self.length, self.n, self.proposal = length, n, (proposal.copy() if n else None)
        self.source = start if n else expected
        return proposal, self.p.get(n, NGRAM_PRIOR)


def confident_drafts(p: float, available: int, confidence: float) -> int:
    """The most drafts (up to `available`) that are all right with at least the probability `confidence`."""
    return int(np.count_nonzero(p ** np.arange(1, available + 1) >= confidence))


class CPUNgramProposer:
    """Drafts by prompt lookup (`"method": "ngram"`), only as many as pay off.

    The proposal is the tokens that followed an earlier occurrence of the request's last n tokens, for the largest n
    that has one (prompt_lookup_max down to prompt_lookup_min), as vLLM's NgramProposer. If there are several, it is
    the one nearest to where the last proposal's source would have continued, so that a copy goes on in the same place
    (vLLM: the latest one).

    Each proposal is checked against the tokens that follow, drafted or not, so each request keeps an estimate p of the
    probability that a proposed token is right if the ones before it were, at no cost, for each length of the match
    (from NGRAM_PRIOR, each check weighted by NGRAM_RATE). The step drafts the d tokens that maximize the expected
    tokens per cost,
    (1 + p + ... + p^d) / NGRAM_STEP_COSTS[d] (0 if none beats 1): in chats, the matches of a few tokens are mostly
    coincidences, and a verification step costs as much as 1-2 tokens.

    For models with recurrent states (Qwen4 on the CPU, whose qwen4/spec.py rolls them back), a verification step must
    not cross a block of the states that prefix caching keeps (mamba_block_size): the drafts are cut there.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        spec_config = vllm_config.speculative_config
        assert spec_config is not None
        self.device: Any = device
        self.model: nn.Module | None = None
        self.num_speculative_steps: int = spec_config.num_speculative_tokens
        self.max_n: int = int(spec_config.prompt_lookup_max or 4)
        self.min_n: int = int(spec_config.prompt_lookup_min or self.max_n)
        block = vllm_config.cache_config.mamba_block_size
        self.block_size: int | None = int(block) if block and vllm_config.model_config.is_hybrid else None
        # beyond the list, each token costs as much more as the last one of the list
        costs = list(NGRAM_STEP_COSTS)
        while len(costs) < self.num_speculative_steps + 1:
            costs.append(2 * costs[-1] - costs[-2] if len(costs) > 1 else costs[-1])
        self.costs: np.ndarray = np.array(costs[: self.num_speculative_steps + 1]) / costs[0]
        self.requests: dict[str, _NgramRequest] = {}
        # The runner's CPURequestState (set by vllm-cpu.patch)
        self.req_states: Any = None

    def load_model(self, target_model: nn.Module) -> None:
        """Nothing to load (the speculator interface of vllm-cpu.patch)."""

    def init_attn_groups(self, attn_groups: list[list[Any]]) -> None:
        """No attention of its own."""

    def dummy_run(self, num_reqs: int, hidden_size: int, dtype: torch.dtype) -> None:
        """Nothing to warm up."""

    def num_drafts(self, p: float, available: int) -> int:
        """The number of drafts with the most expected tokens per cost."""
        expected = 1 + np.cumsum(p ** np.arange(1, available + 1))
        gains = np.concatenate([[1.0], expected / self.costs[1 : available + 1]])
        return int(np.argmax(gains))

    @torch.inference_mode()
    def propose(self, input_batch: Any, hidden_states: torch.Tensor, num_sampled: torch.Tensor,
                num_rejected: torch.Tensor, last_sampled_tokens: torch.Tensor, block_tables: tuple[torch.Tensor, ...],
                kv_cache_config: Any) -> torch.Tensor:
        """Draft tokens [num_reqs, num_speculative_steps], -1 where there are none."""
        # The other arguments are the MTP drafter's (the same interface).
        del hidden_states, num_rejected, last_sampled_tokens, block_tables, kv_cache_config
        num_reqs = input_batch.num_reqs
        drafts = torch.full((num_reqs, self.num_speculative_steps), -1, dtype=torch.int64)
        req_ids = list(input_batch.req_ids[:num_reqs])
        for req_id in [r for r in self.requests if r not in req_ids]:
            del self.requests[req_id]
        for i in range(num_reqs):
            if int(num_sampled[i]) == 0:
                continue
            r = int(input_batch.idx_mapping_np[i])
            length = int(self.req_states.total_len[r])
            tokens = self.req_states.all_token_ids[r, :length].numpy()
            state = self.requests.setdefault(req_ids[i], _NgramRequest())
            proposal, p = state.propose(tokens, self.min_n, self.max_n, self.num_speculative_steps)
            available = len(proposal)
            if self.block_size:
                # the step computes positions length - 1 .. length - 1 + the drafts
                last = length - 1
                available = min(available, (last // self.block_size + 1) * self.block_size - 1 - last)
            d = self.num_drafts(p, available) if available > 0 else 0
            drafts[i, :d] = torch.from_numpy(proposal[:d].astype(np.int64))
            trace = _trace(r)
            if trace is not None:
                # the trace's next tokens (TRACE_DUMP), within the block of the recurrent states as above
                ids, n_trace, done = trace
                available = min(TRACE_DRAFTS, self.num_speculative_steps, n_trace - done)
                if self.block_size:
                    available = min(available, ((length - 1) // self.block_size + 1) * self.block_size - length)
                drafts[i] = -1
                if available > 0:
                    drafts[i, :available] = ids[done : done + available].long()
        return drafts


def expand_for_drafts(idx_mapping: torch.Tensor, num_drafts: np.ndarray) -> dict[str, Any]:
    """The per-logit fields of InputBatch for num_drafts + 1 logits per request."""
    num_logits = num_drafts + 1
    cu_num_logits_np = np.zeros(len(num_logits) + 1, dtype=np.int32)
    np.cumsum(num_logits, out=cu_num_logits_np[1:])
    counts = torch.from_numpy(num_logits.astype(np.int64))
    expanded_idx_mapping = torch.repeat_interleave(idx_mapping, counts)
    starts = torch.from_numpy(cu_num_logits_np[:-1].astype(np.int64))
    expanded_local_pos = (
        torch.arange(int(cu_num_logits_np[-1]), dtype=torch.int64) - torch.repeat_interleave(starts, counts)
    ).to(torch.int32)
    return {
        "cu_num_logits": torch.from_numpy(cu_num_logits_np),
        "cu_num_logits_np": cu_num_logits_np,
        "expanded_idx_mapping": expanded_idx_mapping,
        "expanded_local_pos": expanded_local_pos,
    }


def first_rows_batch(input_batch: Any) -> Any:
    """input_batch with only the first logits row of each request (all drafts rejected)."""
    first = torch.from_numpy(input_batch.cu_num_logits_np[:-1].astype(np.int64))
    num_reqs = input_batch.num_reqs
    return dataclasses.replace(
        input_batch,
        logits_indices=input_batch.logits_indices[first],
        expanded_idx_mapping=input_batch.idx_mapping,
        expanded_local_pos=torch.zeros(num_reqs, dtype=torch.int32),
        cu_num_logits=torch.arange(num_reqs + 1, dtype=torch.int32),
        cu_num_logits_np=np.arange(num_reqs + 1, dtype=np.int32),
    )


# The largest top-k for which rejection_sample works on the top-k logits only.
MAX_SUBSET_K = 1024
# FRAME_MTP_PLAIN_SAMPLING=0: apply the temperature to all logits, as vLLM's sampler, also when nothing else does.
PLAIN_SAMPLING: bool = os.environ.get("FRAME_MTP_PLAIN_SAMPLING", "1") != "0"


def _processor_active(proc: Any, idx_mapping_np: np.ndarray) -> bool:
    """Whether a logits processor of vLLM v0.34's CPU sampler changes the logits of these requests (unknown: True)."""
    name = type(proc).__name__
    if name == "CPULogitBiasState":
        return bool(np.any(proc.use_logit_bias[idx_mapping_np]))
    if name == "CPUPenalties":
        idx = torch.from_numpy(idx_mapping_np.astype(np.int64))
        return (bool((proc.repetition_penalty[idx] != 1.0).any()) or bool(proc.frequency_penalty[idx].any())
                or bool(proc.presence_penalty[idx].any()))
    if name == "CPUBadWords":
        return any(proc.bad_words[i] for i in idx_mapping_np)
    return True


def _plain_sampling(sampler: Any, idx_mapping_np: np.ndarray) -> bool:
    """Whether only the temperature, top-k and top-p of the CPU sampler apply to these requests' logits.

    The other processing (min-p, logit bias and allowed tokens, min_tokens, penalties, bad words, the thinking budget)
    is read from the sampler's states of vLLM v0.34; any other processor, or a missing attribute, counts as not plain.
    """
    try:
        budget = sampler.thinking_budget_state
        return not (
            np.any(sampler.sampling_states.min_p_np[idx_mapping_np] != 0.0)
            or any(_processor_active(proc, idx_mapping_np) for proc in sampler.logits_processors)
            or (budget.enabled and np.any(budget.use_thinking_budget[idx_mapping_np]))
        )
    except AttributeError:
        return False


def _top_k_then_top_p(logits: torch.Tensor, k: torch.Tensor, p: torch.Tensor, max_k: int,
                      temperature: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The top max_k logits of each row (float32) and their token ids, with -inf where top-k and top-p remove them.

    As vLLM's apply_top_k_then_top_p (vllm-cpu.patch) masks the logits. With temperature (per row), the logits are
    divided by it after the top-k (a positive temperature keeps their order; 0 means greedy, not divided), as the
    sampler's apply_temperature does before it.
    """
    values, indices = logits.topk(max_k, dim=-1)  # descending
    values = values.float()
    if temperature is not None:
        values.div_(torch.where(temperature == 0.0, 1.0, temperature).unsqueeze(1))
    positions = torch.arange(max_k).unsqueeze(0)
    values.masked_fill_(positions >= k.to(torch.long).unsqueeze(1), -float("inf"))
    probs = values.softmax(dim=-1)
    top_p_mask = (probs.cumsum(dim=-1).sub_(probs) >= p.unsqueeze(1)) & (p.unsqueeze(1) < 1.0)
    top_p_mask[:, 0] = False
    values.masked_fill_(top_p_mask, -float("inf"))
    return values, indices


def rejection_sample(sampler: Any, logits: torch.Tensor, input_batch: Any, num_drafts: np.ndarray) -> Any:
    """Verify the drafted tokens (see the module docstring). Returns the CPU sampler's SamplerOutput."""
    states = sampler.sampling_states
    idx_mapping_np = input_batch.idx_mapping_np
    expanded = input_batch.expanded_idx_mapping
    logits_indices = input_batch.logits_indices
    pos = input_batch.positions[logits_indices]
    input_ids = input_batch.input_ids[logits_indices]
    cu = input_batch.cu_num_logits_np
    num_reqs = input_batch.num_reqs
    num_rows = int(cu[-1])

    # With a top-k in every request, the rest works on the top-k logits of each row (vocab holds their token ids):
    # over the 262144 logits, the masking, softmax and sampling took ~5 ms per step. A seed still gives the same
    # Gumbel noise for the same top-k logits; the acceptance draws below are not seeded either way.
    top_k_np = states.top_k_np[idx_mapping_np]
    vocab: torch.Tensor | None = None
    if np.all(top_k_np < logits.shape[-1]) and np.all(top_k_np <= MAX_SUBSET_K):
        max_k = int(top_k_np.max())
        if PLAIN_SAMPLING and _plain_sampling(sampler, idx_mapping_np):
            # Only the temperature before the top-k: applied to the top-k logits instead of copying all of them to
            # float32 and dividing them (2026-12-03).
            processed, vocab = _top_k_then_top_p(logits, states.top_k[expanded], states.top_p[expanded], max_k,
                                                 states.temperature[expanded])
        else:
            processed = sampler.apply_sampling_params(
                logits, expanded, input_batch.idx_mapping, idx_mapping_np, pos, input_ids,
                input_batch.expanded_local_pos, input_batch.seq_lens_cpu_upper_bound.numpy(), skip_top_k_top_p=True,
            )
            processed, vocab = _top_k_then_top_p(processed, states.top_k[expanded], states.top_p[expanded], max_k)
    else:
        processed = sampler.apply_sampling_params(
            logits, expanded, input_batch.idx_mapping, idx_mapping_np, pos, input_ids,
            input_batch.expanded_local_pos, input_batch.seq_lens_cpu_upper_bound.numpy(),
        )
        if processed.dtype != torch.float32:
            processed = processed.float()
        elif processed is logits:
            processed = processed.clone()

    # The drafted token that row r verifies is the input token of row r + 1; the last row of a request is the bonus.
    is_draft_row = np.ones(num_rows, dtype=bool)
    is_draft_row[cu[1:] - 1] = False
    draft_rows = torch.from_numpy(np.flatnonzero(is_draft_row))
    drafted = input_ids[draft_rows + 1].long()
    accept = torch.zeros(num_rows, dtype=torch.bool)
    if draft_rows.numel():
        rows = processed[draft_rows]
        greedy = states.temperature[expanded[draft_rows]] == 0.0
        if vocab is None:
            p_draft = (rows.gather(1, drafted.unsqueeze(1)).squeeze(1) - torch.logsumexp(rows, dim=1)).exp()
            top = rows.argmax(dim=1)
        else:
            row_vocab = vocab[draft_rows]
            p_draft = (rows.softmax(dim=1) * (row_vocab == drafted.unsqueeze(1))).sum(dim=1)
            top = row_vocab.gather(1, rows.argmax(dim=1, keepdim=True)).squeeze(1)
        p_draft = torch.where(greedy, (top == drafted).float(), p_draft)
        accept[draft_rows] = torch.rand(len(draft_rows)) < p_draft
    if TRACE_DUMP:
        # trace replay: the drafts are the trace's tokens, all accepted
        trace_dump(logits, input_batch, cu)
        for i in range(num_reqs):
            if _trace(int(idx_mapping_np[i])) is not None:
                accept[cu[i] : cu[i + 1] - 1] = True

    # The number of leading accepted drafts of each request, and the row sampled after them.
    accept_np = accept.numpy()
    num_accepted = np.zeros(num_reqs, dtype=np.int64)
    for i in range(num_reqs):
        n = 0
        while n < num_drafts[i] and accept_np[cu[i] + n]:
            n += 1
        num_accepted[i] = n
    sample_rows = torch.from_numpy(cu[:-1].astype(np.int64) + num_accepted)
    rejected = num_accepted < num_drafts
    if rejected.any():
        # The residual distribution of a one-hot draft: the target's without the rejected token.
        rows = sample_rows[torch.from_numpy(rejected)]
        if vocab is None:
            processed[rows, input_ids[rows + 1].long()] = float("-inf")
        else:
            processed[rows] = processed[rows].masked_fill(vocab[rows] == input_ids[rows + 1].long().unsqueeze(1),
                                                          float("-inf"))
    final = gumbel_sample(
        processed[sample_rows], expanded[sample_rows], states.temperature, states.seeds, pos[sample_rows],
        apply_temperature=False, is_drafting=False,
    )
    if vocab is not None:
        final = vocab[sample_rows].gather(1, final.long().view(-1, 1)).view(-1)
    for i in range(num_reqs):
        trace = _trace(int(idx_mapping_np[i])) if TRACE_DUMP else None
        if trace is not None and trace[2] + int(num_accepted[i]) < trace[1]:
            final[i] = trace[0][trace[2] + int(num_accepted[i])]

    max_tokens = int(num_drafts.max()) + 1
    sampled = torch.zeros(num_reqs, max_tokens, dtype=torch.int64)
    for i in range(num_reqs):
        n = int(num_accepted[i])
        if n:
            sampled[i, :n] = input_ids[cu[i] + 1 : cu[i] + 1 + n]
        sampled[i, n] = final[i]
    num_sampled = torch.from_numpy((num_accepted + 1).astype(np.int32))
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        num_sampled, input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping,
        sampler.req_states.prefill_len,
    )
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        sampling_mask_tensors=None,
    )
