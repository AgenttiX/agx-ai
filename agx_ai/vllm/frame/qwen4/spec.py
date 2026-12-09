"""Speculative decoding: the recurrent states of the verified tokens rolled back to the accepted ones.

vLLM keeps a Gated DeltaNet state per drafted token for speculative decoding (`num_speculative_blocks`, the
speculative path of `cpu_gdn_attention_core`), but its CPU runner rejects speculative decoding with recurrent states
(`MambaHybridModelState`). Here, with one request at a time: a verification step (one request of 2-MAX_VERIFY tokens
after a prior state) is computed as a short prompt chunk, and each Gated DeltaNet layer keeps its state and
convolution history from before the step, and the step's inputs. When drafts are rejected, the runner calls
`rollback` (vllm-cpu.patch): the states are restored and the accepted tokens computed again, a recurrence over 1-8
tokens per layer. The PLE layers' convolution history is rolled back the same way (ple.py). The QSA layers need
nothing: their caches are indexed by position, and the rejected positions are written again before any query sees
them (a group of 4 tokens is pooled when its last token is computed, and only later queries select it).
"""

import dataclasses
from typing import Any

import torch

# The most tokens of a verification step (1 + the drafted tokens)
MAX_VERIFY = 8
ENABLED = False
# Per Gated DeltaNet layer of the last verification step: (layer, metadata, slot, conv state, SSM state, mixed_qkv,
# b, a); the original function of vLLM
_saved: dict[str, tuple[Any, ...]] = {}
_original: Any = None


def is_verification(num_reqs: int, num_tokens: int, has_initial_state: bool) -> bool:
    """Whether a batch is a verification step whose states are kept for a rollback."""
    return ENABLED and num_reqs == 1 and 1 < num_tokens <= MAX_VERIFY and has_initial_state


def _gdn_nonspec(layer: Any, attn_metadata_i: Any, mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor,
                 core_attn_out: torch.Tensor) -> None:
    """The `_cpu_gdn_attention_nonspec` of vLLM, which keeps the states of a verification step first."""
    meta = attn_metadata_i
    if (meta.num_decodes == 0 and meta.has_initial_state is not None
            and is_verification(meta.num_prefills, meta.num_prefill_tokens, bool(meta.has_initial_state[0]))):
        slot = int(meta.non_spec_state_indices_tensor[0])
        conv, ssm = layer.kv_cache[0], layer.kv_cache[1]
        _saved[layer.prefix] = (layer, meta, slot, conv[slot].clone(), ssm[slot].clone(), mixed_qkv.clone(),
                                b.clone(), a.clone())
    _original(layer, meta, mixed_qkv, b, a, core_attn_out)


def enable() -> None:
    """Keep the states of verification steps (with a speculative configuration)."""
    global ENABLED, _original  # noqa: PLW0603
    if ENABLED:
        return
    from vllm.model_executor.layers.mamba.ops.cpu import gdn_attention  # noqa: PLC0415

    _original = gdn_attention._cpu_gdn_attention_nonspec  # noqa: SLF001
    # cpu_gdn_attention_core looks the function up when it is called
    gdn_attention._cpu_gdn_attention_nonspec = _gdn_nonspec  # noqa: SLF001
    ENABLED = True


def rollback_gdn(keep: int) -> None:
    """The Gated DeltaNet states after the first `keep` tokens of the last verification step (0: none rolled back)."""
    if keep > 0:
        for layer, meta, slot, conv0, ssm0, mixed_qkv, b, a in _saved.values():
            layer.kv_cache[0][slot] = conv0
            layer.kv_cache[1][slot] = ssm0
            loc = meta.non_spec_query_start_loc
            m = dataclasses.replace(meta, num_prefill_tokens=keep, num_actual_tokens=keep,
                                    non_spec_query_start_loc=torch.tensor([0, keep], dtype=loc.dtype))
            out = torch.empty(keep, layer.num_v_heads // layer.tp_size, layer.head_v_dim, dtype=mixed_qkv.dtype)
            _original(layer, m, mixed_qkv[:keep], b[:keep], a[:keep], out)
    _saved.clear()


def without_speculative_blocks(layer: Any) -> None:
    """Make a recurrent layer's state need no extra blocks for drafted tokens.

    vLLM would reserve `num_speculative_blocks` per request for its speculative path (0.24 GiB more of the KV cache
    for 4 drafts), which this module's rollback does not use.
    """
    get_spec = layer.get_kv_cache_spec

    def get_kv_cache_spec(vllm_config: Any) -> Any:
        spec = get_spec(vllm_config)
        return dataclasses.replace(spec, num_speculative_blocks=0) if spec is not None else None

    layer.get_kv_cache_spec = get_kv_cache_spec


def verified_tokens() -> int:
    """The number of tokens of the last verification step (0 if none was kept)."""
    for _, meta, *_ in _saved.values():
        return int(meta.num_prefill_tokens)
    return 0
