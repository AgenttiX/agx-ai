"""The CPU runner's model state for Qwen4: the n-gram context of the PLE layer (nvidia/model_state.py on the CPU)."""

from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.v1.worker.cpu.encoder_cache import EncoderCache
from vllm.v1.worker.cpu.input_batch import InputBatch
from vllm.v1.worker.cpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.cpu.states import CPURequestState


class Qwen4ExpCPUModelState(MambaHybridModelState):
    """Adds the query start offsets and the 2 tokens before each request's chunk (EOS before the first token)."""

    def __init__(self, vllm_config: VllmConfig, model: nn.Module, encoder_cache: EncoderCache | None,
                 device: torch.device) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        config = vllm_config.model_config.hf_text_config
        self.ngram_context_len: int = int(config.ngram_size) - 1
        eos = config.eos_token_id
        self.eos: int = int(eos[0] if isinstance(eos, list) else eos)
        self.offsets: torch.Tensor = torch.arange(-self.ngram_context_len, 0, dtype=torch.int64)

    def prepare_inputs(self, input_batch: InputBatch, req_states: CPURequestState) -> dict[str, Any]:
        inputs = super().prepare_inputs(input_batch, req_states)
        num_reqs = input_batch.num_reqs
        requests = input_batch.idx_mapping[:num_reqs].long()
        end = req_states.num_computed_tokens[requests].long()
        index = end.unsqueeze(1) + self.offsets
        tokens = req_states.all_token_ids[requests.unsqueeze(1), index.clamp_min(0)]
        context = torch.where(index >= 0, tokens, self.eos).to(torch.int32)
        return {**inputs, "query_start_loc": input_batch.query_start_loc[: num_reqs + 1], "ngram_context": context}
