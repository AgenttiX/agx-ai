"""Keep the pixels and the embeddings of images and videos in RAM, instead of in the VRAM.

vLLM copies all pixels of an image or a video to the GPU before its vision tower runs (19 MB per two frames of a
video), and keeps the embeddings (13 KB per token) of the latest ones there, up to the size of the longest video. Muse
Glimmer's tower encodes the frames in chunks and copies the pixels of each itself, and a prompt chunk needs only its own
embeddings.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from vllm.v1.worker.gpu.mm import encoder_runner  # pyrefly: ignore[missing-import]


def _execute_mm_encoder(self: Any, mm_kwargs: list[tuple[str, Any]]) -> list[torch.Tensor]:
    """``EncoderRunner.execute_mm_encoder`` with the inputs and the outputs in RAM."""
    order = sorted(range(len(mm_kwargs)), key=lambda i: mm_kwargs[i][0])
    outputs: list[torch.Tensor] = []
    for _, num_items, batch in encoder_runner.group_and_batch_mm_kwargs(
        [mm_kwargs[i] for i in order], device="cpu", pin_memory=False
    ):
        embeddings = self.model.embed_multimodal(**batch)
        encoder_runner.sanity_check_mm_encoder_outputs(embeddings, expected_num_items=num_items)
        for embedding in embeddings:
            host = torch.empty(embedding.shape, dtype=embedding.dtype, pin_memory=True)
            host.copy_(embedding)
            outputs.append(host)
    return [outputs[i] for i in np.argsort(order)]


def register() -> None:
    """Replace the functions of vLLM."""
    runner = encoder_runner.EncoderRunner
    get_inputs_embeds = runner.get_inputs_embeds

    def with_embeddings_from_ram(
        self: Any, input_ids: torch.Tensor, mm_embeds: list[torch.Tensor], is_mm_embed: torch.Tensor
    ) -> torch.Tensor:
        on_gpu = [e.to(self.device, non_blocking=True) for e in mm_embeds]
        return get_inputs_embeds(self, input_ids, on_gpu, is_mm_embed)

    runner.execute_mm_encoder = torch.inference_mode()(_execute_mm_encoder)
    runner.get_inputs_embeds = with_embeddings_from_ram
