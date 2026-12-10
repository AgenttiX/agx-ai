# SPDX-License-Identifier: Apache-2.0
"""Gemma 4's vision and audio towers on the CPU (agx-ai, see ../vllm/README.md).

On a small GPU, every MiB of VRAM is needed for the language model and its KV cache: E2B's towers take 0.9 GiB in 16
bits, plus their activations. With GEMMA4_VISION_DEVICE=cpu, gemma4_mm.py (v0.34.patch) builds transformers' vision
and audio models (the same modules that vLLM uses on the GPU) in FP32 on the CPU, where they encode images, video
frames and audio; only their outputs are copied to the GPU, where vLLM's embedders project them into the language
model's embedding space. The parameters keep their names, so that vLLM's weight loader fills them, but they are on the
CPU, outside vLLM's memory accounting, CUDA graphs and torch.compile. The model sets mm_encoder_inputs_on_cpu, so that
the model runner leaves the pixel values and audio features on the CPU. Threads: GEMMA4_VISION_THREADS (default:
PyTorch's). A variant of ../../../vllm-radeon-vii/cpu_vision_gemma4.py, which goes through gemma4_mm.py's own encode
code instead of a copy of it.
"""

from collections.abc import Callable, Iterator
import contextlib
import os
from typing import Any

# The module runs in the vLLM image, which has these packages; the development environment does not have them.
import torch  # pyrefly: ignore[missing-import]
from torch import nn  # pyrefly: ignore[missing-import]
from transformers import AutoModel  # pyrefly: ignore[missing-import]

DEVICE_ENV = "GEMMA4_VISION_DEVICE"
THREADS_ENV = "GEMMA4_VISION_THREADS"


def cpu_towers_enabled() -> bool:
    """Whether the vision and audio towers should run on the CPU (GEMMA4_VISION_DEVICE=cpu)."""
    return os.environ.get(DEVICE_ENV, "gpu").strip().lower() == "cpu"


def build_cpu_tower(config: Any, post_init: bool = False) -> nn.Module:
    """A transformers tower in FP32 on the CPU (vLLM builds the model under a GPU device and a 16-bit dtype).

    The vision tower with PyTorch's SDPA, the audio tower (post_init=True) with transformers' default, as it does not
    support SDPA.
    """
    kwargs = {} if post_init else {"attn_implementation": "sdpa"}
    with torch.device("cpu"):
        tower = AutoModel.from_config(config=config, dtype=torch.float32, **kwargs)
        if post_init:
            # As in gemma4_mm.py: from_config does not call post_init(), which creates the buffers that are not in
            # the checkpoint (e.g. the audio tower's inv_timescales).
            tower.post_init()
    return tower.to(device="cpu", dtype=torch.float32).eval()


def build_cpu_input_norm(build: Callable[[Any], nn.Module], model_config: Any) -> nn.Module:
    """Build vLLM's pixel normalization with its buffers on the CPU."""
    with torch.device("cpu"):
        return build(model_config)


def normalize(norm: nn.Module, pixel_values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Apply the pixel normalization on the CPU: its forward() dispatches to a Triton kernel on CUDA platforms."""
    forward_native = getattr(norm, "forward_native", None)
    if forward_native is not None:
        return forward_native(pixel_values, dtype)
    return norm(pixel_values, dtype)


@contextlib.contextmanager
def cpu_threads(enabled: bool = True) -> Iterator[None]:
    """Run the towers with GEMMA4_VISION_THREADS threads (unset or 0: PyTorch's default) and without autograd.

    Does nothing if not enabled (the towers on the GPU).
    """
    if not enabled:
        yield
        return
    threads = int(os.environ.get(THREADS_ENV, "0"))
    previous = torch.get_num_threads()
    if threads:
        torch.set_num_threads(threads)
    try:
        with torch.inference_mode():
            yield
    finally:
        torch.set_num_threads(previous)
