"""Small all-reduces and all-gathers between two GPUs without NVLink (``NEMOCHONK_PUSH=1``, off by default).

A decode step has ~110 all-reduces of a few KB (after each mixer, MLP and MoE block, also the drafter's), and an
all-gather of the logits for the target and for each draft. vLLM's custom all-reduce synchronizes both GPUs before and
after reading the other one's input over PCIe, and NCCL gathers the logits. The kernels of ``experts/push.cu`` write
each GPU's input into the other one's memory instead, and wait only for what arrives in their own. The results are the
same, bit by bit. As no CUDA graph shares PyTorch's memory between the processes then, ``PYTORCH_CUDA_ALLOC_CONF`` can
have ``expandable_segments:True``.

install() replaces these two functions of the tensor parallel group's communicator for the sizes of decode steps. Other
tensors (prompt chunks) still take vLLM's paths. Both GPUs' processes choose by the shape, so they always agree.
"""

import ctypes
import os
from typing import Any

import torch
from vllm.models.mistral.mistral_large5.nvidia.agx_ampere import (  # pyrefly: ignore[missing-import]
    check,
    library,
    pointer,
    stream,
)

#: Bytes of each of the two slots of an inbox: the FP32 logits of 4 tokens in half of the vocabulary
SLOT: int = 4 * 131072 * 4
#: The most tokens of a decode step
STEP_TOKENS: int = 16
#: Bytes per vector of the kernels
VECTOR: int = 16


def enabled() -> bool:
    """Whether to replace vLLM's all-reduces and all-gathers of decode steps."""
    return os.environ.get("NEMOCHONK_PUSH", "0") == "1"


def reducible(shape: tuple[int, ...], dtype: torch.dtype) -> bool:
    """Whether the kernel takes an all-reduce of this shape."""
    return (dtype == torch.bfloat16 and len(shape) == 2 and 0 < shape[0] <= STEP_TOKENS
            and shape[1] * 2 % VECTOR == 0 and shape[0] * shape[1] * 2 <= SLOT)


def gatherable(shape: tuple[int, ...], dtype: torch.dtype, dim: int) -> bool:
    """Whether the kernel takes an all-gather of this shape."""
    return (dtype == torch.float32 and len(shape) == 2 and dim in {-1, 1} and 0 < shape[0] <= STEP_TOKENS
            and shape[1] * 4 % VECTOR == 0 and shape[0] * shape[1] * 4 <= SLOT)


class Push:
    """The inboxes of both GPUs, and the all-reduce and all-gather through them."""

    def __init__(self, communicator: Any) -> None:
        """Collective: both processes create it together, before the CUDA graphs."""
        shared = communicator.ca_comm.create_shared_buffer(2 * SLOT, group=communicator.cpu_group)
        self.rank: int = communicator.rank
        self.mine: ctypes.c_void_p = pointer(shared[self.rank])
        self.theirs: ctypes.c_void_p = pointer(shared[1 - self.rank])
        self.lib: ctypes.CDLL = library()
        self.lib.nemo_push_state_bytes.restype = ctypes.c_size_t
        check(self.lib.nemo_push_clear(self.mine, ctypes.c_size_t(2 * SLOT)))
        self.state: torch.Tensor = torch.zeros(self.lib.nemo_push_state_bytes(), dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        torch.distributed.barrier(communicator.cpu_group)  # nobody sends before both inboxes are empty
        self.slot: ctypes.c_size_t = ctypes.c_size_t(SLOT // VECTOR)
        self.reduce_others: Any = communicator.all_reduce
        self.gather_others: Any = communicator.all_gather

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        """The sum of both GPUs' x."""
        if not reducible(tuple(x.shape), x.dtype):
            return self.reduce_others(x)
        x = x.contiguous()
        out = torch.empty_like(x)
        check(self.lib.nemo_push_reduce(pointer(x), pointer(out), x.numel() * 2 // VECTOR, self.theirs, self.mine,
                                        self.slot, pointer(self.state), stream()))
        return out

    def all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Both GPUs' x next to each other."""
        if not gatherable(tuple(x.shape), x.dtype, dim):
            return self.gather_others(x, dim)
        x = x.contiguous()
        out = torch.empty((x.shape[0], 2 * x.shape[1]), dtype=x.dtype, device=x.device)
        check(self.lib.nemo_push_gather(pointer(x), pointer(out), x.shape[0], x.shape[1] * 4 // VECTOR, self.rank,
                                        self.theirs, self.mine, self.slot, pointer(self.state), stream()))
        return out


def install(communicator: Any) -> Push | None:
    """Use the kernels for the small all-reduces and all-gathers of two GPUs. None if they do not apply."""
    custom = getattr(communicator, "ca_comm", None)
    if not enabled() or custom is None or custom.disabled or communicator.world_size != 2:
        return None
    push = Push(communicator)
    communicator.all_reduce = push.all_reduce
    communicator.all_gather = push.all_gather
    return push
