"""All-reduces and all-gathers between two GPUs without NVLink (``NEMOCHONK_PUSH=1``, off by default).

A decode step has ~110 all-reduces of a few KB (after each mixer, MLP and MoE block, also the drafter's), and an
all-gather of the logits for the target and for each draft. vLLM's custom all-reduce synchronizes both GPUs before and
after reading the other one's input over PCIe, and NCCL gathers the logits. The kernels of ``experts/push.cu`` write
each GPU's input into the other one's memory instead, and wait only for what arrives in their own. The results are the
same, bit by bit. As no CUDA graph shares PyTorch's memory between the processes then, ``PYTORCH_CUDA_ALLOC_CONF`` can
have ``expandable_segments:True``.

Prompt chunks have all-reduces of up to 50 MB. There, the copy engines write the inputs into the other GPU's memory, on
a stream of their own (``NEMOCHONK_PUSH_LARGE=0``: vLLM's paths, NCCL). With Deferred, the model computes something else
until it needs the sum::

    with Deferred() as later:
        y = layer(x)  # ends with an all-reduce
    ...  # y must not be used yet
    later.join()

The projections that end with such an all-reduce are computed in parts of ``NEMOCHONK_PUSH_ROWS`` tokens (reduce_parts,
used by agx_int8.py), so that the first ones are sent while the others are computed.

install() replaces these two functions of the tensor parallel group's communicator for the sizes above. Other tensors
still take vLLM's paths. Both GPUs' processes choose by the shape, so they always agree.
"""

from collections.abc import Callable
import ctypes
import os
from typing import Any, Self

import torch
from vllm.models.mistral.mistral_large5.nvidia.agx_ampere import (  # pyrefly: ignore[missing-import]
    check,
    library,
    pointer,
    stream,
)

#: Bytes of each of the two slots of an inbox: the FP32 logits of 4 tokens in half of the vocabulary
SLOT: int = 4 * 131072 * 4
#: The same of the inbox for the experts' sums of 16 tokens
SIDE_SLOT: int = 16 * 768 * 2
#: The most tokens of an all-gather of logits
STEP_TOKENS: int = 16
#: Bytes of the pieces of larger all-reduces: 1-8 MB were equally fast
PIECE: int = 2 << 20
#: Bytes per vector of the kernels
VECTOR: int = 16


#: What install() has made in this process
INSTALLED: Push | None = None


def enabled() -> bool:
    """Whether to replace vLLM's all-reduces and all-gathers of decode steps."""
    return os.environ.get("NEMOCHONK_PUSH", "0") == "1"


def reducible(shape: tuple[int, ...], dtype: torch.dtype) -> bool:
    """Whether the kernels take an all-reduce of this shape."""
    return dtype == torch.bfloat16 and len(shape) == 2 and shape[0] > 0 and shape[1] > 0 and shape[1] * 2 % VECTOR == 0


def is_large(shape: tuple[int, ...]) -> bool:
    """Whether an all-reduce of this shape goes through the copy engines."""
    return shape[0] * shape[1] * 2 > SLOT


def gatherable(shape: tuple[int, ...], dtype: torch.dtype, dim: int) -> bool:
    """Whether the kernel takes an all-gather of this shape."""
    return (dtype == torch.float32 and len(shape) == 2 and dim in {-1, 1} and 0 < shape[0] <= STEP_TOKENS
            and shape[1] * 4 % VECTOR == 0 and shape[0] * shape[1] * 4 <= SLOT)


def row_ranges(rows: int, part: int) -> list[slice]:
    """Ranges of about part rows (the last one up to 1.5 times as many)."""
    count = max(round(rows / part), 1)
    return [slice(rows * i // count, rows * (i + 1) // count) for i in range(count)]


class Deferred:
    """The large all-reduces started in this context: their results must not be used before join()."""

    active: Deferred | None = None

    def __init__(self) -> None:
        self.started: list[tuple[Push, int, torch.Tensor, torch.Tensor]] = []

    def __enter__(self) -> Self:
        Deferred.active = self
        return self

    def __exit__(self, *_: object) -> None:
        Deferred.active = None

    def join(self) -> None:
        """Let the current stream wait for the sums."""
        for push, call, _, _ in self.started:
            push.wait(call)
        self.started.clear()  # the inputs could be freed only now


class Channel:
    """An inbox of each GPU for small all-reduces. The calls of one channel have to be ordered, on both GPUs alike."""

    def __init__(self, communicator: Any, slot: int) -> None:
        """Collective: both processes create it together, before the CUDA graphs. slot: the most bytes of a call."""
        shared = communicator.ca_comm.create_shared_buffer(2 * slot, group=communicator.cpu_group)
        rank = communicator.rank
        self.bytes: int = slot
        self.mine: ctypes.c_void_p = pointer(shared[rank])
        self.theirs: ctypes.c_void_p = pointer(shared[1 - rank])
        self.lib: ctypes.CDLL = library()
        self.lib.nemo_push_state_bytes.restype = ctypes.c_size_t
        check(self.lib.nemo_push_clear(self.mine, ctypes.c_size_t(2 * slot)))
        self.state: torch.Tensor = torch.zeros(self.lib.nemo_push_state_bytes(), dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        torch.distributed.barrier(communicator.cpu_group)  # nobody sends before both inboxes are empty
        self.slot: ctypes.c_size_t = ctypes.c_size_t(slot // VECTOR)

    def takes(self, shape: tuple[int, ...], dtype: torch.dtype) -> bool:
        """Whether all_reduce takes a tensor of this shape."""
        return reducible(shape, dtype) and shape[0] * shape[1] * 2 <= self.bytes

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        """The sum of both GPUs' x (contiguous)."""
        out = torch.empty_like(x)
        check(self.lib.nemo_push_reduce(pointer(x), pointer(out), x.numel() * 2 // VECTOR, self.theirs, self.mine,
                                        self.slot, pointer(self.state), stream()))
        return out


class Push:
    """The inboxes of both GPUs, and the all-reduce and all-gather through them."""

    def __init__(self, communicator: Any) -> None:
        """Collective: both processes create it together, before the CUDA graphs."""
        self.rank: int = communicator.rank
        self.lib: ctypes.CDLL = library()
        self.main: Channel = Channel(communicator, SLOT)
        #: For the experts' sums on a stream next to the model's (agx_offload.py)
        self.side: Channel = Channel(communicator, SIDE_SLOT)
        self.rows: int = int(os.environ.get("NEMOCHONK_PUSH_ROWS", "1024"))
        self.large: ctypes.c_void_p | None = None
        if os.environ.get("NEMOCHONK_PUSH_LARGE", "1") == "1":
            self.lib.nemo_large_bytes.restype = ctypes.c_size_t
            self.lib.nemo_large_new.restype = ctypes.c_void_p
            piece = ctypes.c_size_t(PIECE)
            shared = communicator.ca_comm.create_shared_buffer(self.lib.nemo_large_bytes(piece),
                                                               group=communicator.cpu_group)
            check(self.lib.nemo_large_clear(pointer(shared[self.rank]), piece))
            torch.cuda.synchronize()
            torch.distributed.barrier(communicator.cpu_group)
            state = self.lib.nemo_large_new(pointer(shared[1 - self.rank]), pointer(shared[self.rank]), piece)
            if not state:
                raise RuntimeError("The streams for large all-reduces could not be created")
            self.large = ctypes.c_void_p(state)
        self.reduce_others: Any = communicator.all_reduce
        self.gather_others: Any = communicator.all_gather

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        """The sum of both GPUs' x."""
        shape = tuple(x.shape)
        if not reducible(shape, x.dtype) or (is_large(shape) and self.large is None):
            return self.reduce_others(x)
        x = x.contiguous()
        if is_large(shape):
            out = torch.empty_like(x)
            self._finish(self._start(x, out), x, out)
            return out
        return self.main.all_reduce(x)

    def _start(self, x: torch.Tensor, out: torch.Tensor) -> int:
        """Start a large all-reduce after the current stream's work. Returns its number for wait()."""
        call = ctypes.c_int()
        check(self.lib.nemo_large_start(self.large, pointer(x), pointer(out), ctypes.c_size_t(x.numel() * 2), stream(),
                                        ctypes.byref(call)))
        return call.value

    def _finish(self, call: int, x: torch.Tensor, out: torch.Tensor) -> None:
        """Wait for a large all-reduce now, or in Deferred.join()."""
        if Deferred.active is None:
            self.wait(call)
        else:
            Deferred.active.started.append((self, call, x, out))

    def takes_parts(self, shape: tuple[int, int], dtype: torch.dtype) -> bool:
        """Whether reduce_parts takes an all-reduce of this shape: a large one of at least two parts."""
        return (self.large is not None and self.rows > 0 and reducible(shape, dtype) and is_large(shape)
                and len(row_ranges(shape[0], self.rows)) > 1)

    def reduce_parts(self, compute: Callable[[slice, torch.Tensor], Any], shape: tuple[int, int],
                     like: torch.Tensor) -> torch.Tensor:
        """The sum of both GPUs' outputs of compute(rows, output), sent part by part while the next one is computed."""
        mine, out = (torch.empty(shape, dtype=like.dtype, device=like.device) for _ in range(2))
        call = 0
        for rows in row_ranges(shape[0], self.rows):
            compute(rows, mine[rows])
            call = self._start(mine[rows], out[rows])
        self._finish(call, mine, out)
        return out

    def wait(self, call: int) -> None:
        """Let the current stream wait for a large all-reduce."""
        check(self.lib.nemo_large_wait(self.large, call, stream()))

    def all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Both GPUs' x next to each other."""
        if not gatherable(tuple(x.shape), x.dtype, dim):
            return self.gather_others(x, dim)
        x = x.contiguous()
        out = torch.empty((x.shape[0], 2 * x.shape[1]), dtype=x.dtype, device=x.device)
        to = self.main
        check(self.lib.nemo_push_gather(pointer(x), pointer(out), x.shape[0], x.shape[1] * 4 // VECTOR, self.rank,
                                        to.theirs, to.mine, to.slot, pointer(to.state), stream()))
        return out


def install(communicator: Any) -> Push | None:
    """Use the kernels for the all-reduces of BF16 and the all-gathers of logits of two GPUs, or None."""
    custom = getattr(communicator, "ca_comm", None)
    if not enabled() or custom is None or custom.disabled or communicator.world_size != 2:
        return None
    global INSTALLED  # noqa: PLW0603
    INSTALLED = push = Push(communicator)
    communicator.all_reduce = push.all_reduce
    communicator.all_gather = push.all_gather
    return push
