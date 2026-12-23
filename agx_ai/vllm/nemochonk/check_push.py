"""Check and time the all-reduces and all-gathers of agx_push.py against vLLM's, on two GPUs.

In the image, with no server running (``--gpus all --ipc=private --shm-size 2g``)::

    python3 -m vllm.models.mistral.mistral_large5.nvidia.check_push

The results have to be the same, bit by bit, for changing shapes (also with the NaN that marks an empty word), also of
large all-reduces next to other work on the GPUs, and if their input's memory is used again right after them. The times
are those of 100 calls in a CUDA graph, or for the large ones those of 10 calls.
"""

from collections.abc import Callable
import os
import time
from types import SimpleNamespace

import torch
from torch import multiprocessing
import torch.distributed as dist
from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.models.mistral.mistral_large5.nvidia import agx_push  # pyrefly: ignore[missing-import]

CALLS: int = 100


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two tensors have the same values and NaNs at the same places."""
    return torch.equal(a.isnan(), b.isnan()) and torch.equal(a.nan_to_num(), b.nan_to_num())


def run(rank: int) -> None:
    """The process of a GPU."""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29533")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("gloo", rank=rank, world_size=2)
    group = dist.new_group([0, 1], backend="gloo")
    custom, nccl = CustomAllreduce(group, device), PyNcclCommunicator(group, device)
    push = agx_push.Push(SimpleNamespace(ca_comm=custom, cpu_group=group, rank=rank, all_reduce=None, all_gather=None))

    def gather(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((2 * x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)
        nccl.all_gather(out, x)
        return out.view(2, *x.shape).movedim(0, 1).reshape(x.shape[0], -1)

    torch.manual_seed(rank)
    shapes = torch.Generator().manual_seed(0)  # the same on both GPUs
    wrong = 0
    for i in range(3000):
        x = (torch.randn(1 + i % 16, (768, 3072, 4096)[i % 3], device=device) * 10 ** (i % 7 - 3)).bfloat16()
        if i % 50 == 7:
            x.view(torch.int16)[0, :9] = -1
        wrong += not same(push.all_reduce(x), custom.all_reduce(x))
        if i % 10 == 0:
            x = torch.randn(1 + i // 10 % 4, (16384, 131072)[i // 10 % 2], device=device)
            wrong += not same(push.all_gather(x), gather(x))

    def reference(x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        nccl.all_reduce(out, out)
        return out

    busy = torch.randn(2048, 2048, device=device)
    for i in range(400):
        tokens = int(torch.randint(17, 8193, (1,), generator=shapes))
        x, y = (torch.randn(tokens, width, device=device).bfloat16() for width in (3072, 768))
        expected = reference(x), reference(y)
        if i % 4 == rank:  # the GPUs start at different times
            for _ in range(i % 20):
                busy = busy @ busy / 50
        with agx_push.Deferred() as later:
            first, second = push.all_reduce(x), push.all_reduce(y)
        del x
        z = torch.full((tokens, 3072), 7.0, device=device, dtype=torch.bfloat16)  # must not get the memory of x
        third = push.all_reduce(y)
        later.join()
        wrong += not (same(first, expected[0]) and same(second, expected[1]) and same(third, expected[1]))
        del z

    overwritten = 0
    for i in range(4000):  # the memory of the input is used again as soon as the sum is there, on GPUs that start apart
        x = torch.randn(4096, 3072, device=device).bfloat16()
        expected = reference(x)
        if i % 2 == rank:
            for _ in range(4 + i % 8):
                busy = busy @ busy / 50
        if i % 4 < 2:
            result = push.all_reduce(x)
        else:
            source = x.clone()
            result = push.reduce_parts(lambda rows, out, source=source: out.copy_(source[rows]), (4096, 3072), x)
            x = torch.empty_like(x)  # the memory of reduce_parts' own input
        x.fill_(1000)
        overwritten += not same(result, expected)
    counts = torch.tensor([overwritten])
    dist.all_reduce(counts, group=group)  # the other GPU gets the wrong values
    wrong += int(counts)

    def large(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> float:
        times = []
        for _ in range(12):
            torch.cuda.synchronize()
            dist.barrier(group)
            start = time.perf_counter()
            for _ in range(10):
                f(x)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) / 10 * 1e6)
        return sorted(times)[len(times) // 2]

    def microseconds(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> float:
        graph, outputs, times = torch.cuda.CUDAGraph(), [], []
        with custom.capture(), torch.cuda.graph(graph, stream=torch.cuda.Stream()):
            outputs += [f(x) for _ in range(CALLS)]
        for _ in range(12):
            torch.cuda.synchronize()
            dist.barrier(group)
            start = time.perf_counter()
            for _ in range(5):
                graph.replay()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) / 5 / CALLS * 1e6)
        return sorted(times)[len(times) // 2]

    lines = [f"{wrong} wrong results"]
    for tokens, width in ((1, 768), (3, 768), (1, 3072), (3, 3072), (4, 3072), (12, 3072)):
        x = torch.randn(tokens, width, device=device).bfloat16()
        old, new = microseconds(lambda y: custom.all_reduce(y, registered=True), x), microseconds(push.all_reduce, x)
        lines.append(f"all-reduce {tokens} x {width} BF16: {old:.2f} -> {new:.2f} us")
    for tokens, width in ((1, 16384), (3, 131072), (4, 131072)):
        x = torch.randn(tokens, width, device=device)
        old, new = microseconds(gather, x), microseconds(push.all_gather, x)
        lines.append(f"all-gather {tokens} x {width} FP32: {old:.2f} -> {new:.2f} us")
    for tokens, width in ((64, 3072), (300, 3072), (1024, 3072), (8192, 768), (8192, 3072)):
        x = torch.randn(tokens, width, device=device).bfloat16()
        old, new = large(reference, x), large(push.all_reduce, x)
        lines.append(f"all-reduce {tokens} x {width} BF16: {old:.0f} -> {new:.0f} us")
    if rank == 0:
        print("\n".join(lines), flush=True)
    dist.barrier(group)
    os._exit(0)


if __name__ == "__main__":
    multiprocessing.spawn(run, nprocs=2)
