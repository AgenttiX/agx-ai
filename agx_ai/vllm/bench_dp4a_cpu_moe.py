"""Offline benchmark of the dp4a CPU MoE kernels (VLLM_DP4A_CPU_MOE) against the GPU path, in the agx vLLM image.

One MoE layer of synthetic int4 experts in pinned RAM (UVA, as with the offloading of vLLM), by default with the
shapes of Gemma 4 26B-A4B (128 experts, top 8, hidden 2816, expert intermediate 704; 0.43 GB, more than the CPU's
caches). For each batch size: the relative error of the batched CPU kernel (compute_batched of dp4a_w4a8_cpu.cpp, for
more than 4 tokens), of the GPU path and of the GPU/CPU split against the decode kernel (4 tokens at a time), and the
time per layer of each. The GPU path copies all experts over PCIe for batches of more than 16 tokens; the split
computes some experts on the CPU meanwhile, as many as the extension's balance chooses (the GPU's experts are shown),
or with --gpu-experts, each of the given numbers (vllm-t550/changelog.md#prefills-split-between-the-gpu-and-the-cpu).

    docker run --rm --gpus all --ipc host -e VLLM_WSL2_ENABLE_PIN_MEMORY=1 -e VLLM_DP4A_W4A8=1 -e VLLM_DP4A_CPU_MOE=1 \
        -e VLLM_DP4A_CPU_MOE_THREADS=8 -v ./agx_ai/vllm:/bench:ro \
        --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm:v0.34 /bench/bench_dp4a_cpu_moe.py 16 64 128 256

--sustain S also runs the batched kernel for S seconds per size, as a prefill does on a laptop CPU past its turbo
budget (the CPU's sustained power limit sets the speed then, e.g. on the T550 128 tokens 30 ms per layer cool, ~75 ms
sustained).
"""

import argparse
from collections.abc import Callable
import mmap
from pathlib import Path
import time
import weakref

import torch
import torch.nn.functional as F  # noqa: N812
from vllm.model_executor.kernels.linear.mixed_precision import dp4a_w4a8 as dp4a
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

GELU_TANH = 2  # the activation code of the op (Gemma 4)


class Layer:
    """Synthetic int4 experts in pinned host memory and their UVA views."""

    def __init__(self, experts: int, top_k: int, hidden: int, inter: int, huge_pages: bool = True) -> None:
        self.E: int = experts
        self.top_k: int = top_k
        self.K: int = hidden
        self.I: int = inter

        def pinned(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            # As vLLM's empty_pinned (v0.34.patch): an anonymous mapping, with transparent huge pages if asked,
            # registered with CUDA.
            nbytes = int(torch.Size(shape).numel()) * dtype.itemsize
            buf = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            if huge_pages:
                buf.madvise(mmap.MADV_HUGEPAGE)
            host = torch.frombuffer(buf, dtype=torch.uint8)
            cudart = torch.cuda.cudart()
            ptr = host.data_ptr()
            assert cudart.cudaHostRegister(ptr, nbytes, 0) == cudart.cudaError.success
            weakref.finalize(buf, cudart.cudaHostUnregister, ptr)
            return host.view(dtype).view(shape)

        def pinned_ints(shape: tuple[int, ...]) -> torch.Tensor:
            t = pinned(shape, torch.int32)
            t.copy_(torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int64).to(torch.int32))
            return t

        def pinned_scales(shape: tuple[int, ...]) -> torch.Tensor:
            t = pinned(shape, torch.float16)
            t.copy_((torch.randn(shape) * 0.004).half())
            return t

        # The host tensors stay referenced: the views do not keep them alive.
        self.host: list[torch.Tensor] = [
            pinned_ints((experts, 2 * inter, hidden // 8)),
            pinned_scales((experts, 2 * inter, hidden // 32)),
            pinned_ints((experts, hidden, inter // 8)),
            pinned_scales((experts, hidden, inter // 32)),
        ]
        view = torch.ops._C.get_cuda_view_from_cpu_tensor  # noqa: SLF001 (vLLM's op)
        self.w13: torch.Tensor = view(self.host[0])
        self.w13d: torch.Tensor = view(self.host[1])
        self.w2: torch.Tensor = view(self.host[2])
        self.w2d: torch.Tensor = view(self.host[3])
        assert dp4a.is_host_memory(self.w13)

    def inputs(self, m: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hidden states, expert ids and router weights of m tokens (random routing)."""
        x = (torch.randn(m, self.K, device="cuda") * 2).half()
        tw, ids = torch.topk(torch.randn(m, self.E, device="cuda").softmax(-1), self.top_k, dim=-1)
        return x, ids.to(torch.int32).contiguous(), (tw / tw.sum(-1, keepdim=True)).float().contiguous()

    def cpu(self, x: torch.Tensor, ids: torch.Tensor, tw: torch.Tensor) -> torch.Tensor:
        """The CPU op (the decode kernel up to 4 tokens, else the batched one)."""
        out = torch.empty_like(x)
        dp4a.dp4a_w4a8_moe_cpu(x, self.w13, self.w13d, self.w2, self.w2d, ids, tw, out, GELU_TANH)
        return out

    def cpu_decode(self, x: torch.Tensor, ids: torch.Tensor, tw: torch.Tensor) -> torch.Tensor:
        """The decode kernel, 4 tokens at a time."""
        return torch.cat([self.cpu(x[i:i + 4].contiguous(), ids[i:i + 4].contiguous(), tw[i:i + 4].contiguous())
                          for i in range(0, x.shape[0], 4)])

    def gpu(self, x: torch.Tensor, ids: torch.Tensor, tw: torch.Tensor, e_hi: int = -1) -> torch.Tensor:
        """The GPU path of Dp4aWNA16Experts for batches (the experts copied over PCIe beyond 16 tokens).

        With e_hi >= 0, only the experts below it, with the GEMM, in FP32.
        """
        m = x.shape[0]
        bs = dp4a.moe_block_size(m, self.top_k, self.E)
        if e_hi >= 0:
            bs = max(bs, 64)
        sorted_ids, expert_ids, num_post = moe_align_block_size(ids, bs, self.E, None)
        c1 = torch.empty(m * self.top_k, 2 * self.I, dtype=torch.float16, device="cuda")
        dp4a.dp4a_w4a8_moe(x, self.w13, self.w13d, c1, sorted_ids, expert_ids, num_post, None, self.top_k, bs, 0, e_hi)
        a = (F.gelu(c1[:, :self.I].float(), approximate="tanh") * c1[:, self.I:].float()).half()
        acc = torch.zeros(m, self.K, dtype=torch.float32, device="cuda")
        dp4a.dp4a_w4a8_moe(a, self.w2, self.w2d, acc, sorted_ids, expert_ids, num_post, tw.reshape(-1), 1, bs,
                           self.top_k, e_hi)
        return acc if e_hi >= 0 else acc.half()

    def split(self, x: torch.Tensor, ids: torch.Tensor, tw: torch.Tensor, n_gpu: int | None = None) -> torch.Tensor:
        """Experts [0, n_gpu) on the GPU and the rest on the CPU at the same time (default: the balance's choice)."""
        if n_gpu is None:
            n_gpu = dp4a.cpu_moe_split(x.shape[0], self.E, self.w13)
        if n_gpu <= 0:
            return self.cpu(x, ids, tw)
        if n_gpu >= self.E:
            return self.gpu(x, ids, tw)
        out = torch.empty_like(x)
        dp4a.dp4a_w4a8_moe_cpu_split_post(x, self.w13, self.w13d, self.w2, self.w2d, ids, tw, GELU_TANH, n_gpu)
        acc = self.gpu(x, ids, tw, n_gpu)
        dp4a.dp4a_w4a8_moe_cpu_split_wait(out)
        return out.add_(acc)


def timed(f: Callable[..., torch.Tensor], *args: object, repeat: int = 5) -> float:
    """The fastest of repeat calls after a warm-up, in ms."""
    f(*args)
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        f(*args)
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best * 1e3


def main() -> None:
    """Run the benchmark and print a Markdown table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tokens", type=int, nargs="*", default=[8, 16, 32, 64, 128, 256], help="batch sizes")
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=2816)
    parser.add_argument("--inter", type=int, default=704, help="intermediate size of an expert")
    parser.add_argument("--sustain", type=float, default=0, help="seconds of batched calls per size")
    parser.add_argument("--no-huge-pages", action="store_true", help="the experts on 4 KiB pages")
    parser.add_argument("--gpu-experts", type=int, nargs="*", default=[], help="also time these fixed splits")
    args = parser.parse_args()
    torch.manual_seed(0)
    layer = Layer(args.experts, args.top_k, args.hidden, args.inter, huge_pages=not args.no_huge_pages)
    meminfo = Path("/proc/meminfo").read_text().splitlines()
    print(next(line for line in meminfo if line.startswith("AnonHugePages")))  # the experts' huge pages
    limit = dp4a.cpu_moe_max_tokens()
    threads = dp4a._load_ext().cpu_moe_threads()  # noqa: SLF001
    print(f"CPU threads: {threads}, VLLM_DP4A_CPU_MOE_MAX_TOKENS: {limit}")
    fixed = "".join(f" Split {n} |" for n in args.gpu_experts)
    print("| Tokens | Batched vs. decode kernel | GPU vs. decode kernel | Split vs. decode kernel | CPU batched "
          "| CPU decode kernel | GPU | Split (GPU's experts) |" + fixed + (" CPU sustained |" if args.sustain else ""))
    print("|---|---|---|---|---|---|---|---|" + "---|" * len(args.gpu_experts) + ("---|" if args.sustain else ""))
    for m in args.tokens:
        if m > limit:
            print(f"| {m} | (more than VLLM_DP4A_CPU_MOE_MAX_TOKENS) |")
            continue
        x, ids, tw = layer.inputs(m)
        ref = layer.cpu_decode(x, ids, tw).float()

        def rel(out: torch.Tensor, ref: torch.Tensor = ref) -> str:
            return f"{((out.float() - ref).norm() / ref.norm()).item():.1e}"

        row = [str(m), rel(layer.cpu(x, ids, tw)), rel(layer.gpu(x, ids, tw)),
               rel(layer.split(x, ids, tw, layer.E // 2)), f"{timed(layer.cpu, x, ids, tw):.1f} ms",
               f"{timed(layer.cpu_decode, x, ids, tw, repeat=1):.1f} ms" if m <= 64 else "",
               f"{timed(layer.gpu, x, ids, tw):.1f} ms"]
        t_split = timed(layer.split, x, ids, tw, repeat=10)  # the balance learns meanwhile
        row.append(f"{t_split:.1f} ms ({dp4a.cpu_moe_split(m, layer.E, layer.w13)})")
        row += [f"{timed(layer.split, x, ids, tw, n):.1f} ms" for n in args.gpu_experts]
        if args.sustain:
            ts = []
            end = time.perf_counter() + args.sustain
            while time.perf_counter() < end:
                t = time.perf_counter()
                layer.cpu(x, ids, tw)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
            row.append(f"{sum(ts[-len(ts) // 2:]) / (len(ts) - len(ts) // 2) * 1e3:.1f} ms")
        print("| " + " | ".join(row) + " |", flush=True)


if __name__ == "__main__":
    main()
