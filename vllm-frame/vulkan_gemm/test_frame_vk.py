"""Test and time torch.ops.frame_vk.linear (the Vulkan GEMMs) against KleidiAI on the CPU.

In the image (the GPU column includes the CPU share of FRAME_VK_CPU_SHARE, default 20 %):

podman run --rm --device /dev/dri --group-add keep-groups -v ./vllm-frame/vulkan_gemm:/t:ro --entrypoint taskset \
    vllm-frame -c 3-7 python3 /t/test_frame_vk.py
"""

from collections.abc import Callable
import os
from pathlib import Path
import time

import torch

import vllm

os.environ["FRAME_VK_MIN_TOKENS"] = "1"  # everything on the GPU; read by the library at its first use
torch.ops.load_library(str(Path(vllm.__file__).parent / "_C_frame_vk.abi3.so"))
torch.set_num_threads(5)
torch.manual_seed(0)
G = 32
# E4B's linear layers: qkv, o, gate_up, down, the per-layer input gate and projection
SHAPES = [(3072, 2560), (2560, 2048), (20480, 2560), (2560, 10240), (256, 2560), (2560, 256)]
# KleidiAI's ops through the dispatcher (PyTorch names them with a leading underscore)
PACK = torch.ops.aten._dyn_quant_pack_4bit_weight  # noqa: SLF001
MATMUL = torch.ops.aten._dyn_quant_matmul_4bit  # noqa: SLF001


def timed(fn: Callable[[], object], reps: int = 5) -> float:
    """Mean time of fn in seconds, after one warm-up call."""
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps


def submitted(x: torch.Tensor, w: torch.Tensor, k: int, n: int, bf16: bool) -> torch.Tensor:
    """The product x * w^T through linear_submit and linear_result (all rows on the GPU), as in the prefill."""
    return torch.ops.frame_vk.linear_result(torch.ops.frame_vk.linear_submit(x, w, G, k, n, 0, bf16))


def main() -> None:
    """Compare the GPU and the CPU for E4B's shapes and a few token counts."""
    for n, k in SHAPES:
        q = torch.randint(0, 16, (n, k // 2), dtype=torch.uint8)
        s = (torch.rand(n, k // G) * 0.02 + 0.002).to(torch.bfloat16)
        w_cpu = PACK(q, s, None, G, k, n)
        w = torch.ops.frame_vk.adopt(w_cpu)
        assert w.data_ptr() != w_cpu.data_ptr(), "not adopted"
        assert torch.equal(w, w_cpu)
        w_ref = (
            ((q[:, :, None] >> torch.tensor([0, 4], dtype=torch.uint8)) & 15)
            .reshape(n, k)
            .float()
            .sub(8)
            .mul(s.float().repeat_interleave(G, 1))
        )
        for m in (1, 16, 32, 64, 128, 1024):
            x = torch.randn(m, k)
            ref = x @ w_ref.T
            y_cpu = MATMUL(x, w, G, k, n)
            y = torch.ops.frame_vk.linear(x, w, G, k, n)
            err = ((y - ref).norm() / ref.norm()).item()
            err_cpu = ((y_cpu - ref).norm() / ref.norm()).item()
            t_gpu = timed(lambda x=x, w=w, k=k, n=n: torch.ops.frame_vk.linear(x, w, G, k, n))
            t_cpu = timed(lambda x=x, w=w, k=k, n=n: MATMUL(x, w, G, k, n))
            print(
                f"N={n:5} K={k:5} M={m:4}: GPU {t_gpu * 1e3:7.2f} ms (error {err:.4f}), "
                f"CPU {t_cpu * 1e3:7.2f} ms (error {err_cpu:.4f})"
            )
        # The bf16 outputs of the pipelined prefill: the float32 ones rounded to nearest even
        x = torch.randn(512, k)
        y32 = submitted(x, w, k, n, bf16=False)
        y16 = submitted(x, w, k, n, bf16=True)
        assert y16.dtype == torch.bfloat16
        assert torch.equal(y16, y32.bfloat16()), "bf16 output differs"
        t32 = timed(lambda x=x, w=w, k=k, n=n: submitted(x, w, k, n, bf16=False))
        t16 = timed(lambda x=x, w=w, k=k, n=n: submitted(x, w, k, n, bf16=True))
        print(f"N={n:5} K={k:5} M= 512: float32 output {t32 * 1e3:7.2f} ms, bf16 output {t16 * 1e3:7.2f} ms (equal)")


if __name__ == "__main__":
    main()
