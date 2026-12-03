"""Test and time the lm_head's GEMV on the GPU and the CPU together (gemv_q4.comp) against KleidiAI on the CPU.

In the image, with FRAME_VK_GEMV_CPU_SHARE (default 50) the percentage of the rows on the CPU:

podman run --rm --device /dev/dri --group-add keep-groups -v ./vllm-frame/vulkan_gemm:/t:ro --entrypoint taskset \
    -e FRAME_VK_GEMV_CPU_SHARE=50 vllm-frame -c 3-7 python3 /t/test_frame_vk_gemv.py

The weight has the lm_head's shape of Gemma 4 (262144 x 2560, 0.38 GB packed), so that it is read from DRAM.
The last lines time 3 rows with the GPU idle between the calls, as between the speculative steps of the server (~130
ms): the GPU then suspends after 66 ms (runtime PM) and runs at its lowest clock unless set otherwise (gpu_power.sh).
"""

import os
from pathlib import Path
import time

import torch

import vllm

os.environ.setdefault("FRAME_VK_GEMV_MIN_MB", "64")  # the lm_head adopted for the GEMV; read at the first use
torch.ops.load_library(str(Path(vllm.__file__).parent / "_C_frame_vk.abi3.so"))
torch.set_num_threads(5)
torch.manual_seed(0)
G = 32
N, K = 262144, 2560
PACK = torch.ops.aten._dyn_quant_pack_4bit_weight  # noqa: SLF001
MATMUL = torch.ops.aten._dyn_quant_matmul_4bit  # noqa: SLF001


def timed(fn, reps: int = 20, gap: float = 0.0) -> float:
    """Median time of fn in seconds, after two warm-up calls, with gap seconds between the calls."""
    fn()
    fn()
    times = []
    for _ in range(reps):
        time.sleep(gap)
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return sorted(times)[reps // 2]


def main() -> None:
    """Compare the outputs and times for 1-4 rows."""
    q = torch.randint(0, 16, (N, K // 2), dtype=torch.uint8)
    s = (torch.rand(N, K // G) * 0.02 + 0.002).to(torch.bfloat16)
    w_cpu = PACK(q, s, None, G, K, N)
    del q, s
    w = torch.ops.frame_vk.adopt(w_cpu)
    assert w.data_ptr() != w_cpu.data_ptr(), "not adopted"
    del w_cpu
    for m in (1, 2, 3, 4):
        x = torch.randn(m, K)
        y_cpu = MATMUL(x, w, G, K, N)
        y = torch.ops.frame_vk.linear(x, w, G, K, N)
        err = ((y - y_cpu).norm() / y_cpu.norm()).item()
        t_new = timed(lambda x=x: torch.ops.frame_vk.linear(x, w, G, K, N))
        t_cpu = timed(lambda x=x: MATMUL(x, w, G, K, N))
        print(f"M={m}: GPU + CPU {t_new * 1e3:6.2f} ms, CPU {t_cpu * 1e3:6.2f} ms, difference {err:.2e}")
    x = torch.randn(3, K)
    for gap in (0.03, 0.06, 0.12):
        t_new = timed(lambda: torch.ops.frame_vk.linear(x, w, G, K, N), gap=gap)
        t_cpu = timed(lambda: MATMUL(x, w, G, K, N), gap=gap)
        print(f"M=3, {gap * 1e3:.0f} ms idle before each call: GPU + CPU {t_new * 1e3:6.2f} ms, "
              f"CPU {t_cpu * 1e3:6.2f} ms")


if __name__ == "__main__":
    main()
