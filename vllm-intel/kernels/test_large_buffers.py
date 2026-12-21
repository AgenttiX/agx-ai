"""Checks that Triton's and the OpenCL C kernels write correctly more than 4 GiB from the start of an allocation.

vLLM allocates the KV cache of all layers as one tensor, which PyTorch's caching allocator rounds up to 2 MiB. With
Qwen4-35B-A3B's NVFP4 cache, from ~550k tokens on it is larger than 2^32 bytes, and its blocks above 4 GiB (and,
before vLLM's allocation was rounded up, other tensors placed in the allocator's tail of it) lie more than 4 GiB from
the start of their allocation. The driver's compiler addressed pointer arguments as 32-bit offsets from the
allocation's start unless the kernel is built with -cl-intel-greater-than-4GB-buffer-required: Qwen4's hc_silu
(Triton) then wrote nothing, and the model's output was garbage (vllm-l14/changelog.md#1048576-tokens-2026-12-21).
triton_bf16.py and ocl.py add the flag (VLLM_XPU_LARGE_BUFFERS, default 1).

Checks Qwen4's hc_silu (models/qwen4_exp/xpu/ops/hc.py, Triton), the kernel that failed in the server, against its
own output without a large allocation: with its output in the 2 MiB allocator tail of a 4.19 GB allocation, below
2^32 bytes from its start (the control), and of a 4.4 GB allocation, 4.396 GB from its start. A view above 2^32 bytes
inside one large tensor fails the same way without the flag (../bug-reports/repro_triton_4gb.py). The OpenCL C
kernels that address the KV cache above 2^32 bytes are checked by test_qsa_nvfp4.py.

Run in the vllm-intel qwen4 image with the GPU, with no vLLM server running (it needs 4.4 GB of GPU memory, which
the xe driver does not count against the container's memory limit): python test_large_buffers.py
With VLLM_XPU_LARGE_BUFFERS=0 and an empty TRITON_CACHE_DIR, the check above 4 GiB fails (as before the fix).
"""

import importlib
import sys

import torch

ocl = importlib.import_module("vllm.agx_intel.ocl")  # installs the Triton hook (triton_bf16.py)
hc_silu = importlib.import_module("vllm.models.qwen4_exp.xpu.ops.hc").hc_silu

# The KV cache of the 4.4 GB server (561589 tokens), as PyTorch's caching allocator holds it: the request rounded up
# to 2 MiB, the 2064384-byte tail at 4395663360 bytes from the start.
KV_BYTES = 4_395_663_360


def main() -> int:
    """Run the checks; the exit code is 1 if any failed."""
    torch.manual_seed(0)
    # hc_silu's input as in the server: the low-rank columns of the down projection (2304 tokens, 256 of 264 columns).
    x = torch.randn(2304, 264, dtype=torch.bfloat16, device="xpu")[:, :256]
    ref = hc_silu(x, 4).cpu()
    failed = 0
    # The control: a tail of the same 2064384 bytes that ends below 2^32 (4194336768-4196401152).
    for name, size in (("below 4 GiB", 2000 * (2 << 20) + 32768), ("above 4 GiB", KV_BYTES)):
        big = torch.zeros(size, dtype=torch.int8, device="xpu")
        out = hc_silu(x, 4)
        ocl.wait()
        torch.xpu.synchronize()
        offset = out.data_ptr() - big.data_ptr()
        ok = torch.equal(out.cpu(), ref)
        result = "OK" if ok else "WRONG"
        print(f"hc_silu, output {offset} bytes from the start of the large allocation ({name}): {result}")
        failed += not ok
        if offset != size:
            print(f"  the output was not placed in the allocation's tail: the check {name} did not run")
            failed += 1
        del out, big
        torch.xpu.empty_cache()
    print("FAILED" if failed else "OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
