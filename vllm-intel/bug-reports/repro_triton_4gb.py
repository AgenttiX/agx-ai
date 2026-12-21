"""Reproduce Triton kernels on Intel GPUs that write nothing more than 4 GiB from the start of an allocation.

A Triton kernel on an Intel GPU writes nothing to a tensor more than 4 GiB from the start of its allocation, because
Intel's Triton backend does not build kernels with -cl-intel-greater-than-4GB-buffer-required.

Only PyTorch (XPU) and Triton (Intel's backend), no vLLM. The kernel is vLLM's Qwen4 hc_silu (y = silu(x / 4) per row),
the one that failed in vLLM (01-triton-4gb-buffers.md). PyTorch's caching allocator rounds a 4.4 GB request
up to 2 MiB and places the next small tensor that fits in the rest of that segment, 4.396 GB from its start: the
output there stays as it was (zeros or old data), while the same kernel writes correctly to a tensor of its own.

Run (a GPU with allocations over 4 GiB allowed, e.g. UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1, and an empty Triton
cache so that the kernels are compiled with the chosen flags):
  TRITON_CACHE_DIR=$(mktemp -d) python repro_triton_4gb.py           # fails above 4 GiB
  TRITON_CACHE_DIR=$(mktemp -d) python repro_triton_4gb.py --flag    # passes: the flag added to the build
DTYPE=float16 selects 16-bit tensors (default float32).
"""

import os
import sys

import torch
import triton
import triton.language as tl

FLAG = "-cl-intel-greater-than-4GB-buffer-required"

if "--flag" in sys.argv:
    from triton.backends.intel.compiler import XPUBackend

    _make_spv = XPUBackend.make_spv.__func__

    def make_spv(cls, src, metadata, options):
        """XPUBackend.make_spv with the flag appended to the kernel's build flags."""
        spv = _make_spv(cls, src, metadata, options)
        metadata["build_flags"] += " " + FLAG
        return spv

    XPUBackend.make_spv = classmethod(make_spv)


@triton.jit
def silu_kernel(x_ptr, y_ptr, stride_x, stride_y, DIM: tl.constexpr, HC: tl.constexpr) -> None:
    """Compute y = silu(x / HC) for one row."""
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(DIM)
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < DIM
    x = tl.load(x_ptr + row * stride_x + offs, mask).to(tl.float32) / HC
    y = x * tl.sigmoid(x)
    tl.store(y_ptr + row * stride_y + offs, y, mask)


def silu(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Launch silu_kernel over the rows of x."""
    silu_kernel[(x.shape[0],)](x, out, x.stride(0), out.stride(0), DIM=x.shape[1], HC=4)
    return out


def check(name: str, out: torch.Tensor, ref: torch.Tensor, offset: int) -> bool:
    """Print and return whether out (written by silu) equals ref."""
    ok = torch.equal(out.cpu(), ref)
    end = offset + out.numel() * out.element_size()
    print(f"{name}: bytes {offset}-{end} of the allocation ({'above' if end > 2**32 else 'below'} 2^32): "
          f"{'OK' if ok else 'WRONG'} (sum of |out| {out.float().abs().sum().item():.6g}, "
          f"expected {ref.float().abs().sum().item():.6g})")
    return ok


def main() -> int:
    """Run the kernel with its output in an allocation of its own (the reference) and in four places of large ones.

    The exit code is 0 if all outputs are right, 1 if any is wrong, 2 if the allocator did not place a tensor where
    expected (inconclusive).
    """
    dtype = getattr(torch, os.environ.get("DTYPE", "float32"))
    print(f"torch {torch.__version__}, triton {triton.__version__}, {torch.xpu.get_device_name()}, {dtype}, "
          f"flag {'on' if '--flag' in sys.argv else 'off'}")
    torch.manual_seed(0)
    # 1.5 MiB of output: above the allocator's 1 MiB small-block limit and within the 2 MiB tail (2064384 bytes).
    rows = (3 << 19) // (256 * dtype.itemsize)
    x = torch.randn(rows, 264, dtype=dtype, device="xpu")[:, :256]
    ref = silu(x, torch.empty(x.shape, dtype=dtype, device="xpu")).cpu()
    nbytes = ref.numel() * ref.element_size()
    results = []

    # 1. A view inside one 4.4 GB tensor, below and above 2^32 bytes from its start (no allocator involved).
    big = torch.zeros(4_400_000_000, dtype=torch.int8, device="xpu")
    for offset in (1 << 30, 4_300_000_000):
        out = big[offset:offset + nbytes].view(dtype).view(ref.shape)
        silu(x, out)
        torch.xpu.synchronize()
        results.append(check("view in a 4.4 GB tensor", out, ref, offset))
    del big, out
    torch.xpu.empty_cache()

    # 2. A tensor of its own that the caching allocator places in the 2 MiB-rounded tail of a large one (2064384
    # bytes each): the tail below 2^32 bytes (4194336768-4196401152) and above (4395663360-4397727744).
    for size in (2000 * (2 << 20) + 32768, 4_395_663_360):
        big = torch.zeros(size, dtype=torch.int8, device="xpu")
        out = torch.empty(ref.shape, dtype=dtype, device="xpu")
        offset = out.data_ptr() - big.data_ptr()
        if offset != size:
            print(f"inconclusive: the output was placed {offset} bytes from the start of the {size}-byte tensor, "
                  f"not right after its end")
            return 2
        silu(x, out)
        torch.xpu.synchronize()
        results.append(check(f"tensor in the tail of a {size}-byte tensor", out, ref, offset))
        del big, out
        torch.xpu.empty_cache()
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
