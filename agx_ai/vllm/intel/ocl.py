# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415, PLW0603  (runs inside vLLM: a lazy import of the JIT loader, module state)
"""agx-ai: OpenCL C kernels on PyTorch's XPU queue (see ../../../vllm-intel/README.md).

The kernels (*.cl next to this file in the image) are compiled at run time by SYCL's kernel compiler for the GPU
that is present, and launched by a small extension (ocl.cpp) on the SYCL queue of PyTorch's current XPU stream, in
order with PyTorch's own kernels and on its tensors. The extension is compiled on first use with torch's JIT loader
(g++, host code only; cached in TORCH_EXTENSIONS_DIR).
"""

import hashlib
import logging
import os
from pathlib import Path
import threading
from typing import Any

from vllm.logger import init_logger

logger: logging.Logger = init_logger(__name__)

HERE = Path(__file__).resolve().parent
# The OpenCL C files and ocl.cpp: next to this module in the image, in ../../../vllm-intel/kernels in the repository.
KERNEL_DIR: Path = Path(os.environ.get("AGX_OCL_KERNEL_DIR", str(HERE)))
if not (KERNEL_DIR / "ocl.cpp").exists():
    KERNEL_DIR = HERE.parents[2] / "vllm-intel" / "kernels"

try:  # Triton's bf16 kernels on Meteor Lake (triton_bf16.py); the module is imported early by the kernel registration
    from . import triton_bf16

    triton_bf16.install()
except ImportError:  # no Triton (the kernel tests) or a Triton without knobs
    pass

# Triton launches its kernels without a SYCL event on drivers newer than the LTS line (driver.c,
# ENABLE_EXPERIMENTAL_EVENTLESS_SUBMIT), and each of those launches leaves 256 bytes of GPU memory (driver buffer
# objects, system RAM on an iGPU) that are never freed: ~100 KB per token of Qwen4-35B-A3B (~400 Triton kernels per
# decoding step), 3+ GiB per day of serving. With the launcher of the LTS line (an event per launch), none, and a
# launch takes the same time (8.0-8.3 vs. 8.6 us). The flag is part of the key of Triton's launcher cache
# (vllm-l14/changelog.md#memory; 0: Triton's default).
if os.environ.get("VLLM_XPU_TRITON_EVENT_SUBMIT", "1") == "1":
    try:
        import triton.backends.intel.driver as _triton_driver

        _triton_driver.is_lts = lambda _ver: True
    except ImportError:
        pass

# Build the OpenCL C kernels for buffers larger than 4 GiB (see triton_bf16.LARGE_BUFFERS; 0: the driver's default).
LARGE_BUFFERS = os.environ.get("VLLM_XPU_LARGE_BUFFERS", "1") == "1"
_ext: Any = None
_lock = threading.RLock()
# Every MALLOC_TRIM_INTERVAL seconds, return the free memory of glibc's heaps to the system (malloc_trim): the
# engine's heap keeps the freed buffers of loading the model and of the driver's kernel compilations, which glibc
# does not return by itself as they lie between live allocations (0: never; vllm-l14/changelog.md#memory).
MALLOC_TRIM_INTERVAL = float(os.environ.get("VLLM_XPU_MALLOC_TRIM_INTERVAL", "0"))


# At the first step after one of at least this many tokens (a prompt chunk), return the blocks that PyTorch's caching
# allocator keeps to the driver (torch.xpu.empty_cache): the activations of a 2048-token chunk stay reserved as GPU
# memory, which is system RAM on an iGPU (0: never; vllm-l14/changelog.md#memory). Called by the model (step_tokens).
EMPTY_CACHE_AFTER_PREFILL = int(os.environ.get("VLLM_XPU_EMPTY_CACHE_AFTER_PREFILL", "0"))
_last_step_tokens = 0
_steps = 0
_MEM_LOG = int(os.environ.get("VLLM_XPU_MEM_LOG_STEPS", "0"))  # debugging: log PyTorch's memory every N steps


def step_tokens(n: int) -> None:
    """Note the number of tokens of the current step (see EMPTY_CACHE_AFTER_PREFILL)."""
    global _last_step_tokens, _steps
    _steps += 1
    if _MEM_LOG and _steps % _MEM_LOG == 0:
        import torch

        logger.info("step %d: torch reserved %.1f MiB, allocated %.1f MiB", _steps,
                    torch.xpu.memory_reserved() / 2**20, torch.xpu.memory_allocated() / 2**20)
    if EMPTY_CACHE_AFTER_PREFILL and n < EMPTY_CACHE_AFTER_PREFILL <= _last_step_tokens:
        import torch

        torch.xpu.empty_cache()
    _last_step_tokens = n


def _malloc_trim_loop() -> None:
    import ctypes
    import time

    trim = ctypes.CDLL("libc.so.6").malloc_trim
    while True:
        time.sleep(MALLOC_TRIM_INTERVAL)
        trim(0)
_kernels: dict[tuple[str, str, str], int] = {}


def ext() -> Any:
    """The launcher extension (compiled on the first call)."""
    global _ext
    if _ext is not None:  # without the lock: called for every launch
        return _ext
    with _lock:
        if _ext is None:
            import torch
            from torch.utils.cpp_extension import load

            site = Path(torch.__file__).resolve().parents[3]  # .../lib/python3.x/site-packages -> venv root
            include = [str(p) for p in (site / "include", Path("/opt/venv/include")) if (p / "sycl").is_dir()]
            libdirs = [str(p) for p in (site / "lib", Path("/opt/venv/lib")) if (p / "libsycl.so").exists()]
            if MALLOC_TRIM_INTERVAL > 0:  # in the process that runs the kernels (vLLM's engine core)
                threading.Thread(target=_malloc_trim_loop, name="malloc_trim", daemon=True).start()
            logger.info("Compiling the OpenCL C launcher (cached in TORCH_EXTENSIONS_DIR)")
            _ext = load(
                name="agx_ocl",
                sources=[str(KERNEL_DIR / "ocl.cpp")],
                extra_include_paths=include[:1],
                extra_cflags=["-O2"],
                extra_ldflags=[f"-L{libdirs[0]}" if libdirs else "", "-lsycl"],
            )
    return _ext


def kernel(file: str, name: str, options: str = "") -> int:
    """The id of kernel `name` of the OpenCL C file, compiled with the options (cached per file and options)."""
    key = (file, name, options)
    k = _kernels.get(key)
    if k is None:
        with _lock:
            k = _kernels.get(key)
            if k is None:
                src = (KERNEL_DIR / file).read_text()
                # For buffers above 4 GiB (the KV cache of long contexts), as Triton's (triton_bf16.LARGE_BUFFERS).
                large = " -cl-intel-greater-than-4GB-buffer-required" if LARGE_BUFFERS else ""
                opts = f"-cl-std=CL3.0 -cl-mad-enable{large} {options}".strip()
                pkey = (file, hashlib.sha1(src.encode()).hexdigest(), opts)
                prog = _programs.get(pkey)
                if prog is None:
                    logger.info("Compiling %s (%s)", file, options)
                    prog = ext().program(src, opts)
                    _programs[pkey] = prog
                k = ext().kernel(prog, name)
                _kernels[key] = k
    return k


_programs: dict[tuple[str, str, str], int] = {}
# In prefill steps, wait for the queue after every WAIT_EVERY launches: with hundreds of kernels queued without a
# host wait (a 2048-token prefill step of Gemma 4 E2B launches ~800 of these, for seconds of GPU time), long prompts
# hung the engine on Meteor Lake's iGPU at random (the GPU idle, the host waiting for the step's output), with
# batched or immediate command lists and the v2 adapter; waiting after each launch made the same prompts pass
# (README.md of ../../../vllm-l14), and every 64 launches did too (prompts of 40k-125k tokens). Waiting in decode
# steps too cost 30 % of the generation speed of E2B (16 vs. 22.9 t/s); in prefill steps only, it costs nothing
# measurable (E2B: 19.8-20.2 vs. 19.7-19.9 t/s without waits).
WAIT_EVERY = int(os.environ.get("VLLM_XPU_OCL_WAIT_EVERY", "64"))
# In all steps (also decode), wait after every WAIT_EVERY_ALL launches (0: never).
WAIT_EVERY_ALL = int(os.environ.get("VLLM_XPU_OCL_WAIT_EVERY_ALL", "0"))
_launches = 0
# Whether the current step is a prefill: set by the linear layers (xpu_w4a8.linear_impl) from their number of rows.
prefill = False


def launch(k: int, gws: list[int], lws: list[int], args: list[Any]) -> None:
    """Launches kernel k on the current XPU stream (args: tensors, None, ints as int32, floats as float32)."""
    ext().launch(k, gws, lws, args)
    global _launches
    _launches += 1
    if (prefill and WAIT_EVERY and _launches % WAIT_EVERY == 0) or (WAIT_EVERY_ALL and _launches % WAIT_EVERY_ALL == 0):
        wait()


def dtype_opt(x: Any) -> str:
    """The build option of the activations' dtype (fp16 or bf16, a torch.Tensor x) in w4a8.cl and moe.cl."""
    return "-DBF16" if str(x.dtype) == "torch.bfloat16" else ""


def wait() -> None:
    """Waits until the current XPU stream has run everything submitted so far, including the kernels of launch().

    With Level Zero's batched command lists, torch.xpu.synchronize() returned before them; a value read back from a
    tensor computed after them does not.
    """
    import torch

    torch.zeros(1, device="xpu").add_(1).item()
