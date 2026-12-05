# vLLM image for Intel GPUs without XMX

`ghcr.io/agenttix/agx-ai/vllm-intel`: vLLM v0.34.0 for Intel GPUs without XMX (DPAS) matrix engines, written for
the Meteor Lake iGPU (Xe-LPG, 4 Xe cores) of the ThinkPad L14 Gen 5 and used by [`../vllm-l14`](../vllm-l14/README.md),
where the benchmarks are. x86-64 only. Built by
[`../.github/workflows/deploy-docker-vllm-intel.yml`](../.github/workflows/deploy-docker-vllm-intel.yml); locally,
from the root of the repository:

```sh
docker build -f vllm-intel/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-intel:latest .
```

## Why a separate image

- **No CUDA:** the base image is vLLM's official XPU image `vllm/vllm-openai-xpu:v0.34.0` (PyTorch XPU, oneAPI,
  Level Zero), 15.4 GB. The added files are a few hundred KB.
- **The same patches as the generic image:** [`../vllm/vllm.patch`](../vllm/vllm.patch) and its Python modules
  apply to the same vLLM version (Gemma 4 and Qwen3.5/3.6 fixes, quantized embeddings, the Gemma 4 QAT checkpoints),
  then [`vllm-intel.patch`](vllm-intel.patch).
- **vLLM's XPU kernels need XMX or more shared memory than these GPUs have.** On the Meteor Lake iGPU:
  - oneDNN's int4 GEMM (`int4_gemm_w4a16`) read the weights at 14-51 GB/s for one token and 3-5 GB/s for three;
  - the MoE kernels of vllm-xpu-kernels are built only for Xe2/Xe3 and do not run;
  - Triton's `tl.dot` compiles to FMA loops (~0.02 TFLOPS in the MoE kernel), and its attention kernel needs more
    than the 64 KiB of shared memory for Gemma 4's head size of 512;
  - FLA's chunked Gated DeltaNet prefill is built from `tl.dot` (~120 tokens/s for Qwen3.6).

## OpenCL C kernels on PyTorch's queue

The kernels of [`kernels/`](kernels) are OpenCL C, compiled at run time for the GPU that is present by SYCL's
kernel compiler (the image's `ocloc`), and launched by [`kernels/ocl.cpp`](kernels/ocl.cpp) on the SYCL queue of
PyTorch's current XPU stream: in order with PyTorch's own kernels, on its USM tensors, without copies or host
synchronization. `ocl.cpp` is host code only, compiled by g++ against libsycl on first use (cached in
`TORCH_EXTENSIONS_DIR`), so the image needs no DPC++ compiler. Writing them in OpenCL C instead of SYCL allowed
subgroup broadcasts with constant lanes (register regions of the FMA/DP4A instructions), DP4A, 256 registers per
thread and run-time specialization by build options (`-DD=512 ...`) without a device compiler in the image.

| Kernel | Python module | Replaces | Notes |
|---|---|---|---|
| [`w4a8.cl`](kernels/w4a8.cl) | [`xpu_w4a8.py`](../agx_ai/vllm/intel/xpu_w4a8.py) | oneDNN's int4 GEMM | Symmetric int4 weights with group size 32, repacked to llama.cpp's q4_0 blocks at load, times int8 activations (q8_1) with DP4A: a GEMV for up to 8 tokens, a register-tiled GEMM for prefill. The counterpart of [`../vllm/patches/dp4a_w4a8.cu`](../vllm/patches/dp4a_w4a8.cu) |
| [`moe.cl`](kernels/moe.cl) | [`xpu_moe.py`](../agx_ai/vllm/intel/xpu_moe.py) | vllm-xpu-kernels' MoE | The compressed-tensors int4 experts as loaded (no repack), the activations quantized in the matching permuted order. Decode: 3 launches (~57 GB/s for Gemma 4 26B-A4B's experts); prefill: a counting sort by expert and two GEMMs (2.3-2.5 TOPS of DP4A at 2048 tokens) |
| [`attn.cl`](kernels/attn.cl) | [`xpu_attn.py`](../agx_ai/vllm/intel/xpu_attn.py) | Triton's unified attention (`TRITON_ATTN`) | Paged flash attention from an FP16 or int8 per-token-head cache (DP4A for Q K^T), sliding windows, Gemma 4's bidirectional image ranges, split keys for decoding (38-59 GB/s of K/V for one token) |
| [`gdn.cl`](kernels/gdn.cl) | [`xpu_gdn.py`](../agx_ai/vllm/intel/xpu_gdn.py) | FLA's Triton kernels | The Gated DeltaNet recurrence token by token in FP32 registers, prefill and decoding (~8000 tokens/s for Qwen3.6's 30 layers vs. ~120), with the conv1d update fused when decoding |

Each module has a switch (`VLLM_XPU_W4A8`, `VLLM_XPU_OCL_ATTN`, `VLLM_XPU_OCL_GDN`, all on by default) and falls back
to vLLM's own path for what it does not support. The tests (`test_*.py` in [`kernels/`](kernels)) compare each kernel
with a PyTorch reference and time it; run them in the image with the GPU, with the repository's files mounted over
the installed ones:

```sh
V=/opt/venv/lib/python3.12/site-packages/vllm/agx_intel
docker run --rm --device /dev/dri --group-add $(getent group render | cut -d: -f3) \
  -v $PWD/agx_ai/vllm/intel/xpu_attn.py:$V/xpu_attn.py:ro -v $PWD/vllm-intel/kernels/attn.cl:$V/attn.cl:ro \
  -v $PWD/vllm-intel/kernels/test_attn.py:$V/test_attn.py:ro -w $V --entrypoint python \
  ghcr.io/agenttix/agx-ai/vllm-intel:latest test_attn.py
```

## vllm-intel.patch

- `model_executor/kernels/linear/__init__.py`: the `XpuW4A8LinearKernel` first on XPU.
- `fused_moe/oracle/int_wna16.py`: the `XPU_W4A8` MoE backend (`xpu_moe.XpuW4A8Experts`), without
  `replace_parameter()`, whose copies of the expert weights the RAM cannot hold.
- `mamba/gdn/qwen_gdn_linear_attn.py`: `gdn.cl` in `_forward_core()`.
- `v1/attention/backends/triton_attn.py` and `ops/triton_unified_attention.py`: `attn.cl` for the cases it supports;
  the int8 per-token-head scales padded to 16 bytes on XPU (16-byte aligned K and V rows).
- `model_executor/utils.py`: `copy_weight_()` reads a value back after a CPU-to-XPU copy (with batched command lists,
  later kernels otherwise read weights that had not arrived; at startup, the MTP drafter crashed in
  `executeOpenCommandList`), and skips the `_in_own_storage` copy on XPU.

## Level Zero and launch overhead

- **Batched command lists** (`UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`, set in the [`Dockerfile`](Dockerfile)): a kernel
  launch costs ~40 us of GPU time on this iGPU even without work, and a decoding step of Qwen3.6 launches ~1000
  kernels. Generation of Gemma 4 E2B: 22.9 t/s with batched vs. 14.5 t/s with immediate command lists (26B-A4B:
  13.4 vs. 9.6). The v2 adapter (`UR_LOADER_USE_LEVEL_ZERO_V2=1`) was the same as batched (13.5 t/s).
- **No XPU graphs** on Meteor Lake (`UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP` is not supported), so the
  configurations run eagerly; `torch.compile` without graphs was slower (E2B: 18.6 vs. 22.9 t/s).
- **`torch.xpu.synchronize()` does not wait for batched commands:** it returned before the kernels launched by
  `ocl.cpp`, so `ocl.wait()` reads a value back instead. At load, the last 8192 rows of Gemma 4 26B-A4B's lm_head
  were lost without it (`repack_q4_0()` ends with a read-back).
- **Long prompts hung the engine** at random (the GPU idle, the host waiting in `AsyncOutput`'s
  `copy_event.synchronize()`) with any of the three Level Zero modes, after hundreds of kernels were queued without a
  host wait. A host wait after every 64 launches in prefill steps (`VLLM_XPU_OCL_WAIT_EVERY`) fixes it at no measurable
  cost; in decode steps too, it cost 30 % of the generation speed. Making vLLM's copy stream the main stream did not
  help.
- **MTP hangs with batched command lists** (at the second request), and with immediate ones it was slower than
  batched without MTP (E2B 17.5 vs. 22.9 t/s): no speculative decoding.
- **Relaxed allocation limits** (`UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`): single allocations over 4 GiB (the KV
  cache, the experts of the MoE models).
