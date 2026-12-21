# Triton kernels write nothing to a tensor more than 4 GiB from the start of its allocation (no `-cl-intel-greater-than-4GB-buffer-required`)

For [intel/intel-xpu-backend-for-triton](https://github.com/intel/intel-xpu-backend-for-triton/issues). Reproducer:
[`repro_triton_4gb.py`](repro_triton_4gb.py) (PyTorch and Triton only).

## Summary

On an Intel GPU, a Triton kernel whose output lies more than 4 GiB from the start of the device allocation that
contains it writes nothing: the output keeps its old contents, without an error. This happens both for a view into a
tensor larger than 4 GiB and for a separate tensor that PyTorch's caching allocator placed in the rounded-up tail of
such a tensor. The same kernel built with `-cl-intel-greater-than-4GB-buffer-required` writes correctly.

Such tensors are common, not exotic: with `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` (needed for any tensor over
4 GiB), PyTorch's XPU caching allocator rounds a large request up to 2 MiB and places later tensors that fit in the
rest of that segment. In vLLM, the KV cache of all layers is one tensor; with a cache of 4.4 GB, Qwen4's `hc_silu`
(Triton) got its output buffer in that 2 MiB tail, 4.396 GB from the start of the cache's allocation, wrote nothing,
and the model answered garbage for every prompt. A cache of 4.2 GB (tail below 2^32 bytes) worked.

## Cause

Intel's compute-runtime documents that a kernel must be compiled in the stateless addressing model to use an
allocation over 4 GB, with `-ze-opt-greater-than-4GB-buffer-required` (Level Zero, `zeModuleCreate`) or
`-cl-intel-greater-than-4GB-buffer-required` (OpenCL, `clBuildProgram`), since the default stateful addressing model
limits an allocation to 4 GB
([Allocations greater than 4GB](https://github.com/intel/compute-runtime/blob/master/programmers-guide/ALLOCATIONS_GREATER_THAN_4GB.md)).
We infer that without the flag, the compiler addresses some pointer arguments relative to the start of their
allocation with 32-bit offsets, so that accesses beyond 4 GiB from it are lost. Triton's Intel backend (3.9.0,
`backends/intel/compiler.py`) builds kernels with `metadata["build_flags"]` that never contain this flag (only the GRF
modes, `-cl-fp32-correctly-rounded-divide-sqrt` and `-cl-opt-disable`), and PyTorch allows the allocations.

Whether a kernel fails depends on its code: a plain copy kernel (`tl.store(dst + o, tl.load(src + o) * 2)` with
32-bit offsets) wrote correctly both above 4 GiB inside a 4.4 GB tensor and in its tail; the kernel below (an
`int64` row offset from `tl.program_id(0)`) did not.

## Reproducer

[`repro_triton_4gb.py`](repro_triton_4gb.py): `y = silu(x / 4)` per row into a 1.5 MiB output, compared with the
same kernel's output in an allocation of its own: (1) as a view of a 4.4 GB tensor at 1 GiB and at 4.3 GB from its
start, (2) as a tensor of its own that the caching allocator places in the 2064384-byte tail of a large tensor, once
with the tail below 2^32 bytes and once above. It exits with 2 (inconclusive) if the allocator puts the tensor
elsewhere. Run with an empty Triton cache, so that the kernel is compiled with the chosen flags:

```sh
TRITON_CACHE_DIR=$(mktemp -d) python repro_triton_4gb.py           # without the flag
TRITON_CACHE_DIR=$(mktemp -d) python repro_triton_4gb.py --flag    # the flag appended in XPUBackend.make_spv
```

```
torch 2.15.0+xpu, triton 3.9.0, Intel(R) Graphics, torch.float32, flag off
view in a 4.4 GB tensor: bytes 1073741824-1075314688 of the allocation (below 2^32): OK (sum of |out| 39243.3, expected 39243.3)
view in a 4.4 GB tensor: bytes 4300000000-4301572864 of the allocation (above 2^32): WRONG (sum of |out| 0, expected 39243.3)
tensor in the tail of a 4194336768-byte tensor: bytes 4194336768-4195909632 of the allocation (below 2^32): OK (sum of |out| 39243.3, expected 39243.3)
tensor in the tail of a 4395663360-byte tensor: bytes 4395663360-4397236224 of the allocation (above 2^32): WRONG (sum of |out| 0, expected 39243.3)
torch 2.15.0+xpu, triton 3.9.0, Intel(R) Graphics, torch.float32, flag on
view in a 4.4 GB tensor: bytes 1073741824-1075314688 of the allocation (below 2^32): OK (sum of |out| 39243.3, expected 39243.3)
view in a 4.4 GB tensor: bytes 4300000000-4301572864 of the allocation (above 2^32): OK (sum of |out| 39243.3, expected 39243.3)
tensor in the tail of a 4194336768-byte tensor: bytes 4194336768-4195909632 of the allocation (below 2^32): OK (sum of |out| 39243.3, expected 39243.3)
tensor in the tail of a 4395663360-byte tensor: bytes 4395663360-4397236224 of the allocation (above 2^32): OK (sum of |out| 39243.3, expected 39243.3)
```

The same with `DTYPE=float16` (2026-12-21, each once).

## Suggested fix

Build every kernel with `-cl-intel-greater-than-4GB-buffer-required`, at least when the device or the runtime allows
allocations over 4 GiB. In vLLM's server with all
Triton and OpenCL C kernels built with it, generation was as fast as without it within the noise (chat 19.9 vs.
20.1 t/s on Meteor Lake). An environment variable or a `triton.Config`/launch option would also help users who
cannot patch the backend.

## Workaround (in this repository)

- [`triton_bf16.py`](../../agx_ai/vllm/intel/triton_bf16.py) wraps the Intel backend's SPIR-V stage to append the
  flag to `metadata["build_flags"]`, and changes the first value of its `add_stages_inspection_hook` key, since
  Triton's disk cache key uses only that one (with the second value changed, cached kernels without the flag were
  still served).
- vLLM's KV cache allocation is rounded up to 2 MiB on XPU ([`../vllm-intel-qwen4.patch`](../vllm-intel-qwen4.patch),
  `v1/worker/utils.py`), so that no other tensor lands in its tail. This alone fixed the server's garbage output;
  the flag is still needed for the cache's own blocks above 2^32 bytes, as case (1) shows.

## Environment

| | |
|---|---|
| GPU | Intel Meteor Lake iGPU (Xe-LPG, Core Ultra 5 125U, PCI ID 8086:7d45), xe driver |
| OS | Ubuntu 26.04.1 LTS (host), kernel 7.3.0; container Ubuntu 24.04.5 |
| Image | `vllm/vllm-openai-xpu` nightly of 2026-12-10 (vLLM 0.35.0rc1.dev714+ga7969e711) |
| PyTorch | 2.15.0+xpu |
| Triton | 3.9.0+xpu (`triton-xpu` 3.9.0) |
| Compute runtime | `intel-opencl-icd` / `libze-intel-gpu1` 26.31.39395.16, `libigc2` 2.40.16 |
| Settings | `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`, `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0` |

Searched on 2026-12-21: no issue in intel-xpu-backend-for-triton, pytorch/pytorch or intel/intel-graphics-compiler
mentions the flag or allocations over 4 GiB written incorrectly; not tested on GPUs with XMX (Arc, Xe2).
