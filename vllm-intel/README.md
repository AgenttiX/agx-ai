# vLLM image for Intel GPUs without XMX

`ghcr.io/agenttix/agx-ai/vllm-intel`: vLLM v0.35.0 for Intel GPUs without XMX (DPAS) matrix engines, written for
the Meteor Lake iGPU (Xe-LPG, 4 Xe cores) of the ThinkPad L14 Gen 5 and used by [`../vllm-l14`](../vllm-l14/README.md),
where the benchmarks are. x86-64 only. Built by
[`../.github/workflows/deploy-docker-vllm-intel.yml`](../.github/workflows/deploy-docker-vllm-intel.yml); locally,
from the root of the repository:

```sh
docker build -f vllm-intel/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-intel:latest .
```

## Why a separate image

- **No CUDA:** the base image is vLLM's official XPU image `vllm/vllm-openai-xpu:v0.35.0` (PyTorch 2.15 XPU,
  oneAPI, Level Zero, Python 3.14; v0.34.0 until 2026-12-10). The added files are a few hundred KB.
- **The same patches as the generic image:** [`../vllm/v0.35.patch`](../vllm/v0.35.patch) and its Python modules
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
| [`gdn.cl`](kernels/gdn.cl) | [`xpu_gdn.py`](../agx_ai/vllm/intel/xpu_gdn.py) | FLA's Triton kernels | The Gated DeltaNet recurrence token by token in FP32 registers, prefill and decoding (~8000 tokens/s for Qwen3.6's 30 layers vs. ~120), with the conv1d update fused when decoding. With drafted tokens (`-DSPEC`), it writes a state per token (3 tokens: 0.22 vs. 0.74 ms per layer) and can fuse their conv1d update too (`-DCONV -DSPEC`, the window starting at the last accepted token: 0.18 ms, and no Triton launch; off by default, `VLLM_XPU_OCL_GDN_FUSE_CONV_SPEC=1`, see `qsa_ops.cl`). FP16 or (`-DBF16`, Qwen4) BF16 activations |
| [`qsa.cl`](kernels/qsa.cl) | [`xpu_qsa.py`](../agx_ai/vllm/intel/xpu_qsa.py) | Qwen4's Triton QSA kernel (`qwen4_exp/xpu/ops/qsa.py`) | Qwen4's sparse attention over the 2048 tokens that its indexer selects (`-DBLOCKS`: given as blocks of 4, with the output gate applied), from the paged BF16 cache: a work-group per query row and KV head, in 8 parts that share the selected tokens (`-DSP`), the 8 query heads of the group scored together, online softmax. 2048 rows: 57 ms per layer vs. ~6400 ms (Triton's `tl.dot` as FMA loops); one row: 0.24 vs. ~4 ms. Also an FP8 e4m3 cache (`kv-cache-dtype: fp8`, `-DFP8`; keys converted via `half2`, `VLLM_XPU_OCL_QSA_FP8_KEYS`) and an NVFP4 cache (`kv-cache-dtype: nvfp4`, `-DNVFP4`: rows of 144 bytes, E2M1 pairs and an E4M3 scale per 16 values, read as halves with the same bits; 1.65x the tokens of FP8): 2048 rows 69 ms per layer (FP8 73), one row 0.27 ms (FP8 0.29) ([`test_qsa_nvfp4.py`](kernels/test_qsa_nvfp4.py); upstream's Triton kernel made 6.4k prompts 4.4x as slow) |
| [`qsa_index.cl`](kernels/qsa_index.cl) | [`xpu_qsa.py`](../agx_ai/vllm/intel/xpu_qsa.py) (`index_scores`) | Triton's scores of Qwen4's QSA indexer (`qwen4_exp/xpu/ops/qsa_indexer.py`) | Each query row against all compressed keys. 4096 keys: 0.04 ms for 3 rows (Triton ~0.8 ms), 9.4 ms for 2048 rows (Triton's needs 160 KiB of shared local memory, and Meteor Lake has 64) |
| [`qsa_ops.cl`](kernels/qsa_ops.cl) | [`xpu_qsa_ops.py`](../agx_ai/vllm/intel/xpu_qsa_ops.py) | Qwen4's Triton `_store_qsa_rows_kernel` and `_compress_qsa_groups_kernel`, vLLM's `triton_mrope` | The QSA cache stores, the pooling of the indexer's key groups and the multimodal RoPE (QSA indexer and full-attention layers, cos and sin read from the cache without a gather and copies), bit-identical to Triton's: ~66 Triton launches less per step of Qwen4-35B-A3B with MTP 2, 0-2 % faster. Off by default (`VLLM_XPU_QSA_OPS=1`): the engine died on a gather's device assertion in 1 of 6 benchmarks with it, as with `hc.cl` ([`../vllm-l14`](../vllm-l14/changelog.md#cpu-and-gpu-time-of-the-ssd-config-2026-12-13)). Its `qsa_store_nvfp4` (`xpu_qsa.store_nvfp4`, on by default, `VLLM_XPU_OCL_QSA_STORE=0` turns it off) writes K and V of an NVFP4 cache in one launch, bit-identical to upstream's two Triton launches of `qsa_store_nvfp4_cache`: 2048 rows 0.13 vs. 0.67 ms per layer |
| [`ple_conv.cl`](kernels/ple_conv.cl) | [`xpu_ple.py`](../agx_ai/vllm/intel/xpu_ple.py) | Triton's short convolution of Qwen4's PLE layer (`qwen4_exp/common/ops/ple.py`) | For correctness: Triton's Intel backend miscompiled it for prompts ([`../vllm-l14`](../vllm-l14/changelog.md#a-miscompiled-convolution)). No switch |
| [`dense.cl`](kernels/dense.cl) | [`xpu_dense.py`](../agx_ai/vllm/intel/xpu_dense.py) | oneDNN's BF16/FP16 GEMM for 1-4 rows | The unquantized BF16 linear layers of Qwen4 when decoding: oneDNN read their weights at ~4.5 GB/s. Few long rows are split along K (`-DKS`, up to 16 subgroups per 2 rows): Qwen4's hyper-connection down projection (272 x 8192) 222 -> 92 us |
| [`dense.cl`](kernels/dense.cl) (`-DSILU_N`, `gemv_gate_mix`) | [`xpu_hc.py`](../agx_ai/vllm/intel/xpu_hc.py) | Qwen4's `hc_silu` and `hc_gate_mix` (Triton) | Fused into the hyper-connections' down and up projections when decoding: 160 Triton launches less per step, whose host time limits decoding on Meteor Lake ([`../vllm-l14`](../vllm-l14/changelog.md#cpu-and-gpu-time-of-the-ssd-config-2026-12-13)) |
| [`hc.cl`](kernels/hc.cl) | [`xpu_hc.py`](../agx_ai/vllm/intel/xpu_hc.py) | Qwen4's `hc_combine_norm` (Triton) | The hyper-connection combine with the next input norm, 80 Triton launches less per step, 1-3 % faster in RAM. Off by default (`VLLM_XPU_HC_COMBINE_OCL=1`): it crashed the engine on a busy, hot laptop, for an unknown reason ([`../vllm-l14`](../vllm-l14/changelog.md#cpu-and-gpu-time-of-the-ssd-config-2026-12-13)) |

Each module has a switch (`VLLM_XPU_W4A8`, `VLLM_XPU_OCL_ATTN`, `VLLM_XPU_OCL_GDN`, `VLLM_XPU_OCL_QSA`,
`VLLM_XPU_DENSE_GEMV`, `VLLM_XPU_HC_FUSED`, all on by default) and falls back
to vLLM's own path for what it does not support. The tests (`test_*.py` in [`kernels/`](kernels)) compare each kernel
with a PyTorch reference and time it; run them in the image with the GPU, with the repository's files mounted over
the installed ones:

```sh
V=/opt/venv/lib/python3.14/site-packages/vllm/agx_intel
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
- `models/qwen3_5/xpu`: since v0.35.0, Qwen3.5/3.6 have their own implementation for XPU, which `v0.35.patch` does not
  reach: the embedding gets the quantization config and prefix that the int4 embedding needs (without them, loading
  failed with "no module or parameter named 'embed_tokens.weight_packed'").
- `_warmup_prefill_kernels` skipped with `VLLM_XPU_OCL_GDN=1`: vLLM's warm-up autotuned FLA's Triton kernels, which
  `gdn.cl` replaces, for over 10 minutes at 100 % CPU on the first start after each Triton update.
- `renderers/hf.py` (the HF processor not kept in the API server) and `v1/worker/gpu/async_utils.py` (the results
  copied to the host on the main queue), as in [the qwen4 tag](#the-qwen4-tag).
- `v1/core/sched/scheduler.py`: the number of drafted tokens of each step follows the acceptance of the latest ones
  ([`draft_count.py`](../agx_ai/vllm/intel/draft_count.py)), with e.g. `{"xpu_drafts": "3-7:0.2"}` in `additional-config`:
  3 to 7 drafted tokens (`num_speculative_tokens` has to be 7 too), each of which makes a step longer by 0.2 times a step
  without drafts. Off by default; both tags have it. Edits 12-25 % faster at the same speed in chats (Gemma 4 E2B and E4B,
  Qwen3.6, Qwen4; [`../vllm-l14`](../vllm-l14/changelog.md#the-number-of-drafted-tokens-by-the-acceptance-2026-12-31)), if:
  - the smaller number is the best fixed one for chats (with 1, chats got slower),
  - a step does not have more rows (drafted tokens + 1) than the GEMVs take: 8 for int4 layers (`w4a8.cl`), but 4 for
    unquantized ones (`dense.cl`, in Qwen4: at most 3 drafted tokens). Beyond it, edits were 40-50 % slower.

## Level Zero and launch overhead

- **The v2 adapter** (`UR_LOADER_USE_LEVEL_ZERO_V2=1`, set in both Dockerfiles since 2026-12-22): 6-9 % shorter decoding
  steps than the v1 adapter with batched command lists (Qwen4-35B-A3B 100.9 / 96.0 -> 91.6 / 89.5 ms, Gemma 4 26B-A4B
  16.9 -> 17.9 and Qwen3.6 14.4 -> 15.3 t/s in chat), prompts as fast
  ([`../vllm-l14`](../vllm-l14/changelog.md#the-v2-level-zero-adapter-and-the-crash-2026-12-22)). Its batched mode
  (`UR_L0_V2_FORCE_BATCHED=1`) took 175 ms per step.
  `UR_LOADER_USE_LEVEL_ZERO_V2=0` selects v1, for which the next item is.
- **Batched command lists in the v1 adapter** (`UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`, set in the
  [`Dockerfile`](Dockerfile)): a kernel launch costs ~40 us of GPU time on this iGPU even without work, and a decoding step of Qwen3.6 launches ~1000
  kernels. Generation of Gemma 4 E2B: 22.9 t/s with batched vs. 14.5 t/s with immediate command lists (26B-A4B:
  13.4 vs. 9.6; the v2 adapter 13.5, with the i915 driver).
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
- **Gemma 4's MTP hung with batched command lists of the v1 adapter** (at the second request), and with immediate ones it
  was slower than batched without MTP (E2B 17.5 vs. 22.9 t/s). With the v2 adapter it works: chat 34.2 -> 47.9 t/s for
  E2B and 21.2 -> 34.0 for E4B ([`../vllm-l14`](../vllm-l14/changelog.md#mtp-for-gemma-4-e2b-and-e4b-2026-12-22)).
- **Relaxed allocation limits** (`UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`): single allocations over 4 GiB (the KV
  cache, the experts of the MoE models).

## The qwen4 tag

`ghcr.io/agenttix/agx-ai/vllm-intel:qwen4` ([`Dockerfile.qwen4`](Dockerfile.qwen4), built by
[`../.github/workflows/deploy-docker-vllm-intel-qwen4.yml`](../.github/workflows/deploy-docker-vllm-intel-qwen4.yml))
runs Qwen4-35B-A3B ([`../vllm-l14`](../vllm-l14/README.md)): v0.35.0 was branched from vLLM's main before Qwen4 was
merged, so it is built on a nightly of vLLM's XPU image (2026-12-10, 0.35.0rc1.dev714) with
[`vllm-intel-qwen4.patch`](vllm-intel-qwen4.patch) instead of `../vllm/v0.35.patch` and `vllm-intel.patch` (use the
latest tag for Gemma 4 and Qwen3.5/3.6). The patch has the hooks of `vllm-intel.patch` rebased onto the nightly and:

- `models/qwen4_exp/xpu`: hooks in upstream's XPU implementation (since 2026-12-11; the ROCm one on XPU before):
  - `qsa.py` and `ops/qsa_indexer.py`: `qsa.cl` and `qsa_index.cl`, and in `qsa.py` the NVFP4 cache store of
    `qsa_ops.cl` (`xpu_qsa.store_nvfp4`).
  - `ops/qsa.py` and `qsa_indexer.py`: `qsa_ops.cl` for the QSA cache stores, the group compression and the
    indexer's RoPE (`VLLM_XPU_QSA_OPS=1`, off by default).
  - `ngram_embedding.py`: the PLE n-gram table read from its checkpoint file
    ([`qwen4_ple.py`](../agx_ai/vllm/intel/qwen4_ple.py)) instead of 41 GB of pinned RAM, with direct I/O into a row
    cache ([`ple_table.py`](../agx_ai/vllm/intel/ple_table.py); `AGX_QWEN4_PLE_IO=mmap` for a memory map,
    `AGX_QWEN4_PLE_CACHE_MIB` 256, `AGX_QWEN4_PLE_THREADS` 8, `AGX_QWEN4_PLE_TRACE` a directory for a trace of the
    lookups; [`../vllm-l14`](../vllm-l14/changelog.md#the-n-gram-table-on-the-ssd)). Upstream's own `disk_offload` (engram
    config) is used if it is set.
  - The routed experts on the SSD instead of in RAM, with `{"expert_cache_gib": N}` in `additional-config`
    ([`xpu_experts.py`](../agx_ai/vllm/intel/xpu_experts.py), [`expert_cache.cpp`](expert_cache.cpp),
    [`../vllm-l14`](../vllm-l14/changelog.md#experts-on-the-ssd-2026-12-11)): `compressed_tensors_moe_wna16.py` allocates no
    experts, `ep_weight_filter.py` skips them when loading, and `model.py` registers each layer's router for reading the
    next layer's experts ahead. A cache of N GiB in shared USM, which the kernels of `moe.cl` read by slot; between the
    kernels of each MoE layer, a host task on PyTorch's queue (`serve_experts` of `ocl.cpp`) has the missing experts read
    with direct I/O and writes their slots. `AGX_EXPERT_THREADS` (8), `AGX_EXPERT_PREFETCH_K` (8, prompts),
    `AGX_EXPERT_PREFETCH_DECODE_K` (0), `AGX_EXPERT_LOG_STEPS` (0: no statistics).
  - The token embedding read by rows from its checkpoint file instead of 0.95 GiB in memory, with
    `{"embedding_on_ssd": true}` in `additional-config` ([`disk_embedding.py`](../agx_ai/vllm/intel/disk_embedding.py),
    [`../vllm-l14`](../vllm-l14/changelog.md#the-token-embedding-on-the-ssd-2026-12-21)): `model.py` creates it instead of
    `VocabParallelEmbedding` (the MTP drafter shares it), and `ep_weight_filter.py` skips the weight when loading. A
    kernel copies the token ids into shared USM, a host task (`gather_rows` of `ocl.cpp`) copies their rows from a
    memory map of the file (`MADV_RANDOM`; more than 64 rows from 8 threads), and a kernel of `rows.cl` copies them to
    the output, all on PyTorch's queue without a host synchronization. Checked by `test_disk_embedding.py`.
  - `model.py`: the shared expert's gate and sum fused into the next hyper-connection kernel, as upstream does on
    NVIDIA GPUs (`AGX_QWEN4_DEFER_SHARED=0`: off).
  - `mtp.py`: the drafter's logits only for the most frequent tokens
    ([`qwen4_draft_vocab.py`](../agx_ai/vllm/intel/qwen4_draft_vocab.py); `QWEN4_DRAFT_VOCAB=path:N`, default the first
    49152 of `draft_vocab.txt` of [`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md), empty: all tokens).
- `models/qwen4_exp/common/ops/ple.py`: `ple_conv.cl` for the PLE convolution, whose Triton kernels were miscompiled.
  (From 2026-12-08 to 2026-12-11, a flag of them was a compile-time constant instead, which fixed only the garbage with
  MTP.)
- `renderers/hf.py`: the HF processor loaded uncached to read its chat template, not kept in the API server.
- `model_executor/layers/utils.py`: `dense.cl` for the unquantized linear layers with 1-4 rows.
- `mamba/gdn/qwen_gdn_linear_attn.py`: `gdn.cl` also for BF16 models (only when `beta_scale` is 1); the output
  allocated empty and `b` and `a` passed as strided views (the other paths zero and copy them); the gated RMSNorm in
  OpenCL C (`gdn_norm_gate` in `gdn.cl`, `VLLM_XPU_OCL_GDN_NORM=1`, off by default: within the noise).
- `model_executor/layers/rotary_embedding/mrope.py`: `qsa_ops.cl`'s `mrope` on XPU (one OpenCL C launch instead of a
  gather, two copies and Triton's kernel; `VLLM_XPU_QSA_OPS=1`, off by default).
- `models/qwen4_exp/xpu/hyperconnection.py`: `dense.cl`'s fused hyper-connection projections and, with
  `VLLM_XPU_HC_COMBINE_OCL=1`, `hc.cl`'s `hc_combine_norm`.
- `v1/sample/ops/topk_topp_sampler.py` and `v1/worker/gpu/sample/states.py` (only the qwen4 tag): top-k and top-p of
  requests with a seed with `topk()` ([`xpu_sampler.py`](../agx_ai/vllm/intel/xpu_sampler.py)) instead of sorting the
  whole vocabulary (1.57 instead of 6.55 ms per step of Qwen4 with MTP 2), for a top-k of up to
  `VLLM_XPU_SAMPLER_TOPK_MAX` (128; 0: vLLM's sort). Checked by `test_sampler.py`.
- `v1/worker/gpu/async_utils.py`: the results are copied to the host on the main queue. On a second queue that waits for
  the main one, MTP hung the GPU within a few requests with batched command lists, on i915 and xe
  (`AGX_XPU_COPY_STREAM=1` restores it).

MTP works since 2026-12-10, without additional host waits (`VLLM_XPU_OCL_WAIT_EVERY_ALL`, default 0: off): 2 drafted
tokens generate ~1.4 times as fast in chat and ~1.9 times in edits
([`../vllm-l14`](../vllm-l14/changelog.md#the-xe-driver-and-mtp-2026-12-10)).

### Memory: the SYCL device images (2026-12-07)

The engine core of Qwen4 used 3.5-3.7 GiB of anonymous memory, ~1.76 GiB of it the decompressed SYCL device images of
`libtorch_xpu.so`: PyTorch's kernels are stored zstd-compressed, one archive per kernel library with AOT binaries for
eight GPU families (none for Meteor Lake) and SPIR-V (`generic_ir`). The SYCL runtime decompresses each archive the
first time a kernel of it is used and keeps the copy for the life of the process.

[`sycl_image_cache.c`](sycl_image_cache.c), preloaded in both tags (`LD_PRELOAD`; the latest tag since v0.35.0), wraps
`__sycl_register_lib`: it decompresses each compressed image once into a file in `~/.cache/sycl-images` (the cache
volume), keeps only the members for `SYCL_IMAGE_CACHE_DEVICE` (a comma list such as `generic_ir` or `bmg,dg2`; empty
or unset: all), memory-maps the file and hands the runtime an uncompressed table that points at the mapping. The
pages are then page cache, shared and reclaimable, instead of private heap. On Meteor Lake, only `generic_ir` is used
(the driver JIT-compiles it; the 12.70/12.71/12.74 AOT members were rejected), so the configuration of
[`../vllm-l14`](../vllm-l14/changelog.md#memory) keeps only it (a 0.45 GiB cache instead of 9 GiB).
`SYCL_IMAGE_CACHE_DIR=0` turns it off, and `SYCL_IMAGE_CACHE_VERBOSE=1` logs each table.

`VLLM_XPU_MALLOC_TRIM_INTERVAL` (seconds, default 0: off) starts a thread in [`ocl.py`](../agx_ai/vllm/intel/ocl.py)
that calls glibc's `malloc_trim(0)` periodically, returning freed heap pages after the prompts' temporary
allocations.

| Engine core of Qwen4 (after loading) | Anonymous memory | Generation | Prompt, 14.8k tokens |
|---|---|---|---|
| Before | 3657 MiB | 10.1 t/s | 199.6 t/s |
| `MALLOC_MMAP_THRESHOLD_`/`MALLOC_TRIM_THRESHOLD_` | 3588 MiB | 10.3 t/s | 197.2 t/s |
| `sycl_image_cache.c` | 1892 MiB (idle 1727) | 10.6 t/s | 197.1 t/s |
| `sycl_image_cache.c` + trim every 30 s | 1776 MiB | 10.6 t/s | 198.2 t/s |

### Memory: Triton's event-less launches (2026-12-08)

On drivers newer than the LTS line, Triton's Intel launcher submits kernels without a SYCL event
(`ENABLE_EXPERIMENTAL_EVENTLESS_SUBMIT` in its `driver.c`), and each launch left 256 bytes of GPU memory that were
never freed (the process's `drm-total-system0` in `/proc/PID/fdinfo`; with or without immediate command lists). Qwen4
launches ~400 Triton kernels per decoding step: ~100 KB per token, ~3 GiB per day of generation in the container's
shared memory. [`ocl.py`](../agx_ai/vllm/intel/ocl.py) makes Triton build the launcher of the LTS line (an event per
launch; the flag is part of the key of Triton's launcher cache), which leaves nothing and launches as fast (8.0-8.3
vs. 8.6 us). `VLLM_XPU_TRITON_EVENT_SUBMIT=0` restores Triton's default. Details:
[`../vllm-l14`](../vllm-l14/changelog.md#a-leak-of-gpu-memory-in-tritons-launcher).

`SYCL_CACHE_PERSISTENT` (the runtime's cache of JIT-compiled binaries) did not reduce the memory: the decompressed
images are kept either way.

### Buffers larger than 4 GiB (2026-12-21)

Intel's GPU compiler assumes by default that no buffer is larger than 4 GiB: it may address a pointer argument as a
32-bit offset from the start of the allocation that contains it. vLLM allocates the KV cache of all layers as one
tensor, which is larger than 2^32 bytes from ~550k tokens of Qwen4-35B-A3B on (NVFP4), and PyTorch's caching allocator
rounds that allocation up to 2 MiB and placed other tensors in the tail. Qwen4's `hc_silu` (Triton) then wrote nothing
to its output 4.396 GB from the start of the cache's allocation, and the model's output was garbage with any cache
over 4.29 GB, even for short prompts ([`../vllm-l14`](../vllm-l14/changelog.md#1048576-tokens-2026-12-21)). Since
2026-12-21:
- `vllm-intel-qwen4.patch` rounds vLLM's KV cache allocation up to the allocator's 2 MiB on XPU, so that no other
  tensor lands in its tail. This alone fixed the server (4.4 GB and 1048576 tokens).
- [`triton_bf16.py`](../agx_ai/vllm/intel/triton_bf16.py)'s stage hook builds every Triton kernel, and
  [`ocl.py`](../agx_ai/vllm/intel/ocl.py) every OpenCL C kernel, with `-cl-intel-greater-than-4GB-buffer-required`
  (`VLLM_XPU_LARGE_BUFFERS=0`: the compiler's default), for the cache's own blocks above 4 GiB (they were read
  correctly without it in the 1M retrieval, but whether the compiler uses 32-bit offsets depends on the kernel). The
  flag is in the hook's cache key (its first value: Triton's disk cache ignores the second), so the first start
  recompiles the Triton kernels. No measurable cost: the 512k config of `../vllm-l14` ran chat 19.9 / 6.4k 18.3 /
  edits 25.6 t/s with it and 20.1 / 18.9 / 25.8 without (one run each).
- [`test_large_buffers.py`](kernels/test_large_buffers.py) checks `hc_silu` with its output in that tail (with
  `VLLM_XPU_LARGE_BUFFERS=0` and an empty Triton cache, it fails as before), and `test_qsa_nvfp4.py` the QSA kernels
  with the cache's blocks above 2^32 bytes.
- [`bug-reports/repro_triton_4gb.py`](bug-reports/repro_triton_4gb.py) reproduces it with PyTorch and Triton alone:
  without the flag, the same kernel also writes nothing through a view 4.3 GB into one 4.4 GB tensor (FP32 and FP16),
  so the flag matters for the cache's own blocks above 2^32 bytes too, not only for the allocator's tail. Not
  reported upstream yet; the draft is [`bug-reports/01-triton-4gb-buffers.md`](bug-reports/01-triton-4gb-buffers.md).
