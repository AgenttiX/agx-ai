# vLLM image

The vLLM optimizations tried in this repository are collected in [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md).
Why vLLM's Rust front-end is not enabled is in [`RUST.md`](RUST.md).

`ghcr.io/agenttix/agx-ai/vllm`: the official vLLM image for NVIDIA GPUs with a few fixes, not specific to any
machine, for x86-64 and ARM64 (the patch applied to both variants of the v0.31.0 base image, checked on 2026-10-11; for v0.33.0 and
v0.34.0, only x86-64 was checked). Three versions (since 2026-12-29; until 2026-12-11, `latest` was the v0.34.0 build):

- `latest` and `v0.35`: vLLM v0.35.0, x86-64 only, with `v0.35.patch`, `v0.35-offload.patch` and `v0.35-streamed-tower.patch`, built by
  [`../.github/workflows/deploy-docker-vllm-v0.35.yml`](../.github/workflows/deploy-docker-vllm-v0.35.yml) (see below),
- `v0.36`: vLLM v0.36.0, x86-64 only, with `v0.36.patch`, built by
  [`../.github/workflows/deploy-docker-vllm-v0.36.yml`](../.github/workflows/deploy-docker-vllm-v0.36.yml) (see below),
- `v0.34`: vLLM v0.34.0, x86-64 and ARM64, the Dockerfile's defaults, built by
  [`../.github/workflows/deploy-docker-vllm-v0.34.yml`](../.github/workflows/deploy-docker-vllm-v0.34.yml).

Locally, from the root of the repository:

```sh
docker build -f vllm/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm:v0.34 .
```

The tag `v0.34` is used by [`../vllm-rtx3070`](../vllm-rtx3070),
and `v0.36` by [`../vllm-t550`](../vllm-t550) (since 2026-12-29), [`../vllm-rtx3090`](../vllm-rtx3090) (since 2027-01-01, also for Qwen4),
[`../vllm-rtx-a4000`](../vllm-rtx-a4000) and the embedding and reranker servers of
[`../vllm-rtx-a4000-hyperqwen-qwen4`](../vllm-rtx-a4000-hyperqwen-qwen4) (since 2026-12-31). For gfx906 (Radeon VII), see
[`../vllm-radeon-vii`](../vllm-radeon-vii) instead. [`../vllm-t480`](../vllm-t480) (Pascal) applies `v0.36.patch`
to vLLM built from source with CUDA 12.6, as the CUDA 13 base image cannot run on Pascal.

- **The tag `v0.36`** (2026-12-29, x86-64 only): `vllm/vllm-openai:v0.36.0` (Python 3.14, CUDA 13.2, still PyTorch 2.14.0)
  with [`v0.36.patch`](v0.36.patch), the three patches of v0.35.0 (below) ported with a three-way merge of each file and
  merged into one, as every image of this directory applied all of them. The other configurations stay on their tags
  until they have been tested with it; [`../vllm-t550`](../vllm-t550/changelog.md#vllm-v0360-and-4352-token-prefill-chunks-2026-12-29)
  has been, with all four models as fast as with v0.35.0, and [`../vllm-rtx-a4000`](../vllm-rtx-a4000/changelog.md#vllm-v0360-2026-12-31)
  with Qwen3.8-27B, Gemma 4 26B-A4B and the embedding models. What differs from v0.35.0's patches:
  - **Qwen4Exp's QSA attention reads the selected blocks.** Upstream no longer expands the selection into token indices
    (8 KB per row, 25.5 MiB for a chunk of 3264 tokens), but passes the block IDs (2 KB per row) and the query positions. The
    CUDA-core kernel [`patches/qsa_cc.cu`](patches/qsa_cc.cu) now takes both forms, with bit-identical outputs, so
    `VLLM_QWEN4_SLICE_ROWS` no longer slices the selection, only the hyper-connections' gates and the PLE's projections.
  - Upstream has an NVFP4 KV cache for Qwen4 now, for sm_80 and newer. The CUDA-core kernels still write and read it on
    GPUs without tensor cores, for `Qwen4ExpForConditionalGeneration` too.
  - Upstream shares the target's embedding and lm_head with Qwen4's MTP drafter by itself, so that part was dropped.
  - **Without the exllama kernel**, which upstream replaced by Humming: `VLLM_EXLLAMA_MAX_SCRATCH_MB` and
    `VLLM_EXLLAMA_ROW_CHUNK` have no effect any more. Int4 layers of group size 32 use the dp4a kernels as before; other
    int4 and int8 layers on GPUs without tensor cores have not been tested.
  - **The KV cache is allocated after an `empty_cache()`**: the buffers of the profiling's dummy run (two of 514 MiB for
    the QSA indexer's logits, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`) stayed in PyTorch's cache next to it, which was the VRAM
    peak of Qwen4's start on the T550: 3507 instead of 3849 MiB (measured with v0.35.0).
  - **An embedding that is also the output head stays on the GPU** with `cpu-offload-params: [embed_tokens]`, unless
    `lm_head` is listed too. Upstream's new `maybe_offload_embeddings` moved the one of Gemma 4's MTP drafters to the RAM,
    from where every drafted token would read all of it over PCIe.
  - **The new top-k/top-p kernel also on Turing and Pascal** (sm_75 and sm_61). Upstream enables it from sm_80 on, the GPUs that it was tested on,
    and older ones fell back to PyTorch's sort of the whole vocabulary: 6.5 instead of 0.2-0.6 ms for the 4 rows of a
    verification step with 262144 logits, about what each step of Gemma 4 E4B's chat with MTP lost on the T550 (47.1-48.5
    instead of 52.9-54.4 t/s with v0.35.0, whose kernel also ran there, in 0.4-0.9 ms). On the MX150 (2026-12-30), 0.2 instead of
    7.4 ms for 3 rows, and 0.15 instead of 1.8 ms for one row of Qwen4's 248320 logits. The same tokens as with the sort, except for ties
    ([test](../tests/vllm/patches/test_vllm_topk_topp.py)).
  - **For Pascal** (2026-12-30, [`../vllm-t480`](../vllm-t480/changelog.md#vllm-v0360-2026-12-30)): the sparse output head of
    Gemma 4 E2B's drafter without `torch.compile`, which refuses GPUs below sm_70, and FP8 indexer keys for Qwen4
    (`indexer_kv_dtype`) also below sm_89, which upstream now refuses; `qsa.py` checks what our kernels need for them.
  - Upstream's Triton kernel for the hyper-connections' down projection reads `weight`, which int4 layers do not have:
    they skip it.
  - PyTorch is still 2.14.0, so the sleeping wait (below) stays.
  - **Qwen4-35B-A3B on the RTX 3090** (2027-01-01): `qwen4.patch` of the former image `vllm-qwen4` (the nightly of 2026-12-11, whose commits
    v0.36.0 has) merged into `v0.36.patch`, with its new modules in [`../agx_ai/vllm/patches/qwen4_exp`](../agx_ai/vllm/patches/qwen4_exp)
    and the draft vocabulary in [`qwen4_draft_vocab.txt`](qwen4_draft_vocab.txt): the experts and the vision tower on a Radeon VII, the
    micro-batches for it, decode kernels and the indexer's tiles for Ampere ([`../vllm-rtx3090/qwen4.md`](../vllm-rtx3090/qwen4.md)). The
    kernels are used from sm_80 to below sm_90 only, and the rest needs its environment variables or settings, so that
    the T550 and the MX150 keep their paths (not run there since). One difference for all GPUs: mixing projections of the hyper-connections that
    the checkpoint leaves in BF16 are built as unquantized layers.
- **The tags `v0.35` and `latest`** (2026-12-10, x86-64 only; `latest` since 2026-12-11): `vllm/vllm-openai:v0.35.0` (Python 3.14, CUDA 13.2) with
  [`v0.35.patch`](v0.35.patch) and, since 2026-12-12, [`v0.35-offload.patch`](v0.35-offload.patch) on top of it (the
  Dockerfile's `PATCH` takes several patches), used by [`../vllm-rtx3090`](../vllm-rtx3090) and [`../vllm-t550`](../vllm-t550)
  (`v0.35.patch` also by [`../vllm-intel`](../vllm-intel/README.md)). The parts of `v0.35-offload.patch` for small GPUs are active only
  with their environment variables (`VLLM_DP4A_W4A8`, `VLLM_DP4A_CPU_MOE`, `VLLM_GDN_RECURRENT_PREFILL`, `VLLM_PLE_DIRECT_IO`, ...)
  or `kv_cache_host` in `additional_config`, and the ones of Qwen4Exp only for that model (which the RTX 3090 runs from its own
  image) below sm_70, in FP16 or with quantized hyper-connections, so the RTX 3090's configurations take upstream's paths. Two
  changes apply everywhere: the Marlin MoE repack transposes one weight at a time (the same result, a lower peak while loading),
  and the processor whose chat template is used is not kept in the cache. The experts that `cpu-offload-params` puts in RAM are
  created there only with `VLLM_DP4A_CPU_MOE=1` since 2026-12-12 (before, also for Phai-A1-35B on the RTX 3090). Built from the same [`Dockerfile`](Dockerfile) with other build
  arguments (see its top), by
  [`../.github/workflows/deploy-docker-vllm-v0.35.yml`](../.github/workflows/deploy-docker-vllm-v0.35.yml). The patch
  has the parts of `v0.34.patch` that Gemma 4 and Qwen3.5/3.8 need on the RTX 3090, and new:
  - Gemma 4's MTP drafter with a quantized, reduced lm_head (`draft_vocab_size` and `draft_token_ids` of a checkpoint built
    by [`quantize/gemma4_assistant.py`](../agx_ai/vllm/quantize/gemma4_assistant.py)), and without allocating the embedding
    that the target's replaces (0.5 GiB while loading),
  - launch parameters of the Triton attention for Gemma 4's prompts on sm_86 (RTX 3090, RTX A4000): +40 % prompt processing
    for 31B at 36.5k tokens; on the RTX A4000, Gemma 4 26B-A4B with an int8 KV cache on one GPU +51 % at 24k tokens. Those
    of the full-attention layers (head size 512) only with a 1-byte KV cache (since 2026-12-14): with a 16-bit one, as in
    the A4000's configurations with tensor parallelism, their tiles need 192 KiB of shared memory, and Triton refused to
    launch the kernel ("out of resource: shared memory, Required: 196608, Hardware limit: 101376"),
  - an engine that sleeps again while it waits for the GPU (2026-12-11): v0.35.0 keeps a CPU core busy, as PyTorch
    2.14.0 ignores `torch.Event(blocking=True)` on CUDA. Measured on the MX150
    ([`../vllm-t480`](../vllm-t480/changelog.md#vllm-v0350-2026-12-11-to-2026-12-14)) and the RTX 3090 (Qwen3.8-27B: 14 instead of 101 % of a
    core while generating, the same speed). **Already known
    upstream:** [PyTorch #189017](https://github.com/pytorch/pytorch/pull/189017) fixes it in PyTorch 2.16 (not released yet), and
    [vLLM #70886](https://github.com/vllm-project/vllm/pull/70886) (open) describes it, but fixes it only for the Jetson Thor. Drop this
    part once vLLM uses PyTorch 2.16. Report: [`CUDA_BUSY_WAIT_2026-12-11.md`](CUDA_BUSY_WAIT_2026-12-11.md).

  **Why the Dockerfile's default and the RTX 3070 (tag `v0.34`) are still on v0.34.0:** 46 of the 145 hunks of `v0.34.patch` do not apply to v0.35.0, most of them in Qwen4Exp
  (whose attention upstream rewrote), the recurrent Gated DeltaNet prefill and the experts on the CPU, which only the
  T550, the MX150 and the RTX 3070 use. They are ported in [`v0.35-offload.patch`](v0.35-offload.patch) (2026-12-11), which applies on
  top of `v0.35.patch`, tested on the MX150 ([`../vllm-t480`](../vllm-t480/changelog.md#vllm-v0350-2026-12-11-to-2026-12-14)) and the T550
  ([`../vllm-t550`](../vllm-t550/changelog.md#vllm-v0350-2026-12-12): all four models as fast as with v0.34.0); the RTX 3070 can move to
  v0.35.0 once it is tested there. It is a separate patch, as `../vllm-intel/vllm-intel.patch` changes some of
  the same places of `v0.35.patch`. Not in `v0.35.patch`:
  `offloading/scheduler.py` (upstream restores Gemma 4 with MTP from RAM by itself now: tested on the RTX 3090),
  `int_wna16.py`, `routed_experts.py`, `qwen_gdn_linear_attn.py`, `fused_gdn_prefill_post_conv.py`, `renderers/hf.py`,
  `mamba_hybrid.py` and `qwen4_exp`. Since 2026-12-13 also the sampling parameters in GPU memory
  (`v1/worker/gpu/buffer_utils.py`: `UvaBackedTensor(..., on_gpu=True)` keeps a copy on the GPU, used by
  `sample/states.py` and `sample/penalties.py`): upstream keeps them in pinned host memory, and every block of the
  sampler's kernels over the vocabulary read them over PCIe; on the MX150's PCIe 3.0 x4 link, the Gumbel sampler took
  0.8 ms per token instead of 21 µs (greedy), the temperature and penalty kernels 146 and 171 instead of 49 and 86 µs
  ([`../vllm-t480`](../vllm-t480/changelog.md#the-cpu-experts-kernel-2026-12-13)).
- The base image of the tag `v0.34` (`latest` until 2026-12-11) is `vllm/vllm-openai:v0.34.0` (CUDA 13.0), pinned in the [`Dockerfile`](Dockerfile) (v0.33.0 until
  2026-11-29, v0.31.0 until 2026-11-11; the `-cu129` tags are the CUDA 12.9 builds). For v0.33.0 and v0.34.0,
  `v0.34.patch` was ported with a three-way merge of each file; the parts that v0.33.0 does upstream were dropped
  (marked below). v0.34.0 was tested only with the configurations of [`../vllm-t550`](../vllm-t550) (2026-11-30:
  all three faster than with v0.33.0, see its README), not yet with those of the other GPUs. Changes of v0.34.0 that
  matter here: `kv-cache-memory-bytes` now skips the memory profiling, so that buffers of the first prefill are
  allocated on first use; `cudagraph_capture_sizes` is deprecated (a warning; it still works) in favour of
  `decode_cudagraph_capture_request_sizes` and `prefill_cudagraph_capture_token_sizes`; the weight conversion of the
  int4 MoE backends returns 8 instead of 10 values; and the new torch invalidates the JIT-compiled kernels in
  `TORCH_EXTENSIONS_DIR`, which are therefore now compiled when the model is created, before its weights fill the RAM
  (with the 26B-A4B experts in pinned RAM on the T550, nvcc ran out of memory afterwards). Since 2026-12-23 this
  includes all kernels that the model uses (`compile_kernels_early` in `dp4a_w4a8.py`), not only the dp4a and int8 ones.
- [`v0.34.patch`](v0.34.patch), applied by the [`Dockerfile`](Dockerfile). The new modules are separate files that the
  Dockerfile copies into vLLM (since 2026-11-29): the Python ones in [`../agx_ai/vllm/patches`](../agx_ai/vllm/patches)
  (`dp4a_w4a8.py`, `dp4a_moe.py`, `attn_i8.py`, `cpu_vision.py`, `cpu_vision_gemma4.py`, linted and type-checked with the rest of `agx_ai`)
  and the CUDA and C++ kernels in [`patches`](patches) (`dp4a_w4a8.cu`, `dp4a_w4a8_cpu.cpp`, `attn_i8.cu`); the
  patch itself has only the changes to vLLM's own files. The scripts are in [`../agx_ai/vllm`](../agx_ai/vllm), so
  the build context of the image is the root of the repository ([`Dockerfile.dockerignore`](Dockerfile.dockerignore)).
  The weight processing of the DP4A MoE backend moved from `int_wna16.py` to `dp4a_moe.py` on the way.
  - Qwen3.5/3.8 passes its quantization config to the token embedding (main model and MTP module), so that
    checkpoints with a quantized embedding load. Without it, e.g. JRamirez-UAB/Qwen3.8-27B-GPTQ-W4A16-embed-int4-24GB fails with
    `There is no module or parameter named 'embed_tokens.weight_packed' in Qwen3_5Model`. The same fix as in
    [`../vllm-radeon-vii`](../vllm-radeon-vii) and the checkpoint's model card. Since v0.34.0, NVIDIA GPUs use a new
    implementation of Qwen3.5/3.6 (`models/qwen3_5/nvidia/model.py` and `mtp.py`), which the patch did not reach
    until 2026-12-01 (it then created an unquantized embedding, 1 GiB for Qwen3.6-35B-A3B, and the int4 embeddings of
    `quantize/qwen35_moe_w4a16.py` could not load); both implementations now have the fix and the CPU vision tower.
  - The native CPU KV offloading is allowed with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which vLLM
    rejects for all KV connectors, because RDMA connectors register GPU memory that the VMM allocator could remap.
    The native offloading copies with device pointers, and the KV cache is allocated once and never freed. The
    alternative, `enable-cumem-allocator`, works on CUDA but needs more memory: the single-GPU Gemma 4 26B-A4B of
    [`../vllm-rtx-a4000`](../vllm-rtx-a4000) ran out of it.
  - `kv-sharing-fast-prefill` is allowed with Gemma 4's MTP drafter (2026-12-02, `config/vllm.py`), which vLLM
    rejects like EAGLE because it uses the target's hidden states. The drafter is Q-only (it reads the target's KV
    cache and writes none), and after a prefill it uses only the hidden state of each request's last token, a logits
    position that fast prefill computes exactly. With it, the KV-shared layers of Gemma 4 E2B/E4B skip the prompt
    tokens as in llama.cpp: E2B's prompt processing 2.4-2.6 times as fast on the MX150 of
    [`../vllm-t480`](../vllm-t480/changelog.md#fast-prefill-of-the-kv-shared-layers-2026-12-02), with the same draft
    acceptance and generation speed; on the T550 of
    [`../vllm-t550`](../vllm-t550/changelog.md#fast-prefill-of-the-kv-shared-layers-2026-12-02), E2B's 2.4-2.9 times
    and E4B's 1.6-1.7 times as fast.
  - The vision and audio towers of Gemma 4 in the model's dtype, and offloadable (2026-12-02,
    `model_executor/models/gemma4_mm.py`): transformers creates them in the checkpoint's BF16 and vLLM replaces only
    their linear layers, so with `dtype: float16` (Turing) the BF16 subsampling convolution of the audio tower fed an
    FP16 linear layer and every audio request crashed the engine. Their other parameters and BF16 buffers are now cast
    too, and a tower named in `cpu-offload-params` (`vision_tower`, `audio_tower`) is offloaded like the embeddings
    (UVA: computed on the GPU, weights in pinned RAM), which gives Gemma 4 E4B images, video and audio on the 4 GB GPU
    of [`../vllm-t550`](../vllm-t550/changelog.md#images-video-and-audio-2026-12-02). Not for the towers on the CPU
    (`GEMMA4_VISION_DEVICE=cpu`), which stay in FP32 and outside the offloader. Since 2026-12-04, the offloaded weights
    are copied to the GPU per module for its forward (`cc_tower.stage_offloaded_weights`, `GEMMA4_TOWER_STAGE=0`
    reads them in place), as a GEMM otherwise reads its weights over PCIe once per tile of output rows.
  - `VLLM_ENCODER_EMPTY_CACHE=1` (2026-12-02, `v1/worker/gpu/mm/encoder_runner.py`): returns the memory that
    PyTorch's allocator caches to the driver before and after each run of the multimodal encoders, so that their
    activations do not stay reserved on top of a later long prompt (a GPU at the VRAM limit under WDDM).
  - Triton attention (`triton_unified_attention.py`), added on 2026-10-12 and measured on the RTX 3090 of
    [`../vllm-rtx3090`](../vllm-rtx3090) with Qwen3.8-27B, an int8 KV cache and MTP:
    - The split-KV ("3D") kernel is also used for the verification batches of speculative decoding (up to 8 query
      tokens per sequence), not only for single-token decoding. **Upstream since v0.33.0** (`MAX_3D_QUERY_LEN = 8`,
      with the same check of the segment buffers), so the patch no longer has it. Without it, MTP decoding ran one program per KV head
      and sequence over the whole context and slowed down with it: 58.6 t/s at 6.4k and 23.7 t/s at 32k tokens of
      context, with it 83.5 and 64.0 t/s. The kernel and the reduction already handle several query tokens per
      sequence; the patch only checks that the segment buffers (one row per token) are large enough.
    - On sm_86, prefill with head size 256 uses 64 query rows per block and a KV tile of 16 (upstream: 16 and 32,
      with a tuned variant only for Blackwell): 890 instead of 743 t/s for a 32k prompt, 582 instead of 395 t/s for
      96k (tested: block sizes 16-128, tiles 16-128, 4 or 8 warps).
    - Checked with [`../agx_ai/benchmark/quality_http.py`](../agx_ai/benchmark/quality_http.py): the
      long-context retrieval answers (88 questions at 17k and 61k tokens) are identical to the unpatched image.
      The greedy outputs diverge after 35 % of their length on average, as the floating-point sums are reordered;
      changing only the prefill chunk size of the unpatched image (2048 -> 1024) gives a similar divergence (49 %).
  - Qwen3-VL and Qwen3 embedding and reranker models with most weights in RAM (2026-12-17, only in v0.35:
    `v0.35-streamed-tower.patch`, `model_executor/models/streamed_tower.py`), for
    [`../vllm-rtx-a4000-hyperqwen-qwen4`](../vllm-rtx-a4000-hyperqwen-qwen4/README.md#qwen3-vl-embedding-2b-and-qwen3-vl-reranker-2b-2026-12-17), in
    addition to vLLM's prefetch offloading, which covers only the decoder layers. `VLLM_STREAM_VISION_TOWER=1`: the
    weights of Qwen3-VL's vision tower stay in pinned RAM and are copied to the GPU module by module while it computes
    (`VLLM_STREAM_VISION_PATCHES`, default 4096 patches at once). `VLLM_EMBED_TOKENS_UVA=1`: the token embedding
    stays in pinned RAM, from which the GPU reads the rows of a batch. One GPU per server (tensor parallelism was not tested).
  - UVA weight offloading (`offload-backend: uva` with `cpu-offload-params`), added on 2026-10-13 for
    Qwen3.8-Flash-Next with its experts in RAM on the 8 GB RTX 3070 of [`../vllm-rtx3070`](../vllm-rtx3070):
    - Pinned host memory is allocated with exactly its size (`empty_pinned` and `pin_memory_exact` in
      `utils/torch_utils.py`: a private anonymous memory mapping with transparent huge pages (`MADV_HUGEPAGE`, since
      2026-12-01; a shared mapping is shmem, which got none), registered with `cudaHostRegister`, unregistered when it
      is freed). `pin_memory=True` uses PyTorch's caching host allocator, which rounds every block up to the next
      power of two: the 47.6 GiB n-gram table of Qwen3.8-Flash-Next took 64 GiB and its 838 MB expert tensors 1 GiB
      each, which exceeded the 128 GiB of RAM. Used by the UVA offloader, by the re-offloading of weights after
      their post-processing (`model_loader/utils.py`) and by the pinned n-gram table of Qwen4Exp.
    - The offloader no longer skips a module whose first parameter is already on the CPU: the decoder layer that
      holds the pinned n-gram table kept its experts (1.25 GiB) on the GPU.
    - Qwen4Exp offloads its token embedding too (`cpu-offload-params: embed_tokens`; it is created outside
      `make_layers`, which offloads only the decoder layers), and passes its quantization config to the lm_head,
      so that a quantized lm_head loads (checkpoints without one stay unquantized).
    - The Marlin MoE post-processing of GPTQ/AutoRound experts no longer transposes the weights to N-first copies
      and back: with UVA, each copy was new GPU memory (1.2 GiB per layer for Qwen3.8-Flash-Next). The w13 and w2
      weights are now transposed and repacked one after the other, and the repack reads the offloaded weights
      directly.
    - Weights whose post-processing gives them a new shape (e.g. the Marlin repack of compressed-tensors W4A16 experts,
      added on 2026-11-22 for Phai-A1-35B-1M) are offloaded again: since v0.33.0, `replace_parameter` keeps the
      parameter object and its UVA marker and only rebinds its data to the new GPU tensor, so the re-offloading
      (`model_executor/model_loader/utils.py`) now also compares the data pointer. Without it, the 2.7 GiB of experts
      in RAM were back on the GPU after loading (18.14 instead of 15.44 GiB).
    - The UVA lookup of the pinned n-gram table copies FP8 rows as `uint8`, as Triton has no FP8 e4m3 type before
      sm_89 (`type fp8e4nv not supported in this architecture`). **Upstream since v0.33.0** (the lookup kernel copies
      raw bytes), so the patch no longer has it.
  - Native CPU KV offloading with an EAGLE/MTP drafter whose layers share the full-attention KV cache group, added on
    2026-10-13 (`distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`). With the default
    `prefix_cache_retention_interval` of 0, sliding-window groups store only the window ending at the prompt's replay
    boundary, but the lookup drops the volatile trailing chunk of the drafter's group and therefore needs the window
    ending one chunk earlier. For Gemma 4 with MTP (5 sliding-window groups, and the full-attention group as the
    drafter group), no window was ever complete, so nothing was loaded and every evicted conversation was computed
    again. The sliding-window tail is now also kept for the boundary one chunk earlier (one more 16-token block per
    conversation). On the RTX 3070 of [`../vllm-rtx3070`](../vllm-rtx3070), a 26616-token conversation evicted by two
    98k-token prompts came back in 2.2 s instead of 29 s (381 MB loaded), with the same greedy answer as before.
  - Image and video input for Qwen3.8-Flash-Next (Qwen4Exp) with the vision tower on the CPU, added on 2026-10-13 for
    [`../vllm-rtx3070`](../vllm-rtx3070), ported from [`../vllm-rtx3090-flash-next`](../vllm-rtx3090-flash-next/README.md):
    `models/qwen4_exp/nvidia/cpu_vision.py` ([`../agx_ai/vllm/patches/cpu_vision.py`](../agx_ai/vllm/patches/cpu_vision.py), a variant of the module there) runs transformers' Qwen3-VL vision
    model in FP32 on the CPU when `QWEN38_VISION_DEVICE=cpu` (threads: `QWEN38_VISION_THREADS`), the model then
    creates it instead of vLLM's vision transformer and sets `mm_encoder_inputs_on_cpu`, and the encoder runner
    (`v1/worker/gpu/mm/encoder_runner.py`) leaves the pixel values of such a model on the CPU, so that they never take
    VRAM. The separate pixel budget for videos of `vllm-mm.patch` is not needed in vLLM 0.31, which takes
    per-modality processor settings (`mm-processor-kwargs: {"max_pixels": ..., "videos_kwargs": {"max_pixels": ...}}`).
    Since v0.33.0, the processor sends raw uint8 pixels and the vision tower normalizes them (`mm_device_do_normalize`,
    on by default for Qwen3-VL-based models), so the model also builds the normalization (`build_mm_input_norm`) with
    CPU buffers and the CPU tower applies it before transformers' model. With `QWEN38_VISION_DEVICE=stream` (2026-12-21,
    [`../vllm-t480`](../vllm-t480/changelog.md#the-streamed-vision-tower-2026-12-21)), the same module computes the tower
    on the GPU in FP32 with its weights in pinned RAM, copied piece by piece ahead of their use (~120 MiB of VRAM for
    Qwen4's tower and a 1-megapixel image, from a memory pool of its own), and on the CPU if the GPU has no memory for it.
    Since 2026-12-22 its weights stay in BF16, and its GEMMs and attention run on `cc_gemm_bf16w` and `cc_attn_fp32` of
    `cc_gemm.cu` ([kernels](../vllm-t480/changelog.md#the-streamed-towers-kernels-2026-12-22)).
    The same tower is used by Qwen3.5/3.6/3.8 (`model_executor/models/qwen3_5.py`, dense and MoE, e.g.
    Phai-A1-35B-1M in [`../vllm-rtx3090`](../vllm-rtx3090)) with `QWEN38_VISION_DEVICE=cpu`, added on 2026-11-22.
  - Gemma 4's MTP drafter runs only where it drafts (2026-12-03, `v1/worker/gpu/spec_decode/gemma4/speculator.py`):
    vLLM runs the drafter over every prompt chunk, over those that draft nothing only to keep its KV cache in sync, but
    Gemma 4's drafter is Q-only (no KV cache of its own) and uses only each request's last token. The patch skips the
    chunks that draft nothing and runs the last one on the last tokens alone, as a decode step over the target's KV
    cache (`VLLM_GEMMA4_MTP_FULL_PREFILL=1` restores vLLM's behaviour). E2B on the MX150: prompts 4-11 % faster, the
    same draft acceptance ([`../vllm-t480`](../vllm-t480/changelog.md#the-drafters-prompt-pass-2026-12-03)).
  - Image ranges only for batches with queries inside an image (2026-12-03, `v1/attention/backends/triton_attn.py`):
    with `use_bidirectional_attention: "vision"` (Gemma 4 26B-A4B and 31B, not E2B and E4B), the Triton backend
    passes the bidirectional ranges of a request's images to the attention for every step of that request, and the
    CUDA-core attention (`VLLM_CUDA_CORE_ATTN=1`), which does not support them, then left the sliding-window layers
    to Triton's kernel (4-20 times slower on the T550) for every later prompt of a conversation with an image. The
    ranges matter only for query tokens inside an image (for the others the causal mask is exact), so the metadata
    builder now drops the requests whose queries do not overlap any of their images.
  - Gemma 4's vision and audio towers on the CPU (2026-12-02, for E2B on the 2 GB MX150 of
    [`../vllm-t480`](../vllm-t480/changelog.md#images-audio-and-video-2026-12-02)): with `GEMMA4_VISION_DEVICE=cpu`
    (threads: `GEMMA4_VISION_THREADS`), `gemma4_mm.py` builds transformers' vision and audio models in FP32 on the CPU
    (`model_executor/models/gemma4_cpu_vision.py`, from
    [`../agx_ai/vllm/patches/cpu_vision_gemma4.py`](../agx_ai/vllm/patches/cpu_vision_gemma4.py)) instead of on the GPU,
    sets `mm_encoder_inputs_on_cpu`, runs the normalization and patch embedding in FP32 there, and moves only the
    towers' outputs to the GPU for the embedders. Unlike the Radeon VII's copy
    ([`../vllm-radeon-vii`](../vllm-radeon-vii)), it goes through vLLM's own encode code, so images, video and audio
    behave as on the GPU. The audio tower uses transformers' default attention (it has no SDPA).
  - **Upstream since v0.33.0, no longer in the patch** (`_maybe_dequant` in `qsa.py` decodes the e4m3 bytes):
    FP8 KV cache for Qwen3.8-Flash-Next (Qwen4Exp) below sm_89, added on 2026-10-13 for [`../vllm-rtx3070`](../vllm-rtx3070)
    (`models/qwen4_exp/nvidia/ops/qsa.py`): the sparse attention kernel reads the e4m3 cache through Triton's FP8 type,
    which Triton does not support before sm_89 (`type fp8e4nv not supported in this architecture`). Below sm_89, the
    cache is now read as uint8 and converted to FP16 with bit operations: the sign, exponent and mantissa bits shifted
    into their FP16 positions give the value times 2**-8, subnormals included, so a multiplication by 256 restores it
    (exact for all finite values). A first version with int32 operations and selects was ~25 times slower in the
    one-warp tiles of the prefill configuration (363 instead of 14 ms per layer for a 2048-token chunk); this one takes
    15.9 ms (BF16 cache: 14.6 ms). The cache is written by vLLM's CUDA `reshape_and_cache`, which supports FP8 on
    Ampere. As the hybrid model's attention pages are as large as its Gated DeltaNet state pages, the FP8 cache doubles
    the tokens per page, which roughly halves the memory per token of all cache groups.
  - Gemma 4 E2B/E4B QAT on the 4 GB NVIDIA T550 (Turing TU117, sm_75, no usable tensor cores) of
    [`../vllm-t550`](../vllm-t550), added on 2026-11-27. Each part is inactive unless its setting or its hardware asks
    for it, so the other configurations are unchanged:
    - Gemma 4 offloads its token embedding and its per-layer embedding (PLE) with `cpu-offload-params: embed_tokens,
      embed_tokens_per_layer` (`model_executor/models/gemma4.py`; like Qwen4Exp above, they are created outside
      `make_layers`). Each one right after its creation, so that the two never have to fit on the GPU together (the
      PLE of E2B is 2.2 GiB in int8). After the PLE, the patch also calls `torch.cuda.empty_cache()`. **Not needed by
      any configuration**: it was an attempt to make E4B fit, which failed at the same GPU memory use, as PyTorch
      reuses its cached blocks anyway (the cause was `expandable_segments`, see
      [`../vllm-t550/README.md`](../vllm-t550/README.md#gpu-memory-under-windows)). Kept, as it is harmless.
    - CUDA-core kernels for GPUs whose tensor cores are missing or slow (the TU117's `mma.sync` runs at ~0.4 TFLOPS),
      added on 2026-11-27, both compiled with `nvcc` on first use by torch's JIT extension loader (cached in
      `TORCH_EXTENSIONS_DIR`; the image has `nvcc`) and opt-in. With both, E4B on the T550 is faster than llama.cpp
      (chat 47.1 vs. 39.5 t/s, prompt processing 374 vs. 262 t/s) with the same context; the retrieval answers are
      identical to those with vLLM's own kernels (see [`../vllm-t550/changelog.md`](../vllm-t550/changelog.md#cuda-core-kernels-2026-11-27)):
      - `VLLM_DP4A_W4A8=1`: `Dp4aW4A8LinearKernel` (`model_executor/kernels/linear/mixed_precision/dp4a_w4a8.py` and
        `.cu`, first in the CUDA kernel list of `model_executor/kernels/linear/__init__.py`) for symmetric int4 weights
        with a group size of 32. The weights are repacked into llama.cpp's q4_0 layout, the activations quantized to
        int8 per 32 values, and the products computed with `dp4a`: a tiled GEMM for prefill (3.1-3.9 TOPS on the T550,
        2-2.7 times exllama) and a GEMV for up to 8 rows (at the memory bandwidth). The activations are quantized with
        8 values per thread and 16-byte loads (2026-12-08; 0.16 instead of 0.28 ms for 2176 x 2048 on the T550,
        ~86 GB/s, bit-identical). Rows of 2-16 blocks of 32 values (K = 64-512) take a GEMV that gives each lane one
        (row, block) pair (`gemv_smallk_kernel`, 2026-12-12, `AGX_GEMV_SMALLK_P` rows per lane, default 2, 0 for the
        old kernel), as the general one leaves 32 - K / 32 lanes of a warp idle: Qwen4's hyper-connection up
        projection (8192 x 256) 52.9 -> 31.7 us on the MX150, its shared experts' down projection (2048 x 512) 21.0 ->
        17.4 us, bit-identical ([`../vllm-t480`](../vllm-t480/changelog.md#decode-kernels-2026-12-12)).
      - `VLLM_CUDA_CORE_ATTN=1`: attention over the `int8_per_token_head` KV cache on CUDA cores
        (`v1/attention/ops/attn_i8.py` and `.cu`), called by `unified_attention()` of the Triton backend for FP16
        queries, head size 256 or 512 and causal attention with an optional sliding window, and the Triton kernel
        otherwise: `dp4a` for Q K^T, FP32 for P V, an online softmax, and 16 key segments with a combining kernel for
        decoding. Prefill (2026-11-29): the K words in registers for all query rows of a thread, P V with half2 FMAs
        (twice the FP32 rate on Turing) on V as exact FP16 integers, summed in FP16 within a tile of 32 keys and in
        FP32 across tiles, and 8-byte loads of K and V: 1.4 times as fast for a 2048-token chunk of Gemma 4 26B-A4B's
        full-attention layers, with the same error against an FP32 reference (~1 %, from the int8 Q). On Turing
        (2026-12-03), P V of the prefill variant uses `dp4a` instead (P as uint8 per row and tile with the V scale
        folded in, V transposed to words of 4 keys in registers, int32 sums per tile), and Q K^T converts its partial
        sums to float without I2F: 1.26-1.37 times as fast for Gemma 4's prefill (2k-64k tokens), with the same error
        against an FP32 reference (0.0113 vs. 0.0112; `-DPV_DP4A=0` restores the half2 FMAs). End to end, E4B's prompts
        5-8 % faster (4096 tokens to 64k), E2B's 1-3 %. 4-20 times as fast as the Triton kernel on the T550. Single-token decode steps use a variant with
        8-row tiles, P V split over the keys and two blocks per SM (1.3-2.6 times as fast as the general kernel,
        identical outputs). Batches of several sequences (a block finds its sequence by binary search in
        `cu_seqlens_q`, as the Triton kernel does) were checked against a PyTorch reference (mixed decode and prefill
        lengths, with and without key segments and sliding window), and run in the 26B-A4B configuration
        (`max-num-seqs: 4`).
      - `VLLM_CUDA_CORE_TOWER=1` (2026-12-04): Gemma 4's vision and audio towers on the CUDA cores
        (`model_executor/models/cc_tower.py` and `cc_gemm.cu`, called by `gemma4_mm.py`). cuBLAS ran their FP16 GEMMs
        at 0.37 TFLOPS on the T550 (FP32: 0.48), whose CUDA cores sustain 3.2 TFLOPS of FP32 FMAs: the towers' vLLM
        linear layers now use a register-blocked GEMM with FP16 inputs and FP32 sums (128 x 128 tiles, 8 x 8 outputs
        per thread; 1.6-1.8 TFLOPS, 4.4-4.8 times cuBLAS, the same error), and the SDPA attention of transformers'
        towers runs in FP32 (1.0 vs. 0.42 TFLOPS; registered with the SDPA masks, as other names get another mask
        format). Gemma 4 26B-A4B's vision tower for a 1280x960 image: 2.9 instead of 9.6 s, the same error against an
        FP32 reference. Weight quantization was no alternative: q4_0 or int8 weights with int8 activations per 32
        values (the dp4a kernels) gave the tower's outputs 13-35 % relative error instead of 1-3 %, as its
        activations have outliers.
      - `VLLM_CUDA_CORE_LINEAR` (2026-12-08; `1`, or a comma-separated list of model types, e.g. `qwen4_exp_text` in
        [`../vllm-t550/docker-compose.yml`](../vllm-t550/docker-compose.yml)): the model's remaining unquantized FP16
        linear layers on the GPU (Qwen4's router, indexer and Gated DeltaNet a/b projections) on the same `cc_gemm` for
        prefill batches where it beats cuBLAS on the T550 (128+ rows and 128+ columns, or 512+ rows and 32+ columns;
        set in `model_loader/utils.py` after the weights are processed, `PrefillCudaCoreLinearMethod` in
        `cc_tower.py`). For 2176 rows and K 2048: 2.3 instead of 16.2 ms for 640 columns, 3.3 instead of 7.3 ms for
        256, 0.7 instead of 1.9 ms for 64. Decode and narrower layers keep cuBLAS (1 column: 0.11 vs. 0.85 ms).
      - Batches of up to 4 rows (decode) on `cc_gemv` of the same file (2026-12-10): a warp per output column, 16-byte
        loads, FP32 sums. One row: 13 instead of 17 us for Qwen4's router (256 x 2048), 4.7 instead of 10.4 us for 64
        columns, 1.05 times cuBLAS from 640 columns on; 2-4 rows 9-15 times as fast, as cuBLAS ran them at ~5 GB/s.
      - With `VLLM_DP4A_W4A8=1` also int4 MoE experts with a group size of 32 (added on 2026-11-28 for Gemma 4
        26B-A4B on the T550): a DP4A backend in `model_executor/layers/fused_moe/oracle/int_wna16.py`, selected before
        Marlin and Triton, repacks the compressed-tensors experts into q4_0 blocks, and `Dp4aWNA16Experts`
        (`fused_moe/experts/dp4a_moe.py`) runs them with a GEMV (up to 16 tokens) or a GEMM. With the experts in
        pinned RAM (UVA), the kernels copy them to VRAM with the copy engines instead of reading them over PCIe:
        decode steps of up to 4 tokens copy the selected experts of each layer (one host sync per layer, so no CUDA
        graphs; during a capture the zero-copy GEMV is used), prefill copies all experts in double-buffered groups
        of 8, overlapped with the GEMMs. Zero-copy reads by kernels drop from ~6 to ~3.5-4 GB/s once more than ~8 GiB
        are pinned, copies do not (see
        [`../vllm-t550/changelog.md`](../vllm-t550/changelog.md#gemma-4-26b-a4b-qat-2026-11-28)). The dense kernel now
        takes input features that are multiples of 64 instead of 128 (the shared MLP of 26B-A4B has K = 2112).
        Since 2026-11-29, the second GEMM adds the top-k results of each token atomically in FP32, instead of writing
        them for `moe_sum`, and `workspace_shapes` reserves only what the kernels use: 69 instead of 184 MB for a
        2048-token prefill chunk of 26B-A4B (same results within the FP16 rounding of the old path).
        Since 2026-12-12, the first GEMM of a prefill chunk that has no CPU share computes `silu(gate) * up` in its
        epilogue (`silu_mul` of `dp4a_w4a8_moe`, `VLLM_DP4A_MOE_SILU_MUL`, default 1): each block's 64 weight rows are
        32 gate rows and the 32 up rows of the same columns, so the [tokens x top-k, 2 x intermediate] FP16 buffer and
        the activation kernel go, and `workspace_shapes` shrinks by that buffer (51 MiB for a 3264-token chunk of
        Qwen4-35B-A3B). The same roundings as vLLM's `silu_and_mul` of the FP16 output (1 in ~400000 values one FP16
        ulp apart, from another `exp`), and 2-3 % faster than the GEMM and the activation kernel
        ([`../vllm-t480`](../vllm-t480/changelog.md#3264-token-prefill-chunks-2026-12-12)).
      - `VLLM_DP4A_CPU_MOE=1` (2026-11-28): decode steps of up to 4 tokens compute the selected experts in pinned host
        memory on the CPU instead (`dp4a_w4a8_cpu.cpp`, compiled with `-march=native`: q4_0 x q8_0 with AVX-VNNI or
        AVX2, a thread pool of `VLLM_DP4A_CPU_MOE_THREADS`, default 4, waiting with `umwait` where available), as
        llama.cpp does: the CPU of the T550 laptop reads RAM 6 times as fast as its PCIe x4 link carries it. The
        inputs and the result pass through a mailbox in mapped pinned memory, written and polled by two small
        kernels, so there are no host syncs and a decode step can be captured in one CUDA graph
        (`FULL_DECODE_ONLY`). Gemma 4 26B-A4B on the T550: chat 13.7 instead of 5.2 t/s (llama.cpp: 6.2-7.9).
        Since 2026-11-30, prefills of up to `VLLM_DP4A_CPU_MOE_MAX_TOKENS` tokens (default 512) split each layer's
        experts instead of copying all of them over PCIe: the GPU copies and computes experts `[0, n_g)` (the staged
        GEMM's `e_hi`) while the CPU computes the rest with a batched variant of the kernel, and the extension picks
        `n_g` per layer from the measured speeds of both sides and the recent load of the layer's experts
        (`VLLM_DP4A_CPU_MOE_SPLIT=0`: prefills of up to 96 tokens wholly on the CPU instead). On the T550, the first
        token of a 15-488-token prompt after 0.2-2.4 instead of 0.5-2.6 s (`../agx_ai/vllm/bench_dp4a_cpu_moe.py`
        compares the paths offline).
        `VLLM_DP4A_CPU_MOE_GPU_SLOTS=g` (2026-12-10, default 0, not used in any configuration): decode steps of
        experts in pinned RAM compute the first g selected experts of each token on the GPU, reading them from the
        pinned RAM over PCIe (zero-copy), while the CPU computes the others (`w4a8_moe_cpu_post`/`_wait` with
        `slot_lo`, `_apply_slot_split` in `dp4a_moe.py`; capturable). Qwen4-35B-A3B on the T550: 0.33 ms per expert
        on the GPU (5.4 GB/s); 31 layers in a CUDA graph offline 2-14 % faster with g = 1 (g = 2 slower), but in the
        server decode stayed within the variation between runs
        ([`../vllm-t550/changelog.md`](../vllm-t550/changelog.md#decode-steps-without-host-syncs-2026-12-10)).
        Since 2026-12-13, a decode step's experts run in one call of the thread pool without a barrier between the
        gate_up and the down projections (`VLLM_DP4A_CPU_MOE_PIPELINE=0`: the two calls before): each expert's down
        items, of 128 contiguous rows, follow its gate_up items `VLLM_DP4A_CPU_MOE_PIPELINE_LAG` experts later
        (default 6) and wait only for them, and the thread ending a chunk of rows sums the slots' outputs;
        bit-identical. Qwen4-35B-A3B on the T550: a MoE layer 7-9 % faster offline, decode 3 % faster
        ([`../vllm-t550/changelog.md`](../vllm-t550/changelog.md#the-cpu-experts-without-the-barrier-2026-12-13)).
        Since 2026-12-22, a decode step of one token runs its routing in the kernel that posts the call to the CPU
        (`w4a8_moe_cpu_routed`, called by `runner/moe_runner.py` through `Dp4aWNA16Experts.routed_decode`;
        `VLLM_DP4A_CPU_MOE_ROUTE=0`: cuBLAS's GEMV, `topk_softmax` and the post in three): only for unquantized FP16
        routers of up to 256 experts with vLLM's softmax top-k. On the MX150 32 instead of 39 us per layer offline,
        without the post, and the same experts in 2000 of 2000 cases
        ([`../vllm-t480`](../vllm-t480/changelog.md#the-decode-routing-in-one-kernel-2026-12-22)). Not measured on the T550.
        For measurements: `VLLM_DP4A_CPU_MOE_STATS=FILE` writes how often each expert of each layer was selected
        (one line per layer, every 3000 calls), `VLLM_DP4A_CPU_MOE_PROFILE=N` the time of the phases (of the pipelined decode only the total).
        Since 2026-12-13, decode computes the gate and the up row of an expert in one loop and the down rows in pairs
        (`multi_row_dot`, bit-identical), and `VLLM_DP4A_CPU_MOE_PREFETCH=BYTES` (default 0, off; the T480 and the T550 use 1024)
        adds software prefetches that many bytes ahead in each weight row: the i7-8550U's L2 prefetcher stops at every
        4 KiB boundary. A MoE layer of Qwen4-35B-A3B on the T480 0.634 -> 0.585 ms with the pairs, 0.499 ms with the
        prefetches too (28 GB/s; a plain read of the RAM reaches 24-31 GB/s), chat +5 % in the server
        ([`../vllm-t480`](../vllm-t480/changelog.md#the-cpu-experts-kernel-2026-12-13)). On the T550's i7-1260P, 4 % less time
        per layer and chat +3 % ([`../vllm-t550`](../vllm-t550/changelog.md#the-cpu-experts-prefetches-2026-12-22)). If every 4 consecutive scales of each row of an expert
        tensor are equal (GPTQ's group 128 regrouped to 32, e.g. `convert_qwen4_gptq_dp4a.py`), decode reads a copy
        with one scale per 128 values (`compact_scales`, built on the first call; a quarter of the scales' RAM more,
        0.47 GiB for Qwen4-35B-A3B; `VLLM_DP4A_CPU_MOE_COMPACT_SCALES=0` turns it off): 8 % fewer bytes,
        bit-identical, chat +3 % on the T480
        ([`../vllm-t480`](../vllm-t480/changelog.md#the-cpu-experts-compact-scales-2026-12-13)), but no measurable gain in
        the server on the T550. Since 2026-12-23, `multi_row_dot` adds the products with `packs` and `madd` instead of
        `hadd` (bit-identical): on the i7-1260P 2.3 % less time per layer with compact scales, none with full ones
        ([`../vllm-t550`](../vllm-t550/changelog.md#the-gptq-checkpoint-of-qwen4-35b-a3b-2026-12-23-not-adopted)).
      - Gemma 4's dense MLP as the shared experts of its MoE layer (`model_executor/models/gemma4.py`, 2026-11-29),
        so that vLLM's MoE runner computes it on its auxiliary stream while the routed experts run, e.g. on the CPU:
        `VLLM_GEMMA4_SHARED_MLP=1/0`, by default on with `VLLM_DP4A_CPU_MOE=1`, not with tensor parallelism. Its
        norms then run inside the MoE layer's opaque custom op, outside `torch.compile`, so they use vLLM's CUDA
        RMSNorm kernel instead of the native implementation, whose FP32 temporaries took 110 MB more VRAM during
        prefill. 26B-A4B on the T550: chat 14.9 instead of 14.2 t/s, at 16k 14.5 instead of 14.1 t/s.
      - The switches, and those of the exllama changes below, are registered in `envs.py`, so that they are part of
        the `torch.compile` cache key: a graph compiled with exllama references its parameters, and was reused after
        switching to the dp4a kernel (`KeyError: 'qzeros'`).
    - KV cache pages of hybrid models whose page sizes are not multiples of each other
      (`v1/core/kv_cache_planning.py`, 2026-11-28): the smaller pages get a block size scaled by the integer part
      of the ratio, and only the remainder is padded. Gemma 4 26B-A4B with an int8 KV cache has sliding-window pages
      2.016 times the size of its full-attention pages, which upstream padded to twice their size: 10.4 instead of
      20.8 KB per token of context on the T550. Affects only models that were padded before (they get more KV
      cache; their full-attention layers a larger block size).
    - Triton attention on sm_75 with head size 512 (Gemma 4's global layers) uses KV tiles of 16 tokens and one
      pipeline stage (`triton_unified_attention.py`): the default tiles need 96 KiB of shared memory, Turing has
      64 KiB (`OutOfResources`). With `VLLM_CUDA_CORE_ATTN=1`, Gemma 4 no longer uses the Triton kernel on the T550.
    - The exllama (GPTQ) kernel (`model_executor/kernels/linear/mixed_precision/exllama.py`), which the T550 used
      instead of Marlin (`VLLM_DISABLED_KERNELS=MarlinLinearKernel`; Marlin relies on tensor cores) before the dp4a
      kernel, and used for E2B's int8 lm_head until 2026-12-02 (now int4, on the dp4a kernel):
      - Layers whose K x N FP16 dequantization scratch would exceed `VLLM_EXLLAMA_MAX_SCRATCH_MB` (default 512) are
        split into column chunks (ported from `vllm-gfx906.patch` of [`../vllm-radeon-vii`](../vllm-radeon-vii)).
        Gemma 4's lm_head would need 1.3 GiB.
      - `VLLM_EXLLAMA_ROW_CHUNK=N` (off by default) splits the input into chunks of N rows, as the kernel
        dequantizes the weights and calls cuBLAS above 50 rows, whose FP16 GEMM is slow without tensor cores
        (~0.4 TFLOPS on the T550). With 50: prompt processing 119 instead of 65 t/s (E2B). A
        `torch.library.custom_op`, as a Python split fails under `torch.compile`. Column-chunked layers are not
        split into rows: on the T550, that is only the lm_head, which gets one row per sequence (plus the drafts)
        even during prefill, as vLLM computes only the logits it samples.
  - Gemma 4 E2B and 26B-A4B QAT on the 2 GB NVIDIA GeForce MX150 (Pascal GP108, sm_61) of
    [`../vllm-t480`](../vllm-t480), added on 2026-11-30, in the image built there. Inactive on the other GPUs unless
    noted:
    - The compressed-tensors checkpoints are accepted from compute capability 6.0 (`compressed_tensors.py` and the
      W4A16 scheme, before 7.0 and 7.5): vLLM's kernel selection checks each kernel's own minimum (dp4a sm_61,
      exllama sm_60, Marlin sm_75).
    - The embeddings listed in `cpu-offload-params` are created directly in pinned host memory with the UVA backend
      (`creates_on_host` of `offloader/uva.py`, used by `gemma4.py`), instead of on the GPU and then offloaded: E2B's
      per-layer embedding (2.2 GiB in int8) did not fit on the 2 GB GPU even for that moment. Also on the T550, where
      the embeddings no longer pass through the GPU.
    - The RoPE tables of the plain RoPE types (`default`, with mrope since 2026-12-06, and Gemma 4's `proportional`) have
      `max-model-len` rows instead of one per trained position (`rotary_embedding/__init__.py`, for all models):
      131072 for Gemma 4, 140 MiB for E2B, and the MTP drafter computed its own in FP32 (256 MiB at once), which
      `hf-overrides` does not reach.
    - Gemma 4's MTP drafter passes its lm_head to the offloader (`gemma4_mtp.py`), so that `lm_head` in
      `cpu-offload-params` puts it in pinned RAM: it uses only the ~4096 rows of the selected token clusters per draft
      step, so E2B's (128 MiB) costs ~3 % of the generation speed there.
    - The dp4a kernel repacks weight matrices larger than 64 MiB in host memory after freeing their GPU copy
      (`dp4a_w4a8.py`, for all GPUs): 26B-A4B's int4 lm_head (0.35 GiB) did not fit on the GPU twice.
    - The CUDA-core attention computes P V in FP32 instead of half2 when compiled for sm < 70 (the GeForce Pascal
      GPUs run FP16 arithmetic at 1/64 of the FP32 rate: 8-11 times as fast there), and uses tiles of 16 keys for head
      size 512 when the GPU has less shared memory per block than the 55.75 KiB of the 32-key tiles (Pascal: 48 KiB).
      On such GPUs (2026-12-01), its prefill variant is compiled for two blocks per SM instead of one (the 96 KiB of
      shared memory per SM hold two): 1.3 times as fast, bit-identical outputs; E2B's prompt processing +8-18 % at
      6.4k-32k tokens, generation at depth +5-12 % (the MTP verification), 26B-A4B's prompt processing +3-7 %.
    - The fused input normalization of the multimodal encoders (`layers/fusion/mm_input_norm.py`) uses its PyTorch
      reference on GPUs older than sm_70 (2026-12-03): its Triton kernel loads and stores with `evict_first`, which
      ptxas refuses for sm_61, so Gemma 4's towers on the GPU (`GEMMA4_VISION_DEVICE=gpu`) failed at the first image.
  - Qwen3.6-35B-A3B on the same GPU (2026-12-01), see [`../vllm-t480`](../vllm-t480/changelog.md#qwen36-35b-a3b-2026-12-01-to-2026-12-03):
    - `models/qwen3_5/__init__.py` gives GPUs older than sm_75 the previous implementation of Qwen3.5/3.6
      (`model_executor/models/qwen3_5.py`), as the new NVIDIA one calls FlashInfer kernels (`gemma_rmsnorm`) that need
      sm_75.
    - Both implementations create the token embedding in pinned host memory with UVA offloading and
      `cpu-offload-params: [embed_tokens]` (as Gemma 4 does), instead of on the GPU.
    - `VLLM_GDN_RECURRENT_PREFILL=1`: the prefill of the Gated DeltaNet layers as a recurrence on CUDA cores
      (`model_executor/layers/mamba/ops/gdn_rec.py` and `.cu`, [`../agx_ai/vllm/patches/gdn_rec.py`](../agx_ai/vllm/patches/gdn_rec.py)),
      called by the FLA backend of `ChunkGatedDeltaRule` (`qwen_gdn_linear_attn.py`) for FP16, head sizes 128 and
      normalized q and k, writing into the layer's output buffer. FLA's chunked Triton kernels are built from
      `tl.dot`, which runs as FMA loops on GPUs without tensor cores (~18 GFLOPS on the MX150, ~200 tokens/s for the
      30 layers, and ~12 min of autotuning on the first start); the recurrence keeps each head's state in FP32
      registers (a value column per 4 threads, the decay applied lazily): 3130 tokens/s in the server, and a final
      state ~2000 times as exact as FLA's against an FP32 reference.
    - The dp4a MoE GEMM takes 64-row tiles up to 256 rows per expert on GPUs older than sm_70 (`moe_block_size` in
      `dp4a_w4a8.py`; 48 elsewhere): with 256 experts, the 128-row tiles were half padding, and per padded row the
      64-row ones are faster on Pascal (1.17 vs. 0.85 TOPS). Prompt processing +17 % for Qwen3.6-35B-A3B.
    - A smaller activation peak of a prefill chunk (2026-12-03), for all GPUs: with `VLLM_GDN_RECURRENT_PREFILL=1`,
      FP16 and head size 128 (not with FlashInfer or speculative decoding), `fused_post_conv_prep` normalizes q and k
      in place in the convolution's output and leaves v there, instead of writing copies of all three (16 KB per
      token for Qwen3.6-35B-A3B; `fused_gdn_prefill_post_conv.py`, `qwen_gdn_linear_attn.py`; the recurrent kernel
      takes the token strides). `Qwen3NextAttention` copies v out of the q/gate/k/v projection and frees the projection
      before the attention for chunks of more than 256 tokens (`qwen3_next.py`), where only the v slice had kept all of
      it alive (17 KB per token). Qwen3.6-35B-A3B on the MX150: peak 1921 instead of 1941 MiB with 2176-token chunks,
      the same speed, mean KLD 0.001 (a third of the noise floor).
  - Qwen4-35B-A3B (vLLM's Qwen4Exp, `models/qwen4_exp`) on the same GPU (2026-12-05), see
    [`../vllm-t480`](../vllm-t480/changelog.md#qwen4-35b-a3b-2026-12-05-to-2026-12-14):
    - FP16 in the QSA attention and its indexer (`nvidia/qsa.py`, `nvidia/qsa_indexer.py`, `common/qsa_indexer.py`,
      `nvidia/ops/qsa.py`), which accepted only BF16 activations and a BF16 or FP8 KV cache: the queries, the
      indexer's activations and its key cache now take the model's dtype. On GPUs older than sm_75, the indexer's
      RMSNorm is PyTorch's in FP32 instead of FlashInfer's `gemma_rmsnorm`.
    - Smaller Triton tiles on GPUs older than sm_80 (`nvidia/ops/qsa.py`: `BLOCK_N` at most 32;
      `nvidia/ops/qsa_indexer.py`: `TILE_R` 8, one stage, 4 warps, `BLOCK_N` 32), whose 48 KiB (Pascal) or 64 KiB
      (Turing, since 2026-12-06) of shared memory per block held neither kernel's tiles (72-160 KiB).
    - The hyper-connection projections (`nvidia/hyperconnection.py`, created by `nvidia/model.py`) take the checkpoint's
      quantization config when it is compressed-tensors (`_ct_quant_config`) and the model's dtype instead of BF16; with
      it, the low-rank projection (256 + 4 outputs) is padded to 320 instead of 272 columns (a multiple of 64 for the
      dp4a kernel; else it fell back to exllama, half2 on Pascal), and the optional fused paths (`_use_hc_down_silu`,
      `_use_hc_up_gate_mix`) check that their unquantized weights exist. The token embedding takes the quantization
      config too (an int4 embedding in pinned RAM). BF16 checkpoints are unchanged.
  - The KV cache in pinned host memory (2026-12-06), for all models and CUDA GPUs, with `additional-config:
    {"kv_cache_host": true}` (`v1/worker/gpu/attn_utils.py`): the one backing buffer of the KV cache (and of the
    Gated DeltaNet states of hybrid models) is allocated with `empty_pinned` and mapped into the GPU (UVA) instead of
    in VRAM, so that the kernels read and write it over PCIe. Worth it where little of the cache is read per token:
    Qwen4's QSA attention reads only the keys that its indexer selects (2048), the indexer its compressed keys (a
    quarter of the tokens), and the Gated DeltaNet states are fixed in size. Qwen4-35B-A3B on the MX150: 131072
    tokens in 1.7 GB of RAM instead of 8192 in 215 MB of VRAM, at 17-20 % slower generation
    ([`../vllm-t480`](../vllm-t480/changelog.md#context-in-ram-2026-12-06)). Not for dense attention, which reads the whole
    cache every token. Off by default.
  - Qwen4-35B-A3B on the T550 (Turing, 4 GB, 2026-12-06), see
    [`../vllm-t550`](../vllm-t550/changelog.md#qwen4-35b-a3b-2026-12-06):
    - `VLLM_UVA_PIN_MAX_GB` (`model_executor/offloader/uva.py`): at most this many GiB of the UVA-offloaded modules in
      pinned RAM; the modules past it stay in pageable RAM as CPU tensors (`_vllm_host_pageable`, kept pageable by the
      re-offloading of `model_loader/utils.py`). Windows lets the WSL 2 VM pin only ~15 GiB in all (16 GiB failed),
      less than Qwen4's int4 experts (16.9 GiB). Unset: everything pinned, as before.
    - The dp4a MoE of experts in pageable RAM ([`../agx_ai/vllm/patches/dp4a_moe.py`](../agx_ai/vllm/patches/dp4a_moe.py)):
      decode and batches of up to `VLLM_DP4A_PAGEABLE_GPU_MIN_TOKENS` tokens (default 256) on the CPU
      (`dp4a_w4a8_cpu.cpp` takes CPU tensors too), larger ones on the GPU with the experts copied in groups of 32 into
      two shared buffers (the other groups' expert ids point past the group, which the GEMM skips) and the results
      summed in FP32. Since 2026-12-08, a side stream copies the next group while the current one is computed
      (`VLLM_DP4A_PAGEABLE_OVERLAP`, default 1): in a profile of a 4352-token prefill, 1.0 of the 2.0 s of pageable
      copies ran under the GEMMs.
    - The QSA prefill kernel (`nvidia/ops/qsa.py`) with 8 warps per program on sm_75 for more than 2048 programs: with
      one warp, its 16 query rows x 256 dimensions spilled; a 2048-token chunk 5.7 times as fast (2.38 -> 0.42 s),
      identical outputs.
    - `gdn_rec.cu` includes `c10/cuda/CUDAStream.h` instead of `ATen/cuda/CUDAContext.h`, which needs `cusparse.h`
      (missing when the extension is compiled at runtime in the image).
    - Internal prefill checkpoints of the recurrent Gated DeltaNet prefill (2026-12-08,
      `VLLM_GDN_RECURRENT_PREFILL_CHECKPOINTS`, default 1 with `VLLM_GDN_RECURRENT_PREFILL=1`): with prefix caching,
      hybrid models cache their recurrent states at block boundaries (`mamba_cache_mode` 'align'), and the scheduler
      ends a prefill chunk at the last boundary before the end of the prompt to store that state, unless every Mamba
      layer can emit it from within a chunk, which in v0.34 only FlashInfer's GDN prefill does (Hopper and newer).
      `gdn_rec.cu` now also writes the state after a given number of tokens of each sequence, and the GDN layer
      (`qwen_gdn_linear_attn.py`) declares a checkpoint alignment of 1 and hands those states to vLLM's
      `MambaPrefillCheckpointExporter` with the convolution windows (Qwen4's PLE short convolution already supports
      it). For about half of all prompt lengths, the prompt takes one chunk less: on the T550, where each chunk copies
      all experts over PCIe, a 4096-token prompt in 2 instead of 3 chunks (pp 4096 +16 %). The checkpoint states are
      bit-identical to the final states of the prefixes, and a prompt continued from a checkpoint matches its cold
      computation as closely as with vLLM's split (top-5 logprobs of the first token 0.31 and 0.10 apart, against
      0.65 and 0.15 with the split). The checkpoint takes a mamba block more per request (~31 MiB of the KV cache
      for Qwen4), and its 2 MiB buffer is not from vLLM's workspace: reserving the workspace in the warmup kept
      ~490 MiB more VRAM after it.
  - A copy of the running request's Gated DeltaNet states on the GPU when the KV cache is in pinned host memory
    (2026-12-06, `model_executor/layers/mamba/ops/gdn_state_cache.py` from
    [`../agx_ai/vllm/patches/gdn_state_cache.py`](../agx_ai/vllm/patches/gdn_state_cache.py), hooked into
    `mamba/gdn/qwen_gdn_linear_attn.py` and `v1/worker/gpu/model_states/mamba_hybrid.py`): with `kv_cache_host`, one
    sequence (`max-num-seqs: 1`) and no speculative decoding, the packed decode kernel of each Gated DeltaNet layer
    reads and writes a GPU copy of the state (one per layer, 1 MiB each for Qwen4-35B-A3B in FP16) instead of the
    one in RAM, inside the CUDA graph: the copy is filled from RAM when the request's state block changes, and written
    back before a prefill, a new request, or a block boundary of prefix caching ("align" mode) that copies the state
    to another block. Qwen4-35B-A3B on the MX150: chat 10.6-11.0 instead of 8.6-9.1 t/s for 30 MiB of VRAM
    ([`../vllm-t480`](../vllm-t480/changelog.md#the-gated-deltanet-states-on-the-gpu-2026-12-06)). Off with
    `additional-config: {"gdn_state_cache": false}`. Since 2026-12-12 also the convolution states (`kind="conv"`, 1.4
    MiB for Qwen4's 30 layers; their block view may be transposed, so the copy keeps the host's strides): the decode
    convolution 8.7 instead of 36 us per layer on the MX150
    ([`../vllm-t480`](../vllm-t480/changelog.md#decode-kernels-2026-12-12)).
  - Qwen4Exp's QSA prefill with the KV cache in pinned host memory (2026-12-06, `models/qwen4_exp/nvidia/ops/qsa.py`,
    `nvidia/qsa.py`): with `kv_cache_host`, a prefill chunk copies its requests' pages of each QSA layer to a temporary
    GPU tensor in one gather (`agx_stage_host_kv`, the last of the first `cdiv(max_seq_len, page)` pages of each block
    table row, without a host sync, up to `VLLM_QSA_STAGE_MAX_MB`, default 64; the CUDA-core kernel below reads the
    other pages from RAM, Triton's kernel gets a copy only if all pages fit) and the kernel reads them there, instead of each
    query gathering its 2048 selected rows over PCIe (Qwen4-35B-A3B on the MX150: 1.35 s per layer and 1024-token
    chunk from RAM). Prompts 57 instead of 42-44 t/s.
  - Qwen4Exp's QSA prefill on CUDA cores below sm_70 and on Turing without tensor cores (2026-12-06, `v1/attention/ops/qsa_cc.py` and `qsa_cc.cu` from
    [`../agx_ai/vllm/patches/qsa_cc.py`](../agx_ai/vllm/patches/qsa_cc.py) and [`patches/qsa_cc.cu`](patches/qsa_cc.cu),
    called by `qsa_sparse_paged_attention`): one warp per query row and KV head, FP32 registers, the FP8 bytes decoded
    through FP16 bit operations, for an FP8 cache, head size 256, 8 query heads per KV head and at least 16 rows
    (decode keeps Triton's split-K kernel). Triton's `tl.dot` runs as FMA loops on Pascal: 440 instead of 96 ms per
    layer for 1024 rows on the MX150. With the pages on the GPU and 2048-token chunks, Qwen4-35B-A3B's prompts at 81
    t/s (6.4-32k) and 72 t/s (129.5k) instead of 42-44 ([`../vllm-t480`](../vllm-t480/changelog.md#qsa-prefill-the-pages-on-the-gpu-and-a-cuda-core-kernel-2026-12-06)).
    `VLLM_QSA_CUDA_CORE=0` turns it off. Since 2026-12-08 also on the Turing GPUs without tensor cores (GTX 16x0,
    MX450/550, T400-T1200, matched by name; `VLLM_QSA_CUDA_CORE=2` forces it), where Triton's 8-warp kernel took 410
    instead of 62 ms per layer for a 2176-token chunk. There a variant with two warps per row and KV head (4 query
    heads each, half the registers, twice the warps per SM) and half2 products for Q K^T and P V (FP16 runs at twice
    the FP32 rate on sm_70+; scores, softmax and accumulators in FP32) takes 55 ms (`VLLM_QSA_CC_VARIANT`: bit 0
    half2, bit 1 two warps, bit 2 prefetching the next tile, which spilled; default 3 on sm_70+, 0 below). Outputs
    within 1e-4 of Triton's. NVFP4 rows have the half2 variants since 2026-12-23 (97 instead of 114 ms per layer for
    3264 tokens). Since 2026-12-22 also in decode (up to 15 rows, also in CUDA graphs), with FP8 on sm_70+
    and with NVFP4 on all these GPUs: the keys of a row split over 8-32 warps (`VLLM_QSA_CC_SPLITS`), whose sums
    `qsa_merge_kernel` adds. One row over 2048 keys on the T550: 0.044 ms, Triton with FP8 0.167 ms, the unsplit kernel
    with NVFP4 0.66 ms ([`../vllm-t550/changelog.md`](../vllm-t550/changelog.md#nvfp4-kv-cache-2026-12-22)).
  - Qwen4Exp's QSA indexer prefill on CUDA cores below sm_70 (2026-12-07, `qsa_idx_logits` in
    [`patches/qsa_cc.cu`](patches/qsa_cc.cu), `index_logits` and `stage_index_keys` in
    [`../agx_ai/vllm/patches/qsa_cc.py`](../agx_ai/vllm/patches/qsa_cc.py), called by `qsa_select_paged_prefill` in
    `models/qwen4_exp/nvidia/ops/qsa_indexer.py`): the scores sum_h relu(q_h . k) of each prefill row and visible
    compressed block in FP32, 64 x 64 tiles, from the requests' compressed keys copied to the GPU once per call (Triton's
    kernel, `tl.dot` as FMA loops with 8-row tiles on Pascal, read every key again for every 8 rows, from RAM with
    `kv_cache_host`). Qwen4-35B-A3B on the MX150, per layer and 2048-token chunk: 163 -> 21 ms at 30k tokens, 519 -> 67
    ms at 98k (~790 GFLOPS), outputs equal within 1e-7. `VLLM_QSA_INDEX_CUDA_CORE=0` turns it off.
  - Qwen4Exp's QSA decode attention on the CPU with the KV cache in pinned host memory (2026-12-07,
    `models/qwen4_exp/nvidia/qsa.py` `_agx_decode_cpu`, `qsa_indexer.py` `agx_prepare_only`; the CPU side in
    [`patches/dp4a_w4a8_cpu.cpp`](patches/dp4a_w4a8_cpu.cpp) `qsa_decode_cpu`, the post kernel `cpu_call_post` in
    [`patches/dp4a_w4a8.cu`](patches/dp4a_w4a8.cu)): with `kv_cache_host`, the CPU MoE (`VLLM_DP4A_CPU_MOE=1`), an FP8
    cache stored as bytes (below sm_89), no speculative decoding and one query row, the GPU only prepares the queries
    and writes the caches, and the CPU computes the rest of the layer's attention through the CPU MoE's mailbox
    (inside the CUDA graph): the indexer's scores of all visible compressed blocks (sum over its heads of relu(q.k),
    AVX2), the top 512 blocks (a histogram of the scores' bits, then `nth_element` within the threshold's bin), their
    tokens and the open group's tail, and the sparse attention over them (FP8 decoded as `qsa_cc.cu`, softmax in exp2
    units, P V four tokens at a time, denormals flushed). The GPU would read the compressed keys (256 bytes per 4
    tokens) and the selected K/V rows over PCIe; the CPU reads RAM several times as fast and waits for the next MoE
    layer anyway. Per layer on the T480 (MX150 over PCIe 3.0 x4, i7-8550U): 0.98 -> 0.57 ms at 6.4k tokens, 1.50 ->
    0.77 ms at 32k, 2.88 -> 1.23 ms at 100k, outputs equal within FP16 rounding. `VLLM_QSA_CPU_DECODE=0` keeps it on
    the GPU.
  - Qwen4-35B-A3B's MTP drafter with experts and embeddings in pinned RAM (2026-12-06, for all GPUs): the drafter
    shares the target's embedding and lm_head instead of creating its own (`models/qwen4_exp/nvidia/mtp.py`, as
    [`v0.36.patch`](v0.36.patch)), remaps the compressed-tensors `ignore`
    list of its quantization config to vLLM's module names, passes its layers to the offloader, and builds its
    hyper-connection mixer in the model's dtype instead of BF16. Routed experts listed in `cpu-offload-params` are
    created directly in pinned RAM with the UVA backend (`fused_moe/routed_experts.py`, `offloader/uva.py`), and the
    dp4a repack writes host experts into pinned memory (`dp4a_moe.py`, `dp4a_w4a8.py`), so neither passes through the
    GPU. The RoPE cap to `max-model-len` rows covers mrope too (`rotary_embedding/__init__.py`): the drafter's table
    for 1M positions took 256 MiB. [`../agx_ai/vllm/convert_qwen4_gptq_dp4a.py`](../agx_ai/vllm/convert_qwen4_gptq_dp4a.py)
    `--mtp` adds the drafter to a converted checkpoint.
  - Qwen4Exp's PLE n-gram table on the SSD read with direct I/O (2026-12-09, `VLLM_PLE_DIRECT_IO=1`;
    `models/qwen4_exp/nvidia/ple_rows.py` and `ple_rows.cpp` from
    [`../agx_ai/vllm/patches/ple_rows.py`](../agx_ai/vllm/patches/ple_rows.py) and
    [`patches/ple_rows.cpp`](patches/ple_rows.cpp), called by `Qwen4ExpPLEDiskOffloadEmbedding.stage_rows` in
    `models/qwen4_exp/nvidia/ngram_embedding.py`): with `engram-config: {"disk_offload": true}`, vLLM reads each
    step's rows (16 per token) with one buffered `preadv` per row from Python, after `torch.unique`. Here one C++ call
    per plane looks the rows up in a direct-mapped cache (`VLLM_PLE_CACHE_MIB`, default 64), reads each distinct
    missing row once with `O_DIRECT` (its one or two 512-byte sectors) from up to `VLLM_PLE_THREADS` threads (32, at
    least `VLLM_PLE_ROWS_PER_THREAD` rows each, 4) and writes them into the step's host buffer, holding the GIL for
    decode-sized calls (`VLLM_PLE_GIL_ROWS`, 256). Without `O_DIRECT` (or with `VLLM_PLE_BUFFERED=1`, e.g. on ZFS, whose ARC
    then caches the records), buffered `pread` with `POSIX_FADV_RANDOM`. HyperQwen's image of
    [`../vllm-rtx-a4000-hyperqwen-qwen4`](../vllm-rtx-a4000-hyperqwen-qwen4/README.md#the-threaded-reader-2026-12-18) uses it too. On the
    T550: the rows of a 2176-token prefill chunk in 0.23 instead of 1.04 s, of a decode step in 4.0 instead of 4.5 ms,
    and the page cache no longer grows by the 128 KiB that each missing row read ahead
    ([`../vllm-t550/changelog.md`](../vllm-t550/changelog.md#the-n-gram-rows-2026-12-09)). The rows are identical to
    vLLM's reads (23k random ids, read and cached).
  - The same rows read while the GPU computes the layers before the PLE layer (2026-12-10, `VLLM_PLE_ASYNC_TOKENS`,
    default all steps, 0 for none; with `VLLM_PLE_DIRECT_IO=1`): `Qwen4ExpModel.forward` posts the step's n-gram ids
    (computed on the GPU) to an `AsyncStage` of `ple_rows.cpp` with a kernel of
    [`patches/ple_rows_gpu.cu`](patches/ple_rows_gpu.cu), a thread of the extension reads their rows into mapped
    pinned buffers (polling every `VLLM_PLE_ASYNC_POLL_US`, 100: under 1 % of a core), and a kernel before the PLE
    layer waits for them and copies them to the staging buffer (`Qwen4ExpNGramEmbedding.forward`).
    `Qwen4ExpModelState.prepare_inputs` (`models/qwen4_exp/nvidia/model_state.py`) then skips
    `stage_checkpoint_rows`, whose stream sync made the host wait for each step to finish before reading the next
    step's rows. Plain kernels, so a decode step stays one CUDA graph. Only block 0 of the wait kernel polls the
    mailbox over PCIe, which the expert copies of a prefill need. On the T550: decode 5 % faster (A/B in one server;
    decode with no rows at all, the upper bound, 6 %), prompts within the variation (A/B in one server)
    ([`../vllm-t550/changelog.md`](../vllm-t550/changelog.md#decode-steps-without-host-syncs-2026-12-10)).
  - VRAM for larger prefill chunks on a 2 GB GPU (2026-12-12, [`../vllm-t480`](../vllm-t480/changelog.md#3264-token-prefill-chunks-2026-12-12)):
    `hc_combine_norm` (`models/qwen4_exp/nvidia/ops/hc.py`) writes the combined hyper-connection streams over its
    residual input (each program reads its row's stream before writing it, and the callers replace the residual with
    the result; `VLLM_HC_COMBINE_INPLACE=0` for a new buffer): one [tokens, 4 x hidden] buffer less (51 MiB for 3264
    tokens). `VLLM_ROPE_CACHE_IN_RAM=1` keeps the QSA layers' RoPE table (`nvidia/qsa.py`; 16 MiB for 131072
    positions) in pinned RAM. Since 2026-12-22, the rows of a step's positions are gathered into a GPU tensor before the
    fused norm and RoPE kernel (`_project_qkv_gate`), which had read them over PCIe for each head and value (89 instead
    of 4 us per call in decode on the MX150).
  - A lower activation peak of Qwen4Exp's prefill chunks (2026-12-22, the same results;
    [`../vllm-t480`](../vllm-t480/changelog.md#vram-for-4352-token-prefill-chunks-2026-12-22)):
    `VLLM_QWEN4_SLICE_ROWS=N` (default 0, off) gives the QSA layers a top-k buffer of N rows (without speculative
    decoding and HiSparse, below sm_80), in which `Qwen4ExpQSAImpl.attend` expands the selection and attends slice by slice,
    and computes the PLE projections (`ple_layer.py`) and the
    hyper-connections' up projection and gates (`_up_gate_mix`) in slices of N rows. Always on in eager prefills: the QSA
    layers copy v and the indexer's part out of their projection and release it (`qsa.py`); the Gated DeltaNet layers
    keep only z of theirs after the recurrence; the layer with the PLE combines its streams in place and writes the
    PLE's result back into them (`model.py`); and the shared MoE workspace, if it is large enough as it is
    (`workspace_view` in `v1/worker/workspace.py`), takes the hyper-connections' norm, the PLE's output, the Gated
    DeltaNet's convolution output and then z (with `VLLM_GDN_RECURRENT_PREFILL=1`), and the QSA layers' query and gate
    (with `VLLM_ROPE_CACHE_IN_RAM=1`) or otherwise their copies of the KV pages, as nothing else uses it at that time.
  - Qwen4Exp's hyper-connection mix of a decode step in one kernel (2026-12-12, `VLLM_HC_UP_MIX`, default 1;
    `_agx_mix_decode` in `models/qwen4_exp/nvidia/hyperconnection.py`, `dp4a_hc_up_mix` of `dp4a_w4a8.py` and `.cu`):
    for one token with the dp4a int4 up projection (4 streams, low rank 256), `hc_silu`, the activation's quantization,
    the up projection and `hc_gate_mix` in one launch instead of four, with the same roundings (Triton's sigmoid as
    `ex2.approx` and `div.full`, the FP16 outputs, the mix's FMAs): bit-identical, 32.0 instead of 35.1-35.8 us per
    module on the MX150 (80 per token) ([`../vllm-t480`](../vllm-t480/changelog.md#decode-kernels-2026-12-12)).
  - Qwen4Exp's fused QSA prepare below sm_89 for FP16 models (2026-12-12, `VLLM_QSA_FUSED_PREPARE=1`, **default 0**;
    `models/qwen4_exp/nvidia/ops/qsa_prepare.py`, `qsa.py`, `qsa_indexer.py`): vLLM's one-launch prepare of the indexer
    and the main attention, with the roundings in the activation dtype instead of BF16, the main Q in FP16 and the FP8
    cache's uint8 storage written with bit operations (`_agx_e4m3_bits`, the same bytes as `reshape_and_cache_flash` for
    all finite FP16 values). 12.8 instead of ~136 us per layer on the MX150, but no measurable gain in the server and a
    few main-Q values one FP16 step apart (mean KLD 0.047), so off
    ([`../vllm-t480`](../vllm-t480/changelog.md#the-qsa-prepare-in-one-kernel-2026-12-12)).
- Less RAM in the API server and every process (2026-12-09, for all models,
  [`../vllm-t550/changelog.md`](../vllm-t550/changelog.md#ram-of-qwen4-35b-a3b-2026-12-09)):
  - The renderer loads the HF processor uncached (`renderers/hf.py`): it only reads its chat template, and the
    cached processor kept its own copy of the tokenizer for the life of the API server (57 MiB for Qwen4's 248k
    tokens). `VLLM_RENDERER_TOKENIZER_COPIES` sets the number of deep copies in the renderer's tokenizer pool (default
    `renderer_num_workers + 1`, 2); with 1, a call while the copy is in use makes a temporary one.
  - `VLLM_MALLOC_TRIM_INTERVAL` (seconds): every Python process returns the free memory inside glibc's heaps with
    `malloc_trim(0)` in a thread ([`../agx_ai/vllm/patches/malloc_trim.py`](../agx_ai/vllm/patches/malloc_trim.py),
    installed as `agx_malloc_trim` with a `.pth` file that imports it at startup, so no file of vLLM changes).
- v0.33.0 against v0.31.0, both images with the Qwen3.8-27B configuration of [`../vllm-rtx3090`](../vllm-rtx3090)
  measured back to back on 2026-11-11 with the GPU unlock (`--tests generation prompt chat depth --prompt-tokens 145000
  --depth 6400 32000 100000`): the same speed within the noise (prompt processing 1063 vs 1061 t/s at 145k, 1715 vs
  1701 t/s at 6.4k; generation 85.0 / 73.4 / 37.0 vs 83.8 / 69.4 / 39.8 t/s at 6.4k / 32k / 100k; chat 63.3 vs 64.6
  t/s), 8/8 correct answers, and a KV cache of 169449 instead of 168848 tokens.
- The [pth-flash-attn](https://github.com/noon-at-cgn/pth-flash-attn) kernel (v0.1.0, the commit that
  [HyperQwen](https://github.com/syv-ai/HyperQwen) vendors), added on 2026-10-26 on x86-64 only (built from its source
  by the [`Dockerfile`](Dockerfile) in ~1 min; under QEMU for ARM64 it would take long, and it has no kernels for the
  sm_90+ GPUs of the ARM64 machines). It is an attention backend plugin for an `int8_per_token_head` KV cache on
  sm_80/86/89, selected with `attention-backend: CUSTOM`, and for an MTP drafter also with `"attention_backend":
  "CUSTOM"` in the `speculative-config` (the drafter takes its backend from there). It serves causal attention with
  head size 256 and sliding-window or non-causal attention with head size 128 (e.g. Qwen3.5/3.8, DFlash2), and refuses
  the others at startup; vLLM never selects it on its own, so the other configurations are unchanged. With
  Qwen3.8-27B, MTP 2 and the native CPU KV offloading on the RTX 3090 of [`../vllm-rtx3090`](../vllm-rtx3090), it is
  much faster at long contexts than the patched Triton attention above: 69.1 instead of 40.5 t/s at 100k tokens of
  context, 80.4 instead of 66.7 t/s at 32k, and 794 instead of 544 t/s prompt processing at 100k (see
  [`../vllm-rtx3090-hyperqwen/README.md`](../vllm-rtx3090-hyperqwen/changelog.md#combining-the-optimizations)).


## Debugging and profiling

The image has `compute-sanitizer` (`/usr/local/cuda/bin`: memory and race checks of the CUDA kernels, e.g.
`--tool racecheck`), `gdb`, `cuda-gdb-minimal` and `perf` (Ubuntu's build in `/usr/local/bin`, which works on other
kernels too; under WSL 2 only with software events such as `cpu-clock`, as the VM has no hardware counters). Nsight
Systems and Nsight Compute are not in the image: mount them from the host's installation, which on Windows includes
their Linux binaries. `perf` and the CPU sampling of `nsys` need `perf_event_open`, which Docker allows only with the
`PERFMON` capability (no change of `kernel.perf_event_paranoid` is needed); `py-spy` and `gdb` need `SYS_PTRACE`. E.g.
under Docker Desktop (Git Bash: `MSYS_NO_PATHCONV=1`), tested on the T550 (2026-12-12):

```sh
docker run --rm -it --gpus all --cap-add PERFMON --cap-add SYS_PTRACE \
    -v "C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.5.2:/opt/nsight-systems:ro" \
    -v "C:/Program Files/NVIDIA Corporation/Nsight Compute 2026.4.0:/opt/nsight-compute:ro" \
    --entrypoint bash ghcr.io/agenttix/agx-ai/vllm:v0.35
# In the container:
/opt/nsight-systems/target-linux-x64/nsys status --environment
/opt/nsight-compute/target/linux-desktop-glibc_2_11_3-x64/ncu --version
```

`nsys` must be run from its `target-linux-x64` directory (mount the whole installation, not that directory alone).
On a Linux host, mount e.g. `/opt/nvidia/nsight-systems/<version>` the same way. The Compose files add neither the
capabilities nor the mounts: add them for a profiling session only. Nsight Compute's GPU counters under WSL 2 also
need "Allow access to the GPU performance counters to all users" in the NVIDIA Control Panel.


## Checkpoint scripts

Gemma 4 QAT checkpoints for vLLM, built locally into `~/.cache/vllm-models` and mounted as `/models` by the Docker
Compose configurations. The image includes the Gemma 4 scripts as the commands `repack_gemma4_qat.py`,
`quantize_gemma4_ct_embedding.py` and `quantize_gemma4_assistant.py` in `/usr/local/bin` (they run on the CPU;
`repack/gemma4_qat.py` writes shards of 2 GiB, `--shard-gib`, and fits in the 15.5 GiB WSL 2 VM of
[`../vllm-t550`](../vllm-t550/README.md#gemma-4-26b-a4b); before 2026-11-28 it needed ~30 GB of RAM), e.g.:

```sh
docker run --rm --memory 40g -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/out \
    --entrypoint repack_gemma4_qat.py ghcr.io/agenttix/agx-ai/vllm:latest --out /out/gemma-4-26B-A4B-it-qat-q4_0-ct
```

They also run in another image with torch, safetensors, huggingface_hub and compressed-tensors, such as `vllm-gfx906`
of [`../vllm-radeon-vii`](../vllm-radeon-vii), with this repository mounted (from this directory):
`-v "$PWD/..":/work:ro -w /work --entrypoint python3 <image> -m agx_ai.vllm.repack.gemma4_qat`.

- [`repack/gemma4_qat.py`](../agx_ai/vllm/repack/gemma4_qat.py) builds Gemma 4 26B-A4B with all linear weights bit-exact from
  Google's QAT Q4_0 GGUF (int4, group size 32), and the other tensors from Google's unquantized QAT checkpoint
  (~2.5 GB of it, downloaded with HTTP range requests). The embedding and the lm_head are untied and quantized with
  round-to-nearest (`--embed-bits` 4/8/16, `--lm-head-bits` 4/8). Checkpoints built before 2026-10-29 lack the
  vision tower's linear weights; `--vision-only` adds them to an existing checkpoint. The reasons are in
  [`../vllm-radeon-vii/README.md`](../vllm-radeon-vii/README.md#checkpoints-2026-10-09). Used by the Gemma 4 26B-A4B
  configurations of [`../vllm-radeon-vii`](../vllm-radeon-vii), [`../vllm-rtx-a4000`](../vllm-rtx-a4000),
  [`../vllm-rtx3070`](../vllm-rtx3070), [`../vllm-rtx3090`](../vllm-rtx3090) and [`../vllm-t550`](../vllm-t550).
  `--model e4b` builds Gemma 4 E4B the same way, with its per-layer input gates and projections bit-exact from the
  GGUF and its per-layer embeddings (5.6 GB in fp16) quantized like the embedding (or with other bits,
  `--per-layer-embed-bits`); used by [`../vllm-frame`](../vllm-frame). `--rounding mse` chooses the scale of each
  group of the embeddings and the lm_head by the smallest squared error instead of absmax (no measurable difference
  for E4B on the Frame, see [`../vllm-frame/changelog.md`](../vllm-frame/changelog.md#embeddings)). The embeddings are downloaded and quantized in row chunks and written to files of
  their own (`embed_tokens.safetensors`, `embed_tokens_per_layer.safetensors`, `lm_head.safetensors`, listed in the
  index with the 2 GiB shards of the rest), so that E4B can be built on a 16 GB machine.
- [`quantize/gemma4_ct_embedding.py`](../agx_ai/vllm/quantize/gemma4_ct_embedding.py) quantizes only the embedding and the lm_head
  of an existing compressed-tensors checkpoint (`--repo`: Google's `google/gemma-4-31B-it-qat-w4a16-ct` by default,
  or a directory built by `repack/gemma4_qat.py`), with the functions of `repack/gemma4_qat.py`, and copies all other
  tensors unchanged. Used by the Gemma 4 26B-A4B (int8 embedding) and 31B (int4 embedding and lm_head)
  configurations of [`../vllm-rtx3090`](../vllm-rtx3090) (see its README for the commands).
- [`quantize/qwen35_dense_w4a16.py`](../agx_ai/vllm/quantize/qwen35_dense_w4a16.py) quantizes a dense Qwen3.5 text model to int4
  (round-to-nearest, BF16 tied embedding), e.g. nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft to 3.1 GB. That draft model does
  not work with vLLM v0.33.0 yet, see
  [`../vllm-rtx3090`](../vllm-rtx3090/README.md#external-draft-model-qwen35-4b-qwen38-27b-draft-2026-11-23).
