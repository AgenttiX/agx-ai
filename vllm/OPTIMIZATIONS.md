# vLLM optimizations in this repository

A catalog of the vLLM settings, patches and runtimes that were tried in the configurations of this repository,
what they did, and when they were rejected. The measurements and their full context are in the README files of the
configurations; this file collects them by topic, so that a new configuration can start from what is known.
The Claude Code skill [`optimize-vllm`](../.claude/skills/optimize-vllm/SKILL.md) applies them. For llama.cpp, see
[`../llama-cpp/OPTIMIZATIONS.md`](../llama-cpp/OPTIMIZATIONS.md).

Abbreviations: tg = generation, pp = prompt processing, TTFT = time to the first token, TP = tensor parallelism.
Configurations: [vllm](.) (the generic image and [`v0.34.patch`](v0.34.patch)), [radeon-vii](../vllm-radeon-vii),
[rtx-a4000](../vllm-rtx-a4000), [rtx3070](../vllm-rtx3070), [rtx3090](../vllm-rtx3090),
[flash-next](../vllm-rtx3090-flash-next), [hyperqwen](../vllm-rtx3090-hyperqwen),
[hyperqwen-qwen4](../vllm-rtx3090-hyperqwen-qwen4), [muse-glimmer](../vllm-rtx3090-muse-glimmer),
[frame](../vllm-frame).

## Order of priority

What has given the largest gains, roughly in order:

1. **Size the KV cache explicitly** (`kv-cache-memory-bytes`) instead of relying on the profiling of
   `gpu-memory-utilization`, and free the VRAM that vLLM allocates by default for things the configuration does not
   need (CUDA graph sizes, RoPE caches for 262144 positions, the vision tower, BF16 embeddings, extra sequences).
2. **An int8 KV cache with a fast attention kernel**: `kv-cache-dtype: int8_per_token_head` (2x the context of
   BF16) with `attention-backend: CUSTOM` (pth-flash-attn, Ampere) or `TRITON_ATTN` with split-KV decoding for
   speculative decoding (upstream since vLLM v0.33.0; `v0.34.patch` before). This made tg flat over the context instead of falling to a third at 100k tokens.
3. **Speculative decoding**: MTP with 2 drafted tokens, or DFlash2 (hyperqwen) where available.
4. **Full CUDA graphs for decoding** with only the capture sizes that are used.
5. **CPU KV offloading** for conversations that return after other prompts (agents): TTFT from 25 s to 2 s.

## Memory: `kv-cache-memory-bytes` and `gpu-memory-utilization`

- **Profiling wastes memory:** with `gpu-memory-utilization` alone, ~0.8 GiB stayed unused on the Radeon VII and
  ~1 GiB on the RTX 3070, and the 1-GPU A4000 Gemma got only 0.16 GiB of KV cache. Every single-GPU configuration
  sets `kv-cache-memory-bytes` (e.g. 6.4 GB on the RTX 3090 for Qwen3.8-27B at 155648 tokens). Since vLLM 0.34 also
  with tensor parallelism: on the 2x A4000, vLLM 0.34/0.35 left ~2 GiB per GPU of the profiled KV memory to other
  layer groups and ~1.5 GiB of the GPU unused, so Qwen3.8-27B (229376 tokens) and Gemma 4 26B-A4B (262144) no longer
  started; 4.6 GB and 3.9 GB restore them with 8 sequences (2026-12-14).
- **vLLM still checks at startup** that `gpu-memory-utilization` x the total memory is free. Set it below what the
  desktop or the other servers leave (0.8 on the RTX 3090 with a desktop; hyperqwen `GPU_UTIL=0.85`).
- **Two servers on the same GPUs** (rtx-a4000 LLM + embedding server): an explicit KV size for both, a small
  `gpu-memory-utilization` for the embedding server (0.05; 0.1 failed to start), and the LLM's set below what is
  left. Stress-test after a joint `docker compose up -d`.
- **`max-model-len`**: raise it to what the startup log says the KV cache holds ("GPU KV cache size"), divided by
  ~1.05-1.1: the scheduler needs extra blocks for the recurrent states of hybrid models.
- **Probe:** a prompt of `max-model-len - 1500` tokens, concurrent long prompts, embeddings and media if they are
  served, and the peak VRAM per process. Many configurations ran out of memory on the *first request*, not at
  startup. On an OOM, lower `kv-cache-memory-bytes` and `max-model-len` together (Qwen3.8-27B int8: ~2.9k tokens
  per 0.1 GB; Gemma 4 26B-A4B ~5k).
- **Headroom:** radeon-vii ~80 MiB of 16368; rtx3090 ≤21 GiB next to the desktop; rtx3070 ~7.6 of 7.84 GiB
  (7722 MiB was too close); rtx-a4000 peaks 15.6-15.96 of 16.38 GiB. Another program opening the GPU (a video
  player) crashed hyperqwen at ~1 GiB of headroom.

## Freeing VRAM

- **What a step reads only a little of can stay in pinned RAM** (muse-glimmer, 2026-12-23,
  [`host_tensor.py`](../agx_ai/vllm/muse_glimmer/host_tensor.py)): a tensor over pinned memory made with
  `__cuda_array_interface__` is a CUDA tensor for PyTorch, Triton and CUDA kernels, which then read it over PCIe. The RoPE
  table of 1M positions (256 MiB) and the token embedding (int4, 0.64 GiB). Read the rows of a step once and not in every
  layer: 39 layers took 35 ms of an 860-ms prompt chunk.
- **Long videos in the VRAM** (muse-glimmer, 2026-12-23, [`encoder_ram.py`](../agx_ai/vllm/muse_glimmer/encoder_ram.py)): vLLM copies the
  pixels of the whole video to the GPU and sizes the cache of the embeddings by the longest one (76800 tokens of 13 KB each).
  Both can stay in RAM if the tower encodes in chunks. Also compute the tower's MLPs in chunks of rows: their hidden layer
  is 4-6 times as wide.
- **A second GPU for the vision tower before the experts:** with the attention K/V in RAM (hyperqwen-qwen4), every
  layer of routed experts moved to the Radeon VII cost speed (prompts ~7000 t/s with none, ~5200 with 20 layers, ~4000
  with 40; the GPUs wait for each other per layer without micro-batches), while moving only the vision tower there
  (`cpu_vision.py`, `QWEN38_VISION_DEVICE=rvii`) cost nothing in text and code and left the Radeon VII free for an
  embedding server. The experts there pay off for the VRAM they free: an on-card KV cache for the model's 1M tokens.
- **Custom ops that talk to another device in CUDA graphs:** check every step size that the server captures, not only
  the decode size. HyperQwen captures prefill steps of up to 256 tokens and verify steps of 9, 25 and 64 tokens, and
  the Radeon VII experts' general path (`rvii.py`, right eagerly) gave wrong answers to short prompts there, while
  long prompts (eager chunks) and retrieval looked right. Short prompts and tool calls in the smoke test found it.
  The cause (2026-12-22): vLLM's routers give the padding rows of a graph the expert -1 (`get_moe_padding_mask`,
  `VLLM_MOE_SKIP_PADDING`), so code that takes over the experts has to skip such rows.
- **A prefill chunk larger than the other device's request:** split it over the device's request slots instead of keeping the
  chunk small. hyperqwen-qwen4 with 5 layers on the Radeon VII (2304 tokens per request): chunks of 3072 tokens in two
  requests, prompts +5-9 % for 0.35 GiB of VRAM, without the port of the micro-batches.
- **Long prompts next to short ones with a hybrid (Mamba, Gated DeltaNet) model:** chunks end at KV blocks (1472 tokens in
  hyperqwen-qwen4), and a new prompt that does not fit into the rest of the step gets nothing until the long one is read.
  `long-prefill-token-threshold` of one block, with `max-num-batched-tokens` of at least two, prevents it: an
  844-token prompt next to a 250k one was answered after 1.0 instead of 40.6 s. Test with prompts of several sizes.
- **`hf-overrides: {"text_config": {"max_position_embeddings": <max-model-len>}}`**: the RoPE caches are otherwise
  allocated for the trained maximum (262144): +0.1-0.33 GiB (radeon-vii Gemma 34816 -> 47104 tokens). Use whenever
  the context is below the trained maximum. Since 2026-11-30, `v0.34.patch` caps the tables of the plain RoPE types
  (`default` without mrope, and Gemma 4's `proportional`) at `max-model-len` by itself, also those of MTP drafters,
  which `hf-overrides` does not reach (Gemma 4 E2B's drafter computed a 256 MiB FP32 table for 131072 positions,
  `../vllm-t480`); the override is still needed for the other RoPE types.
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`**: -840 MiB after startup on radeon-vii, and needed for the
  Marlin MoE repack on the 1-GPU A4000. It conflicts with KV connectors (CPU offloading) unless `v0.34.patch` is used.
  **On AMD, it can destroy the weights without an error** (2026-12-10, ROCm 7.14, Linux 7.0): the driver zeroes mapped
  pages when less than ~18 MiB of the VRAM is free, and scratch memory of Triton's autotuner leaks ~1 GB at the first
  start, which `hipMemGetInfo` does not show. `../vllm-radeon-vii` compiles in a temporary server and keeps 48 MiB free
  (`vram_guard.c`). Check `mem_info_vram_used` in sysfs, and checksums of the weights if answers turn into "!!!!".
- **On AMD, releasing `expandable_segments` memory can corrupt live tensors** (2026-12-12, ROCm 7.14, the gfx906 image
  of vLLM v0.33.0): vLLM v0.33.0 sets `max_split_size_mb:20` while it loads the model and profiles, so PyTorch never
  splits free blocks above 20 MiB; each repacked weight then got new memory until the GPU was full, PyTorch released its
  cache, and the quantized weights of all later layers were wrong (NaN scales, Qwen3.8 answered NaN). An explicit
  `torch.cuda.empty_cache()` after each layer did the same. `../vllm-radeon-vii/vllm-gfx906.patch` skips the split
  limit on gfx906. Check new images with checksums of the loaded weights against the previous image (`LLM.apply_model`)
  when the answers are wrong but the speed is normal. vLLM v0.33.0's own `empty_cache()` calls during the startup
  corrupted Gemma 4's MTP drafter in 8 of 12 starts (2026-12-13: 0 % accepted drafts or a memory fault, while other
  starts drafted fine), so the patch also makes `empty_cache()` a no-op on gfx906 with `expandable_segments` (Qwen3.8:
  +440 MiB at the peak; Gemma: none). A bug that depends on the start needs several cold starts to test (and to rule
  out a fix that only looked like one: an extra synchronization "fixed" it once by chance).
- **The activation peak of large prefill chunks** (2026-12-12, Qwen4-35B-A3B on the 2 GB MX150, `../vllm-t480`): find
  it with `agx_ai/benchmark/vllm/memprobe.py` (the allocations at the out-of-memory error, by code). Below Ampere,
  PyTorch gives every CUDA stream that calls cuBLAS an 8 MiB workspace, each in its own memory segment (the main
  stream and two side streams of Qwen4: ~40 MiB of segments, which looked like two 8.1 MiB "outputs" of the side
  streams); `CUBLAS_WORKSPACE_CONFIG=:16:8` (128 KiB) freed 42 MiB at the same decode speed, as the FP16 GEMMs left
  are small. Elementwise kernels that replace their input can write in place (the
  hyper-connection combine: -51 MiB at 3264 tokens), an activation can move into the epilogue of the GEMM before it
  (the dp4a MoE's `silu(gate) * up`: -25 MiB), and per-position tables that each token reads once can live in pinned
  RAM (the RoPE table: -16 MiB). Together they made room for 3264- instead of 2176-token chunks: prompts +10 % at 32k
  tokens (same-day A/B), at a peak 50 MiB lower.
- **CUDA graphs** (see below): the default 51 capture sizes took 5.89 GiB on gfx906; sizes 1-8 0.83 GiB.
- **`max-num-seqs`** as small as the client needs (1 for one user, 4 for agents or PaperQA2): each sequence costs a
  sliding-window cache (Gemma ~0.2-0.4 GiB) or a recurrent state (Qwen3.8 ~0.32 GiB).
- **`max-num-batched-tokens`** 512-2048: the activation peak, and for Gemma 4 one prefill chunk per sliding-window
  layer.
- **`mamba-ssm-cache-dtype: float16`** for the Gated DeltaNet states of Qwen3.8: +6.5 % tokens, no speed change.
  Qwen4-35B-A3B (checkpoint state FP32, 2 MiB per GDN layer): +20 % tokens in the same memory (135498 vs 112581),
  blocks of 1152 instead of 2176 tokens, retrieval within the noise (mean KLD 0.011 vs 0.018).
- **The embedding in pinned RAM** (`cpu-offload-gb`, `cpu-offload-params: [embed_tokens]`, with `v0.34.patch`): only the rows of
  the current tokens are read over PCIe, no measurable cost in speed, so it can stay in 16 bits (Gemma 4 31B: 0.75 GiB less
  VRAM than int4, 26B-A4B: 0.37 GiB).
- **Find what takes the VRAM** with PyTorch's memory history instead of guessing
  (`torch.cuda.memory._record_memory_history(enabled="all", stacks="python")` in `load_model`, then group the active blocks of
  `_snapshot()` by their frames, 2026-12-10). On the Radeon VII: 288 MiB of buffers for Triton's decoding segments, 512 MiB of
  scratch for the drafter's lm_head, 256 MiB of RoPE tables.
- **The vision tower**: `language-model-only: true` (Qwen 0.9 GiB ≈ 25k tokens, Gemma 1.1 GiB ≈ 45k), or better, the
  CPU vision towers below, or for Gemma 4 E2B/E4B the towers' weights in pinned RAM (`cpu-offload-params:
  [vision_tower, audio_tower]`, UVA, `v0.34.patch`): computed on the GPU, an image 1280x960 in 3.4-3.5 s with E4B
  on the T550 (E2B with the towers in VRAM 3.0-3.2 s). Return the encoder's cached memory to the driver (`VLLM_ENCODER_EMPTY_CACHE=1`):
  without it, its activations stayed reserved on top of a long prompt, and Windows froze at the VRAM limit. And keep
  the towers' outputs in pinned RAM until a prefill takes them (`VLLM_ENCODER_OUTPUTS_CPU=1`, 2026-12-05): each
  output of 1-10 MB got its own 20 MiB segment of PyTorch's allocator, which `empty_cache()` cannot free while vLLM's
  encoder cache holds it. E4B on the T550: 67584 instead of 65536 tokens, peak 3821 MiB (69632 tokens: 3867 instead
  of 3871-3889 MiB).
- **Smaller embeddings and lm_head:** quantized (int4/int8, see Quantization) or in pinned RAM
  (`cpu-offload-params: [embed_tokens]` with UVA; hyperqwen `EMBED_UVA=1`, flash-next `QWEN38_EMBED_UVA=1`: -1.18 GiB
  without a measurable speed cost). The usual int4 checkpoints of Qwen3.8-27B keep 2.4 GiB of BF16 embedding and
  lm_head, ~100k tokens of context on the RTX 3090.
- **The KV cache in pinned RAM** (`additional-config: {"kv_cache_host": true}`, `v0.34.patch`, 2026-12-06): the GPU
  reads and writes it over PCIe (UVA). Only for attention that reads a small part of the cache per token: Qwen4's QSA
  (2048 selected keys, an indexer over a quarter of the tokens) plus fixed-size Gated DeltaNet states. Qwen4-35B-A3B
  on the MX150 (PCIe 3.0 x4): 131072 tokens instead of 8192, the VRAM peak independent of the context (1800 MiB at
  32k and at 129.5k tokens), generation 17-20 % slower (chat 8.6-9.1 vs. 10.9 t/s; 8.1-8.3 / 7.7-7.8 / 7.2 t/s at
  6.4k / 32k / 100k tokens), the retrieval within the noise floor. Dense attention would read the whole cache over PCIe every token.
  Most of the lost speed was the Gated DeltaNet states (30 x 1 MiB read and written per token): a GPU copy of the
  running request's states (`gdn_state_cache` of `v0.34.patch`, on by default with `kv_cache_host`, one sequence and
  no speculative decoding; +30 MiB) brought chat back to 10.2-11.0 t/s (9.8-10.0 at 6.4k), within the noise floor
  in quality.
  Prefill: QSA's queries each gather their 2048 selected rows, which over PCIe took 1.35 s per layer and 1024-token
  chunk; copying the chunk's pages to the GPU first (one gather at 3.1 GB/s, ~10 ms per layer at 32k tokens) and a
  CUDA-core QSA kernel instead of Triton's (below) took prompts from 42-44 to 81 t/s (6.4-32k, 1088-token chunks) and
  72 t/s (129.5k), faster than llama.cpp (60 t/s); with 2176-token chunks and the later changes, 103-108 t/s up to 129.5k
  tokens (2026-12-11; with 64 MiB of copies only since the PLE and indexer projections are int4, see below). The copy grows with the context (1.06 MiB per 1088 tokens and
  layer), so it is capped (64 MiB by default) and the kernel reads the older pages from RAM. Copying the indexer's compressed keys the same way gained nothing (2 MB per layer at 32k).
  Decode (2026-12-07): the QSA attention of one query row on the CPU (`qsa_decode_cpu`, on by default with
  `kv_cache_host` and the CPU MoE), which reads RAM several times as fast as the GPU over PCIe and is idle during the
  attention: 0.98 -> 0.57 ms per layer at 6.4k tokens, 2.88 -> 1.23 ms at 100k (the indexer's scores over all
  compressed keys are most of the GPU's time at depth). In the server, generation +7 % at 32k and +5 % at 100k tokens,
  unchanged below: on a laptop the CPU threads' extra work takes from the power budget that the CPU experts share.
  A CPU kernel of this kind must flush denormals (3 times slower without) and keep the scores per token for all heads
  of a KV head (one vectorized exp2, values accumulated four tokens at a time).
  Its profile (2026-12-14, `VLLM_QSA_CPU_PROFILE`, per layer at 6.4k / 32k / 100k tokens): the scores 0.04 / 0.15 /
  0.45 ms (RAM-bound, ~14 GB/s), the top-k 0.045 / 0.081 / 0.148 ms, the attention over the 2048 selected tokens
  ~0.37 ms at every depth (bound by the execution ports, not the RAM: the FP32 FMAs are under half of its vector uops,
  the FP8 decode most of the rest; hyperthreads gain nothing). The top-k's scan of the histograms now starts at the
  highest score's bin instead of walking ~1000 empty bins of 16 per-thread histograms, and one vectorized pass
  collects the blocks above the threshold's bin and the candidates in it instead of two scalar passes: 0.026 / 0.036 /
  0.047 ms. The FP8 decode with an arithmetic shift (3 integer operations instead of 5): attention -2-6 %. Both
  bit-identical; ~1.2 ms per token at 100k tokens.
  The indexer's prefill scores (2026-12-07): on Pascal, Triton's kernel (FMA loops, 8-row tiles that read every key
  again from RAM) took 1.6 s of a 2048-token chunk at 30k tokens and ~5 s at 98k; a CUDA-core kernel over the keys
  copied to the GPU once (`qsa_idx_logits`, 64 x 64 FP32 tiles) is 7.8 times as fast, the same scores.
  The top-k over the scores of all positions (Mistral 5 Nano, 2026-12-22, `agx_ai/vllm/nemochonk/agx_indexer.py`): the kernel that
  computes the scores also writes the largest one of each tile of 16 positions. The k-th largest maximum is a lower bound of
  the k-th largest score, so the top-k reads only the tiles that reach it, with the same selections: a prompt of 1M tokens
  8 % faster ([changelog](../vllm-rtx-a4000-mistral5/changelog.md#2026-12-22-4-the-indexers-top-k-skips-most-of-the-scores)).

## KV cache dtype and attention backend

- **A KV cache type of one's own without patching vLLM** (muse-glimmer, vLLM 0.36, 2026-12-23,
  [`kv_cache.py`](../agx_ai/vllm/muse_glimmer/kv_cache.py)): `register_kv_cache_dtype` with `KVQuantMode.CUSTOM`, a backend registered as
  `CUSTOM` and selected per kind of layer (`attention-config: {"backend_per_kind": {"full_attention": "CUSTOM"}}`), its
  `customize_spec` for the bytes per token, and the quantization config's `get_kv_cache_dtype` for the type of each layer. All
  as a plugin (`vllm.general_plugins`).
- **Mixed KV types waste memory by their page sizes:** vLLM pads the smaller page unless one size divides the other. With 4 bits
  in the global and BF16 in the sliding layers (320 and 1024 bytes per token), choose the tokens per page of each type so that
  the bytes agree (256 and 80 tokens, `block-size: 16`) by replacing `unify_kv_cache_spec_page_size`.
- **Attention kernels for GeForce Ampere** (muse-glimmer, 2026-12-23, [`attn_q4.cu`](../vllm-rtx3090-muse-glimmer/kernels/attn_q4.cu)): FP16 and
  BF16 matrix products with FP32 sums run at half rate on GeForce GPUs, int8 ones at full rate. Scores in int8 (K requantized from
  4 to 8 bits per key) and P V with FP16 sums per tile of 64 keys. **Swizzle shared memory** that `ldmatrix` reads (16-byte
  column i of row r at i ^ (r % 8)): otherwise its 8 rows are in the same banks, which made the whole kernel 2.1 times slower
  (`short_scoreboard` stalls at the matrix products in Nsight Compute). If Q and K are normalized, the scores are bounded, and
  the parts of a row over different keys can be added without a running maximum.
- **`kv-cache-dtype: int8_per_token_head`** (the format closest to llama.cpp's q8_0) is the default choice: ~2x the
  tokens of BF16. FlashAttention 2 (the Ampere default) supports no quantized cache, so it needs
  `attention-backend: CUSTOM` or `TRITON_ATTN`.
- **`attention-backend: CUSTOM`** (pth-flash-attn from hyperqwen, built into the generic image for sm_80/86/89 on
  x86-64): int8 KV, causal head size 256 or sliding-window/non-causal 128 (Qwen3.5/3.8); other shapes are refused at
  startup. The MTP drafter also needs `"attention_backend": "CUSTOM"` in `speculative-config`. RTX 3090 Qwen3.8-27B:
  tg at 100k 41 -> 66-69 t/s, pp at 100k 544 -> ~800 t/s. Works with CPU KV offloading.
- **`int4_per_token_head` on pth-flash-attn** (hyperqwen's `pthfa-int4/`, 2026-11-23; vLLM itself reads it only with
  Triton, 4.5-5.8x slower on sm_86): 1.95x the tokens of int8 in the same memory (Qwen3.8-27B with DFlash2: 262128
  instead of 139264 tokens of context in 5.95 GB) at the same speed (decode attention 2.2x faster, but the 8-token
  verify is compute-bound). KL divergence 12x the noise floor (retrieval 121 vs 123/132): an opt-in, not the default.
- **NVFP4 KV for Qwen4's QSA layers** (HyperQwen `KV=nvfp4`, `qsa-nvfp4-sm86`, the format the model was trained
  for; 2026-12-15, 2x RTX A4000, [README](../vllm-rtx-a4000-hyperqwen-qwen4/README.md#nvfp4-kv-cache-262144-tokens-next-to-the-embedding-model-2026-12-15)):
  1.62x the tokens of fp8 in the same memory (285262 vs 175729 in 1.2 GB per GPU with TP 2), the same speed and
  peak; lossy but small: retrieval at 32k/120k 42/44 as the noise floor of fp8, 2 flips each, mean KLD 0.023 vs
  0.012 (twice the floor at 32k, equal at 120k). The QSA
  indexer's keys in fp8 (`indexer_kv_dtype`) add only 2 %.
  With 2.4 GB per GPU and no embedding server: 524288 tokens with 8 slots (594336 KV tokens), a 522788-token prompt at
  3697 t/s. Past that, HyperQwen's host tier (`HOST_KV=11`, vLLM's HiSparse connector, fp8) works with TP 2: the
  model's 1048576 tokens, one request at a time, a 1040000-token prompt at 2940 t/s, 13.6 GB peak per GPU.
- **262144 tokens of Qwen4 on a 32 GB laptop iGPU** (vllm-intel, Meteor Lake, 2026-12-20,
  [README](../vllm-l14/changelog.md#262144-tokens-2026-12-20)): an FP8 KV cache of the QSA layers (`qsa.cl`) and the
  Gated DeltaNet state in FP16 hold 319815 tokens in 3.62 GB without MTP (BF16 with the FP32 state: 155585), 280333
  with MTP 2. The FP16 state halves the hybrid blocks (2176 -> 1152 tokens), so `max-num-batched-tokens` has to
  follow (2304, two blocks; 2176 gave chunks of one block, 2-4 % slower prompts). Retrieval at 8-100k 122 vs.
  120/132, mean KLD 0.034 vs. a noise floor of 0.028; 20/22 at 250k. With the shared RAM, the KV cache comes out of
  the expert cache: experts on the SSD with 13 GiB of 15.8 in RAM gave 89-94 % of the all-in-RAM speed (8 GiB:
  ~75-80 %). NVFP4 (462119 tokens) fell back to upstream's Triton QSA kernel: 6.4k prompts 4.4x as slow.
- **NVFP4 KV for Qwen4's QSA layers without tensor cores** (`kv-cache-dtype: nvfp4` with `v0.35-offload.patch`;
  2026-12-20, MX150, [changelog](../vllm-t480/changelog.md#nvfp4-kv-cache-2026-12-20)): the same QAT format, written by a
  CUDA store kernel (E4M3 scales rounded in integer arithmetic, bit-identical to upstream's `_store_qat_row`) and read
  by the CUDA-core prefill kernel of `qsa_cc.cu` (two nibbles per `half2` with integer bit moves, the lane's scale on
  its partial dot product) and by the AVX2 decode attention on the CPU (one `pshufb` maps 16 nibbles to signed
  bytes). With the KV cache in pinned RAM: 267185 instead of 144179 tokens in 1.85 instead of 1.7 GB, so 262144 tokens
  of context instead of 131072, at the same chat and generation speed and +7 % prompt speed at 100k tokens (the
  GPU copies of the pages hold 1.8 times the tokens).
  On a T550 (2026-12-22, [changelog](../vllm-t550/changelog.md#nvfp4-kv-cache-2026-12-22)), with the KV cache in VRAM:
  184320 instead of 106496 tokens of context, at the same chat speed. **A kernel written for prefill needs its keys split
  in decode**: with one warp per query row and head group, one row took 0.66 ms per layer (generation ~15 % slower at
  depth); split over 32 warps and merged by a second kernel, 0.044 ms, 3.8 times as fast as Triton's split-K with FP8.
  The indexer's keys in FP8 too (`attention-config: {"indexer_kv_dtype": "fp8"}`; 2026-12-21): below sm_89, written
  as E4M3 bytes from PyTorch (saturated to +-448; Triton has no FP8 there) and read by the CUDA-core prefill scores
  and the CPU decode with the query in FP16; 278091 instead of 267185 tokens, retrieval and KLD as before.
- **NVFP4 KV of Qwen4's QSA layers on an iGPU without XMX** (vllm-intel, Meteor Lake, 2026-12-20,
  [README](../vllm-l14/changelog.md#nvfp4-kv-cache-2026-12-20)): `qsa.cl -DNVFP4` reads upstream's XPU layout (144 bytes
  per row: E2M1 pairs, an E4M3 scale per 16) as halves with the same bits (a few bit operations per value, the
  2^22 applied once), and `qsa_ops.cl` stores K and V in one launch bit-identically to upstream's two Triton ones
  (2048 rows 0.13 vs 0.67 ms). Attention as fast as FP8 for prompts (2048 rows 83.5 ms per layer) and faster for
  decoding (1 row 1.10 vs 1.41 ms); end to end as fast as FP8 in the same memory, and with the 1.22 GB that 262144
  tokens save given to the expert cache, chat +6 %, 6.4k +5 %, edits +2 % (two alternating runs each). Quality: retrieval 120/132 and the answers identical
  to BF16's in 120/132 (FP8: 113/132), mean KLD 0.042 vs FP8's 0.034 and a floor of 0.028. Gotchas: a NaN by
  comparison and select for the 0x7F scale made the attention 25 % slower (by bit operations: 2 %), and
  `torch.xpu.synchronize()` does not wait for OpenCL C launches (time with `ocl.wait()`).
- **A KV cache over 4 GiB on Intel GPUs** (vllm-intel, Meteor Lake, 2026-12-21,
  [README](../vllm-intel/README.md#buffers-larger-than-4-gib-2026-12-21)): Intel's GPU compiler may address a
  pointer as a 32-bit offset from the start of its allocation unless the kernel is built with
  `-cl-intel-greater-than-4GB-buffer-required`. vLLM's single KV cache tensor and the tensors that PyTorch's
  allocator placed in its 2 MiB tail lay beyond that: a Triton kernel wrote nothing there, and Qwen4's output was
  garbage with any cache over 4.29 GB while the server ran without errors (draft acceptance 0 % was the only sign).
  Fixed by rounding the cache allocation up to 2 MiB (nothing else in its tail), plus the flag for all Triton and
  OpenCL C kernels (no measurable cost): Qwen4 with 1048576 tokens on the 32 GB laptop.
- **Triton split-KV fix** (`v0.34.patch` until v0.31.0, upstream since v0.33.0): the 3D split-KV kernel for speculative-decoding verification batches
  (≤8 query tokens). Qwen MTP at 32k 23.7 -> 64 t/s; Gemma at 100k 16.7 -> 84 t/s; identical answers.
- **Triton prefill tuning for sm_86** (head size 256): pp at 96k 395 -> 582 t/s. The same tuning on gfx906 was
  faster in a microbenchmark but slower in the server and lost a request: verify kernel wins in the server.
- **gfx906:** `VLLM_TRITON_ATTN_NUM_PAR_SOFTMAX_SEGMENTS=128` (default 16) fills the 60 CUs with few KV heads:
  Gemma at 32k 30.9 -> 45 t/s, short chats -4 %. The gfx906 CUSTOM flash attention (fp16 KV only) gave a third of the
  context and was rejected. CPU KV offloading needed `VLLM_USE_V2_MODEL_RUNNER=0` until v0.33.0 (memory
  fault otherwise); v0.36.0 works with the V2 runner. v0.36.0 reserves a third recurrent state per Gated DeltaNet layer on AMD
  (Qwen3.8: 28800 instead of 33792 tokens): `VLLM_GDN_PREFILL_CHECKPOINTS=0` of the gfx906 image turns it off.
- **FP8 KV:** FlashInfer FP8 allows only piecewise CUDA graphs with MTP (chat 51 vs 81 t/s), rejected. Triton FP8
  needs sm_89+; the Flash-Next QSA kernel reads e4m3 as uint8 on Ampere (`v0.34.patch` until v0.31.0, upstream since
  v0.33.0). For hybrid models FP8
  halves the attention page, so it nearly halves the memory per token in all groups (1.1 GB: 42598 vs 24041 tokens)
  but doubles the prefix-cache granularity. Quality: KL 0.0056 vs a noise floor of 0.0020.
- **`int4_per_token_head`** (Hadamard rotation): 3.4x the context of int8 for Gemma 4 31B on the RTX 3090 with
  equal retrieval at 9k (42/44 vs 43/44 at 21k), so it is used there; on gfx906 it was 3x slower and rejected. Its
  split-KV kernel does not handle verification batches.
- `kv-cache-dtype-skip-layers: [sliding_window]` (fp16 sliding window + int8 global) needed 4x the memory per token.
- **Gemma 4 31B:** vLLM reserves a sliding window plus a prefill chunk for each of its 50 sliding-window layers (hence
  `max-num-batched-tokens: 512`). It also padded the global layers to their page size, i.e. stored them at twice their size,
  until `v0.34.patch` (and `v0.35.patch`, `vllm-radeon-vii/kernels.patch`) doubled their block size first: with int8, twice
  the context in the same memory for 26B-A4B (47104 -> 86391 tokens on the Radeon VII), and int8 instead of int4 for 31B.
- **Triton launch parameters for Gemma 4's prompts on sm_86** (2026-12-10, `v0.35.patch`, 512-token chunks at 32k tokens of
  context, 31B): head size 512 with 8 query heads per KV head: 64 rows, tiles of 64 keys, 8 warps, 1 stage: 50 -> 26 ms per
  layer; head size 256 with 2: 32 rows, tiles of 32, 4 warps, 1 stage: 1.02 -> 0.54 ms. +40 % pp at 36.5k. On the A4000,
  26B-A4B with an int8 KV cache on one GPU: +53 % at 24k. The head-size-512 ones only with a 1-byte KV cache (since
  2026-12-14): with a 16-bit one, their tiles need 192 KiB of shared memory (sm_86: 99 KiB per block), and the
  kernel failed to launch for Gemma with TP 2 on the A4000.
- **HIP attention kernels for gfx906** (2026-12-10, `vllm-radeon-vii/agx_gfx906/attn.hip`, int8 KV cache, head sizes 256 and
  512, one sequence): 13x as fast as Triton's in prefill (31 vs ~417 ms per 26B-A4B global layer and chunk at 32k tokens;
  `v_dot4`, the keys and values broadcast from scalar registers to 64 query rows), so that generation at 32k tokens fell by 14 %
  instead of 58 % from that of a short chat. Choose the prompt chunk so that its workgroups fill the CUs: 480 tokens
  = 120 workgroups for 60 CUs. Set the workgroup size and `amdgpu_waves_per_eu` explicitly, or the compiler limits itself
  to 64 VGPRs and spills.

## Quantization formats and checkpoints

- **Fractional zero points** (Meta's `fractional_q4`, Muse Glimmer 1.5 INT4, 2026-12-23,
  [`gemm_q4.cu`](../vllm-rtx3090-muse-glimmer/kernels/gemm_q4.cu)): W = (q + offset) * scale splits into a product with the centered codes
  q - 8 and a small one of the sums of the activations per group. The weights stay bit-exact. A CUDA kernel with the weights in
  the order of the warps' matrix fragments reads them at 95 % of the memory's bandwidth in a decode step (Triton: 60 %).
- **Check custom kernels in every shape of the model:** a bug in one of several code paths (chosen by the number of outputs) passed a
  test with two small shapes, and the server's output was garbage at a plausible speed.
- **Re-using int4 experts across checkpoints:** compressed-tensors `pack-quantized` W4A16 (symmetric, no `g_idx`) has
  the layout of ModelOpt's `INT4_PB_WO` and is the transpose of GPTQ's `qweight`, so the experts of one checkpoint can
  replace the NVFP4 experts of another of the same model without requantizing
  ([`qwen4_int4_experts.py`](../agx_ai/vllm/hyperqwen/qwen4_int4_experts.py)): hyperqwen-qwen4, 1.45 GiB less VRAM,
  which made it fit next to the desktop.
- **Kernels:** W4A16 runs on Marlin on Ampere (`MARLIN` MoE backend for Gemma's intermediate size 704) and on exllama
  on gfx906 (the gfx906 Triton W4A16 kernel is 10x slower).
- **Exllama sums in fp16 on gfx906:** its kernel for up to 50 tokens adds the products of the integer weights (before
  their scale) and the activations in fp16, which overflowed with 8-bit weights and Qwen3-Embedding-4B's large
  activation channels (NaN for short texts); for more tokens it multiplies the dequantized weights with
  `hipblasHgemm`, which sums in fp16 too (relative error 1.3e-2 instead of 1e-3). `../vllm-radeon-vii` dequantizes
  symmetric 8-bit weights in PyTorch and uses `torch.matmul` (fp32 sums): cosine similarity 0.9982-0.9994 ->
  0.99949-0.99977, 12 % slower than exllama. For decoders this path was slow (160-490 us per layer at 1-3 tokens
  instead of 20-40 us), so since 2026-12-14 the 8-bit weights stay in GPTQ's layout for an FP32-summing GEMV for 1-5
  tokens (`gemv8_kernel` of `vllm-radeon-vii/agx_gfx906/gemv.hip`, 16-45 us, faster than exllama's 25-74 us) and a
  one-pass dequantization for more tokens (64 tokens with the GEMM: 1.5-2.4x faster than with PyTorch's three
  kernels). The int4 models' prompt chunks still go through
  `hipblasHgemm`: fp32 sums there gave the same retrieval answers and KLD within the noise for Qwen3.8-27B and Gemma 4
  26B-A4B, with 9-30 % slower prompts (2026-12-14), so the fp16 sums are harmless for these int4 models.
- **The int8 Qwen3-Embedding-4B retrieves like FP16** (2026-12-14, 299 questions on a corpus of this repository and
  the Python standard library): R@1/5/10 0.495/0.819/0.893 vs 0.492/0.823/0.896, at most one question apart.
- **Gemma 4 QAT:** [`repack/gemma4_qat.py`](../agx_ai/vllm/repack/gemma4_qat.py) repacks Google's QAT Q4_0 GGUF bit-exactly into
  compressed-tensors int4 (group size 32) with `dtype: float16`; third-party AWQ checkpoints are off Google's grid.
  The embedding and lm_head must be untied (`--embed-bits`, `--lm-head-bits`;
  [`quantize/gemma4_ct_embedding.py`](../agx_ai/vllm/quantize/gemma4_ct_embedding.py) requantizes only them). An int8 embedding gave
  +55k tokens on the RTX 3090; on the Radeon VII only int4/int4 fit. Check that the vision weights are included
  (`--vision-only`).
- **Qwen4-35B-A3B:** processreap's GPTQ W4A16 leaves the MTP drafter's packed 3-D experts and the lm_head in BF16;
  [`quantize/qwen4_mtp_experts.py`](../agx_ai/vllm/quantize/qwen4_mtp_experts.py) splits the drafter's experts into
  int4 per expert (-0.5 GiB) and the lm_head into int8 (-0.47 GiB, +22 % generation, KLD within the noise floor).
  vLLM loads every tensor of a shard: a replaced tensor must be removed from the original shard (a filtered copy),
  or loading fails with "no parameter named ...". The lm_head also needs the model to pass `quant_config` to it.
  Qwen's updated MTP head (2026-12-07, only `mtp.*` changed) goes into the same view with `--mtp-from
  Qwen/Qwen4-35B-A3B` (only the 3 shards with `mtp.*` are needed): acceptance 54 -> 61 % in chat and 89 -> 99.8 % in
  edits, and 3 drafted tokens now beat 2 in all four configurations (edits +15-18 %, code context -3 to +10 %, chat
  -3 to +3 %); 4 lose again (chat -4 %, code context -5 %, edits +10 %; 1M configuration).
- **Qwen3.8-27B:** GPTQ W4A16 with int4 embedding and lm_head and an int8 MTP head
  (`JRamirez-UAB/Qwen3.8-27B-GPTQ-W4A16-embed-int4-24GB`, revision `mtp-int8`; needs `v0.34.patch`); AWQ int4 for TP2;
  AutoRound with an int8 embedding in RAM in hyperqwen.
- **Flash-Next:** [`../vllm-rtx3070/quantize_flash_next_dense.py`](../vllm-rtx3070/quantize_flash_next_dense.py)
  quantizes the dense projections to int8 (round-to-nearest, 0.8 % error vs 14 % for int4; 8.0 -> 4.83 GiB) and the
  lm_head to int4 (KL 0.0042).
- **Embedding models:** `quantization: fp8` (weight-only) halves Qwen3-Embedding-4B without a retrieval loss.
- W4A8 (hyperqwen `INT8_ACT=int8`): pp +23-63 % but chat 136 -> 40 t/s with DFlash2; rejected for generation-bound use.
- **No vLLM checkpoint of a finetune:** quantize the BF16 checkpoint with llm-compressor's GPTQ into the format of the
  checkpoint the configuration expects (`../agx_ai/vllm/hyperqwen/quantize_w4a16.py`: compressed-tensors W4A16,
  int4 symmetric group 128, static act order; Terminal-RSI-27B in 40 min on the RTX 3090 with the model in RAM,
  164/176 retrieval answers vs 166 for the base model's quant). llm-compressor 0.15 keeps the MTP module (BF16).
- An int8 lm_head (HyperQwen's `prepare`) costs 526 MiB at the peak more than the GPTQ int4 one of its "fast"
  variant, which needs the drafter pipeline (captured hidden states) for each model.
- **MoE fine-tunes without a 4-bit checkpoint** (Phai-A1-35B-1M, a Qwen3.6-35B-A3B fine-tune, rtx3090):
  [`quantize/qwen35_moe_w4a16.py`](../agx_ai/vllm/quantize/qwen35_moe_w4a16.py) uses llm-compressor's `model_free_ptq`
  (round-to-nearest, 1.5 min on the GPU, little RAM): int4 experts, int8 dense projections and lm_head, int4
  embedding. Unlike `oneshot`, it also quantizes the MTP layer (whose 256 experts would take 1.6 GB in BF16). Retrieval
  152/176 vs 154 for llama.cpp's imatrix IQ4_XS; vLLM was 17-56 % faster than llama.cpp but fit 98304 instead of 151552
  tokens.
- **Fine-tunes published without their MTP head:** [`graft_mtp.py`](../agx_ai/vllm/graft_mtp.py) copies the base model's MTP tensors
  into a checkpoint directory of symlinks (Phai-A1-35B-1M: 43-65 % acceptance with 3 drafts, 99 % in code edits).
- **An int8 lm_head converted at load time** (flash-next, 2026-11-24, `QWEN38_INT8_SKINNY=1`): when the drafter
  needs the target's lm_head unquantized (Flash-Next's reduced MTP draft vocabulary is a view of it), keep its
  method class and convert only the weight after loading, with an int8 kernel for both uses: 0.64 instead of 1.27 GB
  read per use, -1.3 ms per decode step with MTP 3 (the head and 3 drafts). One scale per row: KL divergence 1.5
  times the noise floor; one per row and 128 inputs: at the noise floor. The smaller BF16 projections (3-7 MB) were
  not faster in int8 (latency-bound at 4 tokens).

## CUDA graphs and compilation

- `compilation-config: {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [...]}` with exactly the
  batch sizes that occur: `max-num-seqs` x (1 + drafted tokens). [1] for one sequence without speculative decoding,
  [1, 2, 3] for MTP 2, [1, 2, 3, 4, 6, 8, 9, 12] for 4 sequences with MTP 2. Eager mode is ~2x slower (7.4 vs
  15.3 t/s).
- **"auto_functionalized was not removed" in `mode: 3`:** a custom op that writes into an input and that Inductor
  cannot turn back into an in-place call. Find it by printing the node in the assertion of
  `torch/_inductor/fx_passes/post_grad.py` (`decompose_auto_functionalized`), then add it to `splitting_ops` together
  with vLLM's defaults (`CompilationConfig._attention_ops` and the KV cache updates; an explicit list replaces them).
  The Flash-Next runtime (flash-next, 2026-11-29): `vllm::ple_offload_host_copy`, whose device pointers are integer
  arguments; with it split off (`QWEN38_TORCH_COMPILE=1`), the decode steps stay full CUDA graphs and are ~1.5 %
  faster (0.4 ms of the RTX 3090's ~13.6 ms per step, the KL divergence at the noise floor), but prompt processing
  of 6.4k tokens was ~10 % slower, so it stays off. Its GPU part per layer is mostly weight reads near the bandwidth
  (W8A16 Marlin at 590-770 GB/s, the skinny Triton GEMVs) anyway (see
  [its README](../vllm-rtx3090-flash-next/changelog.md#torchcompile-works-off-by-default)).
  **Decode-only compilation** (flash-next, 2026-11-30, `QWEN38_TORCH_COMPILE=decode`): a patch of the
  `support_torch_compile` wrapper calls the eager `forward` for batches of more than `QWEN38_COMPILE_MAX_TOKENS`
  tokens, so that only the decode steps use the compiled model. The decode gain stays (+1-3 %), and 32k-token prompts
  are as fast as without it, but 6.4k-token prompts are still 5-8 % slower (with all compiled: -12 %); keeping vLLM's
  custom ops (`custom_ops: ["all"]`) did not change that, nor did running the IR ops of the eager prefill (RMSNorm,
  fused add + RMSNorm, whose priority vLLM sets to `["native"]` when Inductor compiles) on their `vllm_c` kernels
  (1706-1870 vs 2246 t/s, reverted). With the adaptive MTP depth (7 drafts, `MAX_NUM_SEQS=1`), the capture of the
  drafter's prefill CUDA graph fails (`expected size 8==1`). Not the default ([details](../vllm-rtx3090-flash-next/changelog.md#decode-only-torchcompile-skipped-cpu-experts-and-the-adaptive-mtp-depth-2026-11-30)).
- Measure kernels in CUDA graphs (`torch.cuda.CUDAGraph` with 10-20 calls, replayed), not with launches: small
  decode GEMVs are 3-15 µs, of the order of a launch. A torch profile of a served model (`--profiler-config`)
  shows the kernels inside the graphs with their grids, which identifies them.
- **Decode kernels of a small batch** (Qwen4-35B-A3B, RTX 3090, 2026-12-09,
  [README](../vllm-rtx3090/changelog.md#decode-kernels-2026-12-09)): profile a decode step first (the torch
  profile of a served model, kernels per step by name and grid). Whatever is not a weight read near the bandwidth is a
  candidate:
  - BF16 skinny GEMMs through cuBLAS (split-K and a separate reduction, 5 launches per hyper-connection mix, ~45 % of
    the bandwidth): two Triton kernels (split-K partials with the reduction in the last program of each column
    block, an atomic counter it resets, CUDA-graph safe and deterministic; then the fused up projection and gate)
    took ~15.5 instead of ~20 µs per mix, generation +4-9 %. In all, with the draft vocabulary below: Qwen4-35B-A3B
    +23-33 % with 129024 tokens, +11-19 % with 1M (most experts on the Radeon VII), quality within the noise.
  - The MoE routing for Marlin experts (router GEMM, split-K reduction, top-k, moe_align_block_size's two kernels,
    ~19 µs per layer on the critical path) in one Triton launch, the experts with vLLM's `_fused_marlin_moe`: +2 %.
    Match the router's output dtype (BF16 logits in vLLM) before the softmax, or 1-3 of 16 tokens get another
    expert set.
  - `linear-backend: humming` for W4A16 dense layers and a W8A16 lm_head instead of Marlin (sm_86, 1-4 tokens):
    +2 %, prompts the same. `exllama` needs FP16 activations, `triton` has no 8-bit weights on CUDA. With int8
    weights of the hyper-connections' mixing projections (W8A16 too), humming took 460 MiB more VRAM than Marlin
    (+6 % in edits): check the peak when switching.
  - The Marlin MoE GEMMs themselves read the selected experts near the bandwidth (4 verified tokens touch ~30
    experts per layer): nothing to gain there but fewer experts.
  - Requests to another GPU through host memory inside CUDA graphs (the experts of Qwen4-35B-A3B on the Radeon VII,
    [README](../vllm-rtx3090/changelog.md#the-requests-to-the-radeon-vii-2026-12-09)): small `copy_` into
    host-registered memory become `Memcpy DtoH` graph nodes with ~10 µs of gap each; write everything from one
    kernel instead (with the routing that precedes it: ~45 to 12 µs per layer, generation +10 % with 29 such
    layers). One `fence.sc.sys` in the program that publishes the request is enough when it has acquired the other
    programs' writes through an atomic counter (one in every program: 26 µs). Poll the response from one program and
    hand it on through GPU memory: 8 programs polling host memory slowed the kernels beside them up to 10 times.
  - **Side streams once the CPU experts are fast** (Mistral 5 Nano, 2x RTX A4000, 2026-12-21,
    [README](../vllm-rtx-a4000-mistral5/changelog.md#the-gpus-work-in-decode-steps-2026-12-21)): when the CPU answers before the GPU
    needs it in most layers, the GPU's work between the CPU request and its wait is on the critical path again. Starting
    the GPU's own (hot) experts on a side stream with the request, next to the mixer's small kernels and all-reduces, made
    the window 30 µs shorter (278 -> 248 µs) although each kernel took longer; with a layer that was below the size
    threshold of the int8 conversion (cuBLAS BF16 21 µs -> Triton int8 9 µs) 3-3.5 % shorter steps; the int8 latent
    projections between the blocks another 2 %. A hand-written CUDA-core GEMV (16 B per lane, rows sharing the loads of x) beat the Triton
    tensor-core split kernel only for one token, not for the 3-4 that MTP verifies. Split-K kernels that count their
    finished parts in a shared buffer must not share it with a kernel on another stream.
  - **The sum on the side stream too, and small kernels** (the same, 2026-12-22,
    [changelog](../vllm-rtx-a4000-mistral5/changelog.md#2026-12-22-8-the-small-kernels-of-decode-steps-and-the-experts-sum-next-to-the-mixer)):
    the wait for the CPU, the sum, its all-reduce (with buffers of its own) and the projection after it next to the mixer: 2 %
    shorter steps. A top-k of 12 launches took 13 µs even when it had nothing to do; one launch whose blocks wait for each other
    (barriers in persistent GPU memory, at most as many blocks as fit on the GPU at once) 1 µs, and 15 instead of 45 µs for 3 rows of
    4k-100k positions. When the CPU's side is limited by the RAM, shorter GPU work also takes away the time in
    which it reads ahead: most of the gain of the small kernels was lost to later answers of the CPU.
  - **Find what makes the peak of the VRAM before giving up on more experts** (the same,
    [changelog](../vllm-rtx-a4000-mistral5/changelog.md#2026-12-22-9-1888-hot-experts-in-vram-from-the-recurrence-of-prompt-chunks)):
    PyTorch's memory history (`_record_memory_history`, the live tensors at the largest sum) showed that FLA's chunked Gated DeltaNet
    kernels took 1 GiB more than anything else in a prompt chunk of 8192 tokens. Run over 4096 tokens at a time, each part from the last state, the
    peak was 300 MiB lower with the same bits, for 0.7 % of the prompt speed. FLA's kernels give wrong outputs without an
    error if a sequence without tokens comes before others.
  - **Prompt chunks: launch the GPU's own experts before preparing the CPU's** (2026-12-22): after the host has read which
    experts a chunk needs, the GPU is idle until the next launch, and gathering the CPU's inputs took ~2 ms per layer. With the hot
    experts launched first and the copies for the CPU on another stream, prompts were 1-3 % faster.
  - **Hot experts per layer by the router's spread** (Mistral 5 Nano, 2x RTX A4000, 2026-12-21,
    [README](../vllm-rtx-a4000-mistral5/changelog.md#the-wait-for-the-cpu-by-block-and-the-rest-of-todomd-2026-12-21-evening)):
    with a fixed number of experts in the VRAM per layer, the CPU's share is very uneven when the routers of the first layers
    spread the tokens over more experts (~400 effective experts of 512 in the first layer, ~250-300 later): 70 % of the
    GPU's wait for the CPU was in 6 of 29 MoE layers. Per-conversation usage counts give each layer's cold share as a
    function of its number of hot experts; moving slots from the late layers to the first ones, with the same total, made
    decode steps 2-3 % shorter. Keep the numbers to a few values: with 21 different numbers the first prompts of a start were
    3-7 % slower, with 3 not (probably the first use of kernels: Humming caches them by a configuration string that includes
    the number of experts).
  - **An all-gather next to a memory-bound kernel** (2x RTX A4000 over PCIe, 2026-12-21): the 2 MB of FP32 logits took 146 µs
    alone. Overlapping the first half's all-gather with the second half of the lm_head needed a high-priority stream (else
    NCCL's 4 blocks waited for the GEMV's 2048 programs), and then the all-gather took 271 instead of 88 µs: 22 µs saved in
    all, not worth it. The router and the next GEMV of the same input in one launch (each part with its own tiles, so that
    the sums stay the same) saved ~2 µs per layer.
  - **PyTorch's cache and the VRAM's peak in prompts**: logging `max_memory_allocated`, `max_memory_reserved` and the
    segments of `torch.cuda.memory_snapshot()` (the CUDA graphs' pools have a `segment_pool_id`) showed the cause of the peak:
    a 32k prompt allocated up to 11.6 GB and reserved 13.1-13.7 GB, of which the graphs' pools were only 150 MiB.
    `torch.cuda.empty_cache()` after the prompt chunks lowered the idle VRAM by 1.6 GB but not the peaks.
  - **Linear layers for a few tokens on gfx906** (2026-12-10, `vllm-radeon-vii/agx_gfx906/gemv.hip`): exllama's kernel took
    ~44 us for 3 tokens whatever the matrix, 5 times the time to read it. K split into segments for ~500 waves, with the
    last one adding up the partial sums: 15-21 us; a 128 x 2816 FP16 router 120 -> 12 us. Gemma 4 26B-A4B with MTP: +33 %.
  - With the experts on the CPU (Qwen3.8-Flash-Next, RTX 3090 + Radeon VII + Threadripper, 2026-12-09,
    [README](../vllm-rtx3090-flash-next/changelog.md#decode-kernels-2026-12-09)), only the GPU's part of each layer up to
    the CPU request is on the critical path (~200 µs per layer against ~500 µs of the CPU); the work after the request
    (the GPU's own experts, the shared expert, the next layer's pre-gating hints) is free. There ~25 small launches
    of 1-3 µs each cost ~50 µs per layer: the hyper-connection mix in two launches (the same kernels as Qwen4's), a
    rank-1 projection (abliteration) in one instead of four, the runtime's split-K skinny GEMM with its reduction in
    the last program (bit-identical), and a Triton top-k softmax for 512 experts (vLLM's CUDA op runs one block for
    more than 256 experts; the same expert ids, ties to the lower id; one warp per token): 207 -> 195 µs per layer,
    edits +2.5 %. The router and its top-k in one launch were slower (19 instead of 10 µs for 4 tokens): the top-k
    then runs in one program after the GEMV, token after token, instead of one program per token. The
    CPU's experts read the RAM at ~60-69 of ~71 GB/s, so that part has nothing left but fewer or smaller experts.
    Profile it with Nsight Systems (`--cuda-graph-trace=node`); its injection needed ~9 GiB more of the container's
    memory limit.
  - With the experts on the CPU on a 2 GB Pascal laptop GPU (Qwen4-35B-A3B on the MX150, 2026-12-12,
    [changelog](../vllm-t480/changelog.md#decode-kernels-2026-12-12),
    [`profile_kernels.py`](../agx_ai/benchmark/vllm/profile_kernels.py)): in a CUDA graph the kernels follow each other
    after ~0.6 µs, so ~1900 launches per step cost only their run time (~6 ms of 77). A layer is ~1.1 ms of GPU work,
    mostly int4 GEMVs at 39-42 of 48 GB/s, then ~0.7 ms of the CPU's experts. Worth fixing: a GEMV whose rows have
    fewer than 32 blocks of 32 values (K = 256: 24 of a warp's lanes idle, half the bandwidth; one (row, block) per lane
    instead, bit-identical), state that the decode kernels read over PCIe (the Gated DeltaNet's convolution state with
    the KV cache in RAM: 36 -> 8.7 µs per layer with a GPU copy), and a table in pinned RAM that a Triton kernel reads
    (the RoPE table: 4 -> 89 µs per call). cuBLAS's FP16 GEMV for the router (45 µs at 23 GB/s, on the critical path)
    has a faster CUDA-core GEMV, but its other summation order changed some expert choices (mean KLD 0.0186 instead of
    0.0126) for ~1 % of decode, so it was left out: a router replacement should sum like the original. The
    hyper-connection mix of one token in one kernel (SiLU, quantization once per block in shared memory, int4 GEMV, gate
    mix; bit-identical with the Triton kernels' roundings) saved ~3.5 µs per module. In the server, chat +5.5 % and
    edits +1.7 % over the same day's configuration before, about half of the GPU time saved: the CPU's part did not
    shrink. vLLM's fused QSA prepare (one launch for the indexer's and the main attention's norm, RoPE, key pooling
    and cache writes; made to work below sm_89 with an FP8 writer in bit operations) took 12.8 instead of ~136 µs per
    QSA layer, 1408 instead of 1980 launches per step, and gained nothing measurable in tokens/s
    ([changelog](../vllm-t480/changelog.md#the-qsa-prepare-in-one-kernel-2026-12-12)): with the CPU setting the pace, saving
    ~1.5 % of the GPU's time is below the noise of a run.
  - Use the edit test (`bench_http` `edit`, draft acceptance ~99 %) for A/B tests of kernels: it repeats within
    ±0.5 %, chat and code context within ±5-10 %.
- Keep the compile caches on a volume (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, the `vllm-cache` volume):
  gfx906 first start ~6 min, later 1.5-3 min. `TORCHINDUCTOR_COMPILE_THREADS=1` when the RAM is nearly all pinned.

## Scheduler: `max-num-seqs`, `max-num-batched-tokens`

- `max-num-batched-tokens` (the prefill chunk) 2048 on Ampere, 1024 on the 1-GPU A4000, 512 on gfx906 and for Gemma
  4 31B. Larger chunks were not faster (4096 on the RTX 3090 Qwen: same pp, 139k vs 147k context; 8192 at TP2: same
  pp, -0.5 GiB of KV) or cost half the context (RTX 3070 Gemma: +8 % pp).
- Gemma 4 encodes each image or video in one chunk (bidirectional attention), so the chunk limits the media size
  (512: a video of 6 frames).
- `max-num-seqs`: 1 for a single user on a tight GPU, 4 for agents and PaperQA2, 8 at TP2. DFlash2 reserves pages for
  8 verified tokens per sequence; it is as fast as MTP for 1-2 agents, MTP faster at 4.
- With experts behind PCIe (Qwen4-35B-A3B with 29 layers' experts on the Radeon VII), `max-num-seqs: 2` still pays
  off for agents: two agents with cached 16k contexts at 241 t/s in total (144 t/s each) instead of 169 t/s one
  after the other (262k with 5 layers: 292 vs 199 t/s), as the decode of 6 tokens costs less than twice that of 3. Two new prompts at once were
  slower in total (181 vs 221 t/s), since one's prefill delays the other's decode. A single request is as fast as
  with `max-num-seqs: 1`; the KV cache is shared, so one request can still use all of it.
  Fewer MTP drafts for two requests (`num_speculative_tokens_per_batch_size: [[1, 1, 2], [2, 2, 1]]`) were 2-3 %
  slower in total: not adopted.
- **Space out prompts next to answers with `prefill-schedule-interval`** (Mistral 5 Nano, experts streamed per chunk,
  2026-12-20): if a chunk takes 1.5-2.5 s, an answer gets one step per chunk while another request's prompt is read (4.5
  t/s). With a chunk only every 16th / 32nd step: 22 / 41 t/s, and the 90k-token prompt 16 / 22 % longer. Without other
  requests, it has no effect.
- **Parallel requests with cold experts on the CPU are bound by the RAM** (Mistral 5 Nano, 2026-12-20): 4 requests need
  ~27 cold experts per block instead of 8-10, so a step takes ~2.5 times as long: 283 instead of 138 t/s while all
  generate. More CPU threads did not help, as 16 already read at the RAM's 65 GB/s.
- **Test parallel requests with prompts that share a chunk** (2026-12-20): tests with long prompts passed, as each
  prompt filled its chunks alone, while several short ones in one chunk broke the server for good within seconds. Cause:
  `token_to_seq` of the DSA indexer's prompt metadata is the request of each *context position*, not of each query token
  (that is where `cu_seqlen_ks` equals the request's start in `cu_seq_lens`). With one request both are 0. Random
  prompts of 300-16000 characters from 4 clients, each with a fact to find, showed it in 5-40 s
  ([`parallel_check`](../agx_ai/benchmark/vllm/parallel_check.py)), and `CUDA_LAUNCH_BLOCKING=1` the kernel.

## Prefix caching

- `enable-prefix-caching: true` everywhere. Hybrid (Gated DeltaNet) models checkpoint their states only at block
  boundaries (`mamba-cache-mode: align`; blocks of 784-3200 tokens), so part of a returning prompt is recomputed.
- With prefix caching, hybrid models also **end each prefill chunk at a block boundary**
  (`_mamba_block_aligned_split` of the scheduler): make `max-num-batched-tokens` a multiple of the block size (in the
  startup log: "Setting attention block size to N tokens"). Qwen4-35B-A3B on the RTX 3090, blocks of 1152: chunks
  of 1024 ran as 1024 + 128 (prompts 5300-5850 t/s), 1152 gave 7200-8000 t/s for +16 MiB; see also the MX150 below.
- The prompt's **last chunk** is not split there: the backend saves the state of the last cacheable boundary inside
  it (the prefill checkpoint, `compute_mamba_prefill_checkpoints`), if the query starts hash-aligned and the boundary
  is at an aligned offset in it, and the scheduler publishes that block as cached either way. Anything that changes
  the query of that chunk (micro-batches, below) must keep it, or the prefix cache serves the block's previous
  contents to the next request with that prefix (Qwen4-35B-A3B with `dbo-schedule: offload-overlap`, 2026-12-06:
  answers like "duct Register Register ..." after a long prompt had left its data in the freed blocks; on a fresh
  server only a zeroed conv state, i.e. slightly worse answers).
- **Models with a sliding window: set `prefix-cache-retention-interval`** (vLLM 0.36, muse-glimmer, 2026-12-23). At the default of 0,
  the sliding layers and a DFlash drafter keep only the window before the end of each prompt. Conversations that grow hit it.
  Another question about the same text that is a few tokens shorter can miss it completely, and then the whole prompt is computed
  again (31 min for 1M tokens). An interval (a multiple of the common block size, here 20480 tokens) adds places to continue
  from. The windows kept there take cache from other conversations, so do not make it much smaller. The hit rate of a
  test that only repeats or extends its prompts does not show this.
- Test returns with [`../agx_ai/benchmark/vllm/prefix_return.py`](../agx_ai/benchmark/vllm/prefix_return.py) and concurrent agents
  with [`../agx_ai/benchmark/vllm/concurrent_agents.py`](../agx_ai/benchmark/vllm/concurrent_agents.py). Check the
  answers of returning prompts after a long prompt of other content too (it fills the freed blocks with other data):
  a fresh server hides stale state, as its blocks are zero.

## CPU KV offloading

- **The attention K/V in RAM (HyperQwen's `HOST_KV`, vLLM's HiSparse tier, Qwen4 only):** for a sparse-attention model
  the card keeps only the selection index, the pages being written and the rows read last. hyperqwen-qwen4: 524288
  tokens of Qwen4-35B-A3B with MTP in 6 GiB of RAM, where an on-card cache of the same VRAM (~1 GB) held ~59k tokens;
  generation 285-309 t/s at 6.4-100k, prompts 6100-6950 t/s (4810 t/s over 523k tokens), against 232-259 t/s with
  the KV cache and experts split between the RTX 3090 and the Radeon VII (rtx3090-qwen4, 1M tokens, same day).
- `kv-offloading-size: <GiB>` with `kv-offloading-backend: native` (pinned RAM): a 25k-token conversation returned
  after eviction in 1.7-4 s instead of 26 s (RTX 3090 Qwen), 0.2 s instead of 27 s (radeon-vii Gemma), without a
  GPU memory or speed cost on single-GPU setups. Size it by the bytes per token (Qwen3.8-27B ~36 KB; hyperqwen
  ~100 KB with its recurrent snapshots, so 32-40 GiB).
- **Gotchas:** needs `v0.34.patch` for `expandable_segments` (`enable-cumem-allocator` needs more memory); Gemma 4 with
  its MTP drafter needed a scheduler fix in `v0.34.patch`; its GPU buffers caused an OOM on the first request on the
  1-GPU A4000; the second TP rank fails `cudaHostRegister`; pointless when the GPU cache is as large as the CPU cache;
  incompatible with the Flash-Next runtime. Use `docker compose stop` instead of `docker rm -f` (unpinning takes a
  while), and give hyperqwen its own `shm_size` instead of `ipc: host`.
- **Hybrid model with a 1M-token GPU cache** (Qwen4-35B-A3B, RTX 3090 + Radeon VII, 2026-12-06): 16 GiB hold 1.36M
  more tokens (~12.4 KB per token with the Gated DeltaNet states); a 100k-token conversation came back in 0.33 s
  instead of 13 s after 1.2M tokens of other prompts, no VRAM, generation unchanged (A/B twice). `qwen4.patch` has the
  same `expandable_segments` exemption as `v0.34.patch`. Greedy answers of this model are not reproducible even
  between two GPU prefix-cache hits, so `prefix_return.py` now also compares the return with the GPU hit.
- **Slow prefill makes it worth more** (MX150, 2026-11-30): E2B 12k tokens back in 0.67 s instead of 62 s (3.3 KB per
  token in RAM), 26B-A4B 6k tokens in 2.4 s instead of 84 s (28 KB per token), the same greedy answers, no GPU memory
  or speed cost even on 2 GB. The region is a `/dev/shm` file (4.29 GB for 4 GiB).
- **The live K/V of sparse attention in pinned RAM** (flash-next, 2026-12-04, `QWEN38_HOST_KV_BYTES`, after Millie
  Runtime): not an offload of cached prefixes but the working KV cache. Flash-Next's QSA layers read only the 2048
  tokens that their indexer selects per query, so the K/V can stay in RAM and be read over PCIe in decode (~22 GB/s
  for 1 KiB rows). vLLM's block pool gets a second tier of block ids whose pages, in CUDA VMM address ranges
  shared with the VRAM pages, are pinned RAM (`cuMemCreate` with a host location), so the kernels are unchanged;
  prefill copies a request's host blocks to a VRAM staging area first (otherwise each of 8192 queries reads its
  2048 rows over PCIe). All K/V in RAM: -2.8 GiB of VRAM, but decode up to ~17 % slower at short contexts; the
  attention blocks therefore spill: VRAM first, RAM beyond, as fast as before (KV pool 287k -> 529k tokens for 3.8 GiB
  of RAM). With YaRN (factor 4) for positions beyond the trained 262144: 1M tokens of context with 13.3 GiB of
  pinned RAM, retrieval right at 250k-900k tokens (46/48 questions), decode at 500k as fast as at 6.4k (61 t/s,
  ~85 % of the K/V in RAM), prompts 2066 t/s at 500k; but YaRN moves the output at all lengths (KLD 2.8 times the
  noise floor at 8-75k tokens), so a separate configuration for long documents
  ([details](../vllm-rtx3090-flash-next/changelog.md#ideas-from-millie-runtime-kv-in-ram-yarn-and-a-routing-bias-2026-12-04)).

## Speculative decoding

- **DFlash2 at temperature 1.0: sample the drafts** (muse-glimmer, vLLM 0.36, 2026-12-23): `"draft_sample_method":
  "probabilistic"` instead of the most likely tokens gave 147 instead of 124 t/s in chats (15 drafts), and
  `"rejection_sample_method": "block"` accepts at least as many. Neither changes the distribution of the output. For a dense model
  whose steps are bound by reading the weights, up to 16 tokens cost the same: use all drafts of a block (15 vs. 7: +12 %).
- **Drafts from the context next to DFlash2** (muse-glimmer, 2026-12-23, [`lookup.py`](../agx_ai/vllm/muse_glimmer/lookup.py)): vLLM's runner has the
  tokens of all requests on the GPU (`req_states.all_token_ids`, with `prefer_dense_token_history`). If the last 6 occurred
  before, the tokens after them replace the drafter's: code edits 238 -> 539 t/s, chats unchanged, 26 us per step for 1M
  tokens. With sampled drafts, the rejection sampler needs a distribution with all probability on the proposed token.
- **An int8 drafter** that was trained with BF16 activations (DFlash2 of Muse Glimmer 1.5): the same acceptance, chat +9 %.
- **MTP:** `speculative-config: {"method": "mtp", "num_speculative_tokens": 2}` (Gemma 4 needs its assistant drafter
  as `"model"`). A4000 TP2 Qwen chat 37.5 -> 55.4 t/s; RTX 3070 Gemma +19 %; Meteor Lake iGPU (v2 Level Zero adapter) Gemma 4 E2B
  +40 %, E4B +60 % (3 tokens), 26B-A4B +54 % (3 tokens, int4 drafter), Qwen3.6-35B-A3B +47 %. 3 tokens were faster only for edits.
  Rejected where the drafter costs too much context (Gemma 4 31B on the RTX 3090: 8192 tokens; Qwen on the Radeon
  VII: 9.2k).
- **The MTP drafter's own embedding and lm_head:** vLLM shares the target's only if the drafter has none of its
  own. Qwen4's drafter in the `qwen4` image allocated both in BF16 (2 x 0.95 GiB; out of memory on 24 GB):
  [`qwen4.patch`](../vllm/v0.36.patch) creates them on the `meta` device and sets
  `has_own_embed_tokens`/`has_own_lm_head` to false. Check the startup log for a shared embedding with new models.
- **Qwen4-35B-A3B (RTX 3090):** MTP 2 chat 205 t/s, MTP 1 199, MTP 3 192 (edits 262 / 220 / 258); MTP 3 also needs
  more KV cache per request.
- **Fewer drafts with experts outside the GPU** (Mistral 5 Nano, cold experts on the CPU and a second GPU, 2026-12-18):
  every drafted token adds (token, expert) pairs to each MoE block that the CPU computes while the GPU waits. MTP 2
  instead of the model card's 3: the CPU's share 270 -> 222 µs per block, acceptance 29 -> 41 %, chat +6-10 %, prompts at
  32k +11 %; edits 3 % slower.
- **Let the number of drafts follow the acceptance** (Mistral 5 Nano on two RTX A4000, 2026-12-19): 3 drafts instead of 2
  make a step ~16 % longer there: edits +5 %, chat -5 %. vLLM's runner can change the number from step to step (its
  `num_speculative_tokens_per_batch_size`), but chooses it by the batch size only. With the scheduler choosing it from the
  averages of the last ~16 steps ([`agx_draft_count.py`](../agx_ai/vllm/nemochonk/agx_draft_count.py), for one request at
  a time): edits 193 instead of 182 t/s, chat and long answers unchanged.
  On the RTX 3090 (2026-12-20): edits +6 %, with a threshold of 0.21 instead of 0.16 (else chat -3 %).
  On the Meteor Lake iGPU (2026-12-31, [`draft_count.py`](../agx_ai/vllm/intel/draft_count.py)): edits +20-25 % for Gemma 4 E2B
  and E4B (3-7 drafts instead of 3), +12-27 % for Qwen3.6-35B-A3B (2-4 instead of 2), +13 % for Qwen4-35B-A3B (2-3 instead of 2), chats
  unchanged. Take the best fixed number as the least one, and check up to how many rows the kernels keep their fast path: one
  draft too many made edits 40-50 % slower ([details](../vllm-l14/changelog.md#the-number-of-drafted-tokens-by-the-acceptance-2026-12-31)). No gain for Gemma 4 26B-A4B, where each
  draft makes a step a third longer.
- **Quantize the drafter** (Gemma 4, 2026-12-10, [`quantize/gemma4_assistant.py`](../agx_ai/vllm/quantize/gemma4_assistant.py)):
  Google's QAT assistants are trained for Q4_0, so int4 drafts as well as BF16 (31B: acceptance 57 % with both) with 250
  instead of 900 MiB; with the lm_head's rows of 28928 frequent tokens
  ([`gemma4_draft_vocab.txt`](gemma4_draft_vocab.txt)) 100-124 MiB. Chat +8 % and +4 %, edits +14 % and +5 %. Then draft
  more: for 31B, 6 tokens instead of 4 gave +25-30 % in code edits at the same chat speed.
  On the Meteor Lake iGPU it decides whether MTP helps at all (26B-A4B, 2026-12-23): with the BF16 drafter, whose 0.5 GB
  lm_head is read once per drafted token, chat fell from 17 to ~9 t/s; with the int4 one and 28928 tokens (97 MiB) it is
  26.5 t/s, and edits 30.8 instead of 16.1 ([details](../vllm-l14/changelog.md#mtp-for-gemma-4-26b-a4b-2026-12-23)). E2B and
  E4B: chat +24 % and +14 %, edits +47 % and +17 %, with 3 drafted tokens instead of 2 and 3 (the BF16 drafters' layers run
  on oneDNN's slow GEMV there; [details](../vllm-l14/changelog.md#int4-drafters-for-gemma-4-e2b-and-e4b-2026-12-23)).
- **A drafter that shares the target's KV cache can destroy it** (Gemma 4 with an int8 KV cache, vLLM v0.30, fixed upstream by
  v0.35): the Triton backend filled the cache's scales with 1.0 at the first forward pass of each attention layer, also of the
  drafter's, i.e. after the first prompt. The first answer after a start was garbled, with plausible speed and acceptance.
  Read the text of the first answer after every change of the speculative decoding, not only the speeds.
- **Drafting from part of the vocabulary** (Qwen4-35B-A3B, RTX 3090, 2026-12-09): with greedy drafting
  (`draft_sample_method` greedy, the default) the drafter needs only the argmax of its logits, but it computes them
  over the whole vocabulary: with 248320 tokens and an int8 lm_head, 0.6 ms per drafted token, 1.8 ms (~15 %) of a
  decode step with 3 drafted tokens. The most frequent tokens (the model's own outputs and a code corpus,
  [`../agx_ai/vllm/draft_vocab.py`](../agx_ai/vllm/draft_vocab.py)) in a Triton GEMV over their int8 rows: 32768
  tokens (~93 % of generated tokens, 64 MiB) in 0.09 ms, 49152 (~96 %, 96 MiB) in ~0.13 ms. Generation +10-17 %,
  edits +14 %; the output is the same, as the target verifies every token (`QWEN4_DRAFT_VOCAB` of
  [`qwen4.patch`](../vllm/v0.36.patch)). Copying code is sensitive to rare identifier pieces: 16384
  tokens cut the edit test's acceptance to 90 %, and with one list 32768 to 95.6 % (49152: 99.1 %, as with the full
  vocabulary). Worth checking for any MTP model with a large vocabulary: the drafter's lm_head is read once per
  drafted token.
- **Qwen4-35B-A3B with the experts on the CPU** (MX150, 2026-12-06): MTP 1 accepted 72 % in chat (edits 99.9 %), but
  a step took 177 instead of 111 ms, as the draft token's experts double the CPU's work: chat 9.8 t/s against 8.6-9.1
  without MTP and 10.2-11.0 with the GPU copy of the Gated DeltaNet states (which excludes speculative decoding).
  Its drafter needed several loader fixes in `v0.34.patch` to fit on a 2 GB GPU (shared embedding and lm_head, experts
  created in pinned RAM, the mrope table capped).
- **DFlash2** (hyperqwen `SPEC=dflash2`): a 7-token block drafter plus lookup drafting from the context. RTX 3090
  chat 136 vs 83 t/s with MTP, code edits 290 vs 112 t/s, 80 t/s at 100k; PaperQA2 on the A4000 1.5x stock vLLM.
- **DFlash2 transfers to finetunes:** the drafter of Qwen3.8-27B accepted Terminal-RSI-27B's tokens better than the
  base model's (35-45 % vs 26-33 %), and beat the finetune's own MTP head (int8, 3 drafts) by 36 % in chat and 2x in
  edits (RTX 3090).
- **N-gram drafting alone and MTP are bad for MoE models with experts on the CPU or behind PCIe:** verifying more
  tokens reads more experts (flash-next on the RTX 3070: edits 1.7x, everything else 2-4x slower). The same for
  Qwen4-35B-A3B on the MX150 (2026-12-07, 3 drafts): edits 11.7 instead of ~10 t/s, chat 4.2 instead of 10.7.
- **N-gram drafts: which match to copy from matters more than how many tokens** (2026-12-23, Qwen4-35B-A3B on the CPU,
  [changelog](../vllm-frame/changelog.md#qwen4-35b-a3b-better-n-gram-drafts-2026-12-23)): the latest earlier occurrence
  of the last 4 tokens is often the wrong one of several in a file. The longest match of up to 8 tokens, and of equally
  long ones the one nearest to where the last copy would go on, took the acceptance in edits from 85 to 99 % and edits
  from 14.4 to 18.4 t/s (`ngram_match` of `agx_ai/vllm/frame/cpu_mtp.py`). With vLLM's own `ngram`, a larger
  `prompt_lookup_max` alone gives most of it (simulated: 1.82 -> 2.15 times no drafts with 12 instead of 4). Compare
  draft policies offline, on recorded tokens of the server with the measured step costs: seconds instead of a server run
  each. In chats and questions about code, n-gram drafts gain only 2-4 %. Up to 15 drafts instead of 7 made edits
  another 6-10 % faster ([changelog](../vllm-frame/changelog.md#qwen4-35b-a3b-up-to-15-n-gram-drafts-2026-12-23)),
  about half of what the simulation had promised (18-22 %): use it to rank policies, and the server for the gain.
- **MTP, but n-gram drafts while a request copies:** on the Steam Frame (Gemma 4 E4B / E2B on the CPU, 2026-12-23,
  [changelog](../vllm-frame/changelog.md#gemma-4-n-gram-drafts-while-a-request-copies-2026-12-23)), the drafts come from
  the text being copied (up to 31 tokens) once the lookup's own proposals have been right long enough (checked in every
  step, also in those with MTP drafts, at no cost): edits 57 / 77 % faster than with up to 7 MTP drafts, ~2x after 32k
  tokens of code, chat the same. Not tried on the GPUs: there, the drafter and each further verified token cost
  something else, and the CUDA graphs need a size for the longer steps.
- **...unless the drafts are adaptive:** on the Steam Frame (Qwen4-35B-A3B with its experts on the SSD, 2026-12-09,
  [`../vllm-frame`](../vllm-frame/changelog.md#qwen4-35b-a3b-skipped-experts-and-n-gram-drafts-2026-12-09)), a step over
  2 / 5 / 8 tokens costs 1.8 / 2.5 / 3.1 decoding steps (1.5 / 2.7 / 3.6 with the whole-layer decoding ops of
  2026-12-11, whose one-token steps got cheaper; re-measuring the costs then gave chats +2-4 % and code context
  +7 %). The CPU runner's n-gram proposer checks every proposal
  against the tokens that follow, drafted or not (free), keeps an acceptance estimate per request and match length,
  and drafts only as many tokens as maximize the expected tokens per cost: edits 7.2 -> 12.9 t/s, chat and code
  context within the noise (fixed drafts: chat -16 %, a numbered list -43 %). For hybrid models, check that the
  recurrent states roll back (identical greedy output) and that the drafts' state blocks fit the KV cache memory.
- **vLLM pads new one-token requests with `-1` drafts** (all of the prompt but the last token from the prefix cache)
  to keep the batch shape for CUDA graphs; a runner without CUDA graphs that takes the drafts as tokens crashes
  (`index -1 is out of bounds`). The Frame's [`vllm-cpu.patch`](../vllm-frame/vllm-cpu.patch) skips the padding on
  the CPU.
- **External Qwen3.5 draft models do not work in v0.33.0** (`method: draft_model`, e.g.
  nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft): the draft config is rewritten into an MTP head, and once that is skipped, the
  v2 runner's draft speculator does not keep the draft's Gated DeltaNet state (acceptance 1-12 %); the v1 runner
  rejects M-RoPE drafts. See [`../vllm-rtx3090`](../vllm-rtx3090/README.md#external-draft-model-qwen35-4b-qwen38-27b-draft-2026-11-23).
- **The rejection sampler sorts the vocabulary for top-k/top-p** when fewer than 8 rows are verified (vLLM 0.31-0.33:
  `apply_top_k_top_p` uses its Triton kernel only from 8 rows): with MTP 3 (4 rows of 248320 logits, top_k 20,
  top_p 0.95) 919 µs per step on an RTX 3090, with the Triton kernel 248 µs and the same tokens kept. flash-next
  lowers the threshold to 2 rows (`flash-next.patch`): -0.6 ms per decode step. Check it in a profile of the step's
  tail (`--profiler-config '{"profiler":"torch","torch_profiler_dir":...}'`, `POST /start_profile`).
- **Profile with the production sampling parameters:** the gfx906 fork's own top-k for k <= 64
  (`VLLM_GFX906_SORT_FREE_SMALL_K`, `torch.topk` over the vocabulary and two host syncs per step) made Gemma 4 with its
  default top-k 64 generate 33 % slower (115 vs 166-173 t/s chat), and Qwen3.8 (top-k 20) 5-8 %; a greedy profile
  showed no difference. Timing 256-token requests with greedy, temperature-only, top-k-only and top-p-only sampling
  found it in minutes. `../vllm-radeon-vii` sets it to 0 (vLLM's Triton top-k, as fast as greedy).
- **More drafts with experts on the CPU do not pay off** (flash-next, 2026-11-26, measured): an adaptive depth
  (`QWEN38_MTP_ADAPTIVE`: the scheduler chooses 1-7 drafts per step from the per-position acceptance and the
  measured step time per depth; the V2 model runner verifies that many with a full CUDA graph per verify length)
  reached ~7 tokens per step in code edits instead of 3.95, but at the same speed: each further verified token
  added ~3.5 distinct CPU experts per layer (memory-bound, ~31 µs each), i.e. nearly the cost of a token of its own,
  and chats lost 8-14 %, as the drafter drafts all 7 tokens in one fused graph anyway. A trace-based estimate
  (+21-34 % in edits) was far off: measure the step time at the real depth. It pays off only when the experts of an
  extra token are cheap (on the GPU). Depths 5-8 need `--block-size` 192 there (the QSA indexer's ring of 12).
  Read the per-position acceptance from vLLM's `SpecDecoding metrics` log lines. With the drafter drafting only the
  chosen number (2026-11-30: the V2 model runner passes `num_spec_tokens_to_schedule` to the speculator, one CUDA
  graph of the fused draft loop per number), it gains +5 % in chats and +9 % in code edits for one request, but needs
  `MAX_NUM_SEQS=1` there, so it stays off ([details](../vllm-rtx3090-flash-next/changelog.md#decode-only-torchcompile-skipped-cpu-experts-and-the-adaptive-mtp-depth-2026-11-30)).
- **Skipping experts with a small routing weight** (flash-next, 2026-11-30, `QWEN38_CPU_EXPERTS_SKIP_BELOW`): the CPU
  leaves out its (token, expert) pairs below a weight threshold (not renormalized). The CPU's experts mostly have
  weights of 0.06-0.10 (of 1 over a token's 10 experts): 0.03 skipped ~2 pairs per step (no effect), 0.06 skipped
  ~40-125 for +3-12 % in decode at a KL divergence 38 % above the noise floor, and 0.10 skipped ~650 of ~900 for
  +26-56 %, but the output broke down at 60k tokens (a NaN log-probability). Off by default
  ([details](../vllm-rtx3090-flash-next/changelog.md#decode-only-torchcompile-skipped-cpu-experts-and-the-adaptive-mtp-depth-2026-11-30)).
  On the Steam Frame (Qwen4-35B-A3B, uncached experts skipped, 2026-12-11), the retrieval test's short answers did
  not show the loss of a threshold of 0.15, but **replaying long reference answers** through decoding steps did (2100
  tokens, top-20 log-probabilities: 4x the noise floor's KL divergence, twice the NLL of the reference); 0.05 was at
  the noise floor ([details](../vllm-frame/changelog.md#qwen4-35b-a3b-decoding-steps-without-the-compiled-graph-2026-12-11)).
- **3-bit cold experts** (flash-next, 2026-11-30, not adopted): requantizing the CPU's INT4 experts (group 128) to
  8 levels (simulated in the INT4 layout, `QWEN38_CPU_EXPERTS_FAKE_Q3`) has a relative weight error of 0.18 and 5x
  the noise floor's KL divergence (7x at the 99th percentile), more than skipping experts below a weight of 0.06.
  Other 8-level codebooks were not better. The 24 % fewer bytes would also mostly go into unpacking, as the INT4
  kernel is already near the memory bandwidth with 8 threads
  ([details](../vllm-rtx3090-flash-next/changelog.md#3-bit-cold-experts-not-adopted-qwen38_cpu_experts_fake_q3-for-measurements)).
- **Split short and medium prefills between the CPU and the streamed experts** (flash-next, 2026-12-02,
  `QWEN38_CPU_PREFILL_SPLIT=1`): streaming the cold experts to the GPU costs ~2.1 s per prefill chunk however short,
  so prompts of 0.4-4k tokens all waited ~2.1 s. In chunks of 65-4096 tokens the CPU now computes the least used of
  the streamed experts of each layer (the GPU's cost per expert is a fixed copy, the CPU's grows with the tokens),
  as many as it finishes meanwhile: modelled from the CPU's measured requests and scaled per step by the measured
  ratio of the GPU's to the CPU's time (CUDA events), since the copies run ahead across layers. First token after
  0.46-0.70 s for 54-500 tokens and 0.97 s for 1270 tokens instead of 2.1 s, code-edit prompts +13 %, quality within
  the noise floor. Above ~4096 tokens, sending x to the CPU and its FP32 result back (T x H x 4 bytes each way per
  layer) cost more than it saved (all chunks split: long prompts -30 %). The same idea as the T550's split prefill
  below, with the GPU streaming instead of copying all experts. Also, the CPU's prefill kernel with int8
  activations as in decode: 1.9-2.1x as fast
  ([details](../vllm-rtx3090-flash-next/changelog.md#split-prefill-and-int8-cpu-prefill-2026-12-02)).
- **A routing bias toward the experts outside the CPU** (flash-next, 2026-12-04, `QWEN38_ROUTE_BIAS`, after Millie
  Runtime's hot experts): in decode, b is added to the router logits of the experts on the GPUs (24 + 135 per layer),
  and the mixture weights come from the original logits over the selected experts. b = 0.5: edits +35 %, mean KLD
  0.0038; b = 1: edits +81 %, chat +20 %, mean KLD 0.0056 (noise floor 0.0026), the same retrieval answers; from 2 on,
  clearly worse (b = 3: 159 instead of ~166/176 retrieval answers, edits no longer verbatim). The MTP head's own
  routing is unbiased, so its drafts are accepted less often at a large bias. Off by default (it changes the output)
  ([details](../vllm-rtx3090-flash-next/changelog.md#routing-bias-toward-the-gpus-and-the-radeon-viis-experts-qwen38_route_bias)).
- Measure with the `chat`, `depth` and `edit` tests of `bench_http.py`; the raw generation test with
  repeated text gives ~98 % acceptance.

- **Fewer drafts per request with more requests:** `"num_speculative_tokens_per_batch_size": [[1, 1, 15], [2, 2, 7], [3, 4, 7]]`
  (muse-glimmer) keeps the tokens per step where a CUDA graph and a fast kernel exist.

## Tensor parallelism (2x RTX A4000)

- **PCIe P2P needs the IOMMU out of the way** (no NVLink, AMD IOMMU): before `iommu=pt`, P2P copies returned
  corrupted data, NCCL hung (`NCCL_P2P_DISABLE=1` sent it through host memory) and the custom all-reduce spun
  forever. With `iommu=pt` (2026-12-14): copies intact at 26 GB/s, NCCL `via P2P/CUMEM`, the same logits, prompts
  +10-25 % and generation +1-11 % with TP 2 (a 20 MiB all-reduce 2858 -> 1126 us, a 10 KiB one 20.5 -> 18.2 us).
  Through host memory, `NCCL_PROTO=LL` cost 16 % pp.
- **The custom all-reduce** works with P2P (+4 % for HyperQwen, +5-11 % for Gemma 4 26B-A4B), but cannot share the
  buffers of `expandable_segments:True` over CUDA IPC (`custom_all_reduce.cuh:166 'invalid argument'`; HyperQwen's
  launcher turns that setting off), and costs 250-900 MiB per GPU: off on the A4000 for now.
- **Small all-reduces by writing instead of reading** (Mistral 5 Nano, 2026-12-22, `agx_ai/vllm/nemochonk/agx_push.py`,
  [changelog](../vllm-rtx-a4000-mistral5/changelog.md#2026-12-22-all-reduces-in-one-crossing-of-the-bus)): the custom
  all-reduce crosses the bus three times (start flag, read, end flag), which is all of its time for a few KB. Each GPU writing
  its input into an inbox of the other one, with a NaN pattern as the mark of an empty word instead of flags, takes 2.6-3.3
  instead of 5.4-5.9 µs, and an all-gather of a decode step's FP32 logits 80-111 instead of 126-157 µs (NCCL): decode steps
  with ~110 all-reduces 3-4 % shorter. No CUDA graph shares PyTorch's memory between the processes then, so that
  `expandable_segments:True` works with TP 2: 1.3-1.6 GiB less at the peak of a prompt, the same peak in every start, and room for 28 %
  more hot experts (another 3-5 % per step,
  [changelog](../vllm-rtx-a4000-mistral5/changelog.md#2026-12-22-2-expandable-segments-and-more-hot-experts)).
- **Large all-reduces through the copy engines** (Mistral 5 Nano, 2026-12-22, the same module,
  [changelog](../vllm-rtx-a4000-mistral5/changelog.md#2026-12-22-7-the-all-reduces-of-prompt-chunks-through-the-copy-engines)): between
  two RTX A4000, a peer copy into a buffer in the other GPU's memory (`cuStreamWriteValue32` after it, `cuStreamWaitValue32` on the other
  side) reaches 23 GB/s, where NCCL, vLLM's custom all-reduce and kernels that read or write over PCIe reach 17-19. It
  needs no SMs, so the model can compute something else meanwhile, and a row-parallel projection can send its first tokens
  while it computes the others. Prompts 2-4.5 % faster in all. Such a call has ended only when the GPU's own copies have left as well as
  all of the other's data arrived: without that, the memory of the input was used again too early now and then, which only retrieval at 300k tokens
  showed clearly
  ([how it was found](../vllm-rtx-a4000-mistral5/changelog.md#a-fault-of-the-large-all-reduces-and-how-it-was-found)). For a change of the
  communication or of streams, compare with fixed experts and at depth, and measure the noise floor on the same day.
- vLLM 0.35 on 2 GPUs uses PyNCCL for the all-reduce: FlashInfer's is not supported for `world_size=2`, the
  symmetric-memory one not on sm_86.
- Split an embedding server on the same GPUs with TP too, so that the LLM gets an equal KV cache on both GPUs.
- **Qwen4-35B-A3B with TP 2** (2026-12-14/15, [README](../vllm-rtx-a4000-hyperqwen-qwen4/README.md)): HyperQwen's Qwen4 track
  (NVFP4 experts, adaptive MTP, drafts copied from the prompt) against the image of `vllm-rtx3090/qwen4.md` (GPTQ int4,
  MTP 3): chat 235 vs 196 t/s (~5 % of it HyperQwen's custom all-reduce), edits 1439 vs 295 t/s, prompts 4600-4950 vs
  5740-6130 t/s, 188k vs 388k KV tokens in 1.6 vs 3.0 GB per GPU, the same retrieval score; with 4 slots, 4 and 8
  concurrent agents about equally fast (397-462 vs 407-429 t/s), HyperQwen with 8 slots 675 t/s. `qwen4.patch` ran
  unchanged with TP 2. `bench_http.py`'s concurrency prompts repeat text, which HyperQwen's `spec-lookup` copies
  (one request 1330 t/s against 235 in chat): compare concurrency with `vllm/concurrent_agents.py` there. HyperQwen's
  63 copy rows (`KCOPY`, taken while `KVM` >= 325 MB per sequence, in bytes also with NVFP4) cost ~0.9 GiB per GPU;
  `KCOPY=24` asked explicitly doubled edits with 8 slots (972 vs 488 t/s, `tp2` with 524288 tokens).
- **Where a TP 2 decode step goes** (Qwen4-35B-A3B with HyperQwen, MTP, 2026-12-15): routed experts 19 %, int8 GEMVs
  17 %, hyper-connections 16 %, int4 GDN projections 14 %, the custom all-reduce and the vocabulary all-gather only
  6 %. Launch configs tuned for one GPU are keyed by the weight's shape, and the halved shapes of TP 2 miss the tables:
  4 of HyperQwen's 6 per-rank int8 GEMV shapes ran a generic config. Retuned on the A4000, the shared expert's
  gate_up took 44 % less in isolation but nothing end to end, as the shared expert runs on a side stream next to the
  routed experts: check the stream in the profile before tuning a kernel.
- TP2 vLLM vs llama.cpp: pp 1.4x, 4 concurrent 8k requests 1.6x; long-context tg better only with int8 + CUSTOM.

## MoE and weights on the CPU

The skill `optimize-vllm-kernel-cpu` describes the method for the CPU kernels here and in "Arm CPUs (frame)".

- **Stock UVA:** `offload-backend: uva`, `cpu-offload-gb: <upper bound>`, `cpu-offload-params: [experts, embed_tokens]`:
  the GPU reads only the selected experts over PCIe (Gemma 4 26B-A4B on 8 GB: 26.6 t/s, PCIe-bound; pp 2-2.5x slower
  than llama.cpp). `offload-backend: prefetch` copies whole layers, which is wrong for MoE decoding.
- `v0.34.patch` fixes UVA: exactly sized pinned memory (PyTorch rounds up to the next power of two: 47.6 -> 64 GiB),
  the Marlin MoE repack without full GPU copies, and quantized embeddings.
- `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` (Flash-Next; Qwen4 in the `qwen4` image): the 512 MiB default OOMed on the
  first request, or in the startup profiling. Qwen4-35B-A3B deep into a 1M-token prompt (2026-12-06, torch profiler):
  per 1152-token micro-batch, the indexer's logits grow from 3.6 to 58 ms and its top-k from 2.1 to 55 ms between the
  start and ~900k tokens, while the sparse attention stays at ~22 ms (the micro-batch 143 -> 252 ms). 512 MiB (with
  one more layer's experts off the RTX 3090) gave the 1M prompt only +3 % (5645 vs 5450-5490 t/s). On the T550 (2026-12-29), PyTorch kept two
  of these buffers: 64 MiB lowered the peak by 600 MiB at the same speed, which gave a third more context. On sm_86, the
  QSA top-k backends `cooperative` and `flashinfer_gvr2` need sm_90 or sm_100, so `auto` is already `persistent`.
  On the RTX 3090 (2026-12-07, `qwen4.patch` item 14): the indexer's logits kernel with Triton tiles tuned for sm_86
  (`TILE_R` 32, `BLOCK_N` 32, 4 warps; tuned on a GB300 upstream) is 1.3-2.1x as fast with identical logits, and
  `persistent_topk` reads the FP32 logits at ~200 GB/s (~4 reads); a Triton top-k with a 12-bit histogram and a
  candidate pass (~2 reads) is 1.3-1.6x as fast from 100k columns (slower below ~50k). Together: the 1M prompt +4.6 %
  (5698 vs 5447 t/s), quality within the noise, no VRAM.
  In decode, generation at 1M tokens of depth is only 10 % slower than at 100k (155 vs 172 t/s, MTP 2): the indexer
  adds ~1.3 ms per step, the logits reading the BF16 indexer cache near the memory bandwidth and `persistent_topk`
  being latency-bound with 3-6 rows (45 µs per layer from 256k). A decode variant of the Triton top-k (5 launches)
  takes 20-31 µs at all depths, i.e. 1-2 % of a step from 128k but 5 µs more than `persistent_topk` below ~32k;
  CUDA graphs cannot pick by depth, so it does not pay.
- **Micro-batches in decode** (`dbo-decode-token-threshold`) do not pay with experts behind PCIe or on another GPU:
  a decode step's own work is mostly fixed (weights, launches), so two micro-batches nearly double it. Qwen4 on the
  RTX 3090 + Radeon VII: a 3-token step takes 11.4 ms, of which ~1.9 ms waiting for the Radeon VII; a 6-token step
  14.6 ms; two 3-token micro-batches would need ~19 ms of RTX 3090 work.
- UVA (`cpu-offload-params: [embed_tokens]`) covers only the modules that `make_layers` wraps: in the `qwen4` image,
  the token embedding stayed on the GPU until [`qwen4.patch`](../vllm/v0.36.patch) wrapped it
  (`get_offloader().wrap_modules`, -0.95 GiB).
  Its hyper-connections' mixing projections (0.64 GB in BF16, `quant_config=None` in the model) load in int8 with
  `qwen4.patch` and `--hc-bits 8`: -312 MiB, but -4 % generation and -8 % prompts (Marlin is slower than cuBLAS on
  matrices with K = 256), quality like the FP8 KV cache; int4 was far beyond the noise (mean KLD 0.71). A merged layer
  matches a compressed-tensors group only if all components of its packing do, including padding components such as
  Qwen4's `_input_mix_padding`.
- **Qwen4-35B-A3B's hyper-connections in int4 need calibration.** Rounded to the nearest (group 32), they raised the next-token
  loss by 0.022 +- 0.005 against BF16; with GPTQ on 21760 tokens of their real inputs, by nothing measurable (-0.005 +- 0.004), in
  the same format. [`qwen4_hc_gptq.py`](../agx_ai/vllm/quantize/qwen4_hc_gptq.py) records the inputs with a hook in the server
  and takes 15 min on an MX150 ([measurements](../vllm-t480/changelog.md#calibrated-hyper-connections-2026-12-31)). The same
  recipe (record, GPTQ, compare the final hidden states offline) suits any small set of layers that a checkpoint leaves in BF16.
- Qwen4-35B-A3B keeps its PLE n-gram table (41.9 GB in BF16) in pinned RAM by default, allocated with
  `pin_memory=True`, which PyTorch's caching host allocator rounded up to 64 GiB (the container took ~67 GiB);
  [`qwen4.patch`](../vllm/v0.36.patch) pins exactly its size (`empty_pinned` of `v0.34.patch`): 45 GB.
  `engram-config: {"disk_offload": true}` reads the rows of each step from the checkpoint file instead (the T480,
  32 GB, 2026-12-05: works; the page cache keeps the rows in use), but serves them as stored, so the table must be in
  the model's dtype (`convert_qwen4_gptq_dp4a.py` rewrites it to FP16 in place for Pascal).
- **Qwen4-35B-A3B on one 16 GB RTX A4000** (2026-12-15, [README](../vllm-rtx-a4000-hyperqwen-qwen4/README.md#one-gpu-2026-12-15)):
  the token embedding and the experts of ~12 layers in pinned RAM (UVA, `cpu-offload-gb: 5.6`): chat 84 t/s,
  prompts 2290-2760 t/s, 65536 tokens of context. HyperQwen's `HQ_MOE_MANAGED=1` (experts in CUDA managed memory)
  did not help when the weights exceed the card (one attempt): the experts are moved to managed memory only after
  they were created on the GPU, which ran out of memory while loading.
- **Qwen4-35B-A3B with experts in RAM** (UVA, RTX 3090, 2026-12-05): each layer of experts in pinned RAM costs ~7 %
  of generation (205 -> 150 t/s with 3 layers, 131 with 5) and more of prompt processing (all of a layer's experts
  over PCIe per chunk: 7300-7980 -> 5240-5670 t/s with 3). 262144 tokens with 3 layers and int8 hyper-connections,
  still 1.5x llama.cpp. `qwen4.patch` (from `v0.34.patch`) keeps the repacked experts in RAM: vLLM's loader re-offloads
  a replaced parameter only if it lost its UVA marker, which the Marlin repack keeps.
- **Qwen4-35B-A3B with the experts of whole layers on a second GPU** (Radeon VII, 2026-12-05,
  `vllm-rtx3090/rvii_experts`, `QWEN4_RVII_LAYERS`): a ROCm worker keeps all 256 experts of up to all 40 layers
  (15.5 GiB) in the Radeon VII's HBM2; vLLM computes the router, writes x and the routing into a host-registered
  `/dev/shm` segment, and polls the response on the GPU, so the round trip is captured in the decode CUDA graphs
  (a seq counter in GPU memory, a system-scope fence before the seq store, plain stores instead of atomics to host
  memory). The layers' weights on the RTX 3090 are released at the first forward pass (before the KV cache is
  allocated). ~0.7 % of generation per layer (40 layers: chat 205 -> 164 t/s; 4 layers: 189), 7-10 times cheaper than
  experts in RAM; prompts ~-1.5 % per layer (40: 3250 t/s, the worker's ~6 ms per layer and 1152-token chunk is the
  critical path). 262144 tokens with 5 layers at chat 188 instead of 150 t/s (RAM), and 1048576 tokens (the model's
  maximum) with 29 layers (chat 166-171 t/s, prompts 7590-8230 t/s with the micro-batches and integer kernels
  below).
  - **Poll in one program, copy with `.cv` loads:** polling the response's seq in every program of the copy kernel,
    with volatile loads of y from host memory, took 6.7 ms for the y of 1152 tokens instead of 0.19 ms (prompts 1780
    instead of 3250 t/s with 40 layers). A single polling program, then a copy whose loads skip the caches
    (`cache_modifier=".cv"`, so no line of an earlier response is reused).
  - **Fewer launches on the worker in prefill:** Flash-Next's prefill launched the down projection once per expert;
    with Qwen4's small chunks and 256 experts per layer, that was 14.5 ms per 1152 tokens; all pairs in one launch
    (each pair's output in FP32, then a weighted sum per token): 6.4 ms.
  - **Chunks of 2304 tokens:** the worker's time per token falls ~10 % from 1152 to 2304 (11.7 instead of 2 x 6.4 ms),
    prompts +5-7 % for ~280 MiB of activations on the RTX 3090, i.e. one layer more on the Radeon VII.
  - **The KV cache for exactly one request** (`kv-cache-memory-bytes` for 1.01 times `max-model-len`, which vLLM
    checks at startup) instead of 1.06 times: 0.67 GB, two layers fewer on the Radeon VII.
  - **Both GPUs at once in prefill** (`enable-dbo` with the new `dbo-schedule: offload-overlap` of `qwen4.patch`):
    each 2304-token chunk runs as two micro-batches of 1152 on one CUDA stream in model runner v2's two threads; the
    offloaded MoE op commits its request and yields, so the RTX 3090 computes the next micro-batch's attention while
    the Radeon VII computes the experts (two prefill slots in the worker). Prompts +35-40 % (4000-4100 -> 5630-5690
    t/s, 1M-token prompt 3330 -> 4490 t/s), the same memory (one workspace, no all-to-all), generation unchanged.
    Correctness pitfalls of splitting one request's chunk, each found by comparing prompt logprobs and per-layer
    dumps against a run with chunks of 1152 (retrieval KLD 0.053 -> 0.014, the baseline's 0.013): the Mamba-type
    states must use the slots of the whole batch (the prefix-caching align mode allocates only the block at the
    chunk's end, so the first micro-batch's own `seq_lens` select the null block, and the PLE short conv then skipped
    it), per-micro-batch rows in batch-wide persistent buffers (the PLE prefetch, the MTP hidden states: MTP
    acceptance 71 -> 89 % in edits), and the n-gram context of a request that starts in the earlier micro-batch.
    Found later (2026-12-06): the prompt's last chunk must run as one batch, or its prefill checkpoint (the state at
    the last cacheable block boundary, written inside that chunk) is never written and the prefix cache serves stale
    state (see Prefix caching above); none of the KLD or logprob tests above could see it, as they never returned to
    a prefix after other content had used the blocks. With `max-num-seqs` 2, also slice the per-request draft-token
    counts per micro-batch (a decode next to a split prefill crashed).
    Micro-batches need to be large enough: with 262144 tokens, chunks of 1152 as two micro-batches of 576 were
    slower than no split (4960-5830 vs 6490-6930 t/s); chunks of 2304 (one more layer on the Radeon VII) +13-16 %.
  - **Integer activations in the worker's prefill** (2026-12-06): x and SiLU(gate) * up quantized per 64 values to
    8 bits in two 4-bit planes, so gate/up and down are `v_dot8_u32_u4` products with the int4 weights as they are:
    11.6 -> 7.7 ms per 2304 tokens (12 bits: 9.6 ms; 16 bits: 11.1 ms), plus the copies of x and y on their own
    streams, overlapping the other micro-batch's kernels. Prompts 5630-5690 -> 7590-8230 t/s (the 1M prompt 4490 ->
    5450 t/s); retrieval mean KLD 0.0174 vs the noise floor's 0.0182 (12 bits: 0.0118). Apply the weights' zero point
    to the sum of the quantized activations, not of the exact ones (otherwise the rounding errors are weighted by q
    instead of q - 8: ~5 times the error). Two runs of the same build already differ in prompt logprobs by half as
    much as two kernel variants do, so check such changes with KLD over many answers, not single logprobs.
  - **The decode kernel's occupancy** (2026-12-06): of a 3-token request's ~100 µs, the CPU takes ~1 µs, the launch
    ~9 µs, and the kernel reads the experts at ~430 GB/s (a plain read of the same 39 MB in the same pattern: 90 µs;
    the best pattern, 60-120 looping workgroups, 54 µs). `__attribute__((amdgpu_waves_per_eu(3)))` (3 waves per SIMD
    instead of 2, a few VGPRs spilled): 3 tokens 100 -> 91 µs, 8 tokens 234 -> 203-206 µs. Wider loads, more
    workgroups or a split-k sum were slower; a persistent kernel would save at most the launch (~1 % of generation).
    Measure decode with realistic gaps between the requests (`bench.py --gap-us 300`): back-to-back requests hide the
    launch and clock effects.
- **MoE kernel for compressed-tensors int4 on sm_86** (Qwen4-35B-A3B, E=256, N=512): Marlin (the default) and
  `moe-backend: humming` are as fast in generation (humming -6 % in prompts); `triton` with its default config (no
  tuned file for the RTX 3090) is three times slower.
- **Flash-Next runtime with CPU experts** (flash-next): hot experts on the GPU (`QWEN38_HOT_ONLY`,
  `QWEN38_GPU_SHARE_FRAC=0.3`), cold experts computed on the CPU with AVX2 int8 activations
  (`QWEN38_CPU_EXPERTS_INT8=1` from `cpu-moe.patch`: +27 % chat, KL equal to the noise), 1 thread per CCX
  (`QWEN38_CPU_EXPERTS_CPUS`; 8 beat 16-48), `QWEN38_STREAM_GROUP=32` (-300 MiB vs 64; 16 saved another 140 MiB on the
  RTX 3070 for +10k tokens of KV at -3 % prompt processing; prefill chunks of 4096 did not fit in 8 GB even then;
  `expandable_segments` had no effect). Decoding is bound by the CPU memory bandwidth; 1.6x stock UVA. The offline
  `cpu_moe_bench` reproduces the server within 7 %.
- **Parallel requests with the experts on the CPU** (flash-next, 2026-11-29): 2 requests with MTP 3 (8 tokens per
  step, `MAX_NUM_SEQS=2`) gave +13-20 % in total for two clients (68.3-72.7 vs 60.4 t/s; a step with both ~1.5 times as long),
  with one request as fast as before and +1 GiB of idle VRAM. The CPU's time grows nearly with the tokens of different
  requests (they share few experts), more slowly with the drafts of one.
- **Larger prefill chunks with the experts streamed** (flash-next, 2026-11-29): 16384 instead of 8192 tokens per chunk
  halve the streaming per token, +7.5 % prompt processing at 32k-120k, but take ~1.3 GiB more VRAM at the peak: the
  context fell from 262144 to 139264 tokens. Not worth it at full context.
- **A second prefetch per CCX between the layers does not pay off** (flash-next, 2026-11-29): the loader threads
  prefetching one more predicted expert each doubled the prefetched experts, but the second ones were used half as
  often, and their reads slowed the others: −5 % in code edits.
- **A second GPU for the cold experts** (flash-next, 2026-11-23): a worker in a ROCm container keeps 135 experts per
  layer in the Radeon VII's 16 GB and computes them on request of the CPU pool over `/dev/shm`
  (`rvii-moe.patch`, `rvii_experts/`, `QWEN38_RVII=1`; ~70 µs per layer, run in parallel with the CPU's ~1 ms):
  +32 % chat, +64-69 % with context, +14 % edits. It only paid off with `QWEN38_GPU_SHARE_FRAC=0` (the GPU share took
  the Radeon VII's experts first) and with the experts ranked by their **measured** decode use
  (`QWEN38_EXPERT_USAGE`; the runtime's static ranking put only 11.8 % of the routed experts on the GPU's 24 hot
  ones, the measured one 24.8 %). Two GPUs of different vendors cooperate through a host-memory protocol, not NCCL.
  - **The second GPU in prefill too** (2026-11-25, `QWEN38_RVII_PREFILL=112`, `rvii_prefill.py`): prefill streams
    every cold expert to the RTX 3090 in each chunk, and the PCIe copy is the bottleneck; the Radeon VII computes 112
    of its experts per layer instead, so they are not streamed (the GPU sends x and the routing to host memory and
    waits for the partial sum on the GPU, without host round trips). +12.5 % prompt processing at 32k. The other GPU
    must not become the critical path: balance the number of experts (96 and 135 were slower than 112), send the
    partial sums in BF16 (as precise as the main GPU's own per-expert BF16 outputs; FP32 took PCIe bandwidth from the
    stream), and write the kernels for the hardware: rocBLAS reached only ~7 TFLOPS on gfx906 at expert sizes, an
    own kernel (int4 weights converted to FP16 in registers, `v_dot2_f32_f16`, activations as scalar loads, 8 tokens
    per wave for occupancy) 10-13.
  - **The same for Mistral 5 Nano** (2026-12-20, [`../vllm-rtx3090-mistral5`](../vllm-rtx3090-mistral5/README.md#prompts-on-the-radeon-vii-2026-12-20)):
    its MXFP4 experts with 16 tokens per batch, 1.1 µs per (token, expert) pair with the copies; prompts +14 % at 100k to
    +24 % at 6.4k and +31 % at 2.2k tokens. Measure the limit first by leaving the second GPU's experts out (the answers
    are wrong, the time per block is right), and split by measured times, so that the second GPU gets less while
    another server works on it.
  - **Tell a restarted worker by a number of its own, not by its PID**: in a container, that is always 1. The server kept
    the old table of the worker's experts after a restart, and the outputs were wrong without any error (2026-12-20,
    found by comparing every block with the main GPU while killing the worker).
  - **Re-rank the placement automatically** (2026-11-25, `RVII_AUTO_RERANK=1`, `agx_ai/vllm/flash_next/rvii_experts/rerank.py`): the
    runtime counts the decode requests per expert all the time (`QWEN38_EXPERT_USAGE` in `/dev/shm`, negligible cost);
    the worker's supervisor decays them (72-hour half-life), and when another set would serve 2 % more of the
    requests, repacks the second GPU's experts in the background and restarts its worker while the server is idle
    (2-20 s of CPU-only cold experts). The main GPU's hot set follows at its next start (`QWEN38_RANKINGS_AUTO`).
    **Benchmarks train it too:** after a day of mostly benchmark traffic, the code-edit test ran at 104.6 instead of
    81.5 t/s, as the CPU got 14.2 instead of 21.9 experts per layer in it, while chats changed by +3 %. Compare
    configurations with the same ranking, and expect real use to move it elsewhere.
- **CPU expert kernel on Zen 2** (flash-next, 2026-11-24, `cpu-moe-opt.patch`): find the bottleneck with a decode
  trace first (`QWEN38_DECODE_TRACE`, `cpu_moe_bench/analyze_trace.py` and the replay mode of `cpu_moe_bench`): the
  CPU part was ~60 % of a step and the RAM was idle while the GPU computed (~0.2 ms between the layers, ~40 %).
  - **Loads, not prefetch instructions, to fill the L3 cache:** on Zen 2, lines brought in by
    `prefetcht0/t2/nta` are not kept in the L3 when the L2 evicts them (a 2.4 MB read afterwards: ~30 GB/s, as
    from RAM; after plain loads: ~114 GB/s). With loads, the idle pool threads read the experts that the next layer
    used in the previous step (`QWEN38_CPU_EXPERTS_PREFETCH=1`, ~45 % of them are used again) and compute them first:
    -9 % CPU time per step. More than 1 per thread did not fit in the gap.
  - **int8 GEMV with AVX2:** sum the `vpmaddubsw` products of 4 rows in int16 (exact for 4-bit weights and int8
    activations), and keep the accumulators of 4 tokens in registers (8 columns at a time, with an empty `asm`
    barrier so that GCC does not hoist all products and spill them): 4-token experts 7.0 -> 9.0 GB/s per core,
    -5.5 % CPU time; bit-exact. `-mtune=znver2` (portable, unlike `-march=znver2`, which gave the same) another
    ~2 %; clang 21 and GCC 15 were not faster than the image's GCC 13.
  - **Loader threads:** a second core per CCX (`QWEN38_CPU_EXPERTS_LOADER_CPUS`) reads the expert that its pool
    thread is computing with plain loads, ahead of it, into the shared L3: -5 % CPU time, +2.5-6 % t/s, as the
    kernel's loop alone reaches ~61 of the 71 GB/s that plain loads get. On the pool cores' SMT siblings only -1 %.
  - **Pre-gating for the prefetch** (`QWEN38_CPU_EXPERTS_PREGATE=1`): the GPU, which waits for the CPU anyway,
    applies the next layer's router to this layer's MoE input and sends the predicted experts; prefetching those
    instead of the previous step's: 61 instead of 42 % of the prefetched experts used, -3.5 % CPU time, +2.4 % t/s
    in code edits. Measure the prediction offline first (`QWEN38_DECODE_XDUMP`, `cpu_moe_bench/pregate_eval.py`:
    70 vs 50 % with 7 experts per layer). A fitted correction of the prediction (2026-11-30,
    `QWEN38_CPU_EXPERTS_PREGATE_FIT`, `cpu_moe_bench/pregate_fit.py`: a scale per hidden dimension and a bias per
    expert, least squares against the next layer's router logits) raised the used share to 69 % offline and the
    prefetch hits by 11 % in the server, but gained only +0.5-1 % in code edits, while 6.4k-token prompts were 4-6 %
    slower in all 5 pairs of runs (not explained; the correction only runs in decode). Not the default
    ([details](../vllm-rtx3090-flash-next/changelog.md#the-nan-the-fitted-pre-gating-hints-and-combinations-2026-11-30)).
  - **Send what the GPU has:** the decode requests were widened from BF16 to FP32 on the GPU, doubling what it
    writes to host memory (~4 GB/s here); BF16 and the widening on the CPU: −0.3 ms per step, bit-identical input.
  - Not better: column slices of an expert for load balance (strided rows halve the RAM bandwidth with 8 threads,
    as the hardware prefetchers read the neighbouring slices' lines), a row-streaming loop order, longer prefetch
    distances, 12-16 threads. Also (2026-11-26) splitting a layer's largest expert between two threads in
    contiguous halves (gate/up by their inputs, down by its outputs): ±0.3 % to +5 % CPU time in the trace replay,
    as the slowest thread waits for the RAM like the others, and a split half loses the expert's prefetch into one
    CCX's L3. The kernel reaches 61-63 GB/s of the 71 GB/s that plain loads get with the same
    access pattern.
- **Other programs on the CPU pool's cores** (flash-next, 2026-11-24): 64 busy threads of a desktop program cut
  decode to 40 %, as each layer waits for the slowest of the pool's 8 threads. Nice values do not help across
  cgroups (Docker's `system.slice` and the desktop's `user.slice` have the same CPU weight); the real-time policy
  SCHED_FIFO for the pool's threads does (`QWEN38_CPU_EXPERTS_FIFO=10`, `cap_add: SYS_NICE`): 88-94 % of the
  unloaded speed with the same load, and the cores are free between requests, as the threads sleep. Keep every other
  thread of the serving processes off the real-time threads' CPUs (`taskset`), and make the runtime's single-slot
  queues wait instead of failing (the PLE offload's `put_nowait` killed the engine under load).
- **Experts read from an SSD during prompts** (Steam Frame, Qwen4-35B-A3B, 2026-12-14): measure the reads with a
  prompt like real ones: a repeated paragraph (`bench_http`'s `prompt` test) used ~90 of 256 experts per layer and
  1152-token chunk, a code context ~225 (2.4 times the reads). An LRU cache of whole experts smaller than one chunk's
  experts of all layers (5 GB: 2787 of 40 x 90-225) hits 0 % in prompts. Reading the next layer's experts ahead with
  its router on this layer's input (89 % of them at 95 % precision with code) cut the waits per layer from 13 to
  0.6 ms with the products barely slower (92.0 -> 92.7 ms), but the router for 1152 rows cost as much: 93.3 vs
  94.6 t/s (all of the next layer's experts: 91.2). Compare against the configuration as shipped: with a trace that
  computed the router in both arms, it looked +2.7 %.
- **A cache policy and larger chunks for experts read in prompts** (Steam Frame, Qwen4-35B-A3B, 2026-12-14): with
  ~225 of 256 experts per layer and chunk, chunks of 2304 instead of 1152 tokens read each expert once for twice the
  tokens (91 instead of 224 reads per 1152 tokens with the policy), and a policy that streams the prompt's misses
  through 600 slots while each layer keeps its experts with the most rows in the rest gets 24 % hits instead of 0 %:
  code context 91.4 -> 101 t/s, the `prompt` test 99.4 -> 106.5.
- **A GPU share of the experts in prompts, on unified memory** (Steam Frame, Adreno 750, 2026-12-14): the expert
  cache as a memfd that the CPU fills with `O_DIRECT` and the GPU imports as dma-bufs of /dev/udmabuf (O_DIRECT
  into Vulkan's own memory fails with EFAULT); grouped int4 GEMMs with 32-row tiles, SiLU and the weighted sums on
  the GPU; each expert computed where it would be done first: code context 101 -> 119.4 t/s, the `prompt` test
  106.5 -> 141.7 t/s, the same error against float32 as the CPU. The GPU does not snoop the CPU's caches for the
  imported memory: only DMA may fill it.
- **Low-rank products with int8 weights on the GPU, sharing the CPU's copy** (Steam Frame, Adreno 750, 2026-12-15):
  Qwen4-35B-A3B's hyper-connections (8192 -> 256 -> 8192 per layer twice) ran at ~627 GFLOPS of BF16 on the CPU,
  its limit; an int8 GEMM shader that reads the weights as the CPU stores them (row-major int8, group scales, row sums
  added) in Vulkan memory that the CPU's decoding reads too, with the CPU's quantizing and injection weights
  overlapped: 36.6 -> 16.5 ms per 2304-row call, code context 118 -> 130.5 t/s; quality checked first by rounding the
  activations the GPU's way on the CPU (KL within the noise). Larger chunks (3456, 4608) gained nothing once the GPU
  shared the experts.
- **Not kept: fusing a pass's dot products into a memory-bound norm pass** (same op): the norm pass slowed by as much
  as the second pass had cost.
- **Profile what the op timers miss, and check the CPU's share of a CPU + GPU split** (Steam Frame, Qwen4-35B-A3B
  prompts, 2026-12-16): vLLM's torch profiler with shapes and stacks on one prompt chunk showed the CPU's 20 % of the
  GPU's projections taking longer than the GPU's 80 % (PyTorch's KleidiAI GEMM at ~375 GMAC/s); the repository's
  own `kai8::tile` GEMM on the same packed weights gives the same bytes at ~500 GMAC/s (+4.6 % prompts). Also a
  transposing `torch.cat` in vLLM's CPU Gated DeltaNet (`rearrange_mixed_qkv`) that strided reads avoid (+2 %).
- **Fuse a one-row product into its neighbor** (same, the router and the shared expert's gate): PyTorch's BF16
  `linear` with N=1 took 74 ms per 2304-token chunk, as much as the 256-row router; one [272, 2048] weight (the
  router's rows, the gate's row, zero padding) through the repository's `gemv_bf16` gives the same bytes in 3.6
  instead of 5.1 ms per layer.
- **Fuse a norm into the kernel that produces its input, on the unrounded rows** (same, the Gated DeltaNet's gated
  RMSNorm in `gdn_prefill`, 2026-12-17): the norm of each head's row while it is in the cache, written straight into
  vLLM's output buffer (a copy onto the same memory, which PyTorch skips), through an op that replaces vLLM's
  attention op and passes `z`; closer to float64 than the separate norm on the bf16 output (1.66e-3, the rounding
  floor, vs 2.33e-3), but only +0.6 % in the server. A rounding-sized change in 30 layers still moved retrieval's
  log-probabilities by a mean KL of 0.046 (the same server twice: 0.0016).
- **Keep the CPU cores of a benchmark free of short processes** (same): samplers that ran `podman inspect` / `podman
  top` every 5-30 s made the prompts 20-27 % slower: the OpenMP threads on the server's cores wait for each other.
- **Reproducing a vLLM CPU kernel bit for bit** (same, `causal_conv1d_fwd_cpu`): its packed weight pairs the taps for
  BFDOT, and its SiLU uses `Vectorized<float>::fexp_u20`; emulating the sum in float64 first showed that only the
  SiLU differed. A row-major version was faster in a test program but too small a share of a chunk to keep.
- **Start offloaded experts before the mixer, if the model allows it** (Mistral 5 Nano, 2026-12-19): its routed experts read
  the block's input (a latent MoE with a shortcut), so the CPU and the second GPU compute them while the GPU computes the
  attention or recurrence and the shared experts. The wait was 3.4 of 18.5 ms per step; chat 90 -> 121 t/s, edits 101 ->
  141 t/s (with int8 drafts, no other new kernel). Also in prompts: the experts' copies over PCIe run during the mixer (+24-30 % at 32k).
  Check what each part of a block reads before optimizing its kernels.
- **Let the experts in the VRAM follow the conversation** (Mistral 5 Nano, 104 + 132 of 512 experts per block on two GPUs,
  2026-12-19): a fixed ranking of the experts covers 24-60 % of an answer's (token, expert) pairs with the first GPU's
  104, the answer's own most used ones 83 %, and a ranking from other topics is no better. With decaying counts of the
  decode steps and the prompt's usage, and replacements copied in the background: 13.7 instead of 18.7 ms per step in
  long answers. Do it outside Python (its main thread launches the steps), and copy from the RAM, not from the disk.
  With TP 2 on two RTX A4000 (48 of 256 own experts per block on each GPU, the others on the CPU): 22 % less time per step in
  edits, 11 % in long answers. Short answers on changing topics gain little.
  Put batches of replacements in place in the order in which they were chosen: a later one can replace an expert that an
  earlier one is still bringing in. Out of order, the weights went to slot -1, over other data in the VRAM, and all later
  answers were broken. Fewer cold experts are not always faster: other constants of the scores cut them by 17 % (3.5 instead
  of 4.2 per block and GPU) with more replacements, and the steps took as long as before (three starts each).
- **Fewer than 8 bits for dense layers in decode** (Mistral 5 Nano, RTX A4000, 2026-12-19): not adopted. Int4 with a scale per
  32 values had a mean KLD of 0.006 (the recurrence's input projections) to 0.02 (the shared experts) against int8, at a
  noise floor of 0.0017. 6 bits (a nibble and a 2-bit plane) took 16-31 % longer than int8 in a Triton GEMV on the tensor
  cores, as unpacking costs more than the bytes save.
- **Larger prompt chunks with experts streamed over PCIe** (Mistral 5 Nano, TP 2 on two RTX A4000, 2026-12-19): a chunk
  uses nearly all experts whatever its size, so their copies are shared by more tokens: 2899 / 3082 / 3149 t/s at 100k
  tokens with chunks of 4096 / 6144 / 8192 tokens. On one RTX 3090 (2026-12-20): 2919 -> 3335 t/s with 8192 instead of
  4096. The VRAM for it came from 12 of 104 experts per block, which cost < 1 % in decode, as the experts in the VRAM
  follow the conversation.
- **Give the CPU only the tokens that it needs in prompt chunks** (Mistral 5 Nano, two RTX A4000,
  2026-12-20): the CPU computed the least
  used experts of a chunk, but each thread cleared and summed an output for all 8192 tokens (25 MB), so the GPUs waited ~18 ms per
  block, 20 % of the prompt, whatever the CPU's share. With the ~1400 tokens that occur, and a split by measured costs
  of both sides (including the GPU's work per token): 3012-3030 -> 3476-3493 t/s at 32k. Look for gaps without any GPU activity in a trace
  (Nsight Systems, `--cuda-graph-trace=node`) before tuning a split, and test small chunks too.
- **Read the next layer's experts into the CPU's L3 caches while it waits** (Mistral 5 Nano, two RTX A4000 and a Threadripper PRO
  3975WX, 2026-12-20): the CPU experts are bound by the RAM's bandwidth, which is idle between two blocks. The router of the
  next block, applied to this block's input, finds 56-63 % of its cold experts (47-57 % of the predicted ones are used), without any training.
  Decode steps 3-8 % shorter, without VRAM. The jobs have to go to the cores whose L3 cache has the weights (4 cores on Zen 2), and the
  prediction's kernels to a second CUDA stream: on the main one they cost nearly the whole gain.
  Only where the CPU's wait is long: with one RTX 3090 and a Threadripper 3970X (2026-12-21), where a decode step waits ~1.1 of ~13 ms
  for the cold experts, the prefetch made decode steps 1-4 % shorter within one start, but the GPU's part of the prediction cost as
  much (edits 2 % slower over 7 and 3 starts): off there. Compare such a change across starts too, as a switch within one start
  cannot remove what is captured in the CUDA graphs. If the GPU's work between two requests is short (~240-430 µs there), read the
  first matrix (w1) of all predicted experts before their second: all of w1 is used, of w2 only the active neurons' rows (~46 %),
  so w1 saves more per byte read (2-9 % less time per request offline at 150-250 µs of idle time).
- **Test a fitted predictor on the model's own answers** (the same, 2026-12-20): a linear map fitted to code and documentation found 62 % of the
  experts on held-out text of the same kind, with 64 % of its predictions used, but only 16-19 % of them in the served chats.
- **A direct-mapped copy of cache blocks in the VRAM: claim the frames before writing** (Mistral 5 Nano's K/V in RAM
  with the latest blocks in the VRAM too, 2026-12-20): a kernel that writes a step's rows and claims the frames at the
  same time mixes the rows of two blocks with the same frame. With one program per token, some see the old tag and some
  the new one. Claim in a kernel of its own first.
- **A busy main thread is not yet the limit** (Mistral 5 Nano, 2026-12-20): py-spy showed vLLM's main thread at 100 %,
  but removing a sixth of its work (32 per-layer copies of the recurrent states' indices) left the step time unchanged:
  it only waited for the GPU more. The torch profiler also makes the GPU look idle between the steps. Measure the time
  per step over a long answer without any profiler (within 1 % between runs) before optimizing either.
- **Cast integer arguments of Triton kernels to int64 before address arithmetic** (2026-12-19): Triton passes a Python integer
  that fits as an int32, so `ptr + offset * 16` overflowed with an offset below 2^31, and whether it did depended on the
  addresses of the buffers: an illegal memory access on one machine, none on another. `offset.to(tl.int64) * 16`.
- **Skip the zero neurons of hot experts too** (squared ReLU, 83 % zeros, RTX 3090, 2026-12-19): w2 stored with a row per
  neuron and a CUDA kernel that reads only the nonzero ones took ~27 instead of ~47 µs per block. For w1, the
  tensor cores stay faster (decoding 4-bit values on the CUDA cores: 78 against 41 µs for 12 experts).
- **Keep vLLM's threads off spinning expert threads and their SMT siblings** (Threadripper 3970X, 2026-12-19): the
  scheduler ran the main thread on the sibling of a spinning thread in most samples; 9 % less time per step with
  an affinity for the other cores.
- **Split a decode step's few CPU experts finely enough for all threads** (Mistral 5 Nano, Threadripper 3970X, 16
  threads, 2026-12-18): one thread reads only ~4-5 GB/s of the ~70 GB/s that 16 threads get, so an expert as 2 jobs (half
  its neurons each) left 4 of 16 threads idle with a step's ~6 CPU experts. Splitting into 2-16 parts of whole 32-neuron
  blocks (at least 2 jobs per thread): 388 -> 324 µs per block, chat +9 %.
- **E2M1 weights as FP16 dot products on gfx906** (same, the Radeon VII's expert worker): a 256-entry table of FP16
  pairs in LDS turns a word of 8 MXFP4 weights into 4 operands of `v_dot2_f32_f16` (`__builtin_amdgcn_fdot2`, FP32
  sums), with the activations rounded to FP16 in LDS: 20-25 % faster than FP32 FMAs of single values, error 3e-4.
  Decode the word once for all tokens: with the lookups inside the token loop, 4 tokens x 10 experts took 835
  instead of 486 µs.
- **Dense BF16 layers as int8 (W8A16) on Ampere** (same, RTX 3090): one FP32 scale per row and 128 inputs, a Triton
  GEMV-like kernel for 1-16 rows (16-row tiles, 32-64 columns, 128 inputs, 5 stages, no split-K) and a dequantized
  BF16 copy + cuBLAS for prompt chunks: 1.1-1.9x as fast as BF16 for weights of >= 3072 x 3072 (in CUDA graphs over
  40 distinct weights), 0.55x for 3072 x 1536 (kept BF16). 86 layers: chat +8 %, 1.9 GiB less VRAM, KL unchanged.
- **K/V rows in RAM behind PCIe are not free once the rest is fast** (sparse attention with 2048 of the rows per token and
  layer, RTX 3090, 2026-12-19): 216 µs per layer for 3 tokens, 2.0 of 14 ms per step. A write-through copy of the latest
  64k tokens in the VRAM (306 MB, a tag per block of 1344 tokens) made it 13-24 µs. In Triton, compute such addresses in
  units of 16 bytes: with an offset whose alignment the compiler does not know, it loads single bytes (450 µs).
- **No huge pages for large pinned host buffers next to a large checkpoint** (Mistral 5 Nano, 2026-12-18): a 38 GiB
  arena of experts with `MADV_HUGEPAGE` (THP `defrag` = madvise) loaded in 84 s on fresh RAM, but after a few starts,
  with the 63 GB checkpoint in the page cache, each 2 MiB fault waited for direct compaction: over 10 min (1600 s of
  system time in 6 min), and once the driver failed to pin it (`Cannot map memory`). Without the advice: 14-22 s, and the
  CPU kernels that read the arena were not slower.
- **A decode kernel for the recurrence of linear attention with several updates per token** (Mistral 5 Nano's Gated
  DeltaProduct, 3 Householder updates per token, RTX 3090): FLA's generic `fused_recurrent_gated_delta_rule` used 1 warp
  per 32 rows of a 64 x 128 state (48 programs for 24 heads) and stored the state after every update; 4 rows per
  program and stores only after a token's last update: bit-exact, 41.3 -> 19.5 µs per layer for 4 tokens.
- **CPU expert threads across all CCDs of a Threadripper** (3970X, 16 threads, Mistral 5 Nano, 2026-12-18): 2 per CCX
  instead of cores 1-16 (2 CCDs) made the experts' share 12 % shorter, but the decode speed stayed the same and prompts
  were 3-4 % slower (the serving processes share the CCXs); 24 threads were no faster.
- **RAM with DIMMs of different sizes is not equally fast everywhere** (Threadripper PRO 3975WX, 4 x 32 GB and 4 x 16 GB,
  2026-12-19): with 16 cores reading, about half of the 2 MiB pieces of an allocation gave a constant ~45 GB/s, others
  up to 110-140 GB/s; which ones a process gets depends on the free memory, so that the same configuration differs
  between starts. Measure the pieces at the start (flush, read with all threads, ~3 s for 18 GB) and put the most used
  weights in the fastest ones (`nemo_slot_speeds`, `NEMOCHONK_PLACE` of `../agx_ai/vllm/nemochonk/agx_offload.py`): 392
  µs in the fastest against 476-491 in arbitrary and 640-671 in the slowest places for the same experts.
- **What fills the wait for CPU experts** (Mistral 5 Nano, TP 2 on two RTX A4000, 2026-12-19): chat 68 -> 77 t/s, edits
  82 -> 92 t/s in alternating runs, from (1) the CPU servers of the GPUs claiming each other's jobs from a board in shared
  memory (the all-reduce adds the answers, so it does not matter whose answer a job is in; a static split would need
  identical decisions on both GPUs), (2) GPU work that does not need the routed experts (the shared expert) moved into
  the wait, +3-6 %, with the same operations, (3) a few cold experts computed by the GPU straight from pinned RAM (a CUDA kernel
  that reads over PCIe, as a copy with a data-dependent address cannot be in a CUDA graph). The RAM's bandwidth is shared: 2 of
~7 experts per GPU were faster, 3 slower.
  Once the experts start before the mixer (above), (2) is included in it and (3) costs speed: chat 98-101 t/s with it,
  107-111 without, edits 115 and 122 t/s.
- **Give each server of a multi-server benchmark its own random share of the work.** With the same number of experts for
  both CPU servers, the benchmark could not show that one waits for the other.
- **Measure the RAM's read bandwidth per CCD before tuning CPU expert threads, on an idle machine** (Threadripper PRO
  3975WX, two GPUs' servers, Mistral 5 Nano with TP 2, 2026-12-18): each CCD's link to the I/O die reads ~42 GB/s (one
  CCX of 4 cores already reaches it), two CCDs ~76-84, the socket ~90 GB/s; one core 22.5. Servers on cores 1-8 and
  9-16 (mostly two CCDs) read ~73 GB/s together; one CCX of two CCDs per GPU (`4-7,12-15;20-23,28-31`) ~83 GB/s: 12 %
  less CPU time per block in a synchronized benchmark, +3.6 % in the served edit test. Single read samples on a loaded
  shared machine (another user's job was seen on one of the tested cores) had suggested ~55-62 GB/s for the socket and "threads and
  CCDs do not matter"; that was wrong. Time the servers together (both GPUs reach a block at the same moment, the
  all-reduce waits for the slower) and through the decode path's doorbell, not through a wait that sleeps
  (`experts/bench_server.cpp`). Experts used by 2 of 3 tokens cost ~30 % more: the CPU's share is partly compute. A
  kernel that computes faster but reads more still loses: w2 in pairs of neurons (one 32-byte load for 32 outputs of two
  neurons) was 1.3x faster per thread but read the pairs with one active neuron (16 % more bytes) and was slower served;
  w1 with two blocks per load (same bytes) was 1.37x per thread and as fast served.
- **Balance a reduced draft vocabulary across tensor-parallel ranks** (Mistral 5 Nano, TP 2, 2026-12-18): the most
  frequent tokens have low ids, so splitting the drafted rows by the lm_head's vocabulary halves put ~30000 of 32768 on
  one GPU and both computed that many (padded): 395 µs per draft in a BF16 cuBLAS GEMV. Exchange the rows once at the
  start and give each GPU every second one, in int8 through the int8 GEMV: chat +4-5 %, edits +4.5 %, the same draft
  acceptance, 98 MiB less VRAM per GPU.
- **Indexers of sparse attention (DSA) on Ampere** (Mistral 5 Nano, RTX A4000, 2026-12-18): score from the paged int8
  keys in place on the tensor cores (Triton `tl.dot`, 16-row tiles for a decode step's 3 tokens; FP32 accumulation of
  the exact int8 values and the scale after gives the same selections as an FP32 CUDA kernel) instead of a BF16 copy of
  all keys per chunk and layer (3.6-4.6x at 1M positions); a shared-memory tile of 64 rows of 32 ints read by row per
  thread is a 32-way bank conflict (pad to 33: 15.8 -> 10.6 ms per step at 1M); a radix top-k's bin search on one
  thread over 2048 bins cost ~0.1 ms per layer at any depth (two levels: 2.3 -> 1.0 ms per step at 32k). With TP the
  indexer is not split: each GPU scores every second token of a prompt chunk, and an all-gather joins the selections.
- **Check what a name-based skip rule catches**: "gate" in a layer's name, meant for the MoE router, also kept the
  largest projection (`wqkv_gate`, 18432 x 3072, 4.3 ms per decode step) in BF16. Print the converted layers.
- **Embedding model in RAM** (rtx-a4000): `offload-backend: prefetch`, `offload-group-size: 1`,
  `offload-num-in-group: 1`, `offload-prefetch-step: 2` (step 1/2/3: 5895/7153/7560 t/s).
- **Small VL embedding models and rerankers almost entirely in RAM** (rtx-a4000-hyperqwen-qwen4, 2026-12-17): the same for the layers,
  plus `VLLM_STREAM_VISION_TOWER=1` and `VLLM_EMBED_TOKENS_UVA=1` (`vllm/README.md`): Qwen3-VL-Embedding-2B and
  Qwen3-VL-Reranker-2B take ~1.0 GiB of VRAM each instead of ~5 GiB, at 14800-16600 t/s and 0.1-0.4 s per image. One
  model per GPU instead of both split with tensor parallelism saves the overhead of a process per GPU.

## Multimodal

- **CPU vision towers** (`cpu_vision*.py` and the vision patches; `QWEN38_VISION_DEVICE=cpu`,
  `GEMMA4_VISION_DEVICE=cpu`, `*_VISION_THREADS`): no VRAM for the tower, unchanged text speed, ~1000 tokens and
  7-15 s per image; an encode blocks the other requests. In the generic image since 2026-12-02 for Gemma 4 with its audio tower too
  (E2B on the MX150: a 1280x960 image 10.6 s with 4 threads of the i7-8550U, 30 s of audio 6.4 s, the same text speed
  and VRAM, 3.5 GiB more RAM; images built from source need vLLM's `audio` extra). On gfx906, route the CPU math through oneDNN
  ([`../vllm-radeon-vii/cpu_onednn.py`](../vllm-radeon-vii/cpu_onednn.py), 100x faster).
- **Not the GPU in FP16 on Pascal** (2026-12-03, E2B on the MX150): its towers on the GPU with their weights in RAM
  (UVA) were 2-3 times slower than on four CPU cores in FP32 (an image 28.5-28.9 vs. 9.1-9.5 s, 30 s of audio 8.6 vs.
  5.4 s), as Pascal computes FP16 at 1/64 rate, and peaked 44 MiB higher. vLLM's fused input normalization
  (`mm_input_norm.py`) needed sm_70 (`evict_first`); `v0.34.patch` uses its PyTorch reference below.
- **Gemma 4 26B-A4B's vision tower on the CPU** (2026-12-03, i7-8550U): ~42-48 s per image, the same text speed and
  VRAM, but up to 6.7 GiB more RAM (26.3 GiB for the container), so the T480 config stays text only. No video with
  512-token chunks: vLLM samples 6 frames of 168 tokens for it, which must fit in one chunk.
- **Vision tower streamed from RAM** (2026-12-18, Mistral 5 Nano's Pixtral tower, 30 layers, 3.3 GB in BF16, on an RTX
  3090 with ~1.6 GiB left at the peak of a 1M-token prompt): its layers in pinned RAM, copied to two buffers of one layer
  each while vLLM's own tower computes (`agx_vision.py` of `../agx_ai/vllm/nemochonk`, like `streamed_tower.py` for
  Qwen3-VL): 34 MiB more VRAM at rest, a peak of 1.1 GiB above it for a 1540 x 1540 image (3116 tokens, ~0.6 s for the
  tower over PCIe 4.0), the text speed unchanged.
- **Vision tower on a second GPU** (hyperqwen, 2026-11-23): `QWEN38_VISION_DEVICE=rvii` sends the normalized pixels
  to a service on the Radeon VII (FP16, `rvii_vision/server.py`, Unix socket), with the CPU as fallback: 1.1 instead
  of 5.9 s for a 1-megapixel image, no VRAM of the main GPU. On gfx906, compute Qwen3-VL's patch embedding (a
  `Conv3d` with kernel = stride) as a GEMM: MIOpen's naive `Conv3d` kernel took 2.0 of 3.1 s.
- **The same for Qwen4-35B-A3B** (2026-12-06, `vllm-rtx3090/qwen4.md`): its vision tower is Qwen3-VL's (27 layers,
  no deepstack, BF16 weights under `model.visual.`), so the same `cpu_vision.py` and Radeon VII service serve it,
  next to the expert worker on the same GPU (the service rests at ~1.4 GiB with `QWEN_VISION_EMPTY_CACHE=1`; without
  it, PyTorch kept the peak of the largest video). A 1-megapixel image (~1000 tokens) 1.1 s in the tower, a 10-s 720p
  video (64 frames at most, ~5900 tokens) 4.2 s; text speed and VRAM of the RTX 3090 unchanged. vLLM refuses dual
  batch overlap for multimodal models; it is safe without deepstack features (the micro-batches slice the encoder's
  embeddings and the M-RoPE positions), which `qwen4.patch` checks.
- **A vision tower's weights in RAM, streamed block by block** (2026-12-16, `streamed_vision.py`, RTX 3090, PCIe 4.0
  x16): Qwen4's tower (27 blocks, 0.83 GiB) took 0.10 s for a 1-megapixel image and 0.54 s for a 10-s video, 8-11
  times faster than on the Radeon VII with the weights there, with two buffers of one block and at most 340 MiB of
  temporary VRAM (PyTorch's cached memory of the prompts; the server's peak +70 MiB). Compute the frames of a video in
  batches, as the tower attends only within a frame. Try this before a second GPU or the CPU on a card with fast
  BF16 and PCIe.
- **The same on two nearly full 16 GB cards** (2026-12-17, `vllm-rtx-a4000-hyperqwen-qwen4`, TP 2): an image 0.5 instead of 8-11 s, 16
  images 7 instead of 120 s, with the KV cache and the text speed unchanged. The tower's temporary memory was 362 MiB for a
  1280x960 image, most of it avoidable: compute the rotary embedding, the MLPs and the position embeddings for 512
  patches at a time (193 MiB, the same speed). Also return PyTorch's cached memory around the tower (`VLLM_ENCODER_EMPTY_CACHE=1`;
  what prompts leave reserved is too fragmented for it) and keep the finished embeddings in RAM
  (`VLLM_ENCODER_OUTPUTS_CPU=1`, 4 KB per token of every cached image). Test with the neighbours on the GPU busy *all the
  time*: with embedding batches that had ended before the long prompt, a configuration without room passed.
- **A second GPU for the context when the K/V is in RAM already** (2026-12-16, `vllm-rtx3090-hyperqwen-qwen4`): HyperQwen's
  Qwen4 with `HOST_KV=12 MML=1048576 MODE=mtp` reads 1M tokens on an RTX 3090 with int4 experts, chunks of 2048 tokens
  and the FP8 index (`--attention-config '{"indexer_kv_dtype":"fp8"}'`), 0.6 GiB free next to the desktop. The experts of
  only 4 layers on the Radeon VII (2 GiB) make room for the BF16 index and 2.2 GiB of headroom, for ~5 % of the
  prompt speed at 120k tokens.
- **Several requests with the context in RAM and drafts** (2026-12-17, `vllm-rtx3090-hyperqwen-qwen4`): HyperQwen's
  `HOST_KV` serves several requests (`SEQS=4`), although it is documented for one: 4 agents got 508 instead of 250 t/s in total,
  and a single one is as fast as before. Limit the tokens of a decode step rather than the drafts, so that fewer requests
  draft more and every step has a CUDA graph (`step_budget.py`: 16 tokens; HyperQwen's acceptance-based count below that).
- **A long prompt starves the other requests**, which get one step per chunk (8-16 t/s with chunks of 2048 tokens):
  `--prefill-schedule-interval 8` (with HyperQwen also `HQ_PREFILL_DEFER_CHUNKS=1`, else only short prompts wait) gave them
  77-91 t/s for 8 % more time for the prompt, and costs nothing without other requests.
- **Padding rows of CUDA graphs can hold NaN:** what is computed from them must not affect the other rows, e.g. an
  invalid expert number for which a worker drops the whole request.
- **A vision tower on another device should not run in the engine's step** (2026-12-16, `vision_prefetch.py`): vLLM
  blocks every request during the encoding, also if another device does it. Encode in the API server and give the
  engine `image_embeds` / `video_embeds`: a text request during the encoding got its first token after 0.05 instead of
  1.2 s (image) and 3.8 s (video). Keep the requests with media in order (repeated media refer to the engine's
  cache by hash) and invalidate the sender's cache if a request is cancelled during the encoding.
- **Qwen4-35B-A3B in HyperQwen's image with the tower on the CPU** (2026-12-15, `vllm-rtx-a4000-hyperqwen-qwen4`): the same
  `cpu_vision.py` and a two-file patch, also with TP 2, NVFP4 KV and the host KV tier. The same KV cache and text speed as
  text only; an image 8-11 s, a 20-s 360p video 24-28 s with 16 threads. HyperQwen's own `VISION=1` uses the GPU and has no videos.
  Verify test videos by decoding them (`agx_ai/vllm/make_test_video.py`): a model describes a blank one confidently.
- Limits: `limit-mm-per-prompt: {"image": 64, "video": 1}`,
  `mm-processor-kwargs: {"max_pixels": 1048576, "videos_kwargs": {"max_pixels": 12582912}}`,
  `media-io-kwargs: {"video": {"max_frames": 64}}`, `VLLM_VIDEO_LOADER_BACKEND=qwen3_vl`, `skip-mm-profiling: true`.
  transformers 5 (the `qwen4` image) rejects `max_pixels`: give the limits as
  `{"images_kwargs": {"size": {"longest_edge": 1048576, "shortest_edge": 65536}}, "videos_kwargs": {"size":
  {"longest_edge": 12582912, "shortest_edge": 4096}}}` (pixels, as before).
- **A video must fit in one prefill chunk**: limit its frames when `max-num-batched-tokens` is small. Gemma 4
  26B-A4B on the T550 (2026-12-05, chunks of 2048 tokens; 70 tokens per frame, vLLM's default 32 frames up to 2496):
  `limit-mm-per-prompt: {"image": 4, "video": {"count": 1, "num_frames": 24}}` (vLLM sizes the encoder's budget by
  it) and `media-io-kwargs: {"video": {"num_frames": 24}}` (the sampling): a 4-second video in 17.5-20.5 s, correct
  answers, the same VRAM peak and context as text only.

## Embedding servers

- `runner: pooling`, `max-model-len: 8192`, explicit `kv-cache-memory-bytes`, `max-num-seqs` 8-16. Qwen3-Embedding-4B
  retrieved as well as 8B; 0.6B is 6x faster at R@10 0.892 vs 0.922. vLLM: ~7000 t/s vs ~3200 for one llama.cpp
  slot. Online FP8 (`quantization: fp8` of a BF16 checkpoint) took 4846 MiB per GPU for the 4B with TP 2 in vLLM
  0.34/0.35 (3.5 GiB with 0.31): the layers in RAM (`offload-backend: prefetch`, above) need 1.7 GiB in BF16.
- **Weights in RAM on a shared GPU** (2026-12-18, Radeon VII next to Mistral 5 Nano's experts): Qwen3-VL-Embedding-2B
  and -Reranker-2B with `offload-backend: prefetch` (1 layer per group, 2 ahead), the token embedding read over UVA
  and the vision tower streamed module by module (`streamed_tower.py`) took 2.8 GiB for both instead of ~11.5 GiB,
  with identical embeddings and scores and the same speed over PCIe 3.0 (5579 vs 5607 t/s for 64 x 500 tokens): a
  4096-token batch computes for ~0.7 s, longer than the 2.8 GB of weights take over the link. A short single text
  0.21 instead of 0.16 s. The prefetch offloader's `pin_memory=True` locked 8.9 GB for 4.2 GB of weights per server
  (power-of-two rounding); `empty_pinned` (mmap + `hipHostRegister`/`cudaHostRegister`) works on ROCm too.
- **Two processes on one AMD GPU:** a compute-bound server (embeddings) delays a latency-bound neighbour (MoE expert
  kernels) by its long kernels: Mistral 5 Nano fell from 92 to 41-44 t/s while the embedding pair worked. `HSA_CU_MASK=0:0-39`
  for the servers (40 of 60 compute units): 76 t/s, the servers 21-27 % slower. The mask can change at run time:
  `hsa_amd_queue_cu_set_mask` on the queues of the process, which a preloaded library records by interposing
  `hsa_queue_create` (`vllm-radeon-vii/cu_switch.c`, ~0.1-0.3 ms per switch). The runtime ANDs it with `HSA_CU_MASK`,
  so that must not be set. Switched by the neighbour's load (40 units while Mistral generates, 60 otherwise), the
  servers keep their full speed while it is idle, and Mistral lost ~3 % under load against the fixed mask (80.0 vs
  82.4 t/s, within the noise of single runs). A library that keeps a `getenv` pointer
  must copy the string: vLLM changes its environment, and the pointer went stale (the library never found its segment).
- **Splitting work between a CPU and a shared GPU by measured times:** the GPU's latency while a neighbour computes rises
  mostly in its fixed part (50 -> 150-210 µs), less per unit of work. Lines fitted to the
  recent requests (with fixed costs as prior, and a decay back to it when the GPU got no work) gave the CPU ~1 more of
  ~10 experts and Mistral 5 Nano 6-7 % more under load (`vllm-mistral5/experts/server.cpp`). The GPU's latency
  has to come from the GPU's side (a completion time stamp): the CPU's wait after its own part only bounds it.
- **One queue per compute pipe on a shared gfx906** (Mistral 5 Nano's expert worker next to the embedding pair,
  2026-12-20): the GPU has 4 compute pipes, each launching from one queue at a time. Queues on the pipes of a busy
  neighbour waited ~300 µs per request, the others not at all (380 against 73 µs), also with the highest queue priority, and
  the order in which the processes create their queues decides who shares a pipe. The worker creates 4 queues and leaves one
  whose requests wait: 70 µs instead of 3.6 ms per request with HIP streams, Mistral +37 % (four agents +58 %) while the
  pair works. 16 queues gave rare waits of milliseconds. Measurements of two servers on one AMD GPU vary with this from
  start to start.
- **Launch small kernels without the HIP runtime** (same): an empty kernel takes 11 µs from the CPU's request to its answer
  with the request written into the VRAM by the CPU (`hipDeviceMallocFinegrained`, the whole VRAM visible, an HDP flush), one
  AQL packet in an own HSA queue, and a flag in the host's memory written by the kernel. Two copies, three launches and a copy
  back by HIP had ~50 µs of fixed cost. The packet needs the system's acquire scope, or the L2 cache returns old requests.
  HIP leaves out this invalidation between its own launches, so a kernel launched by HIP cannot read such a request safely.
- **One kernel per small request instead of one per stage** (same): each workgroup does all stages for a part of the rows,
  so that no stage waits for the slowest workgroup of the one before, and the last one to finish sums up (64-bit
  fixed-point atomics on gfx906). Together with the launches 2.1-2.9 times as fast as three kernels.
- **What made the waves wait on gfx906** (same): shuffles over lanes go through the LDS unit (`ds_bpermute`, ~64 cycles
  each): DPP moves (`__builtin_amdgcn_mov_dpp`) sum 8 lanes in 3 additions. Lookups with random indices collide in the LDS's 32
  banks, so decoding half of the weights with bit operations was the fastest. Loads in strides of 4 KiB had half the
  bandwidth of 1 KiB in a row per wave. Measure with recorded inputs: 14-25 % of the neurons were nonzero, not 50 %.
- **A small latency-bound kernel next to a neighbour's long kernels on gfx906,** if it does not share a pipe with them
  (above), runs ~2.3 times as long, as its waves get only the compute units that the neighbour leaves free (Mistral 5 Nano's
  expert worker next to the embedding pair on 40 of 60 units: as fast as when restricted to the other 20 units, and
  there the neighbour's HBM traffic cost only ~10 %). A higher queue priority (`hipStreamCreateWithPriority`), wave
  priority (`s_setprio`) and blit instead of SDMA copies (`HSA_ENABLE_SDMA=0`) did not help. Fewer registers per
  thread (more waves per unit: 9-12 % from smaller tiles) and fewer units for the neighbour (24 % less latency) helped
  the kernel, but Mistral's speed by at most ~2.5 % (`vllm-rtx3090-mistral5/README.md`, "The worker's wait under
  load").
- CPU image (`vllm/vllm-openai-cpu`): `dtype: float32` on CPUs without BF16 (Zen 2: BF16 5x, FP16 6x slower),
  `VLLM_CPU_KVCACHE_SPACE` (1 GiB is enough for bidirectional models, which keep no KV cache); do not give it GPUs.
  Threads: `VLLM_CPU_OMP_THREADS_BIND=nobind` with `OMP_NUM_THREADS` on a machine shared with other users
  (rtx-a4000); on a dedicated machine the default `auto` (one thread per physical core) was 5-12 % faster than
  `nobind` with 32 threads (zen2-embeddinggemma2). Keep `torch.compile` (`enforce-eager` -25 %).
  `auto` reserves one core for the engine: `VLLM_CPU_NUM_OF_RESERVED_CPU=0` binds a thread to every core (the engine
  runs on the free SMT siblings), 7-12 % faster with 16 cores (EPYC 7302, zen2-epyc-qwen3-embedding), and it follows
  a cpuset that changes at each boot (Proxmox LXC), unlike a fixed `VLLM_CPU_OMP_THREADS_BIND` list. Threads on both
  SMT siblings of a core were 27-37 % slower in GEMMs.
- **No faster number format on Zen 2:** W8A8 int8 (oneDNN without VNNI) was slower than FP32 (0.48-0.77 TOPS vs
  0.69-0.88 TFLOPS for a 2B model's shapes), and zentorch (vLLM's `ZenCpuPlatform`, not in the image) was as fast as
  oneDNN in FP32 linears, and its SDPA refuses FP32 without AVX-512. FP32 GEMMs and SDPA reach 1.0-1.2 TFLOPS of ~1.5
  on 16 cores, so a 2B model (Qwen3-VL-Embedding-2B) embeds ~350 t/s and an image of 1.3 megapixels takes ~10 s
  (zen2-epyc-qwen3-embedding).
- **Qwen3-VL embedding and reranker on the CPU:** the startup profiles the vision tower with images of the maximum
  size filling `max-num-batched-tokens` (12 images for 16384 tokens, ~1.5 min, ~3 GiB of RAM on top of the 9 GiB of
  FP32 weights): a 20 GiB container limit was too little for a 6 GiB KV cache. Two CPU servers on the same cores
  should start one after the other (`depends_on: service_healthy`).
- **Causal pooling models (Qwen3-Embedding) get the prefix cache by default:** repeated benchmark texts are then served
  from it (4B: 175 -> 1030 t/s), so `bench_http.py` sends a random `cache_salt` with vLLM embedding requests.
  The cache costs nothing on the CPU. The KV cache (`VLLM_CPU_KVCACHE_SPACE`, FP32: 224 KiB per token for 0.6B,
  288 KiB for 4B) must hold `max-num-batched-tokens` (16384 was 6 % faster than 8192). Matryoshka:
  `hf-overrides: {"is_matryoshka": true}` (any `dimensions`).
- **EmbeddingGemma 2 on the CPU needs vLLM > 0.32.0:** v0.32.0's CPU attention ran its `ENCODER_ONLY` layers as
  causal (cosine 0.77-0.91 with sentence-transformers), fixed by vllm-project/vllm#63738 (nightly from 2026-10-27).
  Check new embedding models against sentence-transformers; the CPU attention only honours `ENCODER_ONLY` through
  the fix or the `EncoderOnlyAttention` wrapper. Matryoshka `dimensions` need
  `hf-overrides: {"matryoshka_dimensions": [...]}`. On the Threadripper 3970X: 4300-4700 t/s, 2x llama.cpp.
- **EmbeddingGemma 2 on CUDA (2x RTX A4000, vLLM 0.35, 2026-12-15, `../vllm-rtx-a4000/config-embedding-dp2-gemma2.yaml`)**:
  `limit-mm-per-prompt` 0 for image, video and audio skips its towers (~900 MiB), leaving 0.28 GiB of text weights per
  GPU. For a model this small, one copy per GPU (`data-parallel-size: 2`) was 1.6x as fast as `tensor-parallel-size: 2`
  (142200 vs 88600 t/s on PaperQA2's chunks; one GPU 72100), at 886 MiB per GPU: TP's all-reduces over PCIe cost more
  than they save. `max-num-batched-tokens` 16384 was 2 % slower than 8192, and less than `max-model-len` is refused.
  Its task prefixes (`config_sentence_transformers.json`) are essential: R@10 0.552 without, 0.846 with them.
- **Embedding models on the Radeon VII** (gfx906 image of v0.33.0, `../vllm-radeon-vii-embedding`): EmbeddingGemma 2
  28585 t/s in FP16 (6x the Threadripper, cosine 1.000000 with the FP32 CPU server; 13259 t/s before the kernels below), Qwen3-Embedding-4B 1500-1800 t/s
  in FP16 (7-9x) and 2316-2330 t/s in int8 (2191-2199 with the attention tiles below, 2000-2047 before them; round-to-nearest in groups of 32, cosine 0.99965-0.99984; groups of 128:
  0.99949-0.99977), which fits next to Qwen4's expert worker and vision service. Use `attention-backend: TRITON_ATTN`: the fork's gfx906 FA backend pads a batch to its longest text with an
  FP32 query (a 2.62 GiB buffer). An int8 KV cache lowered the 4B model's cosine similarity to 0.9973. Next to another
  GPU user that allocates in bursts (Qwen4's vision tower), test with new inputs every time: a repeated image comes from
  the encoder cache and never allocates, and a refused allocation does not show in a VRAM log.
- **Embedding models on Pascal** (MX150, 2 GB, `../vllm-t480-embedding`, 2026-12-16): Triton's prefill kernel of
  `ENCODER_ONLY` layers does not fit EmbeddingGemma 2's heads of 512 into sm_6x's 48 KiB of shared memory (vLLM's tile
  estimate assumes 2-byte elements; Triton's FMA dots on sm_6x use FP32 tiles). PyTorch's SDPA with the math backend
  in FP32 instead (`agx_ai/vllm/patches/encoder_sdpa.py`, the approach of gfx906's `encoder_attn.py`): 0.5-0.8 TFLOPS,
  the memory-efficient backend in FP16 0.03 (Pascal's FP16 rate). EmbeddingGemma 2 1650-1910 t/s, cosine 0.999998
  with sentence-transformers. Fold the query heads of each KV head into rows instead of `enable_gqa`, which copies the
  keys and values for every query head (2 x 64 MiB in FP32 for 8000 tokens of Qwen3-Embedding-0.6B: out of memory).
  For causal embedding models (`VLLM_PREFILL_SDPA=1`), the same with the earlier keys of a continued chunk gathered
  from the paged KV cache: 8000-token texts 1.45x as fast as Triton's unified attention (~0.1 TFLOPS on Pascal), short
  texts 8 % slower. The token embedding of Qwen3 in pinned RAM (`cpu-offload-params: [embed_tokens]`, `embedding.patch`,
  and vLLM itself since v0.36.0; before, its offloader moved only the decoder layers): 296 MiB, no speed cost, room for an 8192-token context.
  FP32 weights did not fit for either model, and FP16 matches FP32 (cuBLAS sums FP16 GEMMs in FP32).
- **Bidirectional attention on gfx906 with GEMMs** (2026-12-14, `vllm-radeon-vii/agx_gfx906/encoder_attn.py`):
  Triton's prefill kernel for `ENCODER_ONLY` layers reached 1.2 TFLOPS with heads of 256 (65 % of EmbeddingGemma 2's
  GPU time; 2.4 TFLOPS with the best of 72 tile configurations). PyTorch's SDPA (math backend: FP32 rocBLAS GEMMs and a
  softmax) on texts grouped by length, with query chunks under a score budget and only the keys within a sliding
  window, was 1.5-3.2x faster at the same error: 13421 -> 24200 t/s. Cache the grouping per step: rebuilding it in each
  layer made 64 short texts slower than Triton. SDPA's math backend computes in FP32: 32 M scores per call raised
  the peak by 1.4 GB on texts of mixed lengths, 8 M by 181 MiB at 1 % less speed. For causal prefill with a KV cache (Qwen3-Embedding-4B), the fork's
  per-sequence `VLLM_TORCH_SDPA_PREFILL` was 27 % slower.
- **rocBLAS's default solution for skinny-K FP16 GEMMs on gfx906** (K = 512-2048, thousands of tokens) reached 11
  TFLOPS, another of its solutions 16-19 (`vllm-radeon-vii/agx_gfx906/rocblas_tuned.py`, `VLLM_GFX906_ROCBLAS_TUNE=1`):
  chosen by timing at one token count, used for all counts from 2048 (TunableOp keys on the exact count, which changes
  every step); EmbeddingGemma 2 +18 %. Large-K GEMMs (Qwen3-Embedding-4B, ~20 TFLOPS) gained only 1-5 % with TunableOp.
- **Triton's unified attention on gfx906 for prompt chunks** (2026-12-14, `vllm-radeon-vii/kernels.patch`): the fork
  launches it with 16 rows per program (4 query tokens of a group of 4 heads), 16 keys per tile and one stage: 1.9
  TFLOPS for 32/8 heads of 128. 64 rows (16 tokens) with two stages: 3.9-4.4 TFLOPS, 2.0-2.3x faster with and without
  earlier context, as fast for 1-20 tokens; 128-256 rows, 32-64 keys and 8 warps were slower. Qwen3-Embedding-4B +7.5-9 %.
  Causal attention with GEMMs (SDPA math, or FP16 bmm with a mask) was 2-3x slower than the tuned kernel for these
  heads: it computes the full square.
- **A HIP kernel for the attention of prompt chunks on gfx906** (2026-12-14, `vllm-radeon-vii/agx_gfx906/attn16.hip`):
  the structure of the int8 prefill kernel of `attn.hip` (a lane per query row, keys broadcast from scalar registers,
  `v_dot2_f32_f16` with FP32 sums, V rewritten in words of two keys) for an FP16 cache with heads of 128: 2.1-2.5x faster
  than Triton's unified kernel with the tuned tiles above (~10 TFLOPS of 26.6), the same error. 8 waves per workgroup
  over 32 keys per tile were the fastest; 4 waves were half as fast (two workgroups per CU fit in the shared memory, so
  that more waves per workgroup meant more waves per SIMD). Qwen3-Embedding-4B +6-6.5 % (2316-2330 t/s).
- **Power-of-two strides of the KV cache on gfx906** (2026-12-14): in the Triton backend's cache, K and V of a token
  lie side by side for all KV heads, so with 8 heads of 128 in FP16 the keys of a head are 4 KiB apart. attn16.hip's
  scalar reads of K were 26 % slower there (25 vs 19 ms for 2048 tokens after 6000) than with any stride that is not a
  power of two (4 KiB + 512, 4352 bytes: as fast, so neither the span nor the block order mattered). Copying K into a
  mirror with a head's keys side by side (together with the copy of V that the kernel needs anyway) removed it.
- **int8 activations (W8A8) on gfx906** (2026-12-14, not adopted): `v_dot4_i32_i8` runs at 26.6 TMAC/s, twice
  `v_dot2_f32_f16` and FP16 FMA (13.3), while rocBLAS's FP16 GEMMs reach 19-21 TFLOPS. For Qwen3-Embedding-4B, int8
  activations per token changed the embeddings far too much (cosine similarity down to 0.95: activation channels in the
  thousands); with a scale per group of 32 activations, R@1 of the retrieval test fell by 0.013. A prototype GEMM with
  `v_dot4` and group scales reached 22-23 TFLOPS-equivalent (its loop without tile reloads 30-32), so at most ~1.5x.
- **Check the prompt that the server builds for embedding models and rerankers** (2026-12-15, `../vllm-radeon-vii-embedding`,
  retrieval test of 898 questions): the wording and the special tokens moved R@1 by more than any model choice.
  - Qwen3-Embedding: the query instruction of the model card (`config_sentence_transformers.json`) raised R@1 of the 4B
    from 0.533 to 0.595; a paraphrase of it ("Given a question, retrieve passages that answer the question") lowered it to 0.316.
  - Qwen3-VL-Embedding through the `messages` of `/v1/embeddings`: send `"add_special_tokens": true`. vLLM leaves the
    special tokens out of conversations by default, but the tokenizer appends the `<|endoftext|>` that the model card's
    implementation pools (R@1 of the 2B: 0.352 without it, 0.549 with it, 0.465 as plain text without the template).
  - Qwen3-Reranker: v0.33 uses the generic template of `tokenizer_config.json` instead of the checkpoint's
    `chat_template.jinja`; set `chat-template` to it (otherwise 0.86 instead of 0.00 for an irrelevant document).
  - Qwen3-VL-Reranker: `/rerank` and `/score` render the template without `add_generation_prompt`, so its
    `additional_chat_templates/reranker.jinja` scores the wrong token (0.987 instead of 0.857); use a copy that always
    appends `<|im_start|>assistant\n`.
  - The checks: `/tokenize` with `messages` (and `/detokenize`), and `/rerank` against `/classify` of the
    hand-formatted reference prompt; for quantized checkpoints, `embedding_compare.py` against an FP32 CPU server.
- **A reranker of the top 20 helps more than a larger embedding model** (same test): Qwen3-Reranker-4B in int8 raised
  R@1 from 0.595 to 0.765 after Qwen3-Embedding-4B and from 0.476 to 0.763 after EmbeddingGemma 2 (the two pairs within
  the noise), while Qwen3-Embedding-8B gained 0.008 over the 4B. Qwen3-VL-Reranker-2B in FP16 was as good (R@1
  0.777-0.781, +0.016 over the 4B, -0.008 to +0.039) at half the time. The limit is whether the chunk is in the top 20
  (88-90 %). On the Radeon VII it costs 4.3-4.5 s per question with the VL 2B and ~9 s with the int8 4B (20 chunks of
  ~600 tokens, eager; the 4B's int8 weights dequantized in PyTorch).
- **Pooling models and CUDA graphs:** vLLM captures PIECEWISE graphs for pooling models too; for Qwen3-Embedding-4B
  their capture took 1.57 GiB, and Qwen3-Reranker-4B ran out of memory during the capture next to other servers.
  `enforce-eager: true` saves it on a shared GPU.

## Arm CPUs (frame)

vLLM's CPU backend on the Snapdragon 8 Gen 3 of the Steam Frame (`vllm/vllm-openai-cpu` arm64, v0.36.0 since
2027-01-01), with Gemma 4 E4B and E2B QAT; see [`../vllm-frame`](../vllm-frame/README.md).
- **int4 weights need W4A8 on Arm:** the arm64 build has no `cpu_gemm_wna16` (W4A16 is x86/RISC-V/POWER only), so
  compressed-tensors W4A16 checkpoints fail at the first forward pass. The only int4 kernel is
  `Dynamic4bitLinearKernel` (PyTorch's `_dyn_quant_matmul_4bit`, KleidiAI i8mm, int8 activations per token), selected
  by compressed-tensors' W4A8 int scheme, which stores the int4 values unpacked as int8 under `weight`
  ([`convert_w4a8.py`](../agx_ai/vllm/frame/convert_w4a8.py) converts a W4A16 checkpoint bit-exactly). An int8
  lm_head (W8A16) has no kernel either.
- **Two bugs patched** ([`../vllm-frame/vllm-cpu.patch`](../vllm-frame/vllm-cpu.patch)): quantized embeddings
  (`CompressedTensorsEmbeddingWNA16Int`) are looked up only with a Triton kernel, which the CPU image lacks (a PyTorch
  gather added); and `replace_parameter` copies the repacked KleidiAI weights into the never-shrinking storage of the
  loaded int8 values, keeping 1 byte per weight instead of ~0.56 (3.9 -> 2.2 GiB for E4B; the patch gives them a
  storage of their own).
- **BF16, not FP16:** generation 9.7 vs 5.2 t/s (KleidiAI's grouped int4 kernel needs BF16 scales anyway).
- **Threads:** only the big cores (`VLLM_CPU_OMP_THREADS_BIND`): 5 cores 10.6 t/s, 6 cores 9.7, 4 cores 4.7 (FP16),
  all 8 including the 2 little cores 1.8 t/s (every step waits for the slowest thread).
- **Memory:** each of the three processes (API server, engine core, worker) holds ~0.7-1.3 GiB besides the model.
  `TCMALLOC_AGGRESSIVE_DECOMMIT=true` (the image preloads tcmalloc) saved 0.7 GiB; one process
  (`VLLM_ENABLE_V1_MULTIPROCESSING=0`, `distributed-executor-backend: uni`) 0.5 GiB more but cost 25 % of the
  generation speed. Two processes (2026-12-02: the worker in the engine core process, which vLLM's CPU platform
  forbids because the OpenMP binding is set in the worker process's environment; `vllm-cpu.patch` gives it to the
  engine core with `VLLM_CPU_WORKER_IN_ENGINE_CORE=1`): -0.5 GiB at the same speed. Most of the API server's memory
  was tokenizers (see Images and patches); with the fixes, the processes of the Frame use 4.8 instead of 6.1 GiB.
  Python 3.14 used 10-25 MiB more than 3.12 per process, free-threaded 3.14t ~340 MiB more with Gemma 4's tokenizer
  (and vLLM's `abi3` extensions cannot load in it). Uninstalling torchvision, torchaudio, torchcodec, PyAV and OpenCV
  (unused without vision and audio towers, but imported when present) saves ~30 MiB per process; the towers need all
  of them but torchcodec.
- **Vision and audio towers on the Arm CPU (Gemma 4, 2026-12-02):** PyTorch's BF16 `scaled_dot_product_attention` is
  ~180x slower than FP32 on the Snapdragon 8 Gen 3 (21.8 s vs 0.12 s for 12 heads x 2520 patches; BF16 linear layers
  are 3x faster than FP32), so an image took 6 min in the transformers vision tower and vLLM's startup profiling of a
  32-frame video 14 min. `vllm-frame/vllm-cpu.patch` registers an FP32 SDPA attention function for the vision tower
  on the CPU: 3.9 s per image. vLLM's oneDNN linear also needs a contiguous last dimension, which Gemma 4's audio
  tower does not give (the engine core crashed on every audio request). The towers cost ~0.9 GiB (BF16) plus
  ~0.2 GiB of processor and media packages; text speed unchanged. `max-num-batched-tokens` sizes the sliding-window KV cache: 1 GiB held 47k/42k/35k/26k tokens
  with 512/1024/2048/4096 at equal speed. The KV tokens also grow with `max-model-len` (58k at 36864, 60k at 49152).
- **Speculative decoding without Triton (2026-12-01):** the standalone CPU model runner (Arm) has none upstream, and
  `triton-cpu` could not compile the regular runner's sampling kernels. [`cpu_mtp.py`](../agx_ai/vllm/frame/cpu_mtp.py)
  with `vllm-cpu.patch` adds Gemma 4's MTP drafter to the standalone runner in PyTorch: the Q-only drafter runs on
  the last accepted token only (it reads the target's KV cache and writes none), and rejection sampling for greedy
  drafts keeps the target's distribution. E4B with 2 drafted tokens: chat 15.9 vs 9.6 t/s, generation 23.9 vs 9.9,
  edits 21.6 vs 9.1, 11.2 vs 7.2 t/s at 47k tokens of context; ~0.65 GiB more memory (the drafter is 0.16 GB). On a
  bandwidth-bound CPU, verifying 2-3 tokens costs the int4 GEMVs about as much as one. vLLM's centroid top-token in
  BF16 (`einsum`) took 1.8 ms per draft step on the CPU, 0.4 ms in float32 with `index_select`; the drafter needs
  `torch.compile` (2.6 vs 7 ms per step eager). `enforce-eager` was 25 % slower.
- **`kv-sharing-fast-prefill` on the CPU (2026-12-02):** vLLM's standalone CPU runner supports it, and
  `vllm-cpu.patch` allows it with the MTP drafter of `cpu_mtp.py` (which reads only the hidden states of the sampled
  positions), as `v0.34.patch` does on the GPU. E4B (18 of 42 layers skipped for the prompt tokens) with the GEMMs on
  the GPU: 2048-token prompts 321 instead of 191-195 t/s, 16k 293 instead of 161-175 t/s, 47k 252 instead of
  137-150 t/s; generation and draft acceptance unchanged, mean KLD 0.00053 against the regular prefill (noise floor
  0.0021). E2B (20 of 35 skipped): ~940 t/s for 2048 tokens, 400 t/s for 129k.
- **Gemma 4 E2B on the Frame (2026-12-02):** Google's compressed-tensors QAT checkpoint
  (`google/gemma-4-E2B-it-qat-w4a16-ct`) converts to W4A8 with `convert_w4a8.py` (after
  `quantize/gemma4_ct_embedding.py`; its per-layer model projection is int4 too). The int4 lm_head against a BF16 one:
  88/88 identical retrieval answers, mean KLD 0.00026 (noise floor 0.0082), and the BF16 one made chat 17 % slower
  (19.5 vs 23.4 t/s); int4 is also the only quantized lm_head on Arm. 3 drafted tokens: edits +19 %, chat the same,
  generation at 16k -8 %; 2048-token prefill chunks: prompts +6-7 %. The `generation` test of `bench_http.py`
  (raw prompt with `ignore_eos`) is meaningless for E2B: it emits only end tokens, so the drafts are rejected.
- KleidiAI's int8 GEMMs made prompt processing 2.6x faster than llama.cpp's CPU backend (68.6 vs 26 t/s for 2048
  tokens), but generation is slower than llama.cpp's (10.6 vs 12.8 t/s on the CPU, 14.6 t/s on the GPU).
- **Top-k before top-p on the CPU (2026-11-29):** without Triton, vLLM's sampler sorts the whole vocabulary when
  top-p is set (`apply_top_k_top_p_pytorch`): 24 ms per token for Gemma 4's 262144 logits, a quarter of a token at
  10 t/s. With a top-k (Gemma 4: 64), `topk` first and the top-p over those is the same distribution (0.7 ms):
  `vllm-cpu.patch`, chat 9.7 instead of 8.1 t/s. The `generation` test of `bench_http.py` is greedy and does not
  show it; judge by `chat`. Any CPU or non-Triton platform with a large vocabulary pays this.
- **FP8 KV cache on Arm** ([`../vllm-frame/cpu_attn_quant`](../vllm-frame/cpu_attn_quant/README.md)): upstream only on
  x86 with AVX-512/AMX. Ported to the NEON BFMMLA attention kernel (FP8 decoded to BF16 as it is loaded) as a separate
  extension: half the KV memory, generation as fast, prompts 4-16 % slower, KL divergence 0.0030 (noise floor 0.0021).
  FP8 is limited by its decoding to BF16: FP8 decoded to FP32 for the portable VEC kernel was 3-4x slower than BF16.
- **int8 KV cache on Arm (2026-11-30)** ([`../vllm-frame/cpu_attn_quant`](../vllm-frame/cpu_attn_quant/README.md)):
  `kv-cache-dtype: int8_per_token_head` for the CPU backend, with a new NEON kernel using the int8 matrix
  multiply-accumulate (I8MM): int8 queries and `SMMLA` for Q@K^T, uint8 probabilities (times the V scales) and
  `USMMLA` for P@V, same page size as the Triton backend's format. Decode attention 2x as fast as BF16 (3.2 vs 6.1 ms
  per call at 47k tokens, at the DRAM bandwidth with half the bytes), prefill 1.3-1.5x. On Gemma 4 E4B: half the KV
  memory, generation +14 % at 40k tokens of context (8.0 vs 7.0 t/s), prompts +3-8 %, KL divergence 0.0024 (noise
  floor 0.0021, FP8 0.0030). Quantizing the queries is most of the kernel's own error; 16-bit probabilities (two
  `USMMLA`s) barely helped and made prefill slower. With BF16 at ~31 GB/s of KV cache, the CPU attention's decode is
  bandwidth-bound, not compute-bound as first assumed for FP8.
- **Prompts on the Adreno GPU without a vLLM backend (2026-12-01)**
  ([`../vllm-frame/vulkan_gemm`](../vllm-frame/vulkan_gemm/README.md)): only the int4 GEMMs of prompt chunks
  (>= 128 tokens) run as Vulkan compute shaders, called from `Dynamic4bitLinearKernel` through a custom op that is
  opaque to `torch.compile`; everything else stays on vLLM's CPU backend. The shader reads KleidiAI's packed weights
  from host-visible, cached Vulkan memory that the CPU uses for decoding too (unified memory: no second copy, the GEMVs
  as fast), with the mixed-signedness int8 dot products (`OpSUDot`) that Turnip accelerates; KleidiAI computes 20 % of
  the rows meanwhile. Prompts 2.0-2.7x as fast (E4B, 2048 tokens: 185 vs 69 t/s; 40k: 116 vs 57 t/s), generation
  unchanged, KL divergence 0.0027 (noise floor 0.0021). fp16 shader arithmetic was slower than the CPU. Gotchas:
  `replace_parameter` copies a smaller tensor back into the parameter's old storage (adopt the weights afterwards), and
  converting bf16 inside a custom op costs ~15 us per call (pass float32 so that `torch.compile` fuses the casts).
- **Attention of prompts on the Adreno GPU (2026-12-01)** (same extension): vLLM's KV cache is allocated in Vulkan
  memory (`_allocate_kv_cache_buffer`; the shaders read it by buffer device address, as it exceeds
  `maxStorageBufferRange`), and the CPU backend's `forward()` (eager: attention is an opaque op on the CPU) sends
  prompt chunks of the layers without a sliding window to int8 shaders with the CPU kernel's layout and quantization,
  the CPU computing the last 30 % of the tokens meanwhile. Fusing the softmax of each key tile into Q @ K^T (the
  probabilities relative to the tile maximum, rescaled per row afterwards) instead of storing fp32 logits: 492 vs
  612 ms at 47k. E4B prompts at 47k: 149 vs 109 t/s, at 16k 170 vs 149 t/s; sliding-window layers stay on the CPU (as
  fast at ~1.5k keys). Two shared-memory stages (one barrier per stage) made the GEMMs up to 10 % and the attention
  2-3 % faster. Signed int8 x int8 dot products (Mesa main of 2026-11-25) were slower than the mixed-signedness ones.
- **CPU and GPU pipelined over a prompt chunk (2026-12-03)**
  ([`frame_prefill.py`](../agx_ai/vllm/frame/frame_prefill.py)): with only the GEMMs and some attention on the GPU,
  each waits for the CPU's work between them (norms, activations, RoPE, KV writes, sliding-window attention: 1.3 of
  3.1 s per chunk with the GPU idle). The self-decoder of Gemma 4's fast prefill runs the chunk as two halves, each a
  Python coroutine that yields when it has submitted GPU work (several Vulkan command buffers in flight), so that the
  GPU computes one half while the CPU prepares the other: E4B prompts 15-19 % faster (2048 tokens 380-386 vs 323 t/s,
  47k 291 vs 255 t/s), KLD within the noise floor, ~0.2 GiB more memory during long prompts. The CPU's work must be
  compiled (`torch.compile` of the stages between the GEMMs, float32 in and out to fuse the casts): in eager PyTorch,
  BF16 GELU and the casts made it 2.2 instead of 1.3 s. A CPU share of the GEMM rows no longer helps (the GPU reads
  memory more slowly by as much). With all rows on the GPU, quantize the activations asymmetrically like KleidiAI
  (zero point per row): symmetric int8 doubled the KLD.
- **Softmax reductions in a fused Q @ K^T shader (2026-12-03):** with 16 rows per thread and a row spread over 16
  threads, per-row clustered subgroup reductions (max, sum, max per 32 keys) took a third of the pass; transposed
  reductions (each shuffle step halves the rows a thread holds: 15 instead of 64 shuffles) made Q @ K^T 24 % faster
  (235 vs 310 ms at 47k tokens; the loop alone runs at 2.5 TOPS).
- **Speculative step on the CPU (2026-12-03):** with a top-k in every request, verify the drafts and sample on the
  top-k logits instead of the whole vocabulary (3.0 -> 0.9 ms per step for Gemma 4's 262144 logits); the drafter's
  top token as a BF16 matrix-vector product (0.5 -> 0.2 ms). The lm_head on the Adreno GPU was faster alone (7.2 vs
  9.5 ms for 3 rows) but slower in the server (21 vs 12 ms): between decoding steps the GPU idles at its lowest
  clock. 3 drafted tokens on E4B: chat +7-10 %, edits +25 %, as fast at depth, 0.11 GiB more memory.
- **Memory of coroutines and GPU outputs (2026-12-03):** a Python generator keeps its locals while it is suspended,
  so the pipelined prefill's two halves held every intermediate tensor of a layer while they waited for the GPU;
  passing them on as temporaries or deleting them before each `yield`, and writing the GEMM outputs as bf16 in the
  shader (round to nearest even, the same values as the float32 ones converted afterwards; every consumer converted
  them anyway), left ~0.1-0.3 GiB more headroom during long prompts and made E4B prompts 4-6 % faster. That made room
  for 3 drafted tokens (the default since). Applying the temperature to the top-k logits instead of all 262144: 0.7 ms
  less per step alone, nothing measurable in the server. The lm_head GEMV on the Adreno needs the GPU's runtime PM and
  clock changed as root (it suspends 66 ms after its last job and resumes at 231 MHz): `vllm-frame/gpu_power.sh`.
- **Fused (flash) attention on the Adreno: not worth it for head size 512 (2026-12-04).** The unfused int8 attention
  writes the probabilities as uint8 and reads them back in P @ V, but both passes already run at the GEMMs' ~2 TOPS:
  without any of that traffic and without the normalization and output passes (wrong results, as an upper bound), the
  attention at 47k tokens took 201 instead of 208-214 ms (16k: 74 vs 80 ms). A fused shader would also need the output
  accumulator (rows x 512 floats) in the registers or the 32 KiB of shared memory, i.e. far fewer rows per workgroup
  and more reads of K and V. **Instead, split the attention between the GPU and the idle CPU:** in the pipelined
  prefill the CPU waited ~2.4 of 3.9 s per chunk at 47k tokens; with vLLM's CPU kernel on the last 25 % of the query
  tokens (`FRAME_VK_PIPELINE_ATTN_CPU_SHARE`), prompts at 47k 7 % faster (332 vs 311 t/s), at 16k 3 % (383 vs 372);
  15-20 % gained less, 40 % nothing: the GPU slows down as the CPU kernel competes for the memory bandwidth.
- **Drafted tokens on the CPU: at most 4 verified rows with KleidiAI (2026-12-05).** PyTorch's
  `_dyn_quant_matmul_4bit` (KleidiAI's W4A8) reads the int4 weights again for each 4 rows: E4B's GEMMs of a layer
  1.4-1.7 ms for 1-4 rows, 2.8 ms for 5-8. More than 3 drafted tokens therefore slow a speculative step down far more
  than they gain (6 drafts in edits: ~6.1 instead of ~3.8 tokens per step, but ~220 instead of ~133 ms per step).
  Drafting fewer when the drafter is unsure (stop when the product of its top-token probabilities falls below 0.3,
  `FRAME_MTP_DRAFT_THRESHOLD` of [`cpu_mtp.py`](../agx_ai/vllm/frame/cpu_mtp.py)): chat and generation at 16k 2-3 %
  faster, edits the same; E2B with 2 drafts 2-5 % slower (off there).
- **Longer drafts on the CPU: a cache-blocked KleidiAI call and a second threshold (2026-12-05).** Calling KleidiAI's
  GEMM micro-kernel (`kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm`, exported by `libtorch_cpu` with
  its headers in `torch/include/kai`) on blocks of 32 columns handed out by an atomic counter keeps each block in the
  cache for all row tiles: 5-8 rows 2.2-2.4 instead of 2.9-3.1 ms per layer, bit-identical
  ([vulkan_gemm](../vllm-frame/vulkan_gemm/README.md#longer-drafts-on-the-cpu-and-openmp-2026-12-05)). The kernel is
  then bound by its arithmetic (8 rows twice as long as 4 even in the cache), so drafts past the 3rd must be very
  likely accepted: continuing only while the drafter's product of probabilities is >= 0.85 (`FRAME_MTP_LONG_THRESHOLD`,
  0.3 before), up to 7 drafts made E4B's generation 15-20 % and edits 21 % faster, chat 2 % slower; E2B's edits 40 %
  and chat 4 % faster. With 0.3 for all drafts, chat was 10 % slower.
- **Headroom of the Snapdragon 8 Gen 3's kernels (2026-12-05):** `smmla` peaks at ~123 GMAC/s per A720 and ~170 on
  the X4; KleidiAI's int4 GEMM reaches ~53 % of that (its int4 unpacking and per-group float scaling take more vector
  instructions than its `smmla`), vllm-frame's int8 attention ~77 %. The Adreno 750 peaks at ~6 TOPS of int8 dot
  products (~9.5 measured on 2026-12-10); the Vulkan GEMM reached ~40 % of that, which was not the latency of shared
  memory, as assumed then (next item;
  [details](../vllm-frame/vulkan_gemm/README.md#headroom-of-the-kernels-2026-12-05)). A micro-kernel for 8 rows x 4
  columns over KleidiAI's packed formats ([kai8.h](../vllm-frame/vulkan_gemm/kai8.h), 2026-12-06) issues 68 instead
  of 82 vector instructions per 1024 multiply-adds with bit-identical results: E4B with up to 7 drafted tokens
  generates and edits 8 % faster. Unroll such NEON loops explicitly: GCC kept the arrays of vectors on the stack.
- **What limits int8 shaders on the Adreno 750 (2026-12-10)**
  ([details](../vllm-frame/vulkan_gemm/README.md#the-gemm-shader-again-2026-12-10)): (1) the number of shared-memory
  loads, ~3.7 per clock and core whether scalar or vec4, and ~4x slower if the threads of a wave read scattered
  addresses (put the index over the threads last; keep int4 packed and expand it in registers; 8 x 8 outputs per thread);
  (2) instructions besides the dot products (addresses recomputed per iteration, branches, sign extensions); (3)
  `dp4acc` and `mad.f32` with three distinct source registers of the same parity take ~3x as long, which Mesa's
  register allocation ignores: swapping the components of one operand in pairs avoids most of them. GEMMs 30-36 % and
  attention 24-27 % less GPU time, the GEMMs bit-identical; prompts +16-26 % (E4B), +17-19 % (E2B). Not faster: activations
  broadcast within a wave of 128 threads instead of shared memory, a Turnip that aligns vec4s to even registers.
  The skill `optimize-vllm-kernel-vulkan` describes the method.
- **Build PyTorch extensions that use `at::parallel_for` with `-fopenmp`** (2026-12-05): ATen inlines it from its
  headers, so without the flag it runs on one thread, silently. vllm-frame's Vulkan extension quantized the GPU's
  activations on one thread: prompts 3-7 % faster with the flag.
- **Not better on this CPU (2026-11-29):** int8 instead of int4 for E4B's embedding, with MSE-optimal scales for the
  embeddings and the lm_head (KL divergence at the noise floor); the API server and engine core pinned off the worker's
  cores (`VLLM_CPU_FRONTEND_CPUS` of the patch); the weights and the KV cache in transparent huge pages
  (`VLLM_CPU_HUGE_PAGES`, `MADV_COLLAPSE`). 6 threads (cores 2-7) instead of 5 again: generation -25 %, prompts +8 %.
- **The int4 GEMVs are bandwidth-bound with 5 cores** (corrected 2026-11-30): ~76 % of a decoding step (torch profiler
  and `perf`) is KleidiAI's GEMV at ~37 GB/s of packed weights (int4 values and BF16 scales) from DRAM; a prototype
  GEMV with software prefetching and an uneven split of the rows between the X4 and the A720s did not beat it; plain
  reads reach 44 GB/s with the big cores (39 GB/s with all 8), well below the LPDDR5X's ~77 GB/s peak. An earlier
  ~68 GB/s came from repeating one 13 MB matrix, which stayed in the 12 MB L3 and the system cache: **benchmark GEMVs over a working set larger than the caches.** The little
  cores cannot help, nor the GPU much (llama.cpp's GPU decode without MTP is only ~12 % faster).
- **Profiling vLLM on the CPU:** `profiler-config: {"profiler": "torch", "torch_profiler_dir": ...}` with
  `TORCHINDUCTOR_CPP_ENABLE_KERNEL_PROFILE=1` shows Inductor's C++ kernels, but the profiler inflates small kernels
  (generation 10.7 -> 9.4 t/s; a 110 µs GELU kernel was mostly overhead). `perf record -e cycles:u -p <worker>` on the
  host resolves the container's symbols with `podman unshare` + `podman image mount` and `perf report --symfs`.
  Inductor parallelizes its fused elementwise kernels only over the (dynamic) token dimension, so one decoding token
  runs them on one thread; a custom op splitting the gated GELU across the threads (2.5x as fast in isolation) gained
  nothing in the server and cost 8.5 % in prefill (lost fusion).
- **A MoE larger than the memory, experts from the SSD (Qwen4-35B-A3B, 2026-12-06):** vLLM 0.34 has `qwen4_exp`
  only for CUDA and ROCm; vllm-frame has a CPU version ([agx_ai/vllm/frame/qwen4](../agx_ai/vllm/frame/qwen4)) with
  the 18.4 GB of int4 experts on the SSD and the 41 GB n-gram table memory-mapped
  ([changelog](../vllm-frame/changelog.md#qwen4-35b-a3b-2026-12-06)). Lessons:
  - **Do not leave experts to the page cache.** It evicts single 4 KiB pages, so most experts end up partly cached
    and each step waits for many small random reads (memory-mapped with `MADV_RANDOM`: 0.83 s per token; with
    `MADV_POPULATE_READ` in parallel: 0.27 s). A cache of whole experts in anonymous memory, read with `O_DIRECT` in
    parallel parts on 16 I/O threads (the UFS SSD reads 2.5-3 GB/s with ≥4 parallel reads of ≥256 KiB, 0.5 GB/s with
    16 KiB), with the cached experts computed while the others load: 0.23 s; 4 GB held 77-79 % of a step's experts.
  - **Read the next layer's experts ahead:** its router applied to this layer's input finds 58 % of its 8 experts
    (top 12: 69 %, top 16: 75 %); reading the top 8 ahead raised the hit rate to 88 % and cut the wait per layer
    from 1.5 to 0.65 ms (-10 % per token); the top 12 was slower (more reads).
  - **PyTorch's BF16 matrix-vector products are slow on this CPU** (~5 GB/s): the 81 hyper-connections took 1.7 ms each
    and the lm_head 36 ms per token. int8 in groups of 32 with SDOT (as Q8_0) matched BF16 (4 layers vs transformers:
    mean |Δ logprob| 0.080 vs 0.078); KleidiAI's int4 did not (0.196 for the hyper-connections, 0.103 vs 0.086 for the
    lm_head).
  - **vLLM's CPU Gated DeltaNet prefill (`chunk_gated_delta_rule_cpu`) is very slow on Arm:** 5.2 s per layer for
    1024 tokens; transformers' chunked PyTorch version 0.1-0.2 s ([gdn.py](../agx_ai/vllm/frame/qwen4/gdn.py)), the
    same algorithm in C++ (float32 NEON, a value head per thread; `gdn_prefill` of
    [qwen4_ops.cpp](../vllm-frame/qwen4/qwen4_ops.cpp)) 108 -> 40-45 ms for 1152 tokens: ~40 % of the PyTorch version
    was copies of transposed slices. Its convolution also crashed on one-token prompts (fixed in vllm-cpu.patch).
    Since 2026-12-16, 83 -> 32 ms per layer of 2304 tokens: the zero triangles skipped, the forward substitution's
    row in registers, and the products with BFMMLA on BF16 operands (as fla's GPU kernels round them; float32 sums
    and state; output error 3e-3 vs 1.7e-3 against float64, not growing with the length), 16k code context +16 %
    ([details](../vllm-frame/changelog.md#qwen4-35b-a3b-gdn_prefill-in-bf16-the-routers-gate-2026-12-16)).
  - **vLLM turns torch.compile off for some architectures** ("Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH", then
    `CompilationMode.NONE`, also on the CPU): `VLLM_USE_BREAKABLE_CUDAGRAPH=0` and the untraceable parts as custom
    ops: -10-20 % per token.
  - **Private memory maps of large files exceed the commit limit:** `mmap.ACCESS_COPY` of the 41 GB table failed
    (ENOMEM); `ACCESS_READ` (shared) works. Do not name memory-mapped side files `*.safetensors` in a model
    directory: vLLM loads every one of them.
  - **Call KleidiAI's micro-kernels directly for many small expert products** (2026-12-07): PyTorch's
    `_dyn_quant_matmul_4bit` quantizes the activations again on every call and splits the columns equally between
    the threads (the X4 is faster than the A720s). Decoding: the GEMV micro-kernel on 32-column blocks of all experts
    from a shared counter, 0.64 -> 0.48 ms per layer, generation +8-10 %. Prompts: [kai8.h](../vllm-frame/vulkan_gemm/kai8.h)'s
    tiles on each expert's rows packed once, ~340 GMAC/s (60.8 -> 37.9 ms for 512 tokens over 64 experts).
  - **Compute the experts of a prompt as their reads complete:** a prompt chunk misses most experts in the cache, so
    waiting for all reads before computing serialized the SSD and the CPU (per layer and chunk ~95 ms waiting +
    ~400 ms of products -> 24 + 92 ms): prompts 28 -> 41 t/s, 44-55 t/s with the int4 projections on the GPU.
  - **Sparse attention with BF16 matrix instructions (BFMMLA) for prompts:** the 8 query heads of a KV head are the
    2 x 4 operand, and the indexer selects aligned groups of 4 tokens, so the keys and values of a request are copied
    once per call into the instructions' layouts (4 tokens x 2 dims of the values per register): 3.7 times the float32
    NEON kernel (256 queries x 2051 tokens 88 -> 24 ms) at a relative error of 2e-3 (bf16 queries and probabilities);
    retrieval against the float32 kernel within the noise (mean KLD 0.034 vs 0.061 between two runs that differed
    only in rounding). Prompts of Qwen4-35B-A3B with the C++ Gated DeltaNet below: 55 -> 78 t/s (2048 tokens).
  - **Small PyTorch ops dominate the per-layer bookkeeping of decoding:** the QSA layers' cache writes, the indexer's
    norm and rotation and its key pooling took ~0.7 ms per layer in ~30 ops; one C++ op (`qsa_prepare`) ~0.05 ms.
    Writing through `x.reshape(...)[idx] = ...` loses the writes when `x` is a strided view (the indexer's ring of raw
    keys lives in the blocks of the main cache): `reshape` then copies.
  - **Pin I/O threads away from the compute threads:** threads started from vLLM's first OpenMP thread inherit its
    affinity (one core): the 16 SSD readers of the expert cache shared core 3 with it. On the free cores 0-2:
    generation ~3 % faster.
  - **Concurrent `O_DIRECT` reads slow the CPU's memory-bound products:** decoding's experts 0.47 -> 0.71 ms per layer
    with four `dd iflag=direct` streams on the other cores (the server: ~1.3 ms with its own reads and prefetches).
    Per byte, far more than CPU traffic (2026-12-08): 4 reader threads (~3 GB/s) on cores 0-2 slowed the cached
    experts' products by 38 %, one by 10 %, while a `memcpy` of 16 GB/s there cost the same 38 %. The UFS controller is
    not DMA-coherent (no `dma-coherent` in its device tree node), so the kernel maintains the caches over every read's
    buffer. Not swap, clocks or interrupts (all checked). So the bytes read cost time even when nobody waits for them.
  - **Read random rows of a large file with `pread` from many threads, not through a memory map** (2026-12-07): the
    PLE's n-gram table (41 GB) gives a 1152-token chunk 18432 random rows of 256 bytes. Page faults on the map after
    `posix_fadvise(WILLNEED)` for each page got ~14k rows/s (~1.3 s per chunk); `pread` on 16 threads
    (`read_rows`, through the page cache, `POSIX_FADV_RANDOM`) ~110k rows/s (0.18 s), as many as `O_DIRECT` (the UFS
    SSD peaks at ~110-145k random 4 KiB reads/s with 16-32 in flight): prompts 64.7 -> 73.7 t/s.
  - **Around oneDNN's BF16 products, keep the BF16 outputs:** converting them to float32 and back cost ~4 ms of a
    32 ms hyper-connection (1152 rows); and for a short output (8192 -> 256), `W @ X^T` was faster than `X @ W^T`
    (8.1 vs 10.2 ms, the same values): 28.8 -> 22.1 ms per call, prompts +~8 % (73.7 -> 80.6 t/s, one run each).
  - **Turnip can read memory that `O_DIRECT` reads fill:** a `memfd` (shared memory, which `O_DIRECT` can target,
    unlike a Vulkan mapping) turned into a dma-buf by `/dev/udmabuf` and imported with
    `VK_EXT_external_memory_dma_buf`: the GPU sees each new read (128 MiB copied in ~9 ms). The way to a GPU share of
    the experts in the cache without a second copy.
  - **A large lm_head in two stages:** an int4 copy (288 MB) for all 248320 logits, then the 64 largest again from the
    int8 rows, read from the checkpoint's file through the page cache instead of kept in memory (2026-12-08): 14.1 ->
    8.1 ms per token, ~200 MB less memory, the top 16 logits exactly the int8 ones; retrieval within the noise floor
    (mean KLD 0.047 vs 0.061). `torch.topk` over one long row runs on one thread (1.7 ms for 248320 values); over 32
    slices of the row and then over their candidates, 0.34 ms.
  - **An op opaque to torch.compile costs decoding its small operations:** the Gated DeltaNet layers as one custom op
    (to pipeline the halves of prompt chunks over the GPU and the CPU) made prompts 5 % faster and decoding 8 % slower
    (2026-12-08); the whole model eagerly for prompt chunks lost as much as the pipeline gained. `torch.cond` on the
    number of tokens could not take vLLM's TorchScript objects in its branches.
  - **...but decoding steps as whole-layer C++ ops beat the compiled graph** (2026-12-11): the graph ran ~20 small ops
    per layer, each with its own OpenMP region, conversions and copies, ~46 of 131 ms per token between the
    computations. One op per layer (one OpenMP parallel region, blocks taken from an atomic counter, spinning
    barriers between the stages, KleidiAI's GEMV called directly, int8 hyper-connections, a float32 Gated DeltaNet
    recurrence of 77 instead of 179 µs) for steps of up to 8 tokens (verification steps included), the compiled graph
    for prompts: ~96 ms per token, chat 7.3 -> 10.2 t/s ([details](../vllm-frame/changelog.md#qwen4-35b-a3b-decoding-steps-without-the-compiled-graph-2026-12-11)).
    vLLM's CPU Gated DeltaNet kernel computes the gate beta = 1 / (1 + exp(-b)) in BF16 (`std::exp` of a
    `c10::BFloat16` returns one), so a float32 kernel's states differ from it by ~1e-3: compare against a float64
    reference, not against vLLM.
  - **Then the rest of a step's Python and its thread wake-ups** (2026-12-12, chat 8.8 -> 9.2 t/s, a 6.4k-token code
    context 8.2-8.3 -> 8.7-9.6 t/s at the same quality; [details](../vllm-frame/changelog.md#qwen4-35b-a3b-hyper-connections-expert-selection-qsa-and-ple-in-the-decoding-ops-2026-12-12)):
    the attention layers' ~20 PyTorch calls of slicing and conversion between their ops (~0.4 ms per layer) as one C++
    op; the next layer's router for the experts' read-ahead guessed with an int4 copy (a quarter of the bytes, as many
    experts found); the PLE's n-gram rows read from the start of the step. Waking a sleeping thread costs the waker
    ~5 us each: `notify_all` on 16 I/O threads per expert read took most of the expert selection's ~76 us per layer;
    one `FUTEX_WAKE` for as many threads as reads, 44 us. A spinning I/O thread that wakes the others instead made the
    reads start later (one more wake-up, from a small core) and lost more than it saved.
  - **Then the order of the SSD reads** (2026-12-12, chat 9.2 -> 9.4 t/s, edits 13.4 -> 13.8 t/s in an A/B;
    [details](../vllm-frame/changelog.md#qwen4-35b-a3b-the-read-ahead-after-the-awaited-reads-openmps-spin-2026-12-12)):
    the next layer's read-ahead shared the SSD with the reads that the step waited for (~690 us per expert); started
    after them, ~500 us. Not kept: OpenMP's threads spinning ~3-6 ms between the C++ calls (`GOMP_SPINCOUNT`; libgomp
    sleeps after ~0.1-0.2 ms, and each call that starts a parallel region woke them in ~50-63 us): ~1 ms per token in
    a profile, but no gain with drafts beyond the noise and prompts 1-3 % slower. The PLE's projection in int8: 0.4 ms
    per token faster, the replay's KL 17 % higher.
  - **Verification steps** (2026-12-13,
    [details](../vllm-frame/changelog.md#qwen4-35b-a3b-verification-steps-prompts-the-ssds-reads-and-the-memory-2026-12-13)):
    8 tokens cost ~4 times one, almost all in their experts (31-33 distinct per layer instead of 8, read from memory
    and the SSD). The experts that 3 or more tokens share with the 4-row GEMM kernel instead of a GEMV per row: ~2.5 %
    of an 8-token step. Not on by default: a higher skip weight (0.1) for the drafted tokens only, edits +9-10 %, but
    a replay through verification steps (2026-12-14: the drafts forced to the reference's tokens, every row's
    log-probabilities written to a file, as vLLM returns none with drafts) showed a KL divergence 1.5 times the noise
    floor. **Measure the quality of a draft-only change where the drafts are**, not with one-token steps. No gain from reading an expert in 8 or 16 parts instead of 4: its ~500 us are the
    transfer, not the latency.
  - **Prompts: quantize each token once, not once per expert** (2026-12-13, 4096-token prompts ~91 -> ~99 t/s,
    bit-identical): the int8 rows of a token are packed once per layer and gathered into each expert's tiles; the
    stages of uneven work taken expert by expert from a shared counter instead of a static split over unequal cores.
    The hyper-connections' sigmoid of BF16 values from a 65536-entry table: the same values, 2.7 ms less per call.
    A profile of the kernel alone (~500 GMAC/s against ~250 in the server) showed that the overhead around it was
    the target.
    Then (2026-12-14, ~+1.6 %): the SiLU with a NEON exp (glibc 2.35 has no vector `expf` on aarch64, so the
    compiler calls the scalar one) and tiles of 12 rows (~2 % each per call). Not kept: int8 `smmla` for the
    hyper-connections' products (group-32 scales need a float multiply-add per group and block, so it was no faster
    than oneDNN's BF16 `bfmmla`, and 20 times less accurate).
  - **py-spy's Python profile misattributes small C++ ops:** the Gated DeltaNet's convolution update looked like
    3.5 % of a token, 0.7 % in a native profile (`py-spy --native`), mostly OpenMP's barrier.
  - **Prefix caching of hybrid models cuts prompts at the state blocks:** with vLLM's 'align' mode the chunks are
    multiples of the Gated DeltaNet's block (1152 tokens for Qwen4), not `max-num-batched-tokens`; check the chunk
    sizes before tuning it.
  - **Not worth it for Qwen4 on this CPU:** MTP (a 3-token step costs 2.3 times a 1-token step, as each token brings
    its own experts from the SSD), another expert cache policy than LRU (simulated on a chat trace: within 1 point),
    reading a layer's experts ahead from its own router applied to the attention's input (no change), the dense int4
    projections of decoding with KleidiAI's GEMV called directly (PyTorch's already reads them at ~37 GB/s), larger
    prompt chunks (2304 tokens: the experts are bound by the CPU's arithmetic, ~250 GMAC/s, not by their reads),
    transparent huge pages for the expert cache (the memory is too fragmented to get them), reading the next layer's
    experts ahead for prompts too (the waiting fell from 7.5 to 2.3 ms per layer, but the products slowed from 84 to
    88 ms: 77.6 vs 76.8 t/s), `OMP_WAIT_POLICY=ACTIVE` (within the noise), a C++ version of the Gated DeltaNet's
    decoding step alone (vLLM's `fused_sigmoid_gating_delta_rule_update_cpu` takes 0.19-0.21 ms per layer; it paid
    only as part of the whole-layer ops above). The
    experts' products of decoding are ~2.5 times slower per expert in the server than in a benchmark also without
    the read-ahead, and not from TLB misses (perf: the walks are mostly in Python and libtorch), but from the SSD's
    reads (above). Also not worth it (2026-12-08): fewer experts read ahead (4: 74 % of them used instead of 63 %,
    but more waiting), another CPU share of the GPU's prompt projections (10-30 %: the same).
- **An NVFP4 K/V cache for a hybrid model on the CPU (Qwen4-35B-A3B, 2026-12-21,
  [changelog](../vllm-frame/changelog.md#qwen4-35b-a3b-an-nvfp4-kv-cache-for-131072-tokens-2026-12-21)):** Qwen4's QAT
  format (an E4M3 scale per 16 E2M1 values, 288 instead of 1024 bytes per head and token for K and V) in the QSA layers
  of the CPU port: 137029 instead of 37941 tokens in ~1 GiB, `max-model-len` 131072 instead of 32768, retrieval within
  the noise floor of two BF16 servers (mean KL 0.030 vs 0.040), but the replay of 2100 tokens of BF16's own answers
  sees a small difference (mean KL 0.067-0.072 vs 0.058-0.061,
  [2026-12-22](../vllm-frame/changelog.md#qwen4-35b-a3b-the-attention-and-the-indexer-at-long-contexts-2026-12-22)): retrieval answers are too short to show it. Lessons:
  - **E2M1 times E4M3 is exact in BF16** (2 + 4 significant bits of 8): the kernels decode the rows into the BF16 (or
    float32) layout their BFMMLA (or FMA) loops already read, bit-identical to the BF16 kernels on the dequantized
    cache. A NEON table lookup (`vqtbl1q_s8` of the values x 2 as int8; `vtbl1_s8` has only 8 entries) decodes 16
    codes at once.
  - **vLLM sizes a hybrid model's block from the first attention backend in layer order** (`_align_hybrid_block_size`,
    `customize_spec` of `backend_classes[0]`): a cache layout that only the model's own backend knows must belong to
    the layer registered first in `static_forward_context`. Here the indexer's caches came first and counted NVFP4 rows
    as FP8 bytes. The block holds one page of the Gated DeltaNet's state (2.1 MB per layer), so a smaller K/V means
    larger blocks: 3840 tokens instead of 1152, which other caches must divide (the QSA indexer's ring of 4 + drafted
    tokens), and prefix-cache hits only at block boundaries: **`prefix-match-unit: 384`** restores the finer hits
    (vLLM keeps the Gated DeltaNet's state at the prompt's last boundary of the unit): repeated questions about one
    context 343 instead of 737 s, as BF16 (348 s).
  - **At 131072 tokens, the costs that grow with the context are elsewhere:** the indexer's prompt scores (a float32
    einsum with a `[rows, heads, groups]` intermediate: 0.6-0.9 s per layer of a 2304-token chunk; a BFMMLA kernel
    with the ReLU and the head sum in registers: 0.11 s), and the attention's reads of its packed copy of the selected
    K/V, which at depth is the whole context (a chunk's queries select ~98 % of the groups together).
  - **A sparse attention's memory layout matters more than its arithmetic** (2026-12-22,
    [changelog](../vllm-frame/changelog.md#qwen4-35b-a3b-the-attention-and-the-indexer-at-long-contexts-2026-12-22)): each query
    reads its 512 groups in random order from a packed copy of ~128 MiB per KV head. With each group's values
    contiguous (2 KiB), products over blocks of 4 groups, software prefetches 2 groups ahead and transparent huge pages,
    the attention at 126k tokens took half the time (847 -> 420 ms per layer of a 2304-token chunk), and prompts at 102k
    tokens went from 119 to 141 t/s, as fast as at 16k. The format's decoding, suspected first, was not the cost.
  - **Top-k over many scores:** a threshold estimated from every n-th score (aiming at 1.5 k) and a vectorized filter
    before `nth_element`, with all scores as the fallback, gives the same selection in a third of the time.
  - **Check a kernel's microbenchmark in the server:** the BFMMLA attention was faster than float32 FMAs per row for
    decoding and verification steps too in a test program (8 rows over 2051 tokens 2.95 instead of 7.78 ms per layer),
    but generation without drafts was 9 % slower with it in the server (7.2 vs 7.9 t/s at 16k; its pack buffers kept
    between calls: 7.6). And measure each size: without drafts all steps had one row, where it does lose; from 2 rows
    on (verification steps) it wins with the buffers kept, and has been used there since 2026-12-22. NVFP4 itself cost
    nothing per decoding step (7.9 t/s, as BF16).
- **Speculative decoding needs Triton:** on Arm vLLM v0.34.0 uses its standalone CPU model runner (no Triton), which
  has no speculative decoding. `triton-cpu`'s aarch64 wheel (v3.8.0) switches vLLM to the regular runner, but needs a
  `CC` wrapper (GCC's `-mcpu=native` does not know the Snapdragon's cores and rejects LLVM's SVE code), compiles each
  Triton kernel on the CPU at the first start (~45 s each), and could not compile the vocabulary-wide sampling kernels
  (`_bias_kernel`, `_temperature_kernel`: LLVM grew past several GB, also with smaller blocks). KleidiAI's GEMV from
  DRAM costs the same for 1-3 tokens, so MTP would pay off if it ran.

## Images and patches

- Prefer the generic image [`./Dockerfile`](Dockerfile) (stock vLLM + [`v0.34.patch`](v0.34.patch) + pth-flash-attn),
  built by `.github/workflows/deploy-docker-vllm-v0.34.yml`; keep it compatible with all configurations. Separate images
  only for other base images (gfx906, the Flash-Next runtime, hyperqwen), each with its own workflow and the base
  pinned by digest.
- gfx906 (`vllm-gfx906.patch`): exllama `gptq_gemm` allocated a K x N scratch buffer on every call (2.4 GiB for the
  Qwen lm_head); the patch chunks only matrices with scratch above 512 MiB (chunking everything above 64 MiB cost
  40 % tg).
- **Host RAM of the API server (v0.34, 2026-12-02):** it holds four copies of the tokenizer, ~1.3 GiB for Gemma 4's
  262k-token vocabulary: the renderer's thread pool deep-copies it `renderer_num_workers + 1` times, the chat
  template is read by loading the whole HF processor (with its own tokenizer) and caching it, transformers'
  `GemmaTokenizer` keeps the vocab and merges of `tokenizer.json` in Python (~155 MiB) after building the Rust
  tokenizer, and every copy of `CachedTokenizer` recomputes `get_vocab()` (~35 MiB). The engine core loads one more,
  only for structured outputs. Fixed only in
  [`../vllm-frame/vllm-cpu.patch`](../vllm-frame/vllm-cpu.patch) (API server 1.3 -> 0.7 GiB, see
  [Memory](../vllm-frame/changelog.md#memory-of-the-python-processes-2026-12-02)); the GPU servers have RAM to spare,
  but the same changes would apply to `v0.34.patch`.

- **The Rust front-end** (`VLLM_USE_RUST_FRONTEND=1`) is not enabled (2026-12-23): it lacks e.g. embeddings, reranking,
  `media-io-kwargs`, Mistral's chat format and the images of some models. Generation was as fast as with the Python one
  (Muse Glimmer 1.5, text only): [`RUST.md`](RUST.md).

## Power and the host

- **The power limit bounds dense int8 kernels** (RTX 3090 at 350 W, 2026-12-23, muse-glimmer): in prompts the GPU runs at 1410-1515 instead of
  1695-1900 MHz (`clocks_event_reasons.active` 0x4), so that a kernel that was 3 % faster in a short benchmark made no
  difference in the server. After several minutes of a 1M-token prompt, the temperature limit (88 °C) came on top.
- **Laptops whose CPU and GPU share the cooling: limit the CPU's temperature, not only its power** (T480, i7-8550U and
  MX150, Qwen4-35B-A3B with the experts on the CPU, 2026-12-10). The MX150's driver throttles it above 70 °C, down to 139
  of 1911 MHz. With the CPU at 44 W and a trip point of 95 °C, or at 15 W and 85 °C, chat fell from 10.9 to 5.5 t/s and
  prompts from 83 to 16-21 t/s; with 15 W, 72 °C and an undervolt of 80 mV, chat rose to 12.4 t/s (prompts 81 t/s). Log
  the GPU's clock and `clocks_event_reasons.active` during a benchmark: its temperature alone looked normal. An undervolt
  of 100 mV crashed the laptop twice, late in a benchmark, so check one with a long run that alternates between load and idle. See
  [`../vllm-t480/changelog.md`](../vllm-t480/changelog.md#the-cpus-temperature-limit-and-undervolt-2026-12-10).
- **Laptops: check that the fan runs at its fastest regular level** (T480, 2026-12-10). The firmware left it at 3600 rpm
  with both chips at their temperature limits. Level 7 (4000 rpm, set with thinkfan) gave chat +7 % and prompts +10 %, full speed
  (4900 rpm, outside the fan's specification) +14 % and +23 %. Warm the laptop up for ~10 minutes before each
  comparison: a cool one was 12-16 % faster with the same settings. See
  [`../vllm-t480/changelog.md`](../vllm-t480/changelog.md#the-fan-2026-12-10).
- **vLLM v0.35.0 keeps a CPU core busy while it waits for the GPU** (T480, 2026-12-11): it replaced `torch.cuda.Event(blocking=True)`
  by `torch.Event(blocking=True)`, whose `blocking` PyTorch 2.14.0 ignores on CUDA. On a laptop with shared cooling, the GPU
  then probably clocks lower (Gemma 4 E2B: chat -5 %, prompts -7-12 %; [report](CUDA_BUSY_WAIT_2026-12-11.md), known upstream and fixed in
  PyTorch 2.16). `v0.35.patch` restores the CUDA event; on a desktop, the busy
  core only costs power (RTX 3090: 101 instead of 14 % of a core, the same speed). To find such causes, compare the CPU time per thread under load (`/proc/PID/task/*/stat`)
  and the mean clocks and temperatures, not only the speeds.
- **ROCm 7.14 keeps a CPU core busy per PyTorch process, also while idle** (Radeon VII, 2026-12-20): ROCm's profiler, which
  PyTorch registers at each start, leaves signals without an interrupt in the HSA runtime's event loop, which then polls
  ([ROCm/rocm-systems#12674](https://github.com/ROCm/rocm-systems/issues/12674)). `ROCPROFILER_REGISTER_ENABLED=0`: 1.01 ->
  0.01 cores per idle server, the same speed ([`../vllm-radeon-vii/README.md`](../vllm-radeon-vii/README.md#fixes-in-the-image)).
  `py-spy` does not show such native threads: list the threads with `top -H -p PID`, and find the library with gdb.
- **Custom CPU kernels: wait with `wfe`, not `sched_yield` loops** (Steam Frame, Qwen4-35B-A3B's decoding ops,
  2026-12-14). A barrier that spun with `isb` for ~0.2 ms and then called `sched_yield` in a loop: five waiting cores
  took the whole device from 3.2 W to 11.2 W (`isb` 5.6 W, `wfe` 3.5 W). With a short `isb` spin and then `wfe` on the
  barrier's counter (the exclusive monitor wakes the core when it is written; 0.55 vs 0.34 us per wake-up), decoding
  took 1-1.2 W and 8 % of the energy per token less, the CPU 6-7 °C cooler, at the same speed. Measure the power rails
  when a device has them (the Frame's MAX34417, [`../vllm-frame/power_sample.sh`](../vllm-frame/power_sample.sh)): see
  [`../vllm-frame/changelog.md`](../vllm-frame/changelog.md#qwen4-35b-a3b-energy-heat-and-the-ram-bandwidth-2026-12-14).
- **Measure the CPU's own bandwidth limit before calling a kernel bandwidth-bound** (Steam Frame, 2026-12-14): the
  Snapdragon 8 Gen 3's CPU cluster reads at most 42-43 GB/s (two cores reach it), the GPU 55 GB/s, both together
  ~56-62 GB/s, of a 76.8 GB/s peak; KleidiAI's GEMVs reach ~85 % of the cluster's limit.
- **`renderer-num-workers: 1` with few requests at a time** (2026-12-11): v0.35.0 takes 4 by default, each with a deep
  copy of the tokenizer: the API server of [`../vllm-frame`](../vllm-frame/changelog.md#vllm-v0350-2026-12-11) took 0.2 GiB
  more for a vocabulary of 248-262k tokens, at the same speed.
- Towers on the CPU (Gemma 4, `GEMMA4_VISION_DEVICE=cpu`): `MALLOC_MMAP_THRESHOLD_=33554432` and
  `MALLOC_TRIM_THRESHOLD_=268435456` if their threads spend time in the kernel (page faults of buffers that glibc returned):
  an image in 7.9 instead of 8.5 s on the T480 with v0.35.0. See
  [`../vllm-t480/changelog.md`](../vllm-t480/changelog.md#vllm-v0350-2026-12-11-to-2026-12-14).
- Temperatures: `bench_http` records the min, mean and max of the GPUs' (with their memory) and the CPU's sensors
  (`agx_ai/benchmark/temps.py`). The RTX 3090's GDDR6X reached 98 °C in Flash-Next decode benchmarks and 108 °C
  with a 260k-token prefill (it throttles at ~110 °C; the core ~80 °C, the Radeon VII at most 46 °C); its power profiles and those of the Radeon VII are in
  [`../vllm-rtx3090-flash-next/README.md`](../vllm-rtx3090-flash-next/changelog.md#power-profiles).
- Host settings for CPU-expert runtimes (need root, not measured yet): L3 cache allocation (resctrl CAT) that keeps
  most of each CCX's L3 for the expert threads, reserved 1 GiB huge pages for the expert arena
  (`QWEN38_EXPERT_STORE_HUGETLB=1G` in flash-next), and the `performance` energy-performance preference; commands in
  [`../vllm-rtx3090-flash-next/HOST_TUNING.md`](../vllm-rtx3090-flash-next/HOST_TUNING.md).
- RTX 3070: a 1600 MHz clock lock or 170 W limit is needed, as with llama.cpp. LXC does not permit
  `ulimits: memlock: -1`. Faster RAM and the `performance` governor are untried for CPU-expert runtimes.
- GeForce RTX 30 series: [gpu-unlock](../nvidia-unlock/README.md) removes the half-rate cap of FP16/BF16 tensor-core
  math with FP32 accumulation. On the RTX 3090 with HyperQwen (W4A16 Marlin), prompt processing was 40-52 % faster
  and generation unchanged except +11-13 % past 100k tokens of context
  (see [`../vllm-rtx3090-hyperqwen/README.md`](../vllm-rtx3090-hyperqwen/changelog.md#gpu-unlock)).

## Block-diffusion models (DiffusionGemma)

DiffusionGemma 26B-A4B (rtx3090, [`config-diffusiongemma-26b-a4b.yaml`](../vllm-rtx3090/config-diffusiongemma-26b-a4b.yaml)),
natively supported by vLLM 0.33.0:

- The checkpoint: cyankiwi's AWQ int4 (compressed-tensors) takes 15.36 GiB without the vision tower (fp16 dense MLPs
  and tied embedding). It does not fit radeon-vii's 16 GB. NVFP4 and FP8 need matrix units that Ampere lacks.
- `generation-config: vllm` (the checkpoint limits `max_tokens` to 256), `hf-overrides` with the entropy-bound sampler
  and `diffusion-config: {"canvas_length": 256}` as in Google's recipe.
- The int8 KV cache with `TRITON_ATTN` works. The KV cache of 3.7 GB holds 141030 tokens (98304 of context), as the
  sliding-window layers do not grow with the context. `gpu-memory-utilization: 0.88` ran out of memory after the CUDA
  graph capture; set `kv-cache-memory-bytes`.
- Requests must not have `temperature`, `seed`, `min_p` or `min_tokens` (HTTP 400, also inside a stream).
- Speed on rtx3090: 281 t/s end to end in chat, 148 t/s from the second block on at 32k tokens of context, prompt
  processing 2100-2500 t/s: as fast in chat as autoregressive Gemma 4 26B-A4B with MTP, but with 2.4 times slower
  prompt processing and 60 % of its context. 2.7 times as fast as llama.cpp's draft implementation.
- The stream sends each 256-token block as one chunk, so compare the end-to-end speed (`output_tps` in
  `bench_http`) rather than the generation speed between chunks.
- Not tried: `max-num-seqs` > 1, FULL CUDA graphs.

## Turing without tensor cores, 4 GB under Windows (T550)

Gemma 4 E2B, E4B and 26B-A4B QAT on the NVIDIA T550 Laptop GPU (TU117, sm_75) under Docker Desktop with WSL 2,
[`../vllm-t550`](../vllm-t550/changelog.md), 2026-11-26/30:

- **Do not use `expandable_segments` under Windows (WDDM) near the memory limit.** CUDA reports only ~3.2 GiB of the
  4 GiB as free (natively and in WSL 2, with nothing else on the GPU): the driver's budget, not a limit. `cudaMalloc`
  goes past it at full VRAM speed up to ~3.7 GiB (then WDDM pages to system RAM, without an error), but PyTorch's
  `expandable_segments` (the CUDA virtual memory API) fails at ~3.4 GiB with "CUDA driver error: device not ready".
  Without it, E4B fits; llama.cpp, which uses `cudaMalloc` and never asks for the free memory, used ~3.9 GiB.
  Set the KV cache with `kv-cache-memory-bytes` and `gpu-memory-utilization` below the reported free memory.
- **Write CUDA-core kernels when the tensor cores are missing or slow.** The TU117's tensor-core instructions
  (`mma.sync`: cuBLAS FP16, Marlin, Triton's `tl.dot`) run at ~0.4 TFLOPS, its CUDA cores at ~5 TFLOPS in FP16 and
  ~11 TOPS in int8 (`dp4a`). Two opt-in kernels of `v0.34.patch` made E4B faster than llama.cpp (chat 47.1 vs. 39.5
  t/s, prompt processing 374 vs. 262 t/s, 288 vs. 210 t/s at 16k tokens) with identical retrieval answers:
  `VLLM_DP4A_W4A8=1` (int4 weights x int8 activations with `dp4a`, llama.cpp's q4_0/q8_1 scheme: prefill 2-2.7 times
  exllama, decoding at the memory bandwidth) and `VLLM_CUDA_CORE_ATTN=1` (attention over the int8 KV cache: `dp4a` for
  Q K^T, FP32 for P V, flash decoding with 16 key segments; 4-20 times Triton). Profile first: with the dp4a kernel,
  attention was ~75 % of the GPU time at 16k tokens. New kernel switches must be registered in `vllm/envs.py`
  (`v0.34.patch` does it), or vLLM reuses a `torch.compile` graph of the other kernel from its cache (`KeyError:
  'qzeros'` after switching from exllama).
- **A separate decoding instantiation of the attention kernel** (2026-11-29): with one query token per sequence, the
  prefill-sized tiles left most threads idle and one block per SM latency-bound. Tiles of 8 query rows x 16 keys,
  P V split over the keys (each V value dequantized once), `__ldcg` for the KV cache and `__launch_bounds__(256, 2)`
  (128 registers, two blocks per SM) made a global layer's decode attention 1.3-1.8 times as fast (2.46 instead of
  3.25 ms at 64k tokens) and a sliding-window layer's 2.5 times, with identical outputs; generation at 64k tokens
  rose from 11.0 to 12.2 t/s for 26B-A4B. Select it by the query rows per block, not just "decode": for multi-token
  tiles (MTP verification with 4 query heads per KV head) it was slower. Q in registers per warp spilled, and
  hoisting the block-table lookups out of the key loop was ~10 % slower.
- **Prefill attention: half2 FMAs and register blocking** (2026-11-29). Timing the kernel with parts disabled showed
  P V as the largest part (FP32 FMAs plus an int8-to-float conversion per V value and query row group). P V with
  half2 FMAs (twice the FP32 rate on Turing) on V converted to exact FP16 integers with a byte permute, the V scale
  folded into P, summed in FP16 within a tile of 32 keys and in FP32 across tiles; K words held in registers for all
  of a thread's query rows; and 8-byte loads of K and V made a 2048-token chunk of 26B-A4B's full-attention layers
  1.4 times as fast at the same error against an FP32 reference. Prompt processing of 26B-A4B at 64k tokens: 176-182
  instead of 145 t/s; E4B: 217 instead of 162 t/s at 64k (with vLLM v0.34.0). Use in-process A/B runs for such
  kernel changes: the laptop GPU's clocks follow its temperature, so separate runs differed by ~10 %.
- Before those: **Marlin is slow without tensor cores** (15.5 t/s generation for E2B vs. 43.7 t/s with the exllama
  kernel, `VLLM_DISABLED_KERNELS=MarlinLinearKernel`, which needs the column chunking of `v0.34.patch` for wide
  layers), and **exllama calls cuBLAS FP16 above 50 rows**, so its prefill was split into 50-row chunks
  (`VLLM_EXLLAMA_ROW_CHUNK=50`: 119 instead of 65 t/s).
- **Triton attention needs smaller tiles** for Gemma 4's head size 512 on sm_75 (64 KiB of shared memory), see
  `v0.34.patch` (unused for Gemma 4 with `VLLM_CUDA_CORE_ATTN=1`).
- **Embeddings in RAM:** Gemma 4 E2B/E4B's per-layer embedding (PLE) is larger than the int4 decoder (2.2-2.7 GiB in
  int8); with the patched embedding offload it and the token embedding live in pinned RAM (UVA), which needs
  `VLLM_WSL2_ENABLE_PIN_MEMORY=1` under WSL 2. vLLM created the PLE on the GPU first, so it was quantized to int8
  (`quantize/gemma4_ct_embedding.py --ple-bits 8`) to fit even temporarily; since 2026-11-30, `v0.34.patch` creates the
  embeddings listed in `cpu-offload-params` directly in pinned host memory with the UVA backend (needed on the 2 GB
  MX150), and int8 still halves their RAM.
- **The lm_head stays on the GPU** (read for every token; in RAM it would take ~50 ms per token over PCIe x4), in
  int4 on the dp4a kernel. For E4B, whose decoder takes 2.05 GiB, int8 would not fit with its context; for E2B, the
  int4 lm_head (0.19 instead of 0.38 GiB of int8 on exllama) generates ~5 % faster at short contexts (chat 77.8 vs.
  74.2 t/s) with the same retrieval answers (174/176 identical, mean KLD 0.00023).
- **Sliding-window models: small prefill chunks give more context.** Each sliding-window KV cache group reserves its
  window plus 2 x `max-num-batched-tokens` (async scheduling) per request, in pages of the full-attention layers' size.
  For E4B (5 such groups), chunks of 512 instead of 2048 tokens raised the context from 53k to 70k tokens at the same
  speed (prompt processing 403 vs. 380 t/s with the CUDA-core kernels).
- **MTP:** 2 draft tokens were best (E2B: chat 55.6 t/s, vs. 40.9 without the drafter).
- **MoE experts in RAM behind a narrow PCIe link: decode on the CPU, prefill on the GPU** (Gemma 4 26B-A4B, 11.2 GiB
  of experts in pinned RAM). For decode, computing the few selected experts on the CPU straight from RAM (llama.cpp's
  scheme; the laptop's CPU reads RAM at 35-40 GB/s, PCIe 4.0 x4 carries 6.2) beat copying them: chat 13.7 instead of
  5.2 t/s (`VLLM_DP4A_CPU_MOE=1` of `v0.34.patch`, 8 threads, AVX-VNNI). What it took:
  - **No host syncs**, so that a decode step is one CUDA graph: without graphs, launching a layer's kernels took
    3.5 ms on the host, longer than the layer. The hand-off goes through flags in mapped pinned memory, written and
    polled by two small kernels; `cudaLaunchHostFunc` costs ~0.5 ms per call under WSL 2, and piecewise graphs with
    the MoE op outside them gave wrong outputs (the pieces expect fixed addresses for the op's output).
  - **Few instructions per byte**: the laptop CPU's turbo budget runs out after ~1 min, so the sustained speed is set
    by energy per token. Waiting threads use `umwait` instead of spinning; the kernel loads two q4_0 blocks per
    32 bytes against activations pre-arranged to match. 8-10 threads beat 4 even under the power limit, 16 did not.
  - **MTP was slower** (11.1 t/s with 2 draft tokens): verifying 3 tokens reads the union of their experts.
  - **Graphs for every batch size served:** with `cudagraph_capture_sizes: [1, 2, 4]` and `max-num-seqs: 4`, 4
    parallel requests gave 15.6 t/s in total (one: 11.1 with the prefill); without a graph, a batch would pay the
    host's launches again.
  - **The waiting GPU draws power:** a resident wait kernel keeps the GPU at full clocks (24 W of a laptop's shared
    cooling); a longer sleep between its polls did not lower it.
  For prefill, copy the experts with the copy engines rather than reading them in place: kernels reading pinned RAM
  directly slowed from ~6 to ~3.5-4 GB/s once more than ~8 GiB were pinned, `cudaMemcpyAsync` kept 6.2 GB/s. All
  experts in double-buffered groups per prefill chunk (the MoE of a 2048-token chunk 814 instead of 91 t/s; prompt
  processing 359 t/s, 4 times llama.cpp's), with chunks as large as the VRAM allows. But **split short prefills
  between the GPU and the CPU** (2026-11-30): a copy of all experts costs ~1.9 s however few tokens need them, while
  a batched CPU kernel (each used expert read once per layer, unpacked once for 4 tokens) needs ~16 ms per token for
  the 30 layers under the laptop's sustained power limit. Computing a range of experts on the CPU while the GPU copies
  and computes the others, balanced so that both finish together, beat both for 32-512 tokens (e.g. 124 tokens:
  first token after 0.8 instead of 2.2 s). Balance per layer: routing is uneven, so a fixed range of experts got 15-60
  ms of CPU work per layer within one prompt; learn each layer's expert loads and both sides' speeds (the CPU's
  varies 2x with its temperature). Beyond ~500 tokens the MoE layers were still faster split, but the steps slower
  (3-5 %): the busy CPU slowed the rest of the step, so leave long batches to the GPU. The same on the T480 (PCIe 3.0
  x4, half the copy speed, 2026-12-07): a CPU share of 2048-token chunks made prompts 3-6 % slower.
- **KV pages of hybrid models:** when the page sizes are not multiples of each other (26B-A4B with an int8 cache:
  2.016), upstream pads the smaller pages to the larger size (twice the memory); `v0.34.patch` scales their block size
  by the integer ratio and pads only the remainder. Disabling async scheduling (`no-async-scheduling: true`; not
  `async-scheduling: false`, which was ignored) halves the sliding-window reservation (+20k tokens).
- **RAM of the WSL 2 VM:** 11.6 GiB of pinned (unswappable) memory of 15.5 GiB left ~0.7 GiB; a second container
  alongside made the VM run out of memory. The int4 embedding (`--embed-bits 4`) saved 0.37 GB over int8. The vision
  tower (1.0 GiB) needed more: `memory=18GB` in `%UserProfile%\.wslconfig`
  ([`vllm-t550/.wslconfig`](../vllm-t550/.wslconfig), 2026-12-04), which leaves Windows 13.7 GiB while 26B-A4B runs.
- **Near the VRAM budget of WDDM, measure prompt processing after every KV cache increase.** For 26B-A4B, 1.5 or
  1.6 GB of KV cache instead of 1.4 GB (110592 or 122880 tokens of context) started and ran with the same
  `nvidia-smi` peak, but prompt processing fell from ~355 to 211 / 176 t/s (the prefill buffers paged to system
  RAM); chat was unchanged. Prefill chunks of 4096 instead of 2048 tokens were slower for the same reason (250 t/s
  even with 0.3 GB less KV cache), although they halve the expert copies per token. `nvidia-smi` does not show the
  demand: CUDA reported 0 MiB free already at 1.4 GB.
- **Find the prefill memory with PyTorch's allocator, not `nvidia-smi`** (2026-11-29). `torch.cuda.memory_stats()`
  and a snapshot (`torch.cuda.memory._record_memory_history()`, `_dump_snapshot()`) during a long prefill of
  26B-A4B showed weights + KV cache 3055 MiB, at most 255 MiB of prefill activations, and ~200 MiB of cached free
  blocks, which WDDM counts too. The largest avoidable allocations: the FP32 temporaries of the native RMSNorm
  (3 x 22 + 2 x 11 MB per call) in code that runs outside `torch.compile` (inside the MoE layer's opaque custom
  op, where Inductor cannot fuse them; vLLM's CUDA kernel instead), and MoE workspaces of `M x top_k x max(N, K)`
  each (2 x 92 MB) of which 23 and 46 MB were used (FP32 atomic accumulation of the top-k results instead of a
  buffer for `moe_sum`; 69 MB in all). With 115 + 54 MB less, 1.45 GB of KV cache (106496 tokens of context, +8k)
  kept full prefill speed; 1.5 GB still fell to 141 t/s. `expandable_segments`, which would avoid the cached free
  blocks, fails under WSL 2 (above).
- **A VRAM cache of hot experts did not pay off for 26B-A4B decode:** the 8 most used experts per layer took 22 % of
  the selections (64 overall: 8 %), so ~0.2 GiB of cached experts would gain ~4 %, against ~20k tokens of context.
- **Overlap the dense layers with the CPU experts** (2026-11-29): Gemma 4's MoE layers also have a dense MLP, which
  vLLM's MoE runner computes on a second stream when it is passed as the layer's shared experts (up to
  `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`, 256 tokens; in CUDA graphs too). Chat 14.9 instead of 14.2 t/s for
  26B-A4B (`VLLM_GEMMA4_SHARED_MLP` of `v0.34.patch`). Code moved into the MoE layer's custom op runs eagerly: its
  norms needed vLLM's CUDA kernel (above).
- **The GPU's share of a decode step is bandwidth-bound** (torch profiler, 26B-A4B, 2026-11-30): of a 47.6 ms step
  at a short context, the GPU computed for ~19 ms, 16 ms of which the dense GEMVs at ~105 of 112 GB/s (1.7 GB of
  weights incl. the 0.4 GB int4 lm_head), and waited ~20 ms for the CPU experts; the ~600 small kernels (norms,
  quantization, routing, attention) took ~3 ms, so fusing them could gain at most a few %. Computing some of the
  selected experts on the GPU instead would read them over PCIe at <= 6 GB/s, while the CPU reads them at ~33 GB/s.
  The remaining 4.8 ms per step were host work between the steps (sampling, scheduling): **async scheduling** hides
  it, chat 16.3 instead of 14.9 t/s and 16.0 instead of 14.5 t/s at 16k, but costs 20k tokens of context (two prefill
  chunks reserved per sliding-window layer). The T550 configuration uses it (86016 tokens of context).
- **Huge pages for the experts in RAM** (2026-12-01, `v0.34.patch`): `empty_pinned` mapped the UVA-offloaded weights
  as a shared mapping (shmem: no transparent huge pages with `shmem_enabled=never`); now private with
  `madvise(MADV_HUGEPAGE)` before `cudaHostRegister`. 9 of the 11.2 GiB of experts on 2 MiB pages, no measurable
  change (the CPU kernel is arithmetic-bound), kept as it costs nothing.
- **dp4a GEMV for one row** (2026-12-01): 2 output rows per warp and the weights of 2 blocks loaded per lane before
  use: 3-10 % faster (lm_head 4.87 -> 4.66 ms, qkv 155 -> 150 us on the T550), bit-identical. Fusing the activations'
  quantization into the GEMV (per block, into shared memory) was 20-40 % slower than the separate kernel. On Pascal
  (MX150, 2026-12-07), 4 rows per warp and 1 block per lane at a time are 5 % faster for large matrices (12288 x 2048:
  351 -> 333 us, 42.5 of 48 GB/s; the default there since then, `AGX_GEMV_RUW` overrides it).
- **The Intel iGPU for the CPU experts does not pay off** (2026-12-01, measured, T550): an OpenCL MoE layer on the
  Iris Xe (zero-copy from the pinned experts, DP4A) took 0.63-0.72 ms of kernels and ~0.9 ms per call, but Windows
  caps the pinned memory of all devices together at half the RAM (the experts pinned for CUDA count again: 5 of 30
  layers fit), the iGPU took ~60-70 ms to wake up after the idle rest of each step (chat 17.5 -> 11.5-13.1 t/s), and
  the CPU computes a layer in ~1.0 ms in the server anyway. Details:
  [`vllm-t550/changelog.md`](../vllm-t550/changelog.md#the-intel-igpu-not-used). On the T480 (UHD 620, Gen 9.5, Linux;
  2026-12-01, measured), neither problem appeared, but the iGPU shares the package's 25 W with the CPU: a layer
  split between them (5 experts on the CPU, 3 on the iGPU) took 1.5-2.2 ms, more than the CPU alone (1.3-1.9 ms),
  as the cores fell to 1.5-1.6 GHz while the iGPU computed. Gen 9 has no DP4A (16-bit multiply-adds instead), and
  needs `intel-opencl-icd-legacy` (24.35). Details:
  [`vllm-t480/changelog.md`](../vllm-t480/changelog.md#the-intel-igpu-not-used-2026-12-01).
- **Prompt lookup with CPU experts does not pay off** (2026-12-01, measured, Gemma 4 26B-A4B): the CPU kernel took
  1.0 / 2.9 ms per layer for 1 / 4 tokens, so even a 2.3k-token verbatim copy (79 % of 3 drafts accepted) gained
  only 20 % (16.8 -> 20.1 t/s), while chat fell from 17.3 to 6.5-7.2 t/s: vLLM 0.34's V2 model runner implements
  `ngram` and `ngram_gpu` with one Triton kernel that always proposes all drafts (unmatched slots repeat the last
  token), so every step verifies 1 + k tokens. FULL graphs for 1-token steps without async scheduling did not help.
  Details: [`vllm-t550/changelog.md`](../vllm-t550/changelog.md#speculative-decoding-not-used).
- **Checkpoints in a Docker volume under Docker Desktop:** bind mounts of Windows folders are served over 9P at
  ~100 MB/s; a 14.7 GiB checkpoint took 154 s to load, 22-30 s from a named volume (ext4 in the VM).
  [`agx_ai/utils/hf_volume.py`](../agx_ai/utils/hf_volume.py) copies a model or a local checkpoint into one.
- **Check cuBLAS, too, on a GPU without tensor cores** (2026-12-04, `VLLM_CUDA_CORE_TOWER=1`): the TU117's cuBLAS ran
  FP16 GEMMs at 0.37 TFLOPS and FP32 at 0.48, while an FMA loop sustained 3.2 TFLOPS in FP32 and 6.7 in half2. The
  dense linear layers of Gemma 4's vision and audio towers (FP16, not quantized) went through cuBLAS: 26B-A4B's
  vision tower took 9.6 s for a 1280x960 image (2520 patches, 27 layers), and an image took 12.5 s to the first
  token. A register-blocked CUDA-core GEMM (FP16 inputs, FP32 sums, 1.6-1.8 TFLOPS) and the towers' attention in FP32
  (PyTorch's SDPA: 1.0 vs. 0.42 TFLOPS in FP16) cut the tower to 2.9 s, the first token to 5.2-6.5 s, with the same
  error against an FP32 reference. Time the parts first: copying the UVA-offloaded weights to the GPU per module,
  tried first, changed nothing while cuBLAS was the bottleneck (it matters once the GEMM is fast, as a GEMM reads its
  weights once per tile of rows).
- **Do not quantize a vision tower's activations to int8 per 32 values** (2026-12-04, measured offline): with q4_0
  weights and int8 activations (the dp4a kernels), 26B-A4B's vision tower gave a cosine similarity of 0.91 and 35 %
  relative error against FP32 (int8 weights: 0.96-0.99 and 13-20 %; FP16: 0.999 and 1-3 %), as its activations have
  outliers that a block's int8 scale cannot hold.
- **Bidirectional image attention costs the CUDA-core attention later prompts** (2026-12-03, `v0.34.patch`): with
  `use_bidirectional_attention: "vision"` (26B-A4B), vLLM's Triton backend passed a request's image ranges to every
  step, which made the CUDA-core attention hand the sliding-window layers to Triton's kernel for every later prompt
  of a conversation with an image. Dropping the ranges of requests whose query tokens do not overlap an image is
  exact (the causal mask is the same there): a 7006-token follow-up after an image ran at 248-269 t/s, as text does.
- **P V of the prefill attention with `dp4a`** (2026-12-03, `attn_i8.cu`): P as uint8 per row and tile (the V scale
  folded in, a per-row scale), V transposed to words of 4 keys with byte permutes, int32 sums per tile; and int to
  float without I2F (quarter rate on Turing) as `__int_as_float(d + 0x4B400000) - 12582912.0f`, exact below 2^22.
  The kernel: 1.26-1.37 times as fast for Gemma 4's prefill shapes, with the same error against FP32. End to end:
  E4B's prompts 5-8 % faster (741 vs. 682-704 t/s at 4096 tokens, 430 vs. 400-403 at 64k), E2B's 1-3 %.
- **Gemma 4's MTP drafter only where it drafts on the T550** (2026-12-03, `v0.34.patch`): E4B prompts 8-14 % faster
  (4096 tokens: 711-752 vs. 656-660 t/s), E2B's ~7 % at 16k tokens (noisy at 4096 tokens), generation and draft
  acceptance unchanged. 3 drafted tokens for E4B did not start (an assertion on a size of the compiled graph, 69699
  vs. 69698): the `torch.compile` cache of the 2-draft graphs; with its own cache, 3 drafts are faster (2026-12-06, below).
- **Tower attention on the CUDA cores, and FP16 sums only where the error allows** (2026-12-05, `cc_gemm.cu`): with
  the GEMMs fast, the towers' FP32 SDPA took as long as all GEMMs. A flash-attention kernel for the towers'
  non-causal attention (64 x 32 tiles, Q in FP32 shared memory with the scale folded in, K/V/P in FP16, FP32 sums
  and online softmax, the next K/V tile prefetched into registers) was 1.4-1.6 times the FP32 SDPA for head size 72
  and 1.1 for 64: 26B-A4B's vision tower 2.7 instead of 3.0 s with the same error, the first token for a 1280x960
  image 5.8 instead of 6.3-6.5 s. A GEMM with half2 FMAs (FP16 partial sums flushed into FP32 every 32 values of K)
  reached 2.4-2.9 instead of 1.6-2.0 TFLOPS and made the tower another 18 % faster, but with 10-50 % more error
  against FP32, also when flushing every 16 values; opt-in (`VLLM_CC_GEMM_HALF2=1`).
- **Size the attention tiles for MTP verification steps** (2026-12-05, `attn_i8.cu`): 3 tokens x 4 query heads per KV
  head are 12 rows, too many for the 8-row decoding variant, so they ran on the prefill tiles (32 or 64 rows) with
  most rows empty. A 16-row variant made the sliding-window layers' verification (head size 256) 1.6-1.9 times as
  fast (for 512 it was not faster), and skipping Q K^T for the empty rows of the prefill tiles the global layers'
  1.09-1.13 times, with a branch per tile between a full and a partial version (a check in the inner loop made the
  prefill 4-6 % slower). E4B's generation at 32k / 64k tokens: 37.3 / 28.9 vs. 34.3-34.5 / 27.2-27.5 t/s, within the
  variation of the draft acceptance. Not faster: the prefill's softmax within a warp (7-18 % slower).
- **Repeat an A/B before fixing a small difference** (2026-12-05): E2B's prompts were ~7 % slower with the towers
  loaded than text only on 2026-12-02; the same multimodal configuration then ran as fast as text only in one run and
  6-7 % slower in another, and profiles showed 1.5 % more GPU time. The laptop's run-to-run variation, not the towers.
- **Compute the KV cache addresses once per tile, not per load** (2026-12-05, `attn_i8.cu`): timing the attention
  kernel with its parts switched off showed the loads of K and V as the largest part (1.04 of 2.75 ms), mostly the
  address math of each load (a block-table lookup, an integer division and 64-bit multiplies). A tile of 32 keys spans
  at most two KV blocks of 16 or more tokens, so the kernel computes both base addresses once and picks per key: the
  global layers' prefill 1.17-1.22 times and the 3-token decode steps at 64k 1.17-1.19 times as fast. End to end (A/B):
  E4B's prompts 7 % and its generation at long contexts 4-5 % faster, E2B's prompts 6-14 %, 26B-A4B's 3-7 %. Not
  faster: a row-offset table in shared memory (1.08-1.10), Q K^T split over the columns with shared-memory atomics
  (0.84-0.89), two blocks per SM for decode steps (0.5-1.0).
- **Smaller prefill chunks for more context, where VRAM is the limit** (2026-12-05): the sliding-window layers reserve
  their window plus 2 x `max-num-batched-tokens`. E4B on the T550: chunks of 256 instead of 512 tokens give 69632
  instead of 67584 tokens with the same KV bytes (71680 with 0.64 GB, 2026-12-06) and a 14 MiB lower peak, for 2-3 % slower prompts. Larger chunks for
  E2B (4096 instead of 2048), already at the model's maximum context, peaked 194 MiB higher and made the long contexts
  2-3 times slower.
- **Checkpoints in a Docker volume, not a Windows bind mount** (2026-12-05): under Docker Desktop with WSL 2, 9P reads
  ~100 MB/s; from the volume (ext4 in the VM) E4B's weights load in 25-29 instead of 97 s, E2B's in 17-20 instead of
  58 s. `torch.compile` reruns after any change of vLLM's source or the configuration, so a start after an update
  takes ~1 min longer once. The MTP drafters too (2026-12-06): ready after 116-134 instead of 150 s.
- **More key segments when single-token steps leave SMs idle** (2026-12-06, `attn_i8.cu`): a one-token step of a model
  with one KV head (Gemma 4 E2B) launched only 16 blocks of the decoding variant, which fits twice per SM; doubling the
  segments until the blocks fill the GPU twice made E2B's global layers 1.33-1.89 times as fast (2k-64k tokens). Only
  for full attention (a window of 512 keys did not gain) and only shape-dependent, so CUDA graphs still work.
- **Not faster: vLLM's adaptive verification for Gemma 4's MTP** (2026-12-06, `enable_adaptive_verification` with 3
  drafts on the T550): E4B's chat +4 %, but prompts 6-10 % and generation at 16k-64k 2-5 % slower in two A/B rounds;
  E2B within the variation. It is not in the `torch.compile` cache key: toggling it loaded the other setting's graphs,
  which crashed, so clear the cache when trying it. Also not faster: split-K for GEMMs of 144 rows (0.9-1.0) and
  skipping the attention's output rescale when the maximum is unchanged (0.97-1.01).
- **Check FP16 sums with answers, not only the error** (2026-12-06, the half2 GEMM of the towers): 10-50 % more error
  against FP32 in the tower, but 26B-A4B's greedy answers about images were as correct as with FP32, deviating by up to
  0.06-0.22 in a token's log-probability against 0.03-0.13 between two FP32 runs, for an image in 5.4 instead of 6.4 s. The
  same check for E2B and E4B (whose FP32 answers were identical between runs): 0.02-0.17, equally correct answers,
  images in 0.93 instead of 1.21 s and 1.47 instead of 1.70 s, so `VLLM_CC_GEMM_HALF2=1` is the default on the T550.
- **Two keys per thread in Q K^T of the CUDA-core attention** (2026-12-06, `attn_i8.cu`, sm_70+): each Q word read
  from shared memory serves both keys: the global layers' prefill 1.02-1.06 times, the sliding-window layers' 1.10
  times, decode steps 1.01-1.05 times as fast, identical outputs. Pascal keeps one key (128 registers per thread for
  two blocks per SM).
- **Tune the draft count per model, with a cache per count** (2026-12-06): Gemma 4 E4B on the T550 with 3 MTP drafts:
  chat 50.9-52.5 vs. 48.0-48.3 t/s (2 drafts) and 41.3 t/s (1), the rest within the variation, the same VRAM. The
  3-draft start that failed on 2026-12-03 (above) was the `torch.compile` cache, which ignores the count: clear it
  when changing it. On the CPU-expert MoE (26B-A4B) MTP stays slower (11.1 vs. 13.7 t/s), as the experts of the
  verified tokens rarely overlap.
- **Smaller chunks cost prompt speed where each chunk copies all experts** (2026-12-06, 26B-A4B on the T550): chunks
  of 1024 instead of 2048 tokens gave 109k instead of 87k tokens of KV cache, but prompts 25 % slower (281 vs. 378
  t/s); kept at 2048, the alternative commented out. Not worth caching repacked experts on disk either: the repack
  takes ~15 s of a 218-s start.
- **Qwen4-35B-A3B on 4 GB under Windows** (2026-12-06, `../vllm-t550/changelog.md#qwen4-35b-a3b-2026-12-06`):
  - **Windows caps the pinned RAM of the WSL 2 VM at ~15 GiB** (15 GiB pinned, 16 GiB failed, with 24 GB in the VM):
    less than Qwen4's int4 experts (16.9 GiB). `VLLM_UVA_PIN_MAX_GB=13.5` leaves the last layers' experts (9 of 40)
    in pageable RAM; decode computes them on the CPU like the pinned ones, and prefill copies them to the GPU in groups
    of 32 experts. A pageable copy blocks the host thread, but the GEMMs it queued before keep the GPU busy, so a side
    stream copies the next group meanwhile (2026-12-08): half of the pageable copies (1.0 of 2.0 s in a 4352-token
    prefill) ran under the GEMMs, ~4 % of the prefill, within the benchmarks' variation. The pageable groups use the
    fused `silu(gate) * up` of the GEMM's epilogue too (2026-12-12): `workspace_shapes` sizes the MoE workspace for the
    fused path, so every path that takes the same batches must use it (without it, the first prefill chunk of the
    pageable layers failed an assertion of `_resize_cache`); a group of 64 experts at 3264 tokens 8.0 instead of 9.0 ms,
    within 1 ULP of the separate activation on Turing.
  - **Larger prefill chunks again after VRAM savings** (2026-12-12): 3264-token chunks had been slower than 2176 on
    2026-12-08; with the fused MoE activation, the hyper-connection combine in place and a 128 KiB cuBLAS workspace
    (`CUBLAS_WORKSPACE_CONFIG=:16:8`, -36 MiB at the same speed), prompts of 16k-32k tokens 294-305 instead of
    259-290 t/s, at a peak 164 MiB lower (`../vllm-t550/changelog.md#3264-token-prefill-chunks-2026-12-12`). Retest a
    rejected chunk size after kernel changes.
  - **The CPU experts wait for the RAM, not for their arithmetic** (2026-12-12, i7-1260P,
    `../vllm-t550/changelog.md#the-cpu-experts-on-the-i7-1260p-2026-12-12`): offline, a decode call of 8 threads takes
    0.58-0.61 ms from RAM (~24 GB/s of weights) but 0.19 ms with the weights in the caches; one thread 1.02 vs. 0.83 ms.
    Software prefetch 2-8 rows ahead made it 13-27 % slower (the hardware prefetchers keep up), and pinning the threads
    inside the WSL 2 VM 8-20 % slower (the vCPUs still float over P- and E-cores). Measure the cached speed before
    optimizing a CPU kernel's inner loop.
  - **An AVX2 kernel for MXFP4 experts in the caches** (2026-12-20, Zen 2, `../vllm-rtx-a4000-mistral5/changelog.md`, "The CPU kernel,
    part 2"): 20-35 % less time, bit-identical. What helped: one function compiled per number of active neuron pairs (varying
    loop lengths cost more in mispredicted branches than the arithmetic), power-of-two scales added to the exponent of the
    input's scale, two rows at a time (the chain of `fmadd`), inputs prepared once per request instead of per job. Experts
    that come from the RAM gained 2-3 %, and a decode step 1.5-2 %. To measure so little, switch between both versions within
    one start of the server: two starts differ by up to 6 %.
  - **Not used: pre-gating the CPU experts** (2026-12-13, `../vllm-t550/changelog.md#pre-gating-and-the-profilers-2026-12-13`):
    the next layer's router applied to the current MoE input predicted 56-66 % of its 8 experts, and the pool read them
    while the GPU computed; decode 4-12 % slower in one server (16.2-17.6 vs. 18.2-18.4 t/s, the more read the slower),
    the experts' own time 0.73 instead of 0.65 ms per layer although the reads had finished. Prefetching the next work
    item per thread was slower too. A plain read of a layer's 14 MB reaches 36 GB/s (0.40 ms); the kernel's 0.58 ms is
    that plus its compute, so the loss is in the overlap, not the bandwidth, and the "cached" time of a microbenchmark
    that repeats one layer is not reachable by prefetching.
  - **The CPU experts in one pool call, without the barrier between gate_up and down** (2026-12-13,
    `../vllm-t550/changelog.md#the-cpu-experts-without-the-barrier-2026-12-13`): each expert's down items (128 contiguous
    rows of the one expert instead of 32 rows of all 8) are claimed 6 experts after its gate_up items and wait only for
    those; a decode MoE layer of Qwen4-35B-A3B 7-9 % faster offline on the i7-1260P (8 threads), decode 19.1 instead
    of 18.6 t/s in one server, bit-identical. Two traps on the way: a lag of one expert was 25 % slower (the down items
    waited for the gate_up items still running), and the final sum of the slots on one thread cost 0.16 ms of the
    0.6 ms (summed by the thread ending each chunk of rows instead). Weight in the final sum, not in the per-slot
    rows, to keep the compiler's FMA contraction of the old accumulation and stay bit-identical.
  - **The dp4a GEMV is at the memory's limit on the T550** (2026-12-13): 81-91 GB/s for 2048-32768 rows at M = 1, against
    86 GB/s of a device copy; only rows of 512-1024 are slower (51-68 GB/s, ~0.1 ms of a Qwen4 decode step).
  - **Quantize what runs as a plain FP16 GEMM on a GPU without tensor cores**: the hyper-connection projections in
    BF16 took ~12 % of a prefill through cuBLAS (0.4 TFLOPS); in int4 on the dp4a kernel, prompts 1.25 times as fast,
    chat 14.5 instead of 11.2-13.6 t/s and 570 MiB less VRAM, which went to the KV cache (106496 instead of 32768
    tokens). At a measured cost: the mean KLD against BF16 is 1.4 times the noise floor at 6k tokens, 6 times at 24k,
    the retrieval score the same.
  - **The Gated DeltaNet prefill as a recurrence on Turing too** (`VLLM_GDN_RECURRENT_PREFILL=1`): pp 4096 150 vs. 134
    t/s, 166 MiB less VRAM at the peak and ready after 416 instead of 683 s against FLA's chunked kernels.
  - **With prefix caching, hybrid models end prefill chunks at the KV cache's block boundaries** (2026-12-07):
    `mamba_cache_mode` 'align' floors each chunk's end to a block (1088 tokens for Qwen4 here), so
    max-num-batched-tokens 2048 gave chunks of 1088 (and 1024 gave chunks of 1024 and 64, re-aligning at each block,
    which peaked higher). Set max-num-batched-tokens to a multiple of the block size
    (`Setting attention block size to N tokens` in the log): 2176 (2 blocks) made prompts 15-30 % faster at 4096
    tokens and 28-43 % at 16k, with the same VRAM peak; 3264 (3 blocks) was not faster at 16k and peaked 80 MiB
    higher. On the MX150 (2026-12-11), 2176 instead of 2048 made prompts 18 % faster at 32k tokens, with a peak 80 MiB
    higher. `enable-logging-iteration-details: true` logs the real chunks.
  - **Let the recurrent prefill emit vLLM's internal checkpoints** (2026-12-08): the scheduler also ends a chunk at the
    last block boundary before the end of the prompt, to cache the recurrent state there, unless every Mamba layer can
    emit that state from within a chunk (in v0.34 only FlashInfer's GDN prefill, Hopper+). The recurrent kernel
    (`VLLM_GDN_RECURRENT_PREFILL=1`) steps through the tokens anyway, so writing the state once more at an offset was
    a few lines; vLLM's `MambaPrefillCheckpointExporter` stores it with the convolution windows. A 4096-token prompt
    then takes 2 instead of 3 chunks: pp 4096 +16 % on the T550, where each chunk copies all experts. Allocate such
    buffers from PyTorch, not from vLLM's workspace during the warmup: that kept ~490 MiB more VRAM after the warmup.
  - **Where a decode step goes with the experts on the CPU** (2026-12-08, torch profiler, natural text): 45-80 ms
    per step, of which the GPU waits 21-36 ms for the CPU's experts and computes ~12 ms of dense GEMVs; random-token
    prompts that repeat themselves decoded at 21-24 t/s instead of 15-16 t/s, as they route to the same experts
    again: profile decode with natural text. 6 or 10 CPU threads instead of 8 were within the variation (the kernel
    is bound by its arithmetic under the laptop's power limit), and the PLE rows read from the SSD per step took only
    a few ms. MTP was not tried: as with 26B-A4B, each verified token would add its own experts to the CPU's work,
    and vLLM's Qwen4 MTP layer creates its hyper-connections, embedding and lm_head unquantized (it fails to load the
    int4 checkpoint) with its 256 experts on the GPU (0.42 GiB).
  - **Find the VRAM of a peak from the allocator, not from estimates** (MX150, 2026-12-11): cap PyTorch just below the
    peak (`per_process_memory_fraction:0.92` in `PYTORCH_CUDA_ALLOC_CONF`) and record its allocations with their code,
    writing a snapshot at the out-of-memory error
    ([`../agx_ai/benchmark/vllm/memprobe.py`](../agx_ai/benchmark/vllm/memprobe.py)). For Qwen4-35B-A3B, 105 of 1796 MiB
    were held but not usable: gaps between a chunk's activations, and two side streams (the shared experts, the Gated
    DeltaNet's `in_proj_ba`) that each kept a 20 MiB segment for one 8 MiB output. The layers that a GPTQ checkpoint
    leaves in FP16 were 113 MiB; the PLE and indexer projections in int4 freed 50 MiB (the mean KLD 1.2 times the noise
    floor), and vLLM then fused each indexer projection into its layer's q/k/v projection: chat +3 %.
  - **Profile Triton kernels with their real shapes on the target GPU**: the QSA prefill kernel's default of one warp
    per program spilled on Turing and took 70 % of a prefill; 8 warps: 5.7 times as fast, prompts +37 %.
  - **Replace `tl.dot` and cuBLAS FP16 on Turing without tensor cores, too** (2026-12-08): the 8-warp Triton QSA kernel
    still took 410 ms per layer and 2176-token chunk (29 % of a prefill); the CUDA-core kernel of the MX150 took 62 ms,
    and with two warps per row and KV head (half the registers, twice the occupancy) and half2 products 55 ms. The
    model's remaining FP16 linear layers (router, indexer projection, Gated DeltaNet a/b) on `cc_gemm` for wide
    enough prefill batches: 2-7 times cuBLAS. The activation quantization with 16-byte loads: 1.7 times as fast. End
    to end: prompts 1.4-1.7 times as fast (pp 4096 305-343 instead of 206-216 t/s), the same quality. Measure before
    splitting the decode's experts between the CPU and the GPU: the GPU reading pinned RAM (~5 GB/s) took longer for
    1 expert than the CPU for 8 in that measurement (2026-12-10: 0.33 ms for 1 expert against 0.43-0.77 ms for 8 on
    the CPU, see below).
  - **The n-gram (PLE) table on the SSD**: kept FP8 (20.5 GB) in the checkpoint in the Docker volume (ext4) and read
    per step (`engram-config: {"disk_offload": true}`); it fits in neither the VRAM nor the RAM.
  - **Time the host work between the steps, not only the GPU** (2026-12-09): vLLM's disk offload reads the PLE rows
    with one buffered `preadv` per row from Python, after `torch.unique`, while the GPU waits: 4.5 ms per decode step
    (~7 %) and 1.04 s per prefill chunk (~28 % of a prompt), and each missing row read ahead 128 KiB into the page
    cache, which grew by gigabytes and pushed the processes into swap. Direct I/O from threads into a 64 MiB row cache
    (`VLLM_PLE_DIRECT_IO=1`): 0.23 s per chunk, prompts at 16k tokens 1.2 times as fast; decode 4.0 ms, as a read
    took ~0.9 ms in the running server against 0.15-0.18 ms in an idle container, so the threads matter (serial
    reads: chat 13.3 instead of 16 t/s). Hold the GIL in short native calls: getting it back cost more than the call.
  - **Where vLLM's RAM goes besides the weights** (2026-12-09, `/proc/PID/smaps_rollup`, `mallinfo2` and a census of
    the Python objects by a thread in each process): the engine core ~1.45 GiB (its heap 1.1 GiB, nearly all live;
    the imports, the CUDA context and cuBLAS ~0.7 GiB), the API server 1.0-1.2 GiB (the imports ~0.57 GiB: `torch`,
    `transformers`, `vllm.config`, the API server's modules; 4 copies of the tokenizer at 57 MiB each). Kept: 2 copies
    of the tokenizer instead of 4 (-114 MiB), `malloc_trim` every 30 s (~-0.1 GiB in all, the same speed). Not worth
    it: hiding `torchvision` from the text-only model (-9 MiB). `gdb` to call `malloc_trim` crashed the engine core
    under WSL 2, and `gc.get_objects()` sees almost nothing after vLLM's `gc.freeze()` (unfreeze for a census).
  - **Take the host out of the decode step** (2026-12-10): before each step, the host synchronized the stream to read
    the step's n-gram rows, so the GPU idled 2-5 ms per step (of ~60) while the host read the rows and prepared the
    step. The rows are needed only at layer 2 (Qwen4's PLE layer), so the step now posts its ids to a thread of the
    row reader with a kernel and waits for the rows with another before layer 2 (`VLLM_PLE_ASYNC_TOKENS`): decode
    5 % faster in an A/B in one server, which was most of the upper bound (decode without any rows: 6 %); the
    prefills' rows on the thread too: prompts within the variation. On the MX150 (2026-12-11), direct I/O with this
    thread made chat 4 % faster than vLLM's buffered reads, the prompts the same. Poll mapped host memory from one GPU thread only
    (the expert copies of a prefill share the PCIe link; the one run with all 64 blocks of the wait kernel polling
    processed prompts at 215 t/s).
  - **A/B in one server, or not at all** (2026-12-10): on the same configuration, the chat test varied 12.6-16 t/s
    between server starts of one evening, and the two arms of one server 8 % apart; prompts 101-272 t/s within one
    server and 207-318 t/s between servers. Toggle the
    change at runtime (a file the code checks) and interleave the arms, and run a control of the committed
    configuration on the same day. Swap was the largest disturbance: the engine core's pageable experts (3.8 GiB)
    were partly swapped out in the later runs (0.37 GiB), and a decode step that faults them in from the disk takes
    several times as long.
  - **One expert per layer on the GPU from pinned RAM while the CPU computes the rest** (2026-12-10, opt-in
    `VLLM_DP4A_CPU_MOE_GPU_SLOTS=1`): offline in a CUDA graph of 31 layers 2-14 % faster than all 8 on the CPU (the
    CPU's time grew from 0.43 to 0.77 ms per layer within a minute under the power limit; 2 experts on the GPU were
    limited by PCIe at ~0.8 ms), the same error. In the server, decode stayed within the variation between runs (and
    the three runs with it processed prompts at 228-255 t/s, the others of that evening up to 318, within the spread
    of one server): not used.
  - **cuBLAS GEMV for narrow FP16 layers**: 17 us for the router (256 x 2048, 61 GB/s) and 10 us for 64 columns
    (25 GB/s) with one row, and ~5 GB/s for 2-4 rows; a warp per column with 16-byte loads (`cc_gemv`): 13 and 4.7 us,
    and 9-15 times as fast for 2-4 rows. ~0.3-0.6 ms per decode step of Qwen4-35B-A3B (~1 %).

- **vLLM v0.36.0's new kernels may leave older GPUs out** (2026-12-29): its top-k/top-p kernel runs only from sm_80 on, and
  the fallback sorts the whole vocabulary: 6.5 instead of 0.3 ms per verification step of Gemma 4 with MTP, 11 % of E4B's chat.
  Only requests that sample with top-k or top-p show it, not greedy benchmarks. It works on sm_75 too (`v0.36.patch`). To find such a
  case, compare the chat test (the model's own sampling parameters) with the depth test (greedy).
- **A new vLLM version may offload more than the old one with the same `cpu-offload-params`** (2026-12-29): v0.36.0's
  `maybe_offload_embeddings` also took the tied embedding and output head of Gemma 4's drafter ([`README.md`](README.md)).

## Pascal, 2 GB (MX150)

Gemma 4 E2B and 26B-A4B QAT on the NVIDIA GeForce MX150 (GP108, sm_61, 2 GB, no display) of the ThinkPad T480,
[`../vllm-t480`](../vllm-t480/README.md), 2026-11-30:

- **The official vLLM cannot run on Pascal** (CUDA 13 wheels and PyTorch cu130 without sm_6x kernels). vLLM v0.34.0
  builds from source with CUDA 12.6 and PyTorch 2.14.0+cu126 after adding 6.0/6.1 to its CMake architectures and two
  small kernel fallbacks (`pascal.patch`); ~1.8 h on a 4-core laptop, most of it FlashAttention 3 for Hopper (v0.36.0 without
  it: 20 min).
- **Triton's atomics need a PTX rewrite on sm_6x** (`triton-pascal.patch`): Triton 3.8 puts `acq_rel` on every atomic,
  which needs sm_70 (any vLLM Triton kernel with atomics failed in ptxas, e.g. the sampler's penalties). PyTorch's
  Inductor refuses sm < 7.0: `compilation-config: {"mode": 0, ...}` with `FULL_DECODE_ONLY` CUDA graphs. That does not cover
  functions that vLLM compiles by itself, e.g. the sparse output head of Gemma 4 E2B's drafter in v0.36.0.
- **vLLM v0.36.0's top-k/top-p kernel runs on Pascal**, although it is enabled only from sm_80 on: 0.2 ms for 3 rows of
  262144 logits, against 7.4 ms of PyTorch's sort (`v0.36.patch`, 2026-12-30).
- **Avoid FP16 arithmetic**: the GeForce Pascal GPUs run it at 1/64 of the FP32 rate. The half2 P V of the CUDA-core
  prefill attention was 8-11 times slower than FP32 (`attn_i8.cu` now uses FP32 below sm_70). cuBLAS FP16 GEMMs and
  PyTorch's elementwise kernels compute in FP32, so they are fine; the exllama kernel is not (half2).
- **Shared memory: 48 KiB per block** (head-size-512 attention tiles of 16 instead of 32 keys).
- **Nothing large may pass through the GPU on 2 GB**: the per-layer embedding (2.2 GiB) is now created in pinned RAM,
  large dp4a weights are repacked in host memory, the RoPE tables are capped at `max-model-len` (Gemma 4's 131072
  positions took 140 MiB, the MTP drafter's FP32 table 256 MiB), and the int8 lm_head (exllama: 2-3 times its size
  while repacking) became int4 (dp4a; KLD 0.00015 against int8, retrieval 79 vs. 78 of 88).
- **The MTP drafter's lm_head in pinned RAM** (`lm_head` in `cpu-offload-params`): Gemma 4's drafter gathers only
  the rows of its selected token clusters, so 128 MiB moved to RAM for ~3 % speed (~35k tokens of E2B context).
- **MTP 2 pays off** (E2B: chat 33.8 vs. 25.4 t/s); prefill chunks of 512 are as fast as 1024 and leave more KV.
- **26B-A4B with its experts in RAM fits in 2 GB** (1.3 GiB on the GPU, 16k tokens of context): decode on the CPU with
  4 threads on the 4-core i7-8550U (AVX2; 6 and 8 threads were slower), chat 10.1 t/s, 1.9 times llama.cpp.
- **Prefill was the weakness**: the dp4a GEMM reaches only 1.7-2.2 of the ~5.4 dp4a TOPS (46 % of a prefill; the
  MX150 runs at 1.67-1.80 GHz under load), and the head-size-512 attention ~0.3 TFLOPS (32 %); llama.cpp processed
  E2B prompts 2.3-2.5 times as fast, mostly because it skips the KV-shared layers for the prompt tokens (below).
  Replacing the GEMM's quarter-rate int-to-float conversion by an exact integer add and float subtraction was ~4 %
  slower.
- **`kv-sharing-fast-prefill` for Gemma 4 E2B/E4B** (2026-12-02, measured on the MX150): the last 20 of E2B's 35
  layers (18 of E4B's 42) read the KV cache of earlier layers and write none, so a prefill needs them only for the
  sampled token; they hold ~68 % of E2B's linear work (double-wide MLPs). llama.cpp prunes those rows
  (`prune_shared`); vLLM's fast prefill does the same but is off by default and refused with MTP, which `v0.34.patch`
  now allows for Gemma 4's Q-only drafter. E2B with MTP 2: prompts 2.4-2.6 times as fast (4096 tokens 642-677
  instead of 240-250 t/s, as fast as llama.cpp), generation, draft acceptance and peak memory unchanged; without MTP,
  retrieval answers identical and mean KLD 2.5e-5. On the T550 (Turing, 2026-12-02): E2B prompts 2.4-2.9 times as
  fast (4096 tokens 2189-2377 instead of 834 t/s, 671 instead of 275 t/s at 64k; llama.cpp 835 and 294 t/s), E4B
  1.6-1.7 times (706 instead of 426 t/s), generation within the noise, E2B retrieval answers identical (mean KLD
  6.4e-5).
- **8 tokens per block for head size 512 does not fit Pascal's two blocks per SM** (2026-12-03, evaluated, not
  built): it would halve the prefill attention's K/V traffic, but each thread's FP32 output accumulators would double
  from 64 to 128 values, beyond the 128 registers per thread of two 256-thread blocks per SM (one block per SM was
  1.3 times slower, see below). Head size 256 already has 64 rows (8 tokens x 8 query heads per KV head).
- **Gemma 4's MTP drafter only where it drafts** (2026-12-03, `v0.34.patch`, E2B on the MX150): vLLM ran the Q-only
  drafter over every prompt chunk, over the chunks that draft nothing only to keep a drafter KV cache in sync that it
  does not have. Skipping those and running the last chunk's pass on the last token alone: prompts 4-11 % faster
  (16k tokens 399-401 vs. 359-361 t/s), identical draft acceptance. Applies wherever vLLM serves Gemma 4 with MTP; the
  gain is largest where the drafter is a large part of the prefill (small models, fast prefill of the KV-shared
  layers).
- **Draft tokens on Pascal** (2026-12-03, E2B with MTP on the MX150, alternating): 1, 2 and 3 take the same VRAM and
  context; 1 generates 2-5 % faster in chat and at 16k tokens but edits 17 % slower, 3 edits 14 % faster (52 vs. 45
  t/s) and is otherwise within ~2 %. 2 is within ~2 % of the best everywhere, the others are alternatives by use.
- **Async scheduling pays less on the MX150** (2026-12-03, 26B-A4B with CPU experts): +2-4 % generation (T550: ~8 %),
  for 40 % less context (each sliding-window layer reserves two prefill chunks instead of one: 10188 instead of 16966
  tokens in 350 MB). Left off.
- **Two attention blocks per SM** (2026-12-01): the prefill variant of the CUDA-core attention ran one block of 8
  warps per SM, idle at its three barriers per tile; Pascal's 96 KiB of shared memory per SM hold two (at most 128
  registers per thread, no spills). 1.3 times as fast, bit-identical; E2B prompt processing +8-18 % at 6.4k-32k tokens
  and generation at depth +5-12 % (the MTP verification uses it), 26B-A4B prompt processing +3-7 %.
- **Rejected on Pascal** (2026-12-01, microbenchmarks): dp4a GEMMs with the int4 weights unpacked to int8 in shared
  memory once per tile, larger thread tiles (4 x 8, 8 x 4, 16 x 2), warp-broadcast activation loads, register
  prefetch of the next stage, or the integer sum started at the bits of 2^23 + 2^22 instead of an I2F: 1.29-2.04 vs.
  2.00-2.04 TOPS. Without global loads the GEMM reaches only 2.46 TOPS: per 8 dp4a, each output needs a float
  conversion and two FP32 operations for the scales of the block of 32. P V of the attention with dp4a on uint8 P was
  6 % slower with a larger error: Q K^T's shared-memory loads and the K/V tile loads (4 tokens per block) are the
  limit, not P V's FP32 FMAs. The MoE GEMM with unpacked weights: ~1 % overall.
- **Qwen3.6-35B-A3B with its experts in RAM fits in 2 GB too** (2026-12-01; 1.05 GiB on the GPU, 24k tokens): chat
  13.0-13.1 t/s (with 2 GiB of CPU KV offloading, which costs nothing), prompts ~110-120 t/s. It needed:
  - **The previous Qwen3.5 implementation**: v0.34.0's new NVIDIA-only one calls FlashInfer kernels that need sm_75.
  - **The Gated DeltaNet prefill as a recurrence** (`VLLM_GDN_RECURRENT_PREFILL=1`): FLA's chunked algorithm is built
    from `tl.dot`, which Triton compiles to FMA loops without tensor cores (~18 GFLOPS, ~200 t/s for the 30 layers,
    12 min of autotuning on the first start). A CUDA kernel with the state in FP32 registers, a value column per 4
    threads: 3130 t/s in the server, and more exact. Check the other Triton `tl.dot` kernels the same way on GPUs
    without tensor cores. Qwen4's QSA attention was such a kernel (2026-12-06): ~90 GFLOPS in Triton, 0.38-0.44 s per layer
    and 1024-token chunk on the MX150, 38 % of a chunk; a CUDA-core kernel (`qsa_cc`, one warp per query row and KV
    head, FP32 registers, a reduce-scatter of the dot products over the lanes) takes 96 ms (~290 GFLOPS).
  - **A checkpoint in the dp4a format** (int4, group 32, symmetric), from BF16 with
    `quantize/qwen35_moe_dp4a.py` (streams the shards, splits the fused 3D experts).
- **Hybrid models chunk their prefill at the prefix cache's blocks** (`mamba-cache-mode: align`, 1088 tokens for
  Qwen3.6-35B-A3B with FP16 states): `max-num-batched-tokens` should be a multiple of the block size (2048 gave chunks
  of 1088). With the experts copied over PCIe per chunk, 3264 instead of 1088 made prompts 1.1 times as fast, 1.3
  times with the 64-row MoE tiles below. With the experts read from the SSD (ThinkPad L14, Qwen4-35B-A3B, 2026-12-16),
  2176 instead of 2048 made prompts 11-13 % faster, and 4 % with all of them in RAM (also with the vision tower; images
  gained nothing).
- **MoE tiles for many experts**: the dp4a MoE GEMM pads each expert to a tile, so with 256 experts and a few thousand
  tokens per chunk (~68 rows per expert), 128-row tiles were half padding; 64-row tiles are also faster per row on
  Pascal (1.17 vs. 0.85 TOPS), and now used there up to 256 rows per expert (+17 % prompt processing).
- **Memory compaction disturbs CPU-expert benchmarks when the RAM is nearly all pinned** (2026-12-02,
  Qwen3.6-35B-A3B: 17.4 GiB of pinned weights plus 2 GiB of CPU KV cache on 32 GB): a first A/B seemed to show that
  CPU KV offloading cost decode speed (chat 12.2 vs. 13.7 t/s); repeated, 0, 1 and 2 GiB all gave 13.0-13.1 t/s, and
  the slow runs were those in which `kcompactd0` spent tens of seconds forming the experts' 2 MiB pages (most of all
  right after a server with small pages). Log its CPU time (`/proc/<pid>/stat`) during such runs. The experts' huge
  pages still pay off a little (12.6-12.8 t/s without them). A returning 8k-token conversation comes back in 8.7 s
  instead of 68 s.
- **Smaller prefill chunks for more context when activations set the peak** (2026-12-03, Qwen3.6-35B-A3B on the
  MX150): a probe around each layer (`torch.cuda.max_memory_allocated`) and a memory snapshot showed the peak in one
  chunk's activations, nearly equal in the Gated DeltaNet (+210 MiB at 3264 tokens) and full-attention layers (+188),
  so patching one layer type gains nothing. 2176- instead of 3264-token chunks: 96 MiB less, 24576 instead of 16384
  tokens of context, generation unchanged, prompts of several chunks 6-15 % slower (each chunk copies all experts over
  PCIe). Note that vLLM's startup profiling run happens before the KV cache is allocated, so its layers show a lower
  base.
- **Free what only a view keeps alive** (2026-12-03, `v0.34.patch`, Qwen3.6-35B-A3B on the MX150): in the Gated
  DeltaNet layers, q and k normalized in place in the convolution's output and v left there (instead of copies, 16 KB
  per token); in the full-attention layers, v copied out of the q/gate/k/v projection so that the projection (18 KB
  per token) is freed before the attention. Peak -20 MiB at 2176-token chunks, the same speed, mean KLD a third of the
  noise floor. With it, **1088-token chunks hold 35840 tokens** (2176: 26624; 24576 before) for prompts ~9 % slower,
  now the T480's default; on a GPU this small, a chunk's activations are worth more as context than as prompt speed.
- **FP16 Gated DeltaNet states** (`mamba-ssm-cache-dtype: float16`): 29 % more context and 1.5 times the prefill
  chunk (the hybrid blocks halve), retrieval 39/44 vs. 40/44 with FP32 at 13k tokens, mean KLD 1.4 times the noise
  floor (0.0046 vs. 0.0032).
- **Qwen4-35B-A3B in 2 GB** (2026-12-05, vLLM's Qwen4Exp; [`../vllm-t480`](../vllm-t480/changelog.md#qwen4-35b-a3b-2026-12-05-to-2026-12-14)):
  chat 10.9 t/s, 10.7 t/s at 6.4k tokens, prompts 49-50 t/s, 8192 tokens of context. It needed:
  - **FP16 for the QSA attention and indexer** (BF16 only upstream) and **smaller Triton tiles below sm_70** (48 KiB
    of shared memory per block; the QSA kernel asked for 160 KiB, the indexer for 64-72 KiB). Triton's PTX cache
    eviction hints (`.L1::evict_first` and the like) need sm_70 in ptxas: `triton-pascal.patch` removes them.
  - **The hyper-connection projections in int4** (0.65 GiB in BF16, 0.18 GiB in int4 group 32 without calibration):
    mean KLD 1.4 times the noise floor, 3 of 279 top tokens changed, retrieval 40/44 vs. 43/44 at 7.4k tokens. Their
    BF16 copies in pinned RAM (UVA) halve the speed (the retrieval run 1685 vs. 893 s); int8 would cost ~13k tokens of
    KV, more than the context. A small but measurable loss, accepted for the speed.
  - **Dense layers need N and K multiples of 64 for the dp4a kernel**: the hyper-connections' 260-wide low-rank
    projection, padded to 272 by the model, fell back to exllama (half2 on Pascal: a third of a prefill) until it was
    padded to 320.
  - **The PLE table read from the disk** (`engram-config: {"disk_offload": true}`, FP16 in the file); the n-gram rows
    stay in the page cache.
  - On the GPU, the KV cache got little next to the weights (1.32 GiB, 0.25 more than Qwen3.6) and the prefill
    activations of the 4 hyper-connection streams (1024-token chunks ran out of memory): 215 MB held 8673 tokens (FP8
    QSA cache and FP16 indexer keys, ~12 KB per token, plus the Gated DeltaNet states), against llama.cpp's 41984.
  - **The KV cache in pinned RAM** (2026-12-06, see Freeing VRAM): **131072 tokens** in 1.7 GB of RAM, 1024-token
    chunks (the activations got the KV cache's VRAM), chat 8.6-9.1 t/s, 7.2 t/s at 100k tokens, prompts 42-45 t/s
    (a 129.5k-token prompt in 51 min).
  - **NVFP4 KV cache** (2026-12-20, see KV cache dtype): **262144 tokens** in 1.85 GB of RAM (267185 KV tokens), at
    the speed of the FP8 cache (chat 15.4 t/s, 13.5 t/s at 100k tokens, prompts 126-129 t/s), with CUDA-core and AVX2
    kernels for Qwen4's QAT NVFP4 rows.
  - **The default since 2026-12-21**, with FP8 indexer keys (278091 KV tokens in the same 1.85 GB) and images and
    video (the vision tower on the CPU, its attention on the GPU: ~33-35 s to the first token for a 1-megapixel
    image).
  - **Where a decode step goes** (2026-12-07, torch profiler without CUDA graphs, 48 steps): the dp4a GEMVs of the
    1.32 GiB of GPU weights 36.5 ms (~38 GB/s of 48; 42.5 GB/s with the Pascal tile above), waiting for the CPU (the
    experts, ~0.9 ms per layer, and the QSA attention) ~34 ms, the FP16 layers the checkpoint leaves unquantized 3.7
    ms (the routers 1.5 ms, the PLE layer's `kv_proj` 2048 -> 10240 1.0 ms, the indexer's `index_qk_proj` 0.75 ms,
    the Gated DeltaNet's `in_proj_a/b` 0.5 ms), the Gated DeltaNet kernels 3 ms, ~1800 small kernels the rest. So
    decode is ~60 % GPU weight reads near the bandwidth and ~40 % the CPU experts; int4 for the FP16 leftovers would
    gain ~1-2 % (not done).
  - **The CPU experts at the RAM's speed** (2026-12-13, i7-8550U,
    [`../vllm-t480`](../vllm-t480/changelog.md#the-cpu-experts-kernel-2026-12-13)): `perf` put ~41 % of the gate/up loop
    on the first load of each weight cache line, and the memory controller's counters showed only the weights' bytes
    read: the streams stalled, as Kaby Lake's L2 prefetcher stops at every 4 KiB boundary (also on huge pages).
    The gate and up row in one loop and the down rows in pairs (bit-identical): 0.634 -> 0.585 ms per MoE layer;
    with software prefetches 1 KiB ahead in each row (`VLLM_DP4A_CPU_MOE_PREFETCH=1024`): 0.499 ms, 28 GB/s, where a
    plain read of the RAM reaches 24-31 GB/s. Chat +5 %, generation +8 % in the server. On the i7-1260P, prefetches
    2-8 rows ahead were slower (Turing section): measure per CPU, hence off by default. In the server the kernel takes
    0.60 ms, as the CPU runs at ~2.2 GHz at its 72 °C limit next to the GPU; letting the pool's threads sleep between
    layers instead of spinning was slower and drew no less power. With the bandwidth used up, the next gain is fewer
    bytes: GPTQ checkpoints regrouped from group 128 to 32 repeat each FP16 scale 4 times, and a copy with one scale
    per 128 values (`compact_scales`, automatic, 0.47 GiB of RAM for Qwen4-35B-A3B) reads 8 % fewer bytes with
    bit-identical results: 0.61-0.63 -> 0.56-0.59 ms per layer in the server, chat 14.8 -> 15.2 t/s (+3 %). On the
    i7-1260P 6 % less time per layer offline, but no measurable gain in the server (2026-12-23,
    [`../vllm-t550`](../vllm-t550/changelog.md#the-gptq-checkpoint-of-qwen4-35b-a3b-2026-12-23-not-adopted)).
- **The sampling parameters in GPU memory** (2026-12-13, `v0.35-offload.patch`, all GPUs): vLLM's v1 GPU runner keeps the
  temperature, top-k/top-p/min-p, seeds and penalties in pinned host memory (`UvaBackedTensor`), and every block of
  the sampler's kernels over the vocabulary read them over PCIe. On the MX150 (PCIe 3.0 x4), the Gumbel sampler took
  0.83 ms per greedy token instead of 21 µs (1.1 % of a Qwen4 decode step), the temperature and penalty kernels 146
  and 171 µs instead of 49 and 86. A GPU copy (`on_gpu=True`), refreshed when the requests change, gives the same
  samples. Check a profile for kernels over the vocabulary that take far longer than reading the logits does.
- **Nsight Compute does not support Pascal** (2025.3: Turing and newer): on the MX150, the torch profiler's kernel
  times are the tool (`agx_ai/benchmark/vllm/profile_kernels.py`). For a kernel's limit, count the instruction types of
  its loop in the SASS (`cuobjdump -sass` of the extension's `.so` in the `TORCH_EXTENSIONS_DIR` volume): the dp4a GEMM
  of the prefill (2026-12-21, [`../vllm-t480`](../vllm-t480/changelog.md#the-prefill-gemms-2026-12-21-not-adopted)) has
  44 % `IDP` among ~1160 instructions per 4 blocks, which at one instruction per scheduler and clock is its measured
  2.1 TOPS: it is bound by instruction issue. Removing `I2F` (an exact integer add and float subtraction instead) or
  the weights' masks and shifts (unpacked once into shared memory) did not help: each added an instruction or shared-
  memory loads elsewhere (2-10 % slower, bit-identical). Larger tiles run into the register file: 8 x 4 outputs per
  thread (the weights unpacked once for 8 rows) took 157 registers, so only one block of 256 threads fit on an SM
  and nothing hid its `__syncthreads`: 25-30 % slower; limited to 128 registers (two blocks), it spilled and was only
  as fast as 4 x 4. Double buffering the global loads gained nothing, as the second block per SM already hides them
  (`cuobjdump -res-usage` gives the registers per kernel).
- **A "RAM-bound" CPU loop may not be** (2026-12-21, the i7-8550U): the QSA decode's indexer scores were assumed to
  read their keys at the RAM's speed (14 GB/s); FP8 keys (half the bytes) left them at 0.45 ms per layer at 100k
  tokens. A harness with the keys in the L3 cache took as long: 4 chains of 16 dependent FMAs per key, all 64 query
  vectors loaded again per key, 4 horizontal sums and an integer division. Two keys per pass (each query vector loaded
  once for both, 8 independent chains, the 8 dot products reduced together, one lookup per page): 0.26 ms. Before
  shrinking the bytes, check that the loop runs equally fast from the cache.
- **A vision tower on a 4-core CPU** (2026-12-21, Qwen4's, FP32, MKL): 29 s for a 1-megapixel image, its GEMMs at ~240
  GFLOPS and its attention (42 % of the time) at ~165. Its attention alone on the MX150 (PyTorch's SDPA in FP32, the
  tensors copied over PCIe, `QWEN38_VISION_GPU_ATTENTION=1` of `cpu_vision.py`): 23 s, with 72 MiB of VRAM. The whole
  tower streamed to the GPU in FP32: 13.6 s (SGEMM ~440 GFLOPS), but 334 MiB of VRAM, more than the 2 GB card leaves
  next to the language model. In pieces (`QWEN38_VISION_DEVICE=stream`, [`../vllm-t480`](../vllm-t480/changelog.md#the-streamed-vision-tower-2026-12-21)),
  the same tower fits in 148 MiB at 13.2 s: each matrix copied from pinned RAM into one of 3 buffers of a block's
  largest matrix ahead of its use, the attention 4 of 16 heads at a time, the MLPs 512 rows at a time. Give such a
  tower a memory pool of its own (`torch.cuda.MemPool`, released after it) and bring its output back through the CPU:
  in PyTorch's main pool, its freed tensors left 20 MiB pages (the MX150's mapping granularity with expandable
  segments) partly in use, and a video's next prefill chunk ran out of memory (92-108 MiB cached, a 52 MiB allocation
  failed), which stopped the engine, also with the cache emptied before and after the tower.
- **Look for tensors that outlive their use before cutting the chunk size** (2026-12-22, Qwen4-35B-A3B on the 2 GB
  MX150): a snapshot of the allocator at the out-of-memory error showed projections kept alive by one slice (v, z), a
  convolution output next to an idle workspace of its size, the caller's old hidden states next to their replacement,
  and a RoPE table for 262144 positions of which a step reads one row per token. The MoE's workspace, allocated for the
  whole run, can hold the large temporary tensors of the layer's other parts. Releasing or sharing them changed no
  result and made room for 4352 instead of 3264 tokens per prefill chunk (each copies 17 GiB of experts over PCIe)
  ([`../vllm-t480`](../vllm-t480/changelog.md#vram-for-4352-token-prefill-chunks-2026-12-22)). A table in RAM is fine if its
  rows are copied once before the kernel, rather than read by the kernel for every head. To find the real margin, limit
  PyTorch with `per_process_memory_fraction`: the peak VRAM only shows how much its cache could take. Test with a video
  too, as its embeddings stay on the GPU next to the chunk: text up to 100k tokens passed where a video failed.
- **An FP32 tower on the CUDA cores with BF16 weights** (2026-12-22, `cc_gemm_bf16w` and `cc_attn_fp32` of
  `cc_gemm.cu`): cuBLAS's SGEMM ran at 400-520 GFLOPS on the MX150 and PyTorch's FP32 attention at 390-440; a GEMM with
  128 x 128 tiles and 8 x 8 outputs per thread reached 850-970 with the same error, and an attention with 8 x 4 scores per
  thread (instead of 4 x 2) 530-550. In such loops, count the shared-memory reads per FMA: they are the limit until the
  register tile is large. FP32 activations with BF16 weights lose nothing (the checkpoint's weights are BF16) and
  halve the weights' RAM, copies and buffers; softmax probabilities fit in 24-bit fixed point without a visible error,
  while FP16 gave 25 times PyTorch's. The streamed tower above: 13.2 -> 8.2 s per image, 148 -> 118 MiB
  ([`../vllm-t480`](../vllm-t480/changelog.md#the-streamed-towers-kernels-2026-12-22)).
- **Decode the scales of a row once** (2026-12-21, the CPU attention over NVFP4 rows): converting each group's E4M3
  scale inside the loop (a scalar F16C conversion, a multiply and a broadcast per 16 values) cost 9 % of the attention;
  one vector decode of the row's 16 scales and a broadcast load per group are bit-identical.

## Intel iGPU without XMX (Meteor Lake)

Gemma 4 E2B, E4B and 26B-A4B QAT and Qwen3.6-35B-A3B on the Meteor Lake iGPU (Xe-LPG, 4 Xe cores, no XMX, 32 GB of
shared RAM) of the ThinkPad L14 Gen 5, [`../vllm-l14`](../vllm-l14/README.md) with the image of
[`../vllm-intel`](../vllm-intel/README.md), 2026-12-03 to 2026-12-05:

- **vLLM's XPU kernels assume XMX:** oneDNN's int4 GEMM read the weights at 14-51 GB/s, vllm-xpu-kernels' MoE does
  not run on Xe-LPG, and Triton's `tl.dot` (attention, MoE, FLA's Gated DeltaNet) compiles to FMA loops. OpenCL C
  kernels with DP4A (the q4_0/q8_1 scheme of `dp4a_w4a8.cu`), launched on PyTorch's own SYCL queue by a small
  host-only extension (no DPC++ compiler in the image, no copies between APIs), replace all of them.
- **Kernel launches dominate decoding:** ~40 us of GPU time per kernel even without work, ~1000 kernels per decoding
  step of Qwen3.6. Batched Level Zero command lists (`UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`): E2B 22.9 vs. 14.5 t/s,
  26B-A4B 13.4 vs. 9.6 t/s. No XPU graphs on Meteor Lake (the driver lacks record and replay); `torch.compile`
  without them was slower (18.6 vs. 22.9 t/s). Fusing kernels pays: the conv1d update fused into the Gated DeltaNet
  kernel saves one launch per layer and step.
- **With batched command lists, `torch.xpu.synchronize()` does not wait** for the kernels launched outside PyTorch:
  read a value back instead (at load, the last 8192 rows of a 262144-row lm_head were lost without it). Long
  prompts hung the engine at random after hundreds of kernels without a host wait (any Level Zero mode): a wait after
  every 64 launches in prefill steps fixes it at no measurable cost (in every step, it cost 30 % of the decode speed).
- **MTP hung with batched command lists** (Gemma 4, the latest tag), and with immediate ones it is slower than batched
  without it (E2B 17.5 vs. 22.9 t/s). For Qwen4, the cause was vLLM's second queue, below; not tested for Gemma 4. `kv-sharing-fast-prefill` gave garbled text on XPU.
- **int8 KV cache with DP4A for Q K^T**: half the RAM of FP16, the K/V scales padded to 16 bytes so that the rows stay
  16-byte aligned. Gemma 4's image ranges (`mm_prefix_range`) must be handled by the attention kernel, or requests
  with images fall back to Triton (2.5-2.6 vs. 2.2-2.3 s per image for E2B).
- **`gpu-memory-utilization` only gates the startup** when `kv-cache-memory-bytes` is set: on shared RAM, set it just
  above the weights, or the server fails to start next to a browser.
- **Results** (chat t/s / prompt t/s at 8k; vLLM v0.35.0 and the xe driver, 2026-12-10; in parentheses v0.34.0 and
  i915, 2026-12-05): E2B 23.7 / 464 (18.0 / 510), E4B 16.2 / 227 (12.3 / 264), 26B-A4B 15.0 / 244 (11.7 / 294),
  Qwen3.6-35B-A3B 14.6 / 311-326 (8.7 / 357), each with its full context (Qwen3.6: 65536) and E2B/E4B/26B-A4B with
  images and video.
- **vLLM v0.34.0 -> v0.35.0, and the nightly of 2026-12-05 -> 2026-12-10** (PyTorch 2.15, Triton 3.9): the same speed
  and quality within the noise for all five models, with the same kernels of this repository
  ([README](../vllm-l14/changelog.md#vllm-v0350-and-a-newer-nightly-2026-12-10-to-2026-12-11)).
- **Qwen4-35B-A3B** (2026-12-06/07, the image's qwen4 tag): Triton's QSA kernel and FLA's Gated DeltaNet kernels
  are unusable without XMX (QSA ~6400 ms per layer for 2048 rows); OpenCL C replacements (`qsa.cl`, `gdn.cl` in BF16)
  and a GEMV for the BF16 linear layers took prompts from 78.7 to ~200 t/s at 14.8k tokens, chat 8.3 t/s, 16384
  tokens, text only. With MTP 2 and the xe driver (2026-12-10): chat 16.0-16.4 t/s, edits 20.2-20.5 t/s.
- **A second queue that waits for the main one can hang the GPU** (Qwen4's MTP, 2026-12-10, i915 and xe, batched
  command lists): vLLM copies the results to the host on its own stream after `copy_stream.wait_stream(main_stream)`.
  With the copies on the main queue, hours of MTP benchmarks passed without host waits. Host waits every N launches and
  `UR_L0_USE_COPY_ENGINE=0` only delayed the hang. To find such a place, let the GPU write a marker to host-visible
  memory between the launches: the last one written is where it stopped, whatever the host has queued since.
- **The xe driver instead of i915 on Meteor Lake** (`i915.force_probe=!7d45 xe.force_probe=7d45`, kernel 7.0,
  2026-12-10): Qwen4-35B-A3B generates 1.2-1.3 times as fast under sustained load and the other models
  1.3-1.6 times, prompts are the same or up to ~17 % slower, and i915's kernel panic ([report](../vllm-l14/KERNEL_PANIC_2026-12-09.md)) is avoided. But GPU memory is not counted in the container, so
  Docker's memory limit does not bound it, and freed pages stay in the driver's pool: `gpu-memory-utilization` must be
  low (0.05), or a restarted server fails its check of the free memory
  ([README](../vllm-l14/changelog.md#the-xe-driver-and-mtp-2026-12-10)).
- **MTP on the iGPU pays once the extra tokens are cheap** (Qwen4-35B-A3B, 2026-12-10): 2 drafted tokens took a step from
  79 to 153 ms of GPU time at first, 18 ms of the increase in FLA's Triton kernels for the Gated DeltaNet states.
  `gdn.cl` with a state per token and the draft vocabulary of 49152 tokens: edits 17.2 -> 20.2-20.5 t/s, after a code
  context 12.2 -> 13.7-14.6 t/s, chat 14.0 -> 14.1-16.4 t/s. Against no MTP ~1.4x in chat and ~1.9x in edits, for ~10 %
  slower prompts. MTP 1: chat 15.4, edits 17.0; MTP 3: 15.5 and 23.2.
- **Do not trust Triton's masked loads on XPU without a test** (Triton 3.9.0, Meteor Lake): the kernel of Qwen4's PLE
  convolution, which takes each tap from the saved state or the input by masks and `tl.where`, read one of 4 taps from the
  wrong place for prompts (2026-12-11; in FP16 two taps), and before with a runtime flag in a mask, the placeholder
  memory instead of the default value (2026-12-08). Test such a kernel with one tap at a time, large values in the
  memory that it must not read, and several lengths; explicit branches in OpenCL C are safe
  ([README](../vllm-l14/changelog.md#a-miscompiled-convolution)). NaN fails every `>` comparison: count NaNs when
  comparing tensors.
- **A retrieval score does not show a broken layer:** with garbage for all prompts of 65-80 tokens, Qwen4 still got 38/44.
  Better: the draft acceptance per request (0 % for garbage), prompts of every length from 1 to 200 tokens, reading the
  answers, and the log-likelihood of real text (`prompt_logprobs` over ~40k tokens resolves differences of ~0.003). To
  find the layer, dump the outputs for a prompt and for the same one with more tokens: the common rows must be equal.
- **Upstream's XPU implementation of Qwen4 with this repository's kernels** (2026-12-11): 9-19 % faster generation and up
  to 19 % faster prompts than the ROCm implementation on XPU, from an OpenCL C kernel for the indexer's scores (~0.8 ->
  0.04 ms per layer) and fewer launches.
- **Docker's memory limit counts page cache**: a model that memory-maps a large file (Qwen4's 39 GiB PLE table) needs
  free page cache under the limit, or every token reads from the SSD (Qwen4: 0.1 t/s with its vision tower at the
  limit; once it fit, still edits 1.4 vs. 6.8 t/s, until the table was read with direct I/O).
- **Random rows of a table on the SSD: direct I/O, not a memory map** (2026-12-07/08): Qwen4's
  PLE layer reads 16 hashed rows of 256 bytes per token from its 41 GB table. Through a memory map, each missing row
  read 128 KiB (the device's read-ahead) into the page cache, one fault at a time: 1.9 ms per prompt token and the
  page cache at the container's limit. `O_DIRECT` reads of 512-byte sectors from 8 threads into a row cache in the
  process: 0.1 ms per token, no page cache. On the server: prompts after a code context 163 -> 211-224 t/s, edits
  6.8 -> 8.8 t/s, and the vision tower no longer slows generation (edits 1.4 -> 8.7 t/s)
  ([`../vllm-l14`](../vllm-l14/changelog.md#the-n-gram-table-on-the-ssd)).
- **MoE experts on the SSD, with the host waiting on the GPU's queue, not in Python** (Qwen4-35B-A3B, 2026-12-11,
  [`../vllm-l14`](../vllm-l14/changelog.md#experts-on-the-ssd-2026-12-11)): a 4 GiB cache of the 15.8 GiB of experts in
  shared USM (the kernels read the experts by slot), the missing ones read with direct I/O from the original shards,
  least recently used ones evicted, prompts' experts inserted as the oldest. ~10 GB more RAM left; chat 10.5 vs. 16.5
  t/s, long prompts as fast (the next layer's router predicts its experts). Waiting for each layer's routing in Python
  made vLLM's kernel launching (~130 ms per step), the GPU and the SSD take turns (~300 ms per step); a SYCL host task
  between the routing and the experts' kernels lets Python launch on (~220 ms). PyTorch's pinned memory rounds up to a
  power of two; host USM failed above 4 GiB; imported CPU memory was read 2.3x as slowly by the GPU.
  With an 11 GiB cache (the 512k config, 2026-12-21), a decoding step waits only 6.7 % of its time for the SSD (mean
  7.8 of 116 ms, ~6 of ~750 experts missing), so reading ahead while decoding (29-50 % of the predicted experts used)
  would gain ~1-2 %: not built. With a 6 GiB cache, the wait is 30 % of a step (45.8 of 154 ms, 59 experts missing).
- **The token embedding by rows from a memory map, in a host task** (Qwen4-35B-A3B, 2026-12-21,
  [`../vllm-l14`](../vllm-l14/changelog.md#the-token-embedding-on-the-ssd-2026-12-21)): a step needs one 4 KiB row of
  the 0.95 GiB BF16 embedding per token. A SYCL host task on PyTorch's queue (as for the experts) copies them from a
  memory map of the checkpoint (`MADV_RANDOM`: one or two pages per missing row; the rows in use stay in reclaimable
  page cache) into shared USM, after the kernel that wrote the ids: no host synchronization, unlike reading them in
  Python (the MTP drafter embeds its tokens too). vLLM's model memory 3.76 -> 2.81 GiB, speed the same within the noise.
  For a table of mostly random rows (the PLE table), use direct I/O instead (above).
- **The SYCL runtime keeps PyTorch's decompressed kernel images** (~1.76 GiB of `libtorch_xpu.so`, private heap, for
  the life of the process). [`../vllm-intel/sycl_image_cache.c`](../vllm-intel/sycl_image_cache.c), preloaded, keeps
  them as memory-mapped cache files with only the device's members (`generic_ir` on Meteor Lake): the engine core
  3657 -> 1776 MiB with `malloc_trim` every 30 s, at the same speed. Allocator thresholds and `SYCL_CACHE_PERSISTENT`
  did not help the memory (the latter saves the first request's compilations, below).
- **Triton's event-less launches leak GPU memory on Intel** (2026-12-08): on drivers newer than the LTS line,
  Triton's launcher submits without a SYCL event, and each launch left 256 bytes of driver buffers forever (Qwen4:
  ~100 KB per token, ~3 GiB per day). The launcher of the LTS line (an event per launch) leaks nothing at the same
  launch time; [`../agx_ai/vllm/intel/ocl.py`](../agx_ai/vllm/intel/ocl.py) selects it. Find such leaks with the
  driver's `drm-total-*` in `/proc/PID/fdinfo` when PyTorch's `memory_reserved` is flat.
- **A model that is not deterministic across prefill chunks needs its own noise floor**: Qwen4-35B-A3B on XPU changed
  10 of 88 retrieval answers (mean KLD 0.028) with another `max-num-batched-tokens` alone, and its FP8 KV cache
  (0.033) was within that; an identical repeat changes as many (15 of 88, mean KLD 0.027; 2026-12-10). Gemma 4 E2B was
  bit-identical.
- **Decoding Qwen4-35B-A3B on Meteor Lake is limited by the host, not the GPU** (2026-12-13, the SSD config): the
  GPU's kernels take ~93 ms of a ~115 ms step, and the engine's main thread is busy all the time. Faster kernels
  alone (split K for the hyper-connections' 272 x 8192 GEMV: 222 -> 92 us) left the step unchanged; fusing small
  kernels into their neighbours (SiLU into the down projection, the gated mean into the up projection: 160 Triton
  launches less) made the in-RAM config ~10 % faster (A/B on an idle laptop, 2 runs each: chat 19.7/19.6 -> 21.8/21.6
  t/s, edits 24.9/24.7 -> 27.3/26.9 t/s); with the experts on the SSD, it was within the noise of the SSD's waits. A
  Triton launch costs the host several times an OpenCL C one (Intel's launcher
  plus Triton's Python). Measure the step without its waits (`AGX_EXPERT_LOG_STEPS`) before and after; a GPU-only
  microbenchmark says nothing about it. Only Triton's launches matter much: removing 84 PyTorch launches per step (a
  `torch.zeros` and two copies in each Gated DeltaNet layer) and replacing 28 Triton launches plus 28 copies with an
  OpenCL C gated RMSNorm were both within the noise.
- **The v2 Level Zero adapter is faster than v1 with batched command lists** (`UR_LOADER_USE_LEVEL_ZERO_V2=1`,
  2026-12-22, xe driver): Qwen4-35B-A3B's decoding steps 100.9 / 96.0 -> 91.6 / 89.5 ms, Gemma 4 26B-A4B 16.9 -> 17.9
  and Qwen3.6 14.4 -> 15.3 t/s in chat, prompts the same. Its batched mode is nearly twice as slow. Details:
  [`../vllm-l14`](../vllm-l14/changelog.md#the-v2-level-zero-adapter-and-the-crash-2026-12-22).
- **Rare crashes at changing places can be the RAM** (2026-12-22, ThinkPad L14): two segfaults of the engine in unrelated
  code were general protection faults, one with a pointer with only bit 63 wrong, and a plain pattern test next to the
  running model found three wrong reads in ~17 TiB (bits 63, 31 and 63, right when read again). Test the RAM, under the
  GPU's load, before looking for a race. `tvm_ffi` replaces the SIGSEGV handlers and raises the signal again, so
  `coredumpctl` shows `SI_TKILL`: the trap number and the fault address are in the signal frame on the crashed thread's
  stack ([`../vllm-l14`](../vllm-l14/changelog.md#the-v2-level-zero-adapter-and-the-crash-2026-12-22)).
- **Several launches per call of the C++ extension** (2026-12-22): by then, the host waited ~20-30 % of a step for the GPU
  (`py-spy --nonblocking --idle`; the default blocking mode hid it), so the two were roughly balanced. The GEMVs, the
  hyper-connection projections and the MoE step with their allocations and launches in one C++ call each instead of
  Python: 1.5-3 times less host time per call (e.g. int4 linear 22 -> 7 us), and ~2 % shorter steps (100.3/99.7 ->
  97.7/98.6 ms) ([`../vllm-l14`](../vllm-l14/changelog.md#the-decoding-steps-launches-in-c-2026-12-22)).
- **A few query rows need a split of the keys within the work-group** (2026-12-22, `qsa.cl`): with a work-group per row
  and KV head, an MTP step kept 16-48 of 512 threads busy. 8 parts of 4 subgroups per work-group, each with its own
  online softmax: 1-3 rows over 2048 keys ~1.0-1.2 -> 0.3 ms per layer, and prompt chunks 105.7 -> 84.5 ms too. After a
  4000-token context a step takes 9 % less time (110.1 -> 99.8 ms), 14.8k prompts 254 -> 269 t/s. Keep a work-group's local
  memory at or below half of an Xe core's 64 KiB, or only one fits
  ([`../vllm-l14`](../vllm-l14/changelog.md#the-sparse-attention-split-over-more-threads-2026-12-22)).
- **Compare kernel variants within one running server** (2026-12-22): a thread that switches the modules' globals between
  the chats, with the arms in turns, resolved differences below 1 % (quartiles +-1.5 ms of a ~100 ms step), where two starts 20 minutes
  apart differed by up to 5 % either way. And compare the draft acceptance over many texts: a single seeded chat
  lost 5 points from a rounding difference alone.
- **An OpenCL C `hc_combine_norm` crashed the engine, perhaps because of the laptop's RAM** (2026-12-13,
  batched command lists; see the wrong reads above, found only on 2026-12-22): with the
  fused hyper-connection projections, it gave a gather assertion or a segfault in `urEnqueueKernelLaunch` in 2 of 2
  benchmarks on a busy, hot laptop, although it was exact in every call; alone, the fused projections alone, or with a
  host wait every 256 launches, no crash in one benchmark each. The same code ran 3 of 3 benchmarks without a crash on
  the idle laptop (1-3 % faster): the crash depends on timing. Run full benchmarks, also under load, after changing
  which kernels a step launches. On 2026-12-14, other exact OpenCL C kernels in place of Triton's (Qwen4's QSA stores,
  group compression and mrope, ~66 launches, and the conv1d of MTP steps fused into `gdn.cl`, 28) gave the same
  gather assertion while decoding in 1 of 6 benchmarks, and the image's Triton kernels none in 10+; two busy loops on
  the CPU did not provoke it (combine kernel, 2 benchmarks). On 2026-12-16 it did not come back in two 45-minute runs
  with all of these kernels, nor in a stress test of the queue, and a trace showed no difference between Triton's and
  OpenCL C launches for the runtime, and the engine also died once in a benchmark's chats without them, so they are
  probably not the cause ([details](../vllm-l14/changelog.md#the-crash-not-reproduced-2026-12-16)). They stay off for now.
- **Benchmarks with a seed do not use vLLM's fused XPU sampler** (2026-12-16): it does not take requests with a seed, and
  vLLM then sorts the whole vocabulary of every row and scatters it back for top-k and top-p: 6.55 ms per step for 3 x
  248,320 logits on Meteor Lake. `topk()` for the top-k, and the top-p among those, takes 1.57 ms: chat 21.1 -> 22.0 t/s
  in RAM ([`xpu_sampler.py`](../agx_ai/vllm/intel/xpu_sampler.py)).
- **`SYCL_CACHE_PERSISTENT=1`** (with `SYCL_CACHE_DIR` in the cache volume) saves the compilation of PyTorch's SYCL
  kernels on the first request after each start: Qwen4-35B-A3B 124.6 -> 11.6 s for 100 tokens (~1.1 GB on disk).
- **Cooling and other programs move a thin laptop's results more than kernels do** (ThinkPad L14 Gen 5, 2026-12-13):
  the same code gave chat 9.5 t/s with desktop apps busy and the firmware's fan curve (~2000-2300 RPM, the CPU at
  98 °C), and 14.5 t/s idle with `thinkfan` running the fan at full speed from 80 °C (the CPU 81 °C on average, the
  GPU then held by its power limit). Benchmark A/B arms alternately on an idle machine, and log the temperature, fan
  and throttle reasons ([`../vllm-l14`](../vllm-l14/changelog.md#cpu-and-gpu-time-of-the-ssd-config-2026-12-13)).
- **The NPU (3720) does not help vLLM on Meteor Lake**: 1-1.9 TFLOPS FP16 and 0.6-2.3 TOPS int4 against 2.3-2.7 TOPS
  of the iGPU's DP4A, on the same memory bandwidth, with fixed shapes and a second copy of the weights.

## vLLM or llama.cpp?

- **vLLM won:** Gemma 4 E4B on the T550 (4 GB, no usable tensor cores) with the CUDA-core kernels of `v0.34.patch`
  (chat +23 %, prompt processing 2.7x with the fast prefill of the KV-shared layers, the same context), Gemma 4 E2B
  there (chat +23 %, prompt processing 2.3-2.8x, the same context), Gemma 4 26B-A4B with its experts in RAM on the T550 (CPU
  experts for decode, async scheduling: chat 16.3-17.0 vs. 6.2-7.9 t/s; prompt processing 4x; 86k vs. 74k tokens),
  generation on the 2 GB MX150 (Pascal; 26B-A4B with CPU experts: 11.1 vs. 7.4 t/s, chat 10.1 vs. 5.4; E2B with MTP:
  chat 33.6 vs. 26.6 t/s, twice the context and, with fast prefill, as fast prompts; Qwen3.6-35B-A3B with CPU
  experts: chat 13.0-13.1 vs. 7.2 t/s, prompts 1.0-1.25x, the same 24576 tokens; Qwen4-35B-A3B with the KV cache in RAM:
  chat 13.0 vs. 5.7-5.9 t/s, prompts 104-108 vs. 60 t/s, 131072 vs. 41984 tokens, llama.cpp without the CPU's
  temperature limit), Qwen3.8-27B on the RTX 3090 (+52 % context, 65-155 % faster tg; hyperqwen faster still), throughput
  and concurrency on 2x A4000 (PaperQA2 2.2-2.5x), Qwen3.8-Flash-Next (pp 2.4-2.8x, flat tg, video), returning
  conversations (CPU KV offloading), Qwen4-35B-A3B on the RTX 3090 (chat 205 vs 103 t/s, prompts 7300-7980 vs
  1750-2440 t/s, 129024 vs 262144 tokens of context; with 262144 tokens too, chat 188 t/s, prompts 7260-8060 t/s,
  with experts on the Radeon VII; and 1048576 tokens, chat 166-171 t/s, prompts 7590-8230 t/s), and since 2026-12-10
  (llama.cpp won all three before) Gemma 4 31B on the RTX 3090 (chat 114-135 vs 73 t/s, edits 181 vs 96, prompts 1.14-1.3x,
  76800 vs 60416 tokens), Gemma 4 26B-A4B there (chat 350 vs 240 t/s, 262144 vs 159744 tokens) and on the Radeon VII (chat
  177 vs 125 t/s, 128 vs 80 t/s at 36.5k tokens, prompts 1.12x, 131072 vs 86016 tokens).
- **llama.cpp won:** Gemma 4 26B-A4B on the RTX 3070 (CPU expert kernels),
  long prompts with Qwen on the Radeon VII, 26B-A4B's prompt processing on the MX150 (Pascal; 83 vs. 78 t/s at 4k
  tokens; E2B's is even since vLLM's fast prefill of the KV-shared layers, 642-677 vs. 658 t/s) and 26B-A4B's context
  there (26624 vs. 16384 tokens), CPU-only machines (on the Frame's Arm CPU, llama.cpp on the GPU fits 64k instead of
  49k tokens of context of Gemma 4 E4B in 6.4 instead of 8.4-8.7 GiB, both with the vision and audio towers; but since
  2026-12-01 vLLM with MTP and its prompts on the GPU chats faster, 15.9 vs 14.1 t/s, and processes long prompts
  faster, 173 vs 133 t/s at 16k tokens).
- **The Meteor Lake iGPU (Xe-LPG, no XMX; ThinkPad L14 Gen 5): vLLM won** with the OpenCL C kernels of
  [`../vllm-intel`](../vllm-intel/README.md) (vLLM with the xe driver, the others only measured with i915, which is
  slower for vLLM): Gemma 4 E4B chat 16.2 vs. 7.9 t/s (llama.cpp Vulkan) and 12.9 t/s (OpenVINO on the iGPU), prompts
  227 vs. 275-288 and 149 t/s; 26B-A4B chat 15.0 vs. 8.1-8.9 t/s (llama.cpp) and 8.0 t/s (OpenVINO on the CPU),
  prompts 244 vs. 125-129 and 35 t/s; Qwen3.6-35B-A3B chat 14.6 vs. 9.4-9.8 t/s and prompts 311-326 vs. 28 t/s
  (OpenVINO on the CPU). All with the models' full contexts. Qwen4-35B-A3B (chat 17.4 t/s with MTP, prompts 195 t/s at
  6.4k) was not compared there.
- Recurring reasons vLLM loses: ~1-1.35 GiB of runtime overhead on 16 GB cards, Triton attention scaling worse with
  the context on GPUs without tensor cores (fixed for the T550 by the CUDA-core attention kernel of `v0.34.patch`),
  page padding of sliding-window models, and the MTP drafter not fitting.
  llama.cpp also starts in ~15 s and unloads when idle; vLLM holds its VRAM and starts in 1.5-7 min.
- **Embeddings on the CPU (Threadripper 3970X):** vLLM was 2x faster than llama.cpp for EmbeddingGemma 2 and 1.5x for
  Qwen3-Embedding-0.6B, but 1.7x slower for Qwen3-Embedding-4B, where llama.cpp's Q6_K kernels beat vLLM's FP32 (no
  BF16 on Zen 2). The compute-bound small models favor vLLM's batching, larger ones llama.cpp's quantized kernels.

## Methodology

- Test servers: [`../agx_ai/benchmark/vllm/test_server.py`](../agx_ai/benchmark/vllm/test_server.py) `IMAGE CONFIG ENV [PORT] -- args`
  with the production container stopped (`GPUS`, `DOCKER_ARGS`, `CACHE_VOLUME` to reuse the compile caches); it
  prints the KV cache size, the maximum concurrency and the VRAM.
- Speed: `bench_http.py --tests generation prompt chat depth edit concurrency --server-config <yaml>`
  (vLLM is detected; timing from the stream, `cache_salt` against prefix-cache hits, draft acceptance from
  `/metrics`).
- Quality: `quality_http.py --tests retrieval --logprobs N --reference <label>` with speculative decoding
  off, against a noise floor from a lossless change (e.g. `max-num-batched-tokens` 2048 -> 1024: KL 0.0020).
- A single run varies ±5-10 % (chat ±10 %): repeat, and call smaller differences noise.
- **On a laptop, log the battery's charge too** (T550, 2026-12-29): under load, it drew more than its charger supplied (shared with another
  device), so the battery fell from 54 to 11 Wh in 8.5 hours of benchmarks although it was plugged in. In the last runs, Gemma 4
  E2B's chat was 54-57 instead of 80-83 t/s with the same images, while its prompts were as fast (2820 t/s), which looked
  like a regression of the new image. In Windows: `(Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus).RemainingCapacity`.
- **A new image's first runs in an empty compile cache are not comparable** (2026-12-12, vLLM v0.34.0 -> v0.35.0 on the
  T550): Triton compiles kernels during the first requests (the log's `JIT compilation during inference` warnings), which
  made Qwen4-35B-A3B's chat 7.5 instead of 15.0 t/s and a 26B-A4B image 10.4 instead of 6.0 s. Benchmark a second
  start of the new image, or warm up every test (also an image) before measuring.
- **Host overhead: Nsight Systems, not the torch profiler** (2026-12-09, Qwen4-35B-A3B on the RTX 3090): the torch
  profiler's Python stacks slowed the CPU so much that the GPU seemed to wait for it 26 % of a decode step (1.4 ms per
  `cudaGraphLaunch`). With `nsys launch --trace=cuda,nvtx,osrt --cuda-graph-trace=graph` around `vllm` in the
  container (a wrapper script earlier in `PATH`, e.g. `/usr/local/sbin/vllm`, and `/opt/nvidia/nsight-systems`
  mounted) and `nsys start --sample=none --cpuctxsw=none` / `nsys stop` around one request, the launch took 88 µs and
  the GPU waited 1.2 % of the step: async scheduling hides the rest. Sum the GPU's idle time from the exported SQLite
  (`nsys export --type sqlite`: the union of the `KERNEL`, `MEMCPY`, `MEMSET` and `GRAPH_TRACE` intervals).
- Comment every YAML key with the measured reason, record rejected variants and a "not tried" list, keep the summary
  table at the start of the README (with the llama.cpp comparison), and store the results in `../benchmark/results/`.
