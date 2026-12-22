# Prompt processing on the GPU (Vulkan GEMMs and attention)

vLLM has no backend for the Adreno 750, so [../](../README.md) runs Gemma 4 E4B on the CPU. Prompt processing on the
CPU is compute-bound: KleidiAI's int4 x int8 GEMMs (`_dyn_quant_matmul_4bit`) run at ~0.74 TOPS with the 5 big cores
and take ~70 % of a prompt chunk. This extension runs those GEMMs on the GPU through Vulkan instead, and since
2026-12-01 also the attention of prompt chunks in the layers without a sliding window
([Attention](#attention-2026-12-01)). Everything else (the sliding-window attention, norms, activations, the
per-layer embeddings, sampling and all of decoding) stays on the CPU.
Enabled with `VLLM_FRAME_VK=1` and the GPU in the container (`AddDevice=/dev/dri`, `GroupAdd=keep-groups`, see
[../vllm.container](../vllm.container)).

## How it works

- **One copy of the weights.** The Adreno shares the LPDDR5X with the CPU, and Turnip has a memory type that is
  host-visible, coherent and cached. [compressed_tensors_w4a8_int.py](../vllm-cpu.patch) moves each linear weight,
  packed by KleidiAI, into such a Vulkan buffer (`torch.ops.frame_vk.adopt`) and hands vLLM a tensor over the mapped
  memory. The CPU reads it as fast as ordinary memory (43 vs 41 GB/s in a read test), so decoding is unchanged, and no
  memory is spent on a second copy (2.1 GiB of weights; the lm_head, 0.35 GiB, is above Turnip's 128 MiB
  `maxStorageBufferRange` and stays CPU-only, which is fine as prompts need it only for the last token).
- **The shader reads KleidiAI's layout** (`qsi4c32p8x8`: signed int4, a bf16 scale per 32 values, blocks of 8 rows,
  and per row the sum of scale x values), see [gemm_q4.comp](gemm_q4.comp).
- **int8 dot products.** The activations are quantized per token to uint8 with a zero point (asymmetric, the range
  from min(x, 0) to max(x, 0) in 255 steps, as KleidiAI quantizes them; until 2026-12-03 symmetric int8 with an
  offset of 128, see [below](#pipelined-prompt-chunks-asymmetric-activations-and-faster-attention-2026-12-03)). The
  GEMM multiplies them with the sign-extended int4 weights by `dotPacked4x8EXT(int, uint)` (SPIR-V `OpSUDot`): Turnip
  accelerates the *mixed-signedness* 4x8-bit dot product on the A750 (the signed one was slower, see below), and
  llama.cpp's int8 shaders were 2.4x faster than its fp16 ones on this GPU
  ([../../llama-cpp-frame](../../llama-cpp-frame/README.md)). The zero point z is removed exactly with KleidiAI's row
  sums: `y = sx * (sum_g scale_g * dot_g - z * rowsum)`.
- **Per call** ([frame_vk.cpp](frame_vk.cpp), `torch.ops.frame_vk.linear`, called by vLLM's
  `Dynamic4bitLinearKernel`): with at least `FRAME_VK_MIN_TOKENS` (default 128) rows, the CPU quantizes the
  activations straight into Vulkan memory (a quarter of the bytes of copying them), submits the GEMM, and the GPU
  writes the result into a pooled Vulkan buffer that becomes the returned tensor (no copy back). Meanwhile, KleidiAI
  computes the last `FRAME_VK_CPU_SHARE` percent of the rows on the CPU. Fewer rows, such as decoding, go to KleidiAI
  alone; since 2026-12-05, batches of 5 or more rows (the verification of 4 or more drafted tokens) with its
  micro-kernel in blocks of columns ([below](#longer-drafts-on-the-cpu-and-openmp-2026-12-05)). The op is opaque to `torch.compile`, so the choice is made at run time. It takes and returns float32 like
  KleidiAI's groupwise kernel, so that `torch.compile` fuses the conversions from and to bf16 into the neighboring
  kernels.
- **Build:** [build.sh](build.sh) compiles the shader with glslang >= 15 and embeds the SPIR-V in the extension
  (`vllm/_C_frame_vk.abi3.so`). The [Dockerfile](../Dockerfile) builds glslang 16, libdrm 2.4.124 and Turnip (the Mesa
  commit of [../../llama-cpp-frame](../../llama-cpp-frame)) on the vLLM image (Ubuntu 22.04), whose own glslang (11),
  libdrm (2.4.113) and Mesa are too old. The image grows by ~20 MB. Ubuntu 22.04's Vulkan loader (1.3.204) needs
  `VK_ICD_FILENAMES` rather than `VK_DRIVER_FILES`. `FRAME_VK_DEBUG=1` logs the adopted weights and the path of the
  first calls.

**Pitfalls on the way:**
- vLLM's `replace_parameter` copies a new tensor that is smaller than the loaded one into the parameter's existing
  storage (so that weights can be reloaded): adopting the weight before it moved it straight back to ordinary memory,
  and every GEMM ran on the CPU (no speedup at all). The weights are adopted after it, where
  `compressed_tensors_w4a8_int.py` already gave them a storage of their own.
- Converting the activations from and to bf16 inside the op cost ~15 us per call (allocation and dispatch of tiny
  tensors), ~250 calls per token: generation was 3-4 % slower (9.9 vs 10.2 t/s) until the conversions moved to Python,
  where `torch.compile` fuses them as in vLLM's own path. Reading the weights from Vulkan memory costs nothing
  (KleidiAI's GEMV over 48 different 10240 x 2560 matrices: 365 vs 366 us).
- `torch.compile` traced into the library loading (`torch.ops.load_library` is marked as not traceable): the library
  is loaded while processing the weights, and `apply_weights` only checks a module-level flag.

## Measurements (2026-11-30)

### The GEMMs alone

[test_frame_vk.py](test_frame_vk.py) in the image, random weights, 5 threads on CPUs 3-7 for KleidiAI (first version,
with the activations converted from bf16 and quantized by a shader). Relative error against an exact float product
(both quantize the activations to int8 per token):

| E4B layer (N x K), 1024 tokens | GPU | CPU (KleidiAI) | GPU error | CPU error |
|---|---|---|---|---|
| gate + up (20480 x 2560) | 47.0 ms | 154.4 ms | 0.84 % | 0.81 % |
| down (2560 x 10240) | 27.7 ms | 76.7 ms | 0.92 % | 0.90 % |
| q, k, v (3072 x 2560) | 7.6 ms | 23.2 ms | 0.86 % | 0.82 % |
| o (2560 x 2048) | 7.9 ms | 16.1 ms | 0.82 % | 0.80 % |
| per-layer input gate (256 x 2560) | 1.8 ms | 2.8 ms | 0.87 % | 0.82 % |

That is 2.0-2.3 TOPS on the GPU, ~3x KleidiAI. Each GPU call has ~1 ms of fixed cost (submission, fence, copies), so
below ~128 tokens the CPU is as fast or faster (gate + up: 6 vs 20 ms at 128 tokens, 11 vs 10 ms at 64).

**The shader**, tuned in a standalone benchmark (gate + up, 1024 tokens): fp16 math with the int4 values dequantized
in shared memory reached only 0.5-0.7 TOPS (slower than the CPU); int8 dot products 1.4-1.9 TOPS depending on the tile;
uvec4 global loads +12 %; loading the next group into registers while computing the current one, with tiles of
128 tokens x 64 outputs and 16 x 4 per thread (256 threads), 2.1-2.4 TOPS. Two groups per shared-memory stage were
slower, and so were larger or smaller tiles.

### In vLLM

See [../README.md](../changelog.md#prompt-processing-on-the-gpu-2026-12-01): with 20 % of the rows on the CPU
(`FRAME_VK_CPU_SHARE`, default 20), prompts of 2048 tokens 185 vs 69 t/s on the CPU, 16k tokens 149 vs 63 t/s, 40k
tokens 116 vs 57 t/s; generation and memory unchanged; KL divergence 0.0027 against the CPU path (noise floor 0.0021).

## Attention (2026-12-01)

At long contexts, the attention of a prompt chunk takes a large part of it on the CPU: 0.9 s per layer without a
sliding window for 1024 tokens at 47k tokens of context with vLLM's int8 kernel ([../cpu_attn_quant](../cpu_attn_quant/README.md)),
7 such layers per chunk. `torch.ops.frame_vk.attention` computes it on the GPU, over the same int8 KV cache:

- **The KV cache in Vulkan memory.** vllm-cpu.patch allocates vLLM's KV cache (`_allocate_kv_cache_buffer`, one
  buffer for all layers, 0.5 GiB) with `torch.ops.frame_vk.kv_buffer`: host-visible, cached memory as for the
  weights, so the CPU writes and decodes as before (the same speed), and the GPU reads it. It is larger than
  `maxStorageBufferRange` (128 MiB), so the shaders read it through buffer device addresses: the CPU passes the
  address of each group of 16 keys (from the block table) of the sequence.
- **Int8 dot products, as on the CPU.** The queries are quantized per row (token and head) to int8 by the CPU (until
  2026-12-03 stored with an offset of 128, since then signed with the row sum, the keys getting the offset instead); the int8 keys and values are read in the layout of
  the CPU kernel (groups of 16 tokens with their scales). Four passes per part of the query tokens:
  1. [attn_qk.comp](attn_qk.comp): Q @ K^T, with the softmax of each tile of 64 keys in the registers: the
     probabilities relative to the tile maximum, times the V scales, quantized to uint8 per 32 keys like the CPU
     kernel's, and the tile maximum and sum. The fp32 logits never go to memory.
  2. [attn_norm.comp](attn_norm.comp): the row maximum from the tile maxima, the scales of the tiles rescaled to it,
     and the normalizer.
  3. [attn_pv.comp](attn_pv.comp): P @ V with uint8 x int8 dot products, the keys split into parts at long contexts so
     that the GPU has enough workgroups.
  4. [attn_out.comp](attn_out.comp): the parts summed, normalized and written as bf16 in vLLM's layout.

  The query tokens of a chunk are processed in parts whose uint8 probabilities fit in 96 MiB
  (`FRAME_VK_ATTN_SCRATCH_MB`): all 1024 at 2k tokens of context, 224 at 47k.
- **The CPU at the same time.** The CPU kernel computes the last `FRAME_VK_ATTN_CPU_SHARE` (default 30) percent of
  the tokens of the chunk while the GPU computes the others (`attention(..., async=True)`, then `attention_wait()`).
- **Which layers:** the 7 layers without a sliding window, for chunks of at least 128 tokens
  (`FRAME_VK_ATTN_MIN_TOKENS`). The 35 sliding-window layers (512 tokens) attend to at most ~1.5k keys, where the
  CPU is as fast (1024 tokens: 6.9 ms on the CPU, 13.5 ms on the GPU, 7.6 ms with 30 % on the CPU).

[test_frame_vk_attn.py](test_frame_vk_attn.py) in the image, a chunk of 1024 tokens of E4B (8 query heads, 2 KV heads,
head size 512, no window), the CPU kernel with 5 threads on CPUs 3-7:

| Context | CPU (int8 kernel) | GPU | GPU, 20 % on the CPU | GPU, 30 % on the CPU | GPU, 40 % on the CPU |
|---|---|---|---|---|---|
| 2048 tokens | 25.1 ms | 27.5 ms | 17.6 ms | 15.3 ms | 13.5 ms |
| 16384 tokens | 291 ms | 189 ms | 137 ms | 118 ms | 121 ms |
| 47104 tokens | 933 ms | 492 ms | 391 ms | 343 ms | 397 ms |

The relative RMS error against fp32 attention of the int8-rounded keys and values: 1.3-1.5 % on the GPU, 1.3-1.7 % on
the CPU (head sizes 256 and 512, 130-1024 query tokens, 700-8000 tokens of context, with and without a window). With
the GPU timestamps, at 47k tokens Q @ K^T takes 290 ms (~1.4 TOPS) and P @ V 193 ms (~2 TOPS); the GEMMs reach 2.0-2.3.

**On the way:**
- The first version wrote the fp32 logits to memory and computed the softmax in a separate pass: 612 ms at 47k
  tokens (with the uint8 probabilities in memory instead: 492 ms). Its logits limited the query tokens per pass, too.
- Q @ K^T stayed at ~1.4 TOPS. Not faster: 4 x 16 outputs per thread with the reductions by subgroup shuffles
  (305 ms), 4 key tiles per workgroup with the loads running ahead across them (325 ms), the grid ordered by key
  tiles, the KV cache bound as a storage buffer instead of read by address, the reductions in shared memory or by
  clustered subgroup operations (all ~290 ms). Without its softmax, the loop alone takes 255 ms, although its
  instructions are as dense as those of P @ V.

## Double-buffered shared memory, and what did not help (2026-12-01)

- **Two shared-memory stages** in [gemm_q4.comp](gemm_q4.comp), [attn_qk.comp](attn_qk.comp) and
  [attn_pv.comp](attn_pv.comp): each group (or stage of 32 dims or keys) is written into the other half of the shared
  memory, so one barrier per stage suffices instead of two. The down projection (2560 x 10240, 1024 tokens) 31.5-33.8
  instead of 36.7-37.2 ms, the other GEMMs the same or slightly faster; the attention at 47k tokens of context 334
  instead of 343 ms (with the CPU share). In the server, prompts 2-4 % faster (see
  [../README.md](../changelog.md#prompt-processing-and-smaller-questions-again-2026-12-01)).
- **Signed int8 x int8 dot products** in Q @ K^T (`dotPacked4x8EXT(int, int)`, as a test with the offset still in
  place): 2-25 % slower than the mixed-signedness ones with this Turnip (Mesa main of 2026-11-25), so removing the
  offset and the key sums would not pay.
- **The small layers on the CPU** (`N x K` below 2^20): in [test_frame_vk.py](test_frame_vk.py) the GPU and KleidiAI
  were within the noise of each other for the per-layer input gate and projection (2.3-3.4 vs 2.3-2.9 ms and 1.4-2.8 vs
  2.1-2.7 ms for 1024 tokens), and in the server the GPU was faster (195 vs 191-192 t/s). They stay on the GPU.
- **Prefill chunks of 512 or 2048 tokens:** both slower than 1024 in the server (see
  [../config.yaml](../config.yaml)).

## Pipelined prompt chunks, asymmetric activations and faster attention (2026-12-03)

**Several jobs in flight.** [frame_vk.cpp](frame_vk.cpp) now has 4 command buffers (slots), each with its own fence
and the buffers that the CPU writes for its job (quantized activations, queries, key addresses); the buffers that only
the GPU uses are shared, and each command buffer starts with a barrier after the shader writes of the ones before it.
`linear_submit()` and `attention_submit()` start a job and return a ticket, `linear_result()` and `wait()` collect it.
[frame_prefill.py](../../agx_ai/vllm/frame/frame_prefill.py) uses them to pipeline the two halves of a prompt chunk
over the CPU and the GPU (see [../README.md](../changelog.md#pipelined-prompt-chunks-2026-12-03)). The synchronous
`linear()` and `attention()` use the same slots.

**Where a chunk's time went** (`FRAME_VK_STATS=150`, 1024 tokens of a 2048-token prompt, before the pipelining): of
3.14 s, the GEMMs on the GPU with 20 % of the rows on the CPU 1.8 s, quantizing their activations 0.27 s, the rest
of the CPU's work (norms, activations, RoPE, the sliding-window attention, the KV cache writes) 1.06 s; the GPU was
idle for ~1.3 s.

**Asymmetric int8 activations.** With the pipelining, all rows of a GEMM run on the GPU (a CPU share of 10 or 20 %
was not faster: the GPU then reads memory more slowly by as much as the CPU computes). The KL divergence of the
prompts then doubled (0.0045 against the regular prefill, 6 flipped top tokens; noise floor 0.0021 and 1-2):
`quantize_rows` quantized the activations symmetrically (absmax / 127), KleidiAI asymmetrically (its `qai8dx`: the
range from min(x, 0) to max(x, 0) in 255 steps, with a zero point), which loses less of the range of skewed rows
such as the GELU outputs. Now the GPU does the same: the zero point replaces the offset of 128 in the shader's
correction with the row sums, at the same speed, and the errors of [test_frame_vk.py](test_frame_vk.py) against an
exact product are those of KleidiAI to four digits (e.g. gate + up 0.80 % for both, before 0.84 vs 0.80 %).

**Q @ K^T** (47k tokens of context, 1024 query tokens, GPU only; timed with the other passes skipped): 310 ms, of
which the loop alone (without its softmax epilogue) 157 ms, i.e. 2.5 TOPS, as fast as the GEMMs. The epilogue was the
slow part, and in it the three clustered subgroup reductions per row (the tile maximum, the sum and the maximum per
32 keys over the 16 threads of a row): without them (wrong results) 212 ms; without the writes of the probabilities
or the loads of the K and V scales, no faster. Each thread reduced its 16 rows one by one, 16 x log2(16) shuffles per
reduction. Now the reductions are transposed: at each shuffle step a thread keeps half of its rows and takes the
partner's values of them, so that after 4 steps thread `tn` holds row `tn` (15 shuffles per reduction instead of
64), and the row maxima go back to the threads through shared memory. Q @ K^T 235 instead of 310 ms, the whole
attention without a CPU share 436 instead of 508 ms at 47k tokens (16k: 167 instead of 190 ms), with the same errors
in [test_frame_vk_attn.py](test_frame_vk_attn.py).

Not faster: the queries as signed int8 with their row sums and the keys with the offset of 128 (flipping their sign
bits when they go to shared memory), which removes the key-sum dot products (4 of 68 per step) from the loop: within
the noise (kept, as it is not slower).

**The lm_head on the GPU** ([gemv_q4.comp](gemv_q4.comp), `FRAME_VK_GEMV_MIN_MB=64`, off by default): the lm_head
(0.38 GB) is larger than `maxStorageBufferRange`, so it is adopted with a device address, and a GEMV shader for up to
4 rows computes 70 % of its rows while KleidiAI computes the rest. Alone ([test_frame_vk_gemv.py](test_frame_vk_gemv.py)),
3 rows took 7.2 instead of 9.5 ms (the GPU alone reads the weights at ~55 GB/s, the CPU cluster at ~40 GB/s, both
together not much faster than the GPU). In the server, the logits of a speculative step took 21 ms instead of 12 ms
with KleidiAI alone: between the decoding steps the GPU idles at its lowest clock (231 of 903 MHz; the devfreq
governor is `simple_ondemand`, and its settings need root).

## bf16 outputs, P @ V and the lm_head again (2026-12-03)

**bf16 outputs.** `gemm_q4.comp` built with `-DOUT_BF16` (`linear_submit(..., out_bf16=True)`) writes its outputs as
bf16, rounded to nearest even as PyTorch converts the float32 ones, so the pipelined prefill gets the same values
([test_frame_vk.py](test_frame_vk.py) checks that they are equal) in half the memory; every stage of
[frame_prefill.py](../../agx_ai/vllm/frame/frame_prefill.py) converted them to bf16 anyway. The GEMMs are as fast or
slightly faster (512 rows: the qkv projection 5.6 vs 6.1 ms, the rest within 0.1 ms). With the intermediate tensors
released as soon as they are used (see [../README.md](../changelog.md#memory-of-the-pipelined-prompts-2026-12-03)), the
Vulkan buffers of a chunk's work (the outputs, the quantized activations of the 4 slots and the attention's scratch)
peak at 230 MiB at 47k tokens of context (`FRAME_VK_PIPELINE_STATS=1` logs it).

**P @ V** (47k tokens of context, 512 query tokens as in a half chunk, GPU only): of the attention's 213 ms, P @ V
takes ~93 ms (~2.1 TOPS, as the GEMMs) and Q @ K^T ~110 ms (timed with the other pass skipped). The tile of
`attn_pv.comp` is now set by `BM`, `BN`, `TM` and `TN` (with `kPvBM` and `kPvBN` in frame_vk.cpp), but none was faster
than 128 x 64 with 16 x 4 per thread (213 ms): 64 x 64 and 8 x 8 207 ms, 128 x 64 and 8 x 8 211 ms, 64 x 128 and 8 x 8
216 ms, 128 x 128 and 8 x 8 222 ms, 256 x 64 and 16 x 4 238 ms; 128 accumulators per thread (16 x 8 or 8 x 16) spill
registers: 650-700 ms. `dotPacked4x8AccSatEXT` instead of a dot product and an addition: as fast. The scratch of the
probabilities (`FRAME_VK_ATTN_SCRATCH_MB`, which sets how many query tokens a pass holds) is a trade-off: 192 MB
201 ms, 96 MB (the default) 212 ms, 48 MB 229 ms; kept at 96.

**The lm_head on the GPU, with idle gaps** ([test_frame_vk_gemv.py](test_frame_vk_gemv.py), 3 rows, GPU and CPU
together vs KleidiAI alone): back to back 7.1 vs 9.7 ms; with 30 ms of idle before each call 10.3 vs 13.4 ms; with 60
or 120 ms (as between the speculative steps of the server) 17 vs 16-17 ms. The GPU's runtime PM suspends it 66 ms
after its last job (`autosuspend_delay_ms`), and it resumes at its lowest clock (231 MHz). KleidiAI alone is slower
after idle gaps too (the memory bus scales its clock as well), which is why the server measured 12 ms per step.
[../gpu_power.sh](../gpu_power.sh) (as root) raises the GPU's minimum clock (default 578 MHz) and the autosuspend
delay (500 ms), and `--restore` resets both; with it and `FRAME_VK_GEMV_MIN_MB=64` (a commented-out line in
[../vllm.container](../vllm.container)), the lm_head may save ~2-3 ms per step. Measured on 2026-12-04: alone 10.2-10.5 vs 16-17 ms after idle gaps, but in
the server with 3 drafted tokens (4 rows) 1-3 % slower ([../README.md](../changelog.md#the-lm_head-on-the-gpu-2026-12-03)).
A GEMV of the gate and up projections (4 rows, 24 matrices from DRAM) with the clock raised: GPU alone 1.00 ms
(30 GB/s), with 30 / 45 % of the rows on the CPU 0.75 / 0.66 ms, KleidiAI alone 0.63-0.65 ms (45-47 GB/s).

## A fused attention? (2026-12-04)

An upper bound of what a fused attention (the probabilities kept on the chip instead of written as uint8 and read
D / BN = 8 times by P @ V) could save, with [test_frame_vk_attn.py](test_frame_vk_attn.py) (512 query tokens, GPU
only): P @ V with the probabilities taken from registers instead of memory, 196-201 instead of 208-214 ms at 47k
tokens of context (16k: 73-74 vs 80 ms); additionally without their writes in Q @ K^T and without the passes 2 and 4
(wrong results), 201 ms (74 ms). The memory traffic costs only 4-8 %, as both passes already run at ~2 TOPS. With head
size 512, a fused shader would have to keep the output accumulator (rows x 512 floats) in the registers or the 32 KiB
of shared memory (Turnip on the Adreno 750 has no cooperative matrices), so far fewer rows per workgroup: more reads
of K and V and less efficient tiles. Not pursued; instead the CPU computes 25 % of the query tokens in the pipelined
prefill (see [../README.md](../changelog.md#attention-of-prompts-again-2026-12-04)).

## Longer drafts on the CPU, and OpenMP (2026-12-05)

**The verification of 5-8 rows.** `linear()` now multiplies batches of `FRAME_VK_KAI_MIN_ROWS` (default 5; 0 turns
it off) to `FRAME_VK_MIN_TOKENS` rows on the CPU with KleidiAI's GEMM micro-kernel directly (`kai_rows()`, the same
`qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm` that PyTorch's `_dyn_quant_matmul_4bit` uses for more than one row, so the
results are identical). PyTorch gives each thread an equal share of the columns, and the micro-kernel loops over the
rows in tiles of 4 outside the columns, so each thread's share of the weight comes from DRAM again for every 4 rows.
`kai_rows()` hands out blocks of 32 columns (~46 KiB of E4B's weights) from a shared counter: a block stays in the
cache for all row tiles, and the X4 takes more blocks than the A720s. The 4 GEMMs of a layer of E4B (24 copies, from
DRAM, 5 threads):

| Rows | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| PyTorch, ms | 1.58-1.61 | 1.54-1.59 | 1.52-1.65 | 1.47-1.73 | 2.88-2.95 | 2.85-2.99 | 3.09-3.12 |
| `kai_rows()`, ms | 1.38-1.68 | 1.58-1.64 | 1.64-1.74 | 1.42-1.62 | 2.35-2.41 | 2.19-2.29 | 2.20-2.22 |

Beyond that the micro-kernel is bound by its arithmetic, not by the memory: with one weight in the cache (2560 x 2560),
4 rows take 73 us, 8 rows 153 us, 16 rows 301 us (~350 GMAC/s on the 5 big cores; the A720s have two 128-bit vector
pipes). So 8 rows can never cost as little as 4; static shares of the columns (`at::parallel_for` over the blocks)
and blocks of 16-128 columns were 2.5-2.6 ms for 8 rows.

**OpenMP.** [build.sh](build.sh) compiled the extension without `-fopenmp`, and `at::parallel_for` is inlined from
ATen's headers, so it ran on one thread: `quantize_rows()`, the int8 activations of every GEMM on the GPU (and
`kai_rows()` was 5x slower than PyTorch in a first build without it). With `-fopenmp` (the GOMP symbols resolved by PyTorch's libgomp, as for
`_C_cpu_attn_quant`), prompts are 3-4 % faster: 2048 tokens 423 vs 408 t/s, 16k 394 vs 381 t/s, the edit test's
prompt 412 vs 396 t/s (one run each with 3 drafted tokens; generation unchanged).

## Headroom of the kernels (2026-12-05)

Peaks measured with tight loops of independent instructions: `smmla` ~123 GMAC/s per A720 and ~170 on the X4 (~660 on
the 5 big cores), `sdot` half of that; the Adreno 750 ~6.0 TOPS of `dotPacked4x8EXT(int, uint)` (2 ops per MAC, a
standalone Vulkan program, 32 dot products per loop iteration; 5.0 with 8; ~9.5 with the right registers, see
[below](#the-gemm-shader-again-2026-12-10)).

- **KleidiAI's int4 GEMM** (5-8 rows; 1-4 rows are bound by DRAM) reaches ~350 GMAC/s with the weights in the cache,
  ~53 % of the `smmla` peak. Per tile of 4 rows x 8 columns x 32 values its loop issues 32 `smmla` and ~50 other
  vector instructions (16 to unpack the int4 values, 8 `uzp`, 8 `scvtf`, 8 `fmla`, 8 zeroings); the A720s have two
  vector pipes, so the overhead sets the speed. [kai8.h](kai8.h) (2026-12-06), tiles of 8 rows x 4 columns that
  unpack each weight once for 8 rows and apply the scales in the interleaved layout of `smmla` (no `uzp`), issues 68
  instead of 82 vector instructions per 1024 multiply-adds with bit-identical results (the same int32 sums, `scvtf`
  and `fmla` per group, in the same order; checked for 1-100 rows). `kai_rows()` uses it for 5 or more rows: 5-8 rows
  1.9-2.1 instead of 2.2-2.5 ms per layer of E4B (4 rows: 1.8 vs 1.6 ms, so 1-4 rows stay with KleidiAI). The first
  version was 20 % slower than KleidiAI: GCC did not unroll the small loops and kept the unpacked weights and the
  accumulators on the stack (`#pragma GCC unroll`).
- **The int8 attention** (`cpu_attn_quant`) runs at ~93-95 GMAC/s on one A720 for 4 query tokens (~77 % of the
  peak); one thread at 16k tokens: 2.6, 3.4, 5.6 and 11.3 ms for 1, 2, 4 and 8 query tokens, ~0.7 ms per token (8
  query heads), so beyond 2 tokens it is bound by its arithmetic. With 5 threads at 47k tokens: 3.5, 3.7, 4.1 and 8.7
  ms. Its tiles hold 16 rows (`MaxRows`, 4 query tokens per KV head), but vLLM's loop runs all row tiles over each KV
  tile while it is in the cache, so 8 tokens do not read the cache twice: they need twice the arithmetic. (`MaxRows =
  32` made everything ~2x slower, also on one thread; not pursued.) So the verification of 5-8 rows costs ~4.5 ms more
  per full-attention layer at 47k, and each drafted token another ~3.5 ms in the drafter's full-attention layer:
  `FRAME_MTP_LONG_MAX_LEN` (cpu_mtp.py) turns long drafts off beyond a context length.
- **The GEMM shader** ([gemm_q4.comp](gemm_q4.comp), gate + up and down at 1024 tokens, all on the GPU) runs at
  2.1-2.5 TOPS, ~40 % of the peak. Variants with wrong results as upper bounds: without the global loads 2.4-2.75
  TOPS (+11 %), without the per-group conversion and scaling slower (the compiler's register allocation), without the
  shared-memory reads of the activations +8 %, of the weights +0 %, of both 2.9-3.6 TOPS (+30-45 %): the loop is bound
  by the latency of the shared memory at the occupancy its ~130 registers of accumulators allow, not by bandwidth or
  arithmetic. (Wrong, see [below](#the-gemm-shader-again-2026-12-10): it is bound by the number of shared-memory
  loads, its extra instructions and register conflicts.) 8 x 8 outputs per thread (fewer reads) was slower (47.9 vs 42.7 ms with 128 x 64 tiles, 48.1 with
  64 x 128, 102 with 128 x 128).

## The GEMM shader again (2026-12-10)

The GEMM and both large attention passes take 24-36 % less GPU time, the GEMMs with bit-identical results. All times
below are GPU timestamps at 903 MHz, which repeat within ±0.2 %, from [bench_shaders.py](bench_shaders.py) (new: it
compiles shader variants, loads them into the extension through `FRAME_VK_SHADER_DIR` without rebuilding the image,
compares their outputs, and counts what the compiled loop does with `--stats`).

| 512 tokens, bf16 output | Before | Now | |
|---|---|---|---|
| gate + up (20480 x 2560) | 20.78 ms | 14.47 ms | -30 % |
| down (2560 x 10240) | 11.76 ms | 7.51 ms | -36 % |
| q, k, v (3072 x 2560) | 3.15 ms | 2.18 ms | -31 % |
| o (2560 x 2048) | 2.30 ms | 1.54 ms | -33 % |
| per-layer input gate (256 x 2560) | 0.41 ms | 0.28 ms | -32 % |
| attention at 2k tokens (Q @ K^T, P @ V) | 9.06 ms (4.93, 3.80) | 6.89 ms (3.50, 3.07) | -24 % |
| attention at 16k tokens | 78.0 ms (39.8, 37.6) | 57.3 ms (30.7, 25.9) | -27 % |
| attention at 47k tokens | 208.7 ms (112.2, 94.8) | 154.8 ms (81.7, 71.4) | -26 % |

P @ V alone is bit-identical too; Q @ K^T sums the softmax over 8 instead of 16 threads, so the attention differs by the
rounding (3e-6 to 1e-5 relative RMS). The errors of [test_frame_vk.py](test_frame_vk.py) against exact products are
the same to four digits. [compare_versions.py](compare_versions.py) (new) compares two
builds of the extension at sizes that are not multiples of the tiles. In the server, prompts are 16-26 % faster with
E4B ([../README.md](../changelog.md#faster-vulkan-shaders-2026-12-10)).

**What limited the old shader.** Not the latency of the shared memory, as assumed on 2026-12-05. Per group of 32 k, its
compiled loop (`IR3_SHADER_DEBUG=cs`) took 985 cycles to issue, only 512 of them dot products, and:

- **Shared-memory loads.** A probe shader loads ~3.7 times per clock and core from shared memory, whether vec4s or
  scalars, and whether all threads read the same address or 128 different ones, but only ~1.0 times if the threads of a
  wave read scattered addresses. (Buffers through the texture path: ~2 vec4.) In an intermediate version, the
  arithmetic took 61 cycles per workgroup and group (the same instructions run alone with Mesa's `computerator`) and
  its 33 loads per thread 95 cycles: together the ~155 measured.
- **Register conflicts.** `dp4acc` and `mad.f32` take ~3x as long if their three source registers are distinct and
  have the same parity (measured with `computerator`: 64 `dp4acc` with r0.x, r0.y, r0.z 6.1 cycles, with r0.x, r0.z,
  r1.x 19.9; any mix of even and odd, or a register used twice, is fast). Mesa's register allocation does not know
  that. Two versions of the shader with the same schedule but other registers took 17.6 and 20.7 ms, which explains
  why the results of some earlier tile experiments looked erratic.

**What changed**, in the order of the steps (gate + up):

| | Time |
|---|---|
| Before | 20.78 ms |
| No sign extension of the int4 values (the nibble in the high half of a byte is 16 * w), whole uvec4s, no branches, one row at a time; but shared arrays ordered by address | 25.66 ms |
| + the index over the threads last in the shared arrays, so that each load reads adjacent addresses | 19.88 ms |
| + 8 x 8 instead of 16 x 4 outputs per thread (fewer loads per output) | 18.25 ms |
| + the addresses in shared memory computed before the loop | 17.64 ms |
| + the weights in shared memory in int4, expanded in the registers (25 instead of 33 loads) | 17.83 ms (251 conflicts) |
| + the components of X swapped in pairs, so that fewer dot products have a register conflict | 15.52 ms (60 conflicts) |
| + tiles of 64 x 128 instead of 128 x 64 | 14.47 ms |

The attention passes got the same structure (the V and K layouts have the same form as the weights'): Q @ K^T with
128 rows x 64 keys (64 rows: 85-88 ms instead of 81), P @ V with 64 x 128.

**Not faster:**
- 16 x 8, 8 x 12 or 4 x 16 outputs per thread: they spill registers (64-77 ms). 64 x 128, 128 x 128 and 64 x 64 tiles
  are within 10 % of each other, 32 x 64 and 64 x 32 far slower (26-29 ms).
- Loading the next group before the barrier instead of after it (17.9 vs 17.6 ms); all threads writing to shared memory
  instead of a branch (18.5 vs 17.6 ms).
- **No shared memory at all:** a wave of 128 threads whose threads have 4 outputs each and read their own weights, while
  the activations of their 16 common rows are broadcast from the thread that loaded them (one `movs` per value, ~5x
  cheaper than loading them from shared memory). Exact, but 19.7-20.5 ms: the compiler copies each broadcast value to an
  ordinary register (~27 % more instructions with the broadcasts), and without the weight loads it would still take
  14-16 ms. `FRAME_VK_GEMM_SUBGROUP` (the required subgroup size) remains for such experiments.
- **A patched Turnip** whose register allocation puts vec4s at even registers: Q @ K^T without any conflict (75 before)
  85 instead of 82 ms, P @ V with 19 instead of 121 70 instead of 71 ms, the GEMMs with more conflicts and 3 % slower.
  Below ~75 conflicts per 512 dot products, other stalls hide them, so the image keeps the unpatched Mesa.

The swap (`SWAP`) fits the registers that this Mesa version assigns to this code. After changing either, measure both
values. The GEMM now reaches 3.7 TOPS. The peak is ~9.5 TOPS rather than the ~6 measured on 2026-12-05 (64 `dp4acc` of
128 threads in 6.2 cycles on the whole GPU).

## Not tried

- The power cost of `gpu_power.sh` on the headset's battery.

## The routed experts of Qwen4's prompts (2026-12-14)

`host_buffer`, `moe_begin`, `moe_submit` and `moe_finish` compute a share of Qwen4-35B-A3B's experts in prompt chunks
on the GPU: `gemm_q4.comp` with `GROUPED` (a weight address and rows per row of workgroups, 32 x 128 tiles; `GATHER`
for gate/up's rows of the quantized input), [moe_act.comp](moe_act.comp) (SiLU(gate) x up, quantized per row as
`quantize_rows` does) and [moe_sum.comp](moe_sum.comp) (the router-weighted sums per token). The weights are in the
expert cache, a memfd imported as dma-bufs of /dev/udmabuf (`O_DIRECT` into Vulkan's own memory fails with EFAULT),
read through buffer device addresses; the GPU does not see what the CPU wrote but has not written back there.
`build.sh --shaders DIR` compiles the shaders alone (e.g. with the host's glslang), and `SHADERS_H=DIR/frame_vk_shaders.h
build.sh OUT` builds the extension from them in the vLLM image (with the host's Vulkan headers mounted). See
[../README.md](../changelog.md#qwen4-35b-a3b-a-cache-policy-for-prompts-2304-token-chunks-and-a-gpu-share-of-the-experts-2026-12-14).

## Qwen4's hyper-connections: int8 weights (2026-12-15)

[gemm_q8.comp](gemm_q8.comp) is `gemm_q4.comp` for int8 weights as Qwen4's `Int8Linear` keeps them on the CPU: row-major
[N, K] int8, a float32 scale per group of 32 [N, K / 32], and the row sums for the activations' zero points (computed
by `q8_adopt`, which moves the weights into Vulkan memory and returns tensors over it for the CPU's decoding steps:
one copy). A thread reads each of its rows as two uvec4s per group (k 0..15 and 16..31) and pairs them with the rows
of X as they are, without the nibble expansion. 128 x 128 tiles (`FRAME_VK_Q8_BM`, `_BN` for variants loaded with
`FRAME_VK_SHADER_DIR`) for 2304 rows: the down product (N 256, K 8192) 4.4 ms, the up product (N 8192, K 256) 4.3 ms;
64 x 128 5.3 / 4.3 ms, 32 x 128 7.7 / 5.2 ms, 64 x 64 7.0 / 4.5 ms, 8 x 4 or 4 x 8 per thread 6.0-6.7 / 5.2-5.6 ms,
`SWAP=0` 4.6 / 4.2 ms, 512 threads per workgroup (256 x 128, 128 x 256) ~47 ms. The int4 shader takes 2.7 / 3.2 ms
for the same shapes (half the weight loads). `hc_products_begin` / `_end` run both products with SiLU in between in
two parts of the rows (descriptor offsets), so that the CPU quantizes one part while the GPU multiplies the other; see
[../README.md](../changelog.md#qwen4-35b-a3b-larger-chunks-and-the-hyper-connections-products-on-the-gpu-2026-12-15).

## The CPU's share of the prompts' GEMMs with kai_rows (2026-12-16)

`linear` and `linear_result` compute the CPU's share of the rows (`FRAME_VK_CPU_SHARE`, 20 %; the pipelined prefill's
`FRAME_VK_PIPELINE_CPU_SHARE`, 0) with `kai_rows()` (`cpu_share_rows`) instead of PyTorch's `_dyn_quant_matmul_4bit`:
the same bytes (`compare_versions.py`: 264 cases, 0 differ), 25.4 instead of 34.0 ms for 448 rows of Qwen4's
2048 x 13920 input projection, 20-170 % faster for 26-51 rows of E4B's projections. Qwen4's 16k code context +4.6 %;
see [../README.md](../changelog.md#qwen4-35b-a3b-the-rest-of-a-prompt-chunk-2026-12-16).
