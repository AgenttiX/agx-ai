# Prompt processing on the GPU (Vulkan GEMMs)

vLLM has no backend for the Adreno 750, so [../](../README.md) runs Gemma 4 E4B on the CPU. Prompt processing on the
CPU is compute-bound: KleidiAI's int4 x int8 GEMMs (`_dyn_quant_matmul_4bit`) run at ~0.74 TOPS with the 5 big cores
and take ~70 % of a prompt chunk. This extension runs those GEMMs on the GPU through Vulkan instead, and leaves
everything else (attention, norms, activations, the per-layer embeddings, sampling and all of decoding) on the CPU.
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
- **int8 dot products.** The activations are quantized per token to int8 (absmax / 127, as KleidiAI quantizes them
  per token) and stored as uint8 with an offset of 128. The GEMM multiplies them with the sign-extended int4 weights by
  `dotPacked4x8EXT(int, uint)` (SPIR-V `OpSUDot`): Turnip accelerates the *mixed-signedness* 4x8-bit dot product on
  the A750 (the signed one only since Mesa 27), and llama.cpp's int8 shaders were 2.4x faster than its fp16 ones on
  this GPU ([../../llama-cpp-frame](../../llama-cpp-frame/README.md)). The offset is removed exactly with KleidiAI's
  row sums: `y = sx * (sum_g scale_g * dot_g - 128 * rowsum)`.
- **Per call** ([frame_vk.cpp](frame_vk.cpp), `torch.ops.frame_vk.linear`, called by vLLM's
  `Dynamic4bitLinearKernel`): with at least `FRAME_VK_MIN_TOKENS` (default 128) rows, the CPU quantizes the
  activations straight into Vulkan memory (a quarter of the bytes of copying them), submits the GEMM, and the GPU
  writes the result into a pooled Vulkan buffer that becomes the returned tensor (no copy back). Meanwhile, KleidiAI
  computes the last `FRAME_VK_CPU_SHARE` percent of the rows on the CPU. Fewer rows, such as decoding, go to KleidiAI
  alone. The op is opaque to `torch.compile`, so the choice is made at run time. It takes and returns float32 like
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

See [../README.md](../README.md#prompt-processing-on-the-gpu-2026-12-01): with 20 % of the rows on the CPU
(`FRAME_VK_CPU_SHARE`, default 20), prompts of 2048 tokens 185 vs 69 t/s on the CPU, 16k tokens 149 vs 63 t/s, 40k
tokens 116 vs 57 t/s; generation and memory unchanged; KL divergence 0.0027 against the CPU path (noise floor 0.0021).

### Not tried

- The attention of prompts on the GPU: at 40k tokens of context, the CPU's int8 attention is a larger part of a chunk
  than at 2k (prompts 116 vs 185 t/s).
- Overlapping more CPU work with the GPU: the GEMMs wait for the GPU, and only the CPU share runs meanwhile.
- Keeping the small layers on the CPU: with the CPU share, the per-layer input gate and projection (256 x 2560 and
  2560 x 256) took 3.4 and 2.2 ms for 1024 tokens in [test_frame_vk.py](test_frame_vk.py), vs 2.6 and 2.0 ms with
  KleidiAI alone (~1 % of a chunk).
- Larger prefill chunks (`max-num-batched-tokens` 2048) for fewer submissions: they cost KV cache memory for the
  sliding-window layers (see [../config.yaml](../config.yaml)).
