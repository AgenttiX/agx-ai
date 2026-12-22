# Notes: an int8 KV cache for vLLM's CPU attention

Notes for implementing an int8 KV cache with a scale per token and head (like llama.cpp's `q8_0` KV cache) in vLLM's
CPU attention, for the Steam Frame (Snapdragon 8 Gen 3, Armv9.2-A with NEON, dot products, I8MM and BF16) and other
Arm CPUs. Written on 2026-11-29 after the FP8 port (see the [changelog](changelog.md#fp8-kv-cache-2026-11-29)), before the
implementation.

**Implemented on 2026-11-30** in [cpu_attn_quant](cpu_attn_quant/README.md) (results:
[int8 KV cache](changelog.md#int8-kv-cache-2026-11-30)), with these choices among the options below: int8 queries and
`SMMLA` for Q@K^T; uint8 probabilities (times the V scales, per row and KV block) and `USMMLA` for P@V; groups of 16
tokens with their scales after them; the extension renamed from `_C_cpu_attn_fp8` to `_C_cpu_attn_quant`. The rest of
this file is the design as written before.

## Why

- **Memory:** the KV cache is the largest part of the memory that can still be cut: 1 GiB for 60k tokens of Gemma 4
  E4B in BF16. int8 halves it (+0.8-1.6 % for the scales at head sizes 512 and 256), like FP8.
- **Quality:** FP8 E4M3 keeps 3 mantissa bits (a relative error of up to 6 %) with one scale per tensor, which vLLM
  sets to 1.0 unless it is calibrated. int8 with a scale per token and head keeps ~0.4 % (absmax / 127 per 256 or 512
  values), like llama.cpp's `q8_0` (a scale per 32 values), whose KL divergence was within the noise floor for E4B
  on the GPU ([../llama-cpp-frame](../llama-cpp-frame/README.md)).
- **Speed:** attention is ~40 % of the time of a token at 47.5k tokens of context (6.3 vs 10.4 t/s), and it is
  limited by the computation, not by reading the KV cache: FP8 decoded to BF16 for the BFMMLA kernel is as fast as
  BF16 (5.9 vs 6.2 ms per decode call at 47k tokens), with half the bytes. The int8 matrix multiply-accumulate
  (`SMMLA`: a 2x8 by 8x2 int8 product per instruction, twice the multiply-adds of `BFMMLA`'s 2x4 by 4x2 BF16) could
  make it faster than BF16, which FP8 cannot.

## What vLLM already has

- **The format:** `--kv-cache-dtype int8_per_token_head` (`KVQuantMode.INT8_PER_TOKEN_HEAD`), implemented only by the
  Triton backend (`vllm/v1/attention/backends/triton_attn.py`). Its `customize_spec()` adds the scales to the page
  size: each token and head stores its `head_size` int8 values followed by an fp32 scale, for K and V
  (`state_content_bytes = (head_size_k + head_size_v) * 1 + 2 * 4`). The CPU backend can use the same spec, so that
  the KV cache manager, prefix caching and the memory accounting need no changes.
- **The CPU attention** (`csrc/cpu/cpu_attn_*.hpp`): a paged KV cache with the keys column-major per block (for the
  QK products) and the values row-major (for the PV products), a scheduler that splits the work into tiles of query
  heads and KV blocks (`AttentionScheduler`, which also needs the element size), and ISA-specific tile GEMMs:
  `VEC` (portable, also used for FP8), `NEON` (FMLA), `NEON_BFMMLA` (BF16 matrix multiply-accumulate). FP8 shows the
  pattern for a quantized cache: the writer (`reshape_and_cache`) quantizes, and the tile GEMM converts each loaded
  block (to BF16 in `BfmmlaGemm::load_b` of the port) and applies the per-tensor scales to the queries and the output.

## Design

1. **Layout.** Per block and head: K as int8 in the column-major layout of the existing kernels, then the fp32
   scales of the block's tokens; V as int8 row-major, then its scales. With the scales of a block together (instead
   of inline after each token, as in the Triton layout), the kernels read them with one vector load. The page size
   is the same either way, so the spec of the Triton backend still applies; only the CPU backend's
   `get_kv_cache_shape()` and the views of `forward()` differ.
2. **Writer.** `reshape_and_cache` for int8: absmax of each token's head (256 or 512 values), scale = absmax / 127,
   round to nearest. One pass over the new tokens; negligible next to the attention.
3. **QK^T (decode and prefill).** Two options:
   - *Dequantize* each K tile to BF16 and keep the BFMMLA tile GEMM, as the FP8 port does (int8 x scale needs a
     multiply per value, unlike FP8's shift, and BF16 keeps only 8 bits of precision, about int8's). Simple, but as fast
     as BF16 at best. The per-token scales need not be applied to the values: the K scale of a token multiplies its
     logit (one per column of the logits tile), the V scale its probability.
   - *Quantize the queries* to int8 per head (one scale per query head and token) and use `SDOT`/`SMMLA` (I8MM:
     2x8 by 8x2 int8 tiles into int32), then multiply the int32 logits by q_scale x k_scale per token. This is what
     llama.cpp's CPU flash attention does with a `q8_0` cache. Gemma 4 normalizes its queries and keys (QK norm), so
     int8 queries lose little; check with the KL divergence.
4. **PV.** The probabilities are in [0, 1] after the softmax: quantize them to uint8 per row (scale 1/255 of the row
   maximum, which is 1 after the max subtraction) and use the mixed-sign `USDOT`/`USMMLA`, or dequantize the V tiles
   to FP32. Multiply each value row by its scale before the sum (or fold the scale into the probabilities: p x
   v_scale per token, then quantize).
5. **Dispatch.** A new `kv_cache_t` (`int8_t` with a tag) in `generate_cpu_attn_dispatch.py`, instantiated for the
   `NEON` ISA (head sizes 256 and 512 for Gemma 4 E4B are enough), and `Fp8KVCacheDataType` extended or replaced by a
   KV cache type enum. `get_scheduler_metadata` needs the element size (1) and the tile sizes.
6. **Python.** In `cpu_attn.py`: `supported_kv_cache_dtypes` += `int8_per_token_head`, `customize_spec()` as in
   the Triton backend, `get_kv_cache_shape()` for the layout above, the ISA selection, and the views of the K and V
   caches in `forward()` and `do_kv_cache_update()`.
7. **Packaging.** Like [cpu_attn_quant](cpu_attn_quant): build the patched `cpu_attn.cpp` as a separate extension
   against the image's PyTorch and route the int8 dtype to it in `_cpu_ops.py`, so that vLLM itself need not be
   rebuilt. Upstream, it would be a pull request to vLLM's `csrc/cpu`.

## Testing

- A kernel test like [test_cpu_attn_fp8.py](cpu_attn_quant/test_cpu_attn_fp8.py): against FP32 attention
  of the dequantized cache (decode and prefill chunks, sliding windows, GQA, blocks out of order, head sizes 256 and
  512), and the error against the BF16 kernel.
- The speed of the kernel at 6k, 16k and 47k tokens of context against the BF16 NEON kernel (`bench_http.py`
  `depth` and a long prompt).
- The quality: `quality_http.py --tests retrieval --logprobs 20` against the BF16 reference, accepted if the KL
  divergence is within the noise floor (0.0021, see the README).

## Things to watch

- **Sliding-window layers** (35 of 42 in E4B, a 512-token window) and the KV cache shared by the last 18 layers: the
  layout must work for both head sizes (256 for the sliding layers, 512 for the global ones), and the page sizes of
  the KV cache groups must still be unifiable.
- **Attention sinks and the softcap** are applied to the FP32 logits, so they need no change.
- **Prefix caching** reuses the quantized blocks as they are.
- **Chunked prefill** (`max-num-batched-tokens` 1024): the queries of a chunk are many, so the QK^T tiles are larger
  and `SMMLA` pays off more than in decode.
- **Effort:** several days: the kernels (~500-800 lines of C++ next to the existing ones), the Python changes, the
  tests and the measurements.
