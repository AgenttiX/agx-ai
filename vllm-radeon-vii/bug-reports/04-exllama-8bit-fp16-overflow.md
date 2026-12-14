# Exllama's 8-bit GPTQ kernels overflow their fp16 sums (NaN embeddings with Qwen3-Embedding-4B)

## Summary

Symmetric 8-bit GPTQ weights (`uint8b128`, no zero points) go through exllama's `gptq_gemm` on gfx906. Its kernel for
up to 50 rows sums the products in fp16, and the sums overflow: a GPTQ int8 checkpoint of Qwen3-Embedding-4B
(groups of 32, made with llmcompressor) returned NaN embeddings for every text of up to 50 tokens. For more rows,
exllama dequantizes the weights to fp16 and multiplies with `hipblasHgemm`, whose fp16 accumulation gave a relative error
of 1.3e-2 instead of 1e-3 on random 8-bit weights (the dequantized weights themselves were exact). The int4 weights use
the same Hgemm path (relative error 0.5-1.7e-2 vs 2.8e-4 with fp32 sums), but there it changed nothing measurable in the
end-to-end quality of Qwen3.8-27B and Gemma 4.

The kernels are exllama's `gptq_gemm` (`csrc/quantization/gptq`); we tested them only on gfx906 in the fork.
They are reported here as the fork routes gfx906's GPTQ through them.

## Workaround (in [`../vllm-gfx906.patch`](../vllm-gfx906.patch), [`../kernels.patch`](../kernels.patch) and [`../agx_gfx906/gemv.hip`](../agx_gfx906/gemv.hip))

- For more than 5 rows, the 8-bit weights are dequantized to fp16 (`dequant8_kernel`) and multiplied with
  `torch.matmul`, whose sums are in fp32 (relative error 1e-3 in the same test). The int8 Qwen3-Embedding-4B then
  matches the FP32 CPU server (cosine similarity 0.99965-0.99984) and retrieves like FP16.
- For 1-5 rows (decode), `gemv8_kernel` sums in fp32 (`v_dot2_f32_f16`, scaled per chunk of 32 values): relative error
  2.6-5.4e-4, no NaN with activations of 1000, and 16-45 µs per layer against exllama's 25-74 µs (2-16 MiB layers,
  HIP graphs).

## Suggested fix

Accumulate in fp32 in the 8-bit kernel for few rows (at least per group, then scale), and multiply the dequantized
weights of the path for more rows with fp32 sums (as `torch.matmul` does).
