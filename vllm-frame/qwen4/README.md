# CPU ops of Qwen4-35B-A3B

The extension `_C_frame_qwen4` ([qwen4_ops.cpp](qwen4_ops.cpp), built by [build.sh](build.sh) into the image of
[../Dockerfile](../Dockerfile)) for the CPU version of Qwen4 in [../../agx_ai/vllm/frame/qwen4](../../agx_ai/vllm/frame/qwen4).
See [../README.md#qwen4-35b-a3b-2026-12-06](../README.md#qwen4-35b-a3b-2026-12-06) for the measurements.

- `moe_experts_cached`: the routed experts of a MoE layer (`torch.ops.frame_qwen4`), from a cache of whole experts in
  memory (`ExpertCache`, `FRAME_QWEN4_EXPERT_CACHE_MB`) that reads the missing ones from the SSD (the files of
  `convert_qwen4.py`, one per layer) with `O_DIRECT` on a pool of 16 I/O threads (`FRAME_QWEN4_IO_THREADS`). The cached
  experts are computed while the others are read; then the next layer's likely experts (`prefetch`, from the next
  layer's router applied to this layer's input) start being read. The products are KleidiAI's int4 x int8 kernels,
  called directly: for up to 8 rows per expert (decoding) its GEMV micro-kernel on 32-column blocks of all experts,
  which the threads take from a shared counter, with each token's activations quantized once; for more rows
  (prompts) [kai8.h](../vulkan_gemm/kai8.h)'s 8 x 4 tiles on each expert's rows packed once, the experts computed in
  batches of 16 as their reads complete.
- `moe_experts`: the same from the memory-mapped files through the page cache (`FRAME_QWEN4_EXPERT_CACHE_MB=0`). The
  kernel evicts single 4 KiB pages, so most experts end up partly cached, and a step waits for many small random reads:
  2.6 ms per layer instead of 1.5 ms (0.65 ms with the prefetch) with the cache.
- `qsa_attention`: the sparse attention of the QSA layers over the selected tokens of the paged K/V cache (NEON, all
  query heads of a KV head together, each key converted once; ATen's vectorized exp; for a few query rows the
  selected tokens are split between the threads and the partial softmaxes merged): 0.41 ms per layer for 2051 tokens.
- `hc_mix`: the mix of a hyper-connection (RMSNorm per stream, the low-rank gate, the mean over the streams and the
  injection weights) in one op, with its projections in int8 (`matmul_i8`).
- `matmul_i8`: int8 weights in groups of 32 (as Q8_0) times activations quantized to int8 the same way (SDOT); for
  more than 8 rows, PyTorch's BF16 linear on the dequantized weights.
- `gemv_bf16`: BF16 weights times up to 8 rows (NEON), for the router and the other small BF16 projections
  (2-5 times faster than oneDNN).

Build and test in the image:

```sh
podman run --rm -v "$PWD":/src:ro -v /tmp:/out --entrypoint sh ghcr.io/agenttix/agx-ai/vllm-frame:latest \
    -c 'PATH=/opt/venv/bin:$PATH sh /src/build.sh /out/_C_frame_qwen4.abi3.so'
```

Tests:

- [test_qsa_attention.py](test_qsa_attention.py): `qsa_attention` against PyTorch, and its time.
- [reference.py](reference.py) and [compare_reference.py](compare_reference.py): the first layers of the model in
  transformers (dequantized) against vLLM's prompt logprobs (see
  [../README.md#qwen4-35b-a3b-2026-12-06](../README.md#qwen4-35b-a3b-2026-12-06)).

`FRAME_QWEN4_DEBUG_TIMING=1` prints the time of the phases of `moe_experts_cached` (and its hit rate) every 400 calls
(`=N`: every N calls), and the time per call of `qsa_attention` and `hc_mix`, separately for decoding and prompts.
`FRAME_QWEN4_GEMV_MAX_ROWS=0` and `FRAME_QWEN4_KAI_GEMM=0` select PyTorch's `_dyn_quant_matmul_4bit` for the experts
again (for comparisons).
