# CPU ops of Qwen4-35B-A3B

The extension `_C_frame_qwen4` ([qwen4_ops.cpp](qwen4_ops.cpp), built by [build.sh](build.sh) into the image of
[../Dockerfile](../Dockerfile)) for the CPU version of Qwen4 in [../../agx_ai/vllm/frame/qwen4](../../agx_ai/vllm/frame/qwen4).
See [../changelog.md#qwen4-35b-a3b-2026-12-06](../changelog.md#qwen4-35b-a3b-2026-12-06) for the measurements.

- `moe_experts_cached`: the routed experts of a MoE layer (`torch.ops.frame_qwen4`), from a cache of whole experts in
  memory (`ExpertCache`, `FRAME_QWEN4_EXPERT_CACHE_MB`) that reads the missing ones from the SSD (the files of
  `convert_qwen4.py`, one per layer) with `O_DIRECT` on a pool of 16 I/O threads (`FRAME_QWEN4_IO_THREADS`), on the
  CPUs that vLLM's `VLLM_CPU_OMP_THREADS_BIND` leaves free (0-2; `FRAME_QWEN4_IO_CPUS`). The cached
  experts are computed while the others are read; then the next layer's likely experts (`prefetch`, from the next
  layer's router applied to this layer's input) start being read (for prompts only with `FRAME_QWEN4_PROMPT_PREFETCH=router`, or `all` for all of the next layer's
  experts: neither paid, 2026-12-14). `FRAME_QWEN4_MOE_TRACE=FILE` writes a JSON line per prompt
  call (experts, reads, waits, products, rows per expert, the prediction's hits, the GPU's share). Prompts read
  their missing experts into 600 slots (`FRAME_QWEN4_PROMPT_STREAM_SLOTS`, 0: plain LRU); the other slots are shared
  out between the layers, each keeping the experts with the most rows in its recent prompts (a score per expert,
  halved every 1152 tokens): ~23 % of a code context's reads hit instead of 0 % (2026-12-14). Decoding replaces any
  slot (LRU). With `FRAME_QWEN4_GPU_EXPERTS=R` (R: the GPU's speed relative to the CPU's, 0: off), moe.py allocates
  the cache with frame_vk's `host_buffer` (a memfd that the GPU imports as dma-bufs of /dev/udmabuf, which the
  container needs), and each expert of a prompt call, as its read completes, goes to the CPU or, in batches of 16, to
  the GPU (frame_vk's `moe_submit`: grouped GEMMs of 32-row tiles, SiLU and requantization, and the weighted sums on
  the GPU), whichever would be done first by the rows of each side. The GPU reads the cache without snooping the
  CPU's caches: the experts must arrive by DMA (`O_DIRECT` from a disk; on tmpfs it is a CPU copy, which the GPU
  may not see; [test_moe_gpu.py](test_moe_gpu.py)). The products are KleidiAI's int4 x int8 kernels,
  called directly: for up to 8 rows per expert (decoding) its GEMV micro-kernel on 32-column blocks of all experts,
  which the threads take from a shared counter, with each token's activations quantized once; for more rows
  (prompts) [kai8.h](../vulkan_gemm/kai8.h)'s 8 x 4 tiles, the experts computed in batches of 16 as their reads
  complete; each token is quantized once per layer for all its experts, whose tiles are then gathered from those rows
  (`FRAME_QWEN4_PACK_ONCE=0`: each expert's rows quantized again, the same bytes), and the threads take the
  experts of the packing and SiLU stages one by one. The SSD's reads slow the products down (decoding 0.058 -> 0.081 ms per
  cached expert with 4 parallel `O_DIRECT` reads on the other cores, as much as copying 16 GB/s there), so that the
  reads, not only the waits, cost time (see [../README.md](../changelog.md#qwen4-35b-a3b-ssd-reads-lm_head-and-pipelined-prompts-2026-12-08)).
- `moe_experts`: the same from the memory-mapped files through the page cache (`FRAME_QWEN4_EXPERT_CACHE_MB=0`). The
  kernel evicts single 4 KiB pages, so most experts end up partly cached, and a step waits for many small random reads:
  2.6 ms per layer instead of 1.5 ms (0.65 ms with the prefetch) with the cache.
- `qsa_prepare`: the work of a QSA layer before its selection, which took ~0.7 ms per layer in small PyTorch ops while
  decoding: the K/V cache writes, the indexer's queries normed and rotated, and its keys (each completed group of 4
  tokens pooled, normed and rotated into the compressed cache, the open groups' keys into the ring).
- `qsa_select`: the tokens that each query attends to (the 512 best-scored groups of 4 tokens, or all of them, and the
  open group), without the Python loop over the queries. With many groups, only those above a threshold estimated from
  a sample of the scores are compared (all of them if fewer than 512 pass): the same selection.
- `qsa_attention`: the sparse attention of the QSA layers over the selected tokens of the paged K/V cache. For prompts
  and verification steps (2 query rows or more, `FRAME_QWEN4_QSA_MMLA_MIN_ROWS`) with BF16 matrix instructions (BFMMLA) on bf16 queries and probabilities, the keys and
  values of the requests first copied into the instructions' layouts per group of 4 tokens (the indexer selects
  aligned groups): 256 queries x 2051 tokens 88 -> 24 ms, a relative error of 2e-3 (BF16). For single tokens with float32
  NEON (all query heads of a KV head together, each key converted once; ATen's vectorized exp; the selected tokens
  split between the threads and the partial softmaxes merged): 0.41 ms per layer for 2051 tokens.
  `FRAME_QWEN4_QSA_MMLA=0`: prompts with the float32 kernel too.
- `gdn_prefill`: the Gated DeltaNet's prompt part (vLLM's `chunk_gated_delta_rule_cpu`; its C++ kernel is slow
  without AMX or AVX-512): transformers' chunked algorithm (64 tokens) in float32 NEON, one value head of a sequence
  per thread: 108 -> 40-43 ms per layer for 1152 tokens (the PyTorch version of `gdn.py`, ~40 % of it in copies);
  each decay factor `exp(cum_i - cum_j)` computed once instead of twice: 46.2 -> 44.9 ms in the test, the same
  values. ~72 % of it is in its float32 matrix products (`gemm_f32`, `perf`). Since 2026-12-16 (2304 tokens, the
  server's 5 threads): the products' zero triangles skipped, the forward substitution with 64 columns in registers
  and k transposed in 4 x 4 blocks (83 -> 68 ms, the same bytes), the products with the state and of the output with
  BF16 operands (BFMMLA, float32 sums and state, as fla's chunked kernels of vLLM's GPU backends: 68 -> 34 ms), the
  decay factors with `exp4` (-> 32 ms). Its error against a float64 recurrence over 4096 tokens: the output 2.9e-3
  instead of 1.7e-3 (the BF16 rounding of the exact output alone), the state 2.4e-3 instead of 5e-7, not growing
  with the length (8192 tokens: the same). `FRAME_QWEN4_GDN_BF16=0`: the float32 products; `=2`: also q k^T and
  k k^T (-> 28 ms, the output's error 3.7e-3; not the default).
- `hc_mix`: the mix of a hyper-connection (RMSNorm per stream, the low-rank gate, the mean over the streams and the
  injection weights) in one op, with its projections in int8 (`matmul_i8`); the normed input in BF16 (as PyTorch
  rounds it), so that oneDNN takes it as it is for prompts. For prompts, the weights dequantized to BF16 in one pass,
  oneDNN's BF16 outputs used as they are, and the down projection as `W @ normed^T` (oneDNN's faster order for its
  256 outputs): 1152 rows 37 -> 28-30 -> 22 ms, the same values. The gates of the mean (sigmoids of BF16 values)
  from a table of all 65536 BF16 values, computed by the same code: 22 -> 19.5 ms. `FRAME_QWEN4_HC_TIMING=N` prints
  the stages of every N-th prompt call.
- `read_rows`: rows at byte offsets of a file with `pread` on the I/O threads, for the PLE's n-gram table (a
  1152-token chunk reads 18432 random rows of 256 bytes: ~0.18 s, instead of ~1.3 s of page faults on the memory map).
  Before the queued expert reads; `read_rows_start` and `read_rows_wait`: the same in the background (a decoding step
  starts them before its first layer). The I/O threads sleep on a futex that a submission wakes for as many threads as
  it has reads (one system call; `notify_all` woke all 16 for every expert, ~30 us of the decoding thread per layer).
- `decode_register_layer`, `decode_register_qsa`, `decode_layers`, `decode_attn`, `decode_ple`, `decode_mixer`,
  `decode_rollback` ([decode_step.h](decode_step.h)): decoding and verification steps of up to 16 tokens of one request
  as whole-layer ops, see [../README.md](../changelog.md#qwen4-35b-a3b-decoding-steps-without-the-compiled-graph-2026-12-11)
  and the [next section](../changelog.md#qwen4-35b-a3b-hyper-connections-expert-selection-qsa-and-ple-in-the-decoding-ops-2026-12-12).
  `qsa_scores`: the QSA indexer's scores of a few queries (relu(q . key) summed over the heads) for `decode_attn`,
  with BFMMLA on queries rounded to bf16 and the keys read in place, as `qsa_scores_mmla` of the prompts.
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

- [test_hc_gpu.py](test_hc_gpu.py): the hyper-connections' products on the GPU (`FRAME_QWEN4_GPU_HC`, frame_vk's
  `hc_products`) and `hc_mix` with them, against float32 and the CPU's BF16 version, and their times.
- [test_qsa_attention.py](test_qsa_attention.py): `qsa_attention` against PyTorch for decoding-like (any order) and
  prompt-like (groups of 4) selections, and its time.
- [test_gdn_prefill.py](test_gdn_prefill.py): `gdn_prefill` against the PyTorch version of `gdn.py`, and its time.
- [test_read_rows.py](test_read_rows.py): `read_rows` and `read_rows_start` against slices of a file.
- [test_qsa_scores.py](test_qsa_scores.py): `qsa_scores` (the indexer's scores while decoding) against qsa.py's
  PyTorch version on bf16 queries, and the time of both.
- [test_lm_head.py](test_lm_head.py): `TwoStageLMHead` of `quant.py` (the lm_head's int4 copy with the top 64 logits
  in int8) against the int8 lm_head on the converted checkpoint, and the time of both (14.1 vs 8.1 ms per row).
- [reference.py](reference.py) and [compare_reference.py](compare_reference.py): the first layers of the model in
  transformers (dequantized) against vLLM's prompt logprobs (see
  [../changelog.md#qwen4-35b-a3b-2026-12-06](../changelog.md#qwen4-35b-a3b-2026-12-06)).

`FRAME_QWEN4_DEBUG_TIMING=1` prints the time of the phases of `moe_experts_cached` (and its hit rate) every 400 calls
(`=N`: every N calls), and the time per call of `qsa_attention`, `qsa_prepare`, `hc_mix` and `gdn_prefill`,
separately for decoding and prompts; also how many of the prefetched experts a later call used, and the stages of the
lm_head. With it, the decoding ops' stage times and their experts per step size (`decode_step.h T=n`), and the
stages of the prompts' expert products (`compute_experts_gemm`).
`FRAME_QWEN4_GEMV_MAX_ROWS=0` and `FRAME_QWEN4_KAI_GEMM=0` select PyTorch's `_dyn_quant_matmul_4bit` for the experts
again (for comparisons).
