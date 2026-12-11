# EmbeddingGemma 2 on the CPU of agx-z2e with vLLM

Serves the text embeddings of [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) on the
Threadripper 3970X (Zen 2) of agx-z2e with the CPU build of vLLM, so that the GPUs stay free for the LLMs.
[`../llama-cpp-zen2-embeddinggemma2`](../llama-cpp-zen2-embeddinggemma2) serves the same model on the same port with
llama.cpp, which is half as fast on this CPU; run only one of the two.

| Model | Context | VRAM | RAM | 500-token texts | 100-token texts | Single text | Notes |
|---|---|---|---|---|---|---|---|
| EmbeddingGemma 2 (Google's BF16 checkpoint run in FP32), up to 64 sequences per step, 31 pinned threads | 8192 | none | 5.9-6.4 GiB | 4260-4700 t/s | 4650-5000 t/s | 0.18 s (500 tokens), 0.07 s (100 tokens) | 2 times faster than llama.cpp (2200-2300 t/s); needs vLLM v0.34.0 or newer (see below) |

## Hardware and software

| | |
|---|---|
| Computer | Desktop computer with an ASUS ROG Zenith II Extreme (TRX40) motherboard |
| OS | Ubuntu 26.04.1 LTS (Kubuntu), kernel 7.0.0-42-generic |
| CPU | AMD Ryzen Threadripper 3970X (Zen 2, 32 cores, 64 threads, AVX2, no AVX-512 or BF16 instructions) |
| RAM | 128 GB DDR4-2666 (8 x 16 GB Kingston 9965745-002.A00G unbuffered DIMMs, ECC), 125.6 GiB visible to the OS |
| NPU | none |
| GPUs (not used) | NVIDIA GeForce RTX 3090 (Ampere, 24 GB GDDR6X), AMD Radeon VII (Vega 20, GCN 5, 16 GB HBM2), NVIDIA GeForce GTX TITAN (Kepler, 6 GB GDDR5, unused) |
| vLLM | `vllm/vllm-openai-cpu:v0.35.0-x86_64`, unchanged (until 2026-12-11 a nightly, 0.33.0rc1.dev320, whose tag Docker Hub has deleted) |

## Usage

```sh
docker compose up -d
```

- [`config.yaml`](config.yaml) is given to `vllm serve --config`, with the API key of `../llama-cpp/llama-cpp.env`
  (see [`../llama-cpp`](../llama-cpp/README.md)), on port 9933. The model has to be in the Hugging Face cache
  (`HF_HUB_OFFLINE=1`). The cache directory belongs to root, so download it with a container:

  ```sh
  docker run --rm -v /home/mika/.cache/huggingface/hub:/root/.cache/huggingface/hub --entrypoint hf \
      vllm/vllm-openai-cpu:v0.35.0-x86_64 download google/embeddinggemma-2
  ```

  The server starts in ~50 s.
- The API is OpenAI-compatible at http://localhost:9933/v1/embeddings, with the model id `google/embeddinggemma-2`.
  The embeddings have 768 dimensions and are normalized (mean pooling, as in the sentence-transformers configuration).
- Matryoshka truncation: `"dimensions": 512`, `256` or `128` in the request (`hf-overrides` in
  [`config.yaml`](config.yaml)); vLLM renormalizes the truncated embeddings. Other values are rejected.
- Inputs of up to 8192 tokens work; longer ones are rejected with HTTP 400.
- Use the task prefixes of the [model card](https://huggingface.co/google/embeddinggemma-2#1-task-instruction-prefixes),
  e.g. `task: search result | query: {query}` for queries and `title: none | text: {document}` for documents.
- The vision and audio encoders are disabled (`limit-mm-per-prompt`), so only text is supported.

## v0.32.0 and v0.33.0 give wrong embeddings on the CPU

vLLM v0.32.0 (`vllm/vllm-openai-cpu:v0.32.0`), the first release that supports EmbeddingGemma 2, ran fine and fast
(3400-3500 t/s for 500-token texts), but its embeddings had a cosine similarity of only 0.77-0.91 with those of
sentence-transformers. Comparing the hidden states of each layer with transformers showed that the token and
per-layer embeddings were identical, but the output of the first attention layer was not, and it matched
transformers exactly when that was given a causal mask. The model declares its attention as bidirectional
(`AttentionType.ENCODER_ONLY`), but the metadata builder of the CPU attention backend (`CPU_ATTN`) only turned off the
causal mask for cross-attention. The BERT-like models are not affected, as they use the `EncoderOnlyAttention`
wrapper, which sets `causal = False` itself. `attention-backend: CPU_ATTN` and `enforce-eager: true` gave the same
results. vLLM's model code also logs that it forces `TRITON_ATTN`, but on the CPU the result was the same.

This was fixed upstream by [vllm-project/vllm#63738](https://github.com/vllm-project/vllm/pull/63738) on 2026-10-27,
so this configuration used an unchanged nightly image of vLLM's main branch from 2026-10-30 instead of patching
v0.32.0. With it, the embeddings match sentence-transformers with a cosine similarity of 1.00000 (six texts of
16-1500 tokens, including ones longer than the 512-token sliding window), and it is also 25-45 % faster.

**v0.33.0 (2026-11-02) does not have the fix**: cosine similarities of 0.80-0.93 (8 texts of 7-3000 tokens, 2026-12-11). v0.34.0
and v0.35.0 match sentence-transformers with 1.00000. After each update, compare the embeddings, not only the speed.
The two runs labeled "zen2 vLLM 0.32.0" in `../benchmark/results/agx-z2e-kubuntu.jsonl` are of the broken version.

## vLLM v0.35.0 (2026-12-11)

The old nightly could no longer be downloaded, so v0.35.0 was compared with v0.34.0, alternating, two starts each (the RAM now
at DDR4-3466, so the numbers are higher than those below):

| Version | 500-token texts | 100-token texts | RAM | Embeddings |
|---|---|---|---|---|
| v0.33.0 | 5510-5516 t/s | 5751-5780 t/s | 6.5 GiB | wrong (causal attention) |
| v0.34.0 | 4853-4965 t/s | 5569-5596 t/s | | correct |
| **v0.35.0** | 4885-4977 t/s | 5511-5696 t/s | 6.2 GiB | correct |

## Performance

Measured on 2026-10-30 with [`../agx_ai/benchmark/bench_http.py`](../agx_ai/benchmark/bench_http.py)
`--tests embedding --embed-texts 64 --embed-tokens 500` (and 100), i.e. one request with 64 texts, with
[`../agx_ai/benchmark/vllm/test_server.py`](../agx_ai/benchmark/vllm/test_server.py) (`GPUS=none`) and the LLM servers of the GPUs
idle. The results of the production configuration are in `../benchmark/results/agx-z2e-kubuntu.jsonl` (labels
starting with "zen2 vLLM").

| Image, setting | 500-token texts | 100-token texts | Notes |
|---|---|---|---|
| v0.32.0, FP32, 8 sequences, 8192 batched tokens | 3490-3550 t/s | 2390-2430 t/s | Wrong embeddings (see above) |
| v0.32.0, FP32, 16 sequences, 16384 batched tokens | 3500-3560 t/s | 2910-2960 t/s | |
| v0.32.0, FP32, 64 sequences, 4096 batched tokens | 3530-3540 t/s | 3310-3320 t/s | |
| v0.32.0, FP32, 64 sequences, 8192 batched tokens | 3490-3560 t/s | 3330-3420 t/s | |
| v0.32.0, FP32, 64 sequences, 16384 batched tokens | 3470-3510 t/s | 3350-3410 t/s | |
| v0.32.0, FP32, 64 sequences, 32768 batched tokens | 3110-3250 t/s | 3390-3440 t/s | |
| v0.32.0, FP32, 8 sequences, 32 threads on the cores 0-31 | 3340-3430 t/s | 2490-2590 t/s | |
| v0.32.0, BF16 | 680-690 t/s | 680-690 t/s | |
| v0.32.0, FP16, 64 sequences | 550-570 t/s | 680 t/s | |
| nightly, FP32, 16 sequences, 16384 batched tokens | 4430-4440 t/s | 4310-4390 t/s | |
| nightly, FP32, 64 sequences, 16384 batched tokens | 4480-4510 t/s | 4660-4900 t/s | |
| nightly, FP32, 64 sequences, 8192 batched tokens, 32 threads on the cores 0-31 | 4260-4350 t/s | 4570-4770 t/s | |
| **nightly, FP32, 64 sequences, 8192 batched tokens** (this configuration) | **4300-4680 t/s** | **4880-5030 t/s** | |
| The same, 16 texts of 2000 tokens | 3430 t/s | | Single text 0.59 s |
| The same, 2 texts of 8000 tokens | 1570 t/s | | Single text 5.1 s |

- FP32: the Zen 2 CPU has no BF16 instructions (AVX-512 BF16 or AMX), and PyTorch's BF16 and FP16 matrix
  multiplications were 5-6 times slower. The BF16 checkpoint converts to FP32 exactly, so this loses nothing.
  (In llama.cpp, the GGUF type only sets how the weights are stored, and its BF16 weights are computed in FP32.)
- The default thread binding (`VLLM_CPU_OMP_THREADS_BIND=auto`) pins one OpenMP thread to each physical core except
  one, which it leaves for the engine and the API server (cores 32-62, the SMT siblings of 0-30, which are the same
  physical cores). Binding 32 threads to the cores 0-31 was not faster.
- More sequences per step help short texts: 64 sequences were 40 % faster than 8 for 100-token texts. The number of
  batched tokens (4096-16384) made no difference beyond the noise.
- vLLM batches all texts of a request (up to 64 sequences and 8192 tokens) into one forward pass, while llama.cpp
  processes at most one text per slot (8) in a ubatch, which likely explains part of the difference.

## Optimization with the optimize-vllm skill (2026-10-31)

Most steps of [`.claude/skills/optimize-vllm`](../.claude/skills/optimize-vllm/SKILL.md) are for LLMs on GPUs (KV
cache dtype, CUDA graphs, speculative decoding, context headroom, KV offloading, tensor parallelism) and do not apply.
The image, dtype and scheduler were measured above. The remaining CPU settings, on the nightly image with the
configuration above, in this order (two runs each, the baseline at the start and the end):

| Variant | 500-token texts | 100-token texts |
|---|---|---|
| Baseline (start) | 4390-4400 t/s | 4740-4750 t/s |
| `attention-backend: CPU_ATTN` (vLLM logs `TRITON_ATTN` otherwise) | 4290-4310 t/s | 4580-4740 t/s |
| `enforce-eager: true` (no `torch.compile`) | 3370-3440 t/s | 3630-3660 t/s |
| `VLLM_CPU_OMP_THREADS_BIND=nobind`, `OMP_NUM_THREADS=32` (the catalog's setting for a shared machine) | 3750-4100 t/s | 4490-4560 t/s |
| **`VLLM_CPU_KVCACHE_SPACE=1`** (instead of 4) | 4190-4240 t/s | 4750-4830 t/s |
| Baseline (end) | 4280-4290 t/s | 4650-4720 t/s |

- The attention backend made no difference beyond the noise, so it is left to vLLM.
- `torch.compile` (the default) is worth 25 %.
- The automatic thread binding (one thread per physical core, one core left for the engine) beat leaving 32 threads to
  the scheduler by 5-12 %.
- The bidirectional attention keeps no KV cache, so `VLLM_CPU_KVCACHE_SPACE` was lowered to 1 GiB. The RAM use did not
  change (5.9 GiB idle, 6.4 GiB after inputs of 8000 tokens), so the 4 GiB were never touched.
- zentorch's SDPA for encoder attention (vllm-project/vllm#54508) needs AVX-512 and is not in the image.
- The final configuration: 4260 t/s (64 x 500 tokens), 4760 t/s (64 x 100 tokens), 3230 t/s (16 x 2000 tokens),
  1540 t/s (2 x 8000 tokens, 5.2 s for one), and a cosine similarity of 1.00000 with sentence-transformers.

Not tried:
- An int8 (W8A8) checkpoint: the CPU backend has oneDNN int8 kernels, but Zen 2 has no VNNI, the model is
  compute-bound in small matrices (hidden size 512), and it would need a quantization and a retrieval test.
- Several concurrent clients (the benchmark sends one request of 64 texts; vLLM batches concurrent requests in the
  same steps, so the throughput should be similar).
- `VLLM_CPU_SGL_KERNEL` (needs AMX).

Commands:

```sh
docker compose down
cd ../benchmark
# A variant of config.yaml (without the comments) and environment variables:
GPUS=none DOCKER_ARGS="-e VLLM_CPU_KVCACHE_SPACE=1" uv run -m agx_ai.benchmark.vllm.test_server \
    vllm/vllm-openai-cpu:v0.35.0-x86_64 /tmp/config-variant.yaml ../llama-cpp/llama-cpp.env
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9933 --env-file ../llama-cpp/llama-cpp.env --tests embedding \
    --embed-texts 64 --embed-tokens 500 --server-config /tmp/config-variant.yaml --label "..."
docker rm -f vllm-test
```
