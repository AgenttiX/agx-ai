# Qwen3-VL-Embedding-2B and Qwen3-VL-Reranker-2B on the CPU of agx-ai with vLLM

Serves [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) on port 9933 and
[Qwen3-VL-Reranker-2B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B) on port 9934 on the EPYC 7302 (Zen 2) of the
`agx-ai` LXC container, with the CPU build of vLLM, so that the RTX 3070 stays free for the LLMs. The ports, the
models and the API are those of [`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md), which serves
the same pair on the Radeon VII of agx-z2e ~15 times as fast; clients work with both.

| Server | Model | Context | RAM | Speed | Notes |
|---|---|---|---|---|---|
| [`config-qwen3-vl-embedding-2b.yaml`](config-qwen3-vl-embedding-2b.yaml), port 9933 | Qwen3-VL-Embedding-2B (BF16 checkpoint in FP32), text and images, up to 64 sequences and 16384 tokens per step | 8192 | 20-21.5 GiB (9.2 GiB of it the weights, 6 GiB the KV cache) | **347 t/s** for 500-token texts (1.6 s for one), 362 t/s for 100-token texts, 230 t/s for 8000-token texts (35 s for one); an image of 1600x1200 pixels 10.3-11.1 s | the embeddings of transformers in FP32: cosine similarity 1.000000 for texts of 30-3112 tokens and an image |
| [`config-qwen3-vl-reranker-2b.yaml`](config-qwen3-vl-reranker-2b.yaml), port 9934 | Qwen3-VL-Reranker-2B (BF16 checkpoint in FP32), text and images | 4096 | 20-21.5 GiB | ~340 t/s of prompts (measured with vLLM's default 15 threads): 65 s per question for 20 documents of ~1080 tokens (estimated ~35 s for 20 of ~600 tokens, the size of the retrieval test's chunks) | the scores of transformers in FP32 (within 2e-6); needs [`qwen3-vl-reranker.jinja`](qwen3-vl-reranker.jinja) |

Both servers use the same 16 cores: they are fast enough in turn (embed the question, then rerank its candidates), but
not at the same time (see [Both at once](#both-at-once)). No faster setting is left on this CPU: the
language model and the vision tower run at 1.0-1.2 TFLOPS of FP32 GEMMs and attention, near the ~1.5 TFLOPS of 16 Zen 2
cores at ~3 GHz, and Zen 2 has no BF16, VNNI or AVX-512 for a faster number format (see [Tuning](#tuning)). For bulk
indexing, the Radeon VII server or a GPU is the place.

The retrieval quality is that of the models: Qwen3-VL-Embedding-2B with the top 20 reranked by Qwen3-VL-Reranker-2B
found the right chunk first for 77.7 % of the questions of the retrieval test of
[`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md#more-models-next-to-hyperqwens-qwen4-2026-12-15)
(R@1 0.549 for the embedding model alone), in FP16 on the GPU; this server computes the same models in FP32.

## Hardware and software

| | |
|---|---|
| Computer | Proxmox VE host `agx-h12`: Supermicro H12SSL-i; this server runs in its LXC container `agx-ai` |
| OS | Ubuntu 26.04.1 LTS in the LXC container, kernel 7.0.14-34-pve |
| CPU | AMD EPYC 7302 (Zen 2, 16 cores, 32 threads, AVX2, no AVX-512, BF16 or VNNI). The container gets 24 of the 32 threads, which Proxmox picks at each boot (at the time of the tests 1, 5, 8-11, 13-29 and 31: at least one thread of each of the 16 cores) |
| RAM | 256 GB DDR4-2400 ECC RDIMM (8 × 32 GB SK Hynix HMA84GR7AFR4N-UH, dual-rank, one per channel in all 8 channels), of which 144 GiB are available to the container |
| NPU | none |
| GPU (not used) | NVIDIA GeForce RTX 3070 (Ampere, 8 GB GDDR6), see [`../vllm-rtx3070`](../vllm-rtx3070/README.md) |
| vLLM | `vllm/vllm-openai-cpu:v0.35.0-x86_64`, unchanged, the same as [`../vllm-zen2-qwen3-embedding`](../vllm-zen2-qwen3-embedding) (the latest release; the nightlies are newer) |

## Usage

```sh
docker compose up -d
```

- The configurations are given to `vllm serve --config`, with the API key of `../llama-cpp/llama-cpp.env` (see
  [`../llama-cpp`](../llama-cpp/README.md)). The models have to be in the Hugging Face cache (`HF_HUB_OFFLINE=1`):

  ```sh
  docker run --rm --memory 4g -v /home/mika/.cache/huggingface/hub:/root/.cache/huggingface/hub --entrypoint hf \
      vllm/vllm-openai-cpu:v0.35.0-x86_64 download Qwen/Qwen3-VL-Embedding-2B
  docker run --rm --memory 4g -v /home/mika/.cache/huggingface/hub:/root/.cache/huggingface/hub --entrypoint hf \
      vllm/vllm-openai-cpu:v0.35.0-x86_64 download Qwen/Qwen3-VL-Reranker-2B
  ```

- **The startup takes ~7 min per server**, and the reranker starts only when the embedding server is healthy (both
  would compete for the same cores): ~15 min in all. Most of it is the profiling run of the vision tower with 12
  images of the maximum size and the compilation of the language model (see [Startup](#startup)).
- Embeddings: http://localhost:9933/v1/embeddings, model id `Qwen/Qwen3-VL-Embedding-2B`, 2048 dimensions (any smaller
  size with `dimensions`), normalized. Send conversations as the model card does, the instruction as the system
  message and `"add_special_tokens": true` (otherwise vLLM leaves out the `<|endoftext|>` that the model pools, and
  R@1 fell from 0.549 to 0.352 on the Radeon VII); see the commands at the end and
  [`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md). Plain strings skip the chat template.
- Reranking: http://localhost:9934/rerank (or `/score`), model id `Qwen/Qwen3-VL-Reranker-2B`, a query and documents of
  up to 4096 tokens together. The score is the probability of "yes".
- Images: one per input (image URLs or data URLs), scaled to at most 1.31 megapixels (`max_pixels`, ~1280 tokens).

## Correctness

[`check_reference.py`](check_reference.py) (see the commands) compares the servers' outputs with transformers in FP32
on the CPU (`Qwen3VLForConditionalGeneration`, the last hidden state of the last token, normalized; for the reranker
the sigmoid of logit("yes") - logit("no") of the last token of the hand-formatted prompt of the model card), on the
token ids that the server's `/tokenize` gives for the same conversation:

| Input | Tokens | Cosine similarity with transformers |
|---|---|---|
| Queries in English and Finnish (query instruction) | 30, 36 | 1.000000, 1.000000 |
| Documents: English, Japanese, Python code | 41, 37, 51 | 1.000000 each |
| `agx_ai/benchmark/README.md`, 2000 and 12000 characters | 547, 3112 | 1.000000, 1.000000 |
| A 800x600 PNG image (the same 497 token ids as the processor of transformers) | 497 | 1.000000 |

| Reranker: "What is the capital of Finland?" | Server | transformers |
|---|---|---|
| "Helsinki is the capital of Finland." | 0.855329 | 0.855330 |
| "Finland has many lakes." | 0.352474 | 0.352476 |
| "Stockholm is the capital of Sweden." | 0.292737 | 0.292736 |
| 3000 characters of a README | 0.197349 | 0.197349 |

The relevant document's 0.855 is also the reference value of the Radeon VII server (with the template that always
appends `<|im_start|>assistant\n`, see [`qwen3-vl-reranker.jinja`](qwen3-vl-reranker.jinja)).

## Performance

On 2026-12-17 with the host quiet (a GEMM probe of one layer of 2048 tokens, [`gemm_threads.py`](gemm_threads.py) in the commands:
182-185 ms with 16 threads), one server at a time:

| Server | Test | Result |
|---|---|---|
| Embedding (16 threads, the configuration) | 64 texts of 500 tokens | 347 t/s; one text 1.61 s |
| | 64 texts of 100 tokens | 362 t/s; one text 0.35 s |
| | 4 texts of 8000 tokens | 230 t/s; one text 35 s |
| | 1600x1200 image (1271 tokens), one at a time / 8 at once | 10.3-11.1 s / 82.7 s for the 8 |
| Reranker (15 threads, vLLM's default binding; the configuration's 16 are ~8 % faster for the embedding model) | 20 documents of ~1080 tokens per question | 65 s per question (339 t/s) |

That is ~15 times slower than the same pair in FP16 on the Radeon VII (5607 t/s, 4.3 s to rerank 20 chunks of ~600
tokens): for a few questions at a time, with the embedding of the question and the reranking of 20 chunks of ~600 tokens taking ~0.4 s + ~35 s (estimated), this
is a server for background use (agents, batch questions), not for interactive search. Rerank fewer candidates (e.g.
the top 5-10) for faster answers.

**The host's other guests change these numbers.** From 2026-12-18 00:00 on, the same GEMM probe took 346-390 ms for
over an hour (other guests of `agx-h12` loading the same physical cores; the clock stayed at 3.3 GHz, no cgroup
throttling): the embedding server then gave 222-242 t/s for 500-token texts, images took 17 s, and the reranker 224 t/s.
Those runs were discarded except for the ratios below. Run the probe before a benchmark.

## Tuning

Measured on 2026-12-17 and 18 with [`../agx_ai/benchmark/bench_http.py`](../agx_ai/benchmark/bench_http.py)
`--tests embedding` (64 texts of 500 and 100 tokens, 4 of 8000, as plain text), images of 1600x1200 random pixels
(a new image each time, conversations as above: 1271 tokens after the scaling) and
[`../agx_ai/benchmark/bench_rerank.py`](../agx_ai/benchmark/bench_rerank.py) (20 documents per question), one server
at a time with the other stopped. The host runs other VMs, so the speeds vary by a few percent.

| Embedding server | 500-token texts | 100-token texts | 8000-token texts | Image | Startup | RAM |
|---|---|---|---|---|---|---|
| Auto thread binding: 15 cores (vLLM reserves the 16th for the engine), 16384 tokens per step | 315 t/s (1.86 s for one) | 324 t/s | 213 t/s (38 s for one) | 10.8-11.5 s | 7.5 min | 21.6 GiB |
| **16 threads, one per core** (`VLLM_CPU_NUM_OF_RESERVED_CPU=0`), 16384 tokens per step | **347 t/s** (1.61 s) | **362 t/s** | **230 t/s** (35 s) | 10.3-11.1 s | 9 min | 21.5 GiB |
| 16 threads, 8192 tokens per step | 339 t/s (1.51 s) | 341 t/s | 225 t/s (36 s) | 10.1-10.6 s | 7 min | 20.1 GiB |

- **Threads.** One thread per physical core: the default reserves a core for the engine, but the engine and the API
  server need little, and the SMT siblings of the bound cores are free for them. 16 threads were 7-12 % faster than
  15. 24 threads with the SMT siblings of the 8 cores whose both threads the container has were 27-37 % slower in a
  GEMM test (one layer of 2048 tokens: 182-185 ms with 16, 234-253 ms with 24): the AVX2 units are already busy, and
  the threads of the shared cores hold up the others.
- **8192 tokens per step** instead of 16384 was 2-6 % slower (about the noise), but starts 2 min faster and takes 1.4
  GiB less RAM. 16384 is kept.
- **Int8 (W8A8) is slower than FP32 on Zen 2.** vLLM's CPU path for W8A8 checkpoints is oneDNN's int8 GEMM, which has
  no fast kernel without VNNI: 0.48-0.77 TOPS vs 0.69-0.88 TFLOPS of FP32 for the shapes of the language model (dynamic
  per-token activations, per-channel weights, 2048 tokens; the relative error was 1.5 %). No checkpoint was made.
- **zentorch** (AMD's ZenDNN plugin for PyTorch, which vLLM uses for linears and attention when it is installed: its
  `ZenCpuPlatform`) is not in the image. Its FP32 linear was as fast as vLLM's oneDNN path (0.93-1.22 vs 1.01-1.38
  TFLOPS, within the noise), and its SDPA refuses FP32 on Zen 2 ("FP32 requires" AVX-512). Not used.
- **The vision tower's attention** runs with PyTorch's SDPA (flash attention on the CPU) at 0.85-0.90 TFLOPS: 3 s of the
  ~10.5 s of an image (16 heads of 64, ~5000 patches, 24 layers with full attention), the rest its GEMMs (~3 s) and the
  ~1270 tokens in the language model (~3.6 s). Smaller images would be faster (the attention grows with the square of
  the patches), at the cost of detail: `max_pixels` is kept at the 1.31 megapixels of the Radeon VII server, so that
  both give the same embeddings.
- FP32 throughout: Zen 2 has no BF16 instructions (BF16 and FP16 were 5-6 times slower for EmbeddingGemma 2 on the
  Threadripper 3970X, [`../vllm-zen2-embeddinggemma2`](../vllm-zen2-embeddinggemma2/README.md)), and the BF16
  checkpoints convert to FP32 exactly.
- The settings measured on the Threadripper 3970X for Qwen3-Embedding (`torch.compile` 12 % faster than eager, the
  attention backend without effect, the prefix cache free) were not measured again,
  [`../vllm-zen2-qwen3-embedding`](../vllm-zen2-qwen3-embedding/README.md#optimization-with-the-optimize-vllm-skill-2026-10-31).

### Startup

The first start took 7 min (embedding server: 1.5 min for the profiling of the vision tower with 12 images, 3 min
until the compilation, 1.5 min for compiling and warming up the language model, 1.2 min for the KV cache and the final
warmup), with both servers at once 15+ min (they compete for the same cores, so the reranker waits for the embedding
server). The compile cache did not load on that start (`'function' object has no attribute 'finalize_loading'`, vLLM's
open bug [vllm-project/vllm#60611](https://github.com/vllm-project/vllm/issues/60611) with the CPU's
`DYNAMO_TRACE_ONCE`, fix [vllm-project/vllm#60661](https://github.com/vllm-project/vllm/pull/60661) not merged), so
the language model is compiled again. Each start since took 4-9 min per server (with the host quiet or busy alike), all of them compiling again.

### Both at once

Both servers busy at once (with the host busy, see above; the ratios to the same servers alone at the same time): the
embedding server gave 125 instead of 232 t/s (0.54) and the reranker 162 instead of 224 t/s (0.72). They share the
16 cores, and their OpenMP threads displace each other. In a retrieval pipeline they take turns (embed the question,
then rerank), so they do not collide; if they are often busy together (an indexing job during searches), split the
cores (TODO.md).

## Commands

```sh
# An embedding (the instruction as the system message, the tokenizer's <|endoftext|> at the end)
curl -s http://localhost:9933/v1/embeddings -H "Authorization: Bearer $LLAMA_API_KEY" -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen3-VL-Embedding-2B", "add_generation_prompt": true, "add_special_tokens": true,
         "messages": [{"role": "system", "content": [{"type": "text", "text": "Retrieve text relevant to the user'"'"'s query."}]},
                      {"role": "user", "content": [{"type": "text", "text": "How do I start the embedding server?"}]}]}'
# Reranking
curl -s http://localhost:9934/rerank -H "Authorization: Bearer $LLAMA_API_KEY" -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen3-VL-Reranker-2B", "query": "What is the capital of Finland?",
         "documents": ["Helsinki is the capital of Finland.", "Finland has many lakes."]}'
# Correctness against transformers in FP32 (the second command in the vLLM image, with the servers idle)
# (--multi-image: also inputs with 2 to 8 images, for servers that take them)
uv run vllm-zen2-epyc-qwen3-embedding/check_reference.py query /tmp/server.json --env-file llama-cpp/llama-cpp.env
docker run --rm --memory 24g -e HF_HUB_OFFLINE=1 -v /home/mika/.cache/huggingface/hub:/root/.cache/huggingface/hub \
    -v $PWD/vllm-zen2-epyc-qwen3-embedding:/s:ro -v /tmp:/data --entrypoint python3 \
    vllm/vllm-openai-cpu:v0.35.0-x86_64 -I /s/check_reference.py reference /data/server.json
# Is the host quiet? One layer of 2048 tokens: 182-185 ms when quiet. Give it one CPU of each core (the CPUs that the
# servers' logs list as "core ids"; 14,16-29,31 at the time of the tests)
docker run --rm --memory 8g --cpuset-cpus 14,16-29,31 -e OMP_NUM_THREADS=16 \
    -v $PWD/vllm-zen2-epyc-qwen3-embedding:/s:ro --entrypoint python3 vllm/vllm-openai-cpu:v0.35.0-x86_64 \
    -I /s/gemm_threads.py 16
# Speed (one server at a time)
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env --tests embedding \
    --embed-texts 64 --embed-tokens 500 --server-config vllm-zen2-epyc-qwen3-embedding/config-qwen3-vl-embedding-2b.yaml \
    --label "..."
uv run -m agx_ai.benchmark.bench_rerank --url http://localhost:9934 --env-file llama-cpp/llama-cpp.env \
    --questions 6 --docs 20 --doc-tokens 600 --label "..."
```

The results are in [`../benchmark/results/agx-ai.jsonl`](../benchmark/results/agx-ai.jsonl) (labels starting with
"zen2-epyc vLLM CPU Qwen3-VL-Embedding-2B") and [`../benchmark/results/agx-ai-embedding.jsonl`](../benchmark/results/agx-ai-embedding.jsonl)
(the reranker).
