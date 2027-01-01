# Embedding models on the Radeon VII with vLLM

Serves embeddings on port 9933 and a reranker on port 9934 on the Radeon VII of agx-z2e, by default Qwen3-VL-Embedding-2B and
Qwen3-VL-Reranker-2B (since 2026-12-16, started and stopped with Qwen4 by `uv run agx-ai start` / `stop`), next to Qwen4-35B-A3B of agx-z2e's default
[`../vllm-rtx3090-hyperqwen-qwen4`](../vllm-rtx3090-hyperqwen-qwen4/README.md), which also
uses 2.4 GiB of the Radeon VII for the experts of 5 layers (2.2 GiB stay free; the fit tests below were made with its vision service there, 1.7-4.7 GiB), or of [`../vllm-rtx3090/qwen4.md`](../vllm-rtx3090/qwen4.md) in its 262k-rvii configuration
(`QWEN4_CONFIG=config-qwen4-35b-a3b-262k-rvii.yaml`), whose expert worker and vision service use more of it (only
EmbeddingGemma 2 and Qwen3-Embedding-4B were tested there). `EMBEDDING_CONFIG` and `RERANKER_CONFIG` select the YAML
files. The image is `ghcr.io/agenttix/agx-ai/vllm-gfx906:v0.36` (= `latest`) of [`../vllm-radeon-vii`](../vllm-radeon-vii)
(vLLM v0.36.0 for gfx906 since [2027-01-01](changelog.md#2027-01-01-vllm-v0360), before v0.33.0, [`../vllm-gfx906`](../vllm-gfx906)); the Qwen3-VL models need its build with the RoPE fix of
2026-12-15. Not next to `../vllm-radeon-vii`, `../llama-cpp-radeon-vii` or the 1M configurations of Qwen4
(`../vllm-rtx3090/qwen4.md`'s and `rvii-1m` of `../vllm-rtx3090-hyperqwen-qwen4`), which take the whole GPU; the default
of the latter has 1M tokens too and runs next to the default pair here, but the larger models below were tested only
with its vision service (now its `512k` variant with `QWEN4_VISION_DEVICE=rvii`). The CPU
servers [`../vllm-zen2-embeddinggemma2`](../vllm-zen2-embeddinggemma2) and
[`../vllm-zen2-qwen3-embedding`](../vllm-zen2-qwen3-embedding) serve EmbeddingGemma 2 and Qwen3-Embedding on the
same port (9933), so only one of them runs at a time.

Next to Mistral 5 Nano ([`../vllm-rtx3090-mistral5`](../vllm-rtx3090-mistral5/README.md), whose experts take the rest
of the Radeon VII), the same pair runs with its weights in pinned RAM ([`docker-compose.ram.yml`](docker-compose.ram.yml),
[below](#weights-in-ram-next-to-mistral-5-nano-2026-12-18)): `uv run agx-ai start vllm-rtx3090-mistral5` starts it so.

| Configuration | Model | Context | VRAM | RAM | 500-token texts | 100-token texts | Single text | Notes |
|---|---|---|---|---|---|---|---|---|
| [`config-embeddinggemma2.yaml`](config-embeddinggemma2.yaml) | EmbeddingGemma 2 (BF16 checkpoint in FP16), up to 64 sequences per step | 8192 | ~2.1 GiB, 2.9 GiB peak | 3.3 GiB | **28585 t/s** (13421 t/s before the kernels of 2026-12-14) | | 0.04 s (500 tokens) | retrieval R@1 0.476 ([test](#more-models-next-to-hyperqwens-qwen4-2026-12-15)); 6-7 times the CPU server (4260-4700 t/s); attention with GEMMs and tuned rocBLAS solutions ([Kernels](#kernels-2026-12-14)) |
| [`config-qwen3-embedding-4b.yaml`](config-qwen3-embedding-4b.yaml) | Qwen3-Embedding-4B, int8 weights in groups of 32 (built locally, see below) | 8192 | ~6.3 GiB, 7.5 GiB peak | | **2316-2330 t/s** (2191-2199 t/s with Triton's attention tiles, 2000-2047 t/s before them) | | 0.33 s | R@1 0.595; fits next to Qwen4's images (peak 10.4 GiB); 11-14 times the CPU server (170-215 t/s); the FP16 checkpoint (1504-1808 t/s) did not fit; the attention in a HIP kernel ([Kernels](#kernels-2026-12-14)) |
| [`config-qwen3-embedding-8b.yaml`](config-qwen3-embedding-8b.yaml) | Qwen3-Embedding-8B, int8 weights in groups of 32 | 8192 | ~10.6 GiB | | 1046 t/s | | 0.67 s | R@1 0.602, within the noise of the 4B at half its speed; fits next to Qwen4's images and videos (peak 14.5 GiB) |
| [`config-qwen3-vl-embedding-2b.yaml`](config-qwen3-vl-embedding-2b.yaml) | Qwen3-VL-Embedding-2B FP16: text, images and videos | 8192 | ~6.8 GiB | | 3789 t/s | | 0.17 s, an image 1.5-1.8 s | R@1 0.549 with `"add_special_tokens": true` ([why](#more-models-next-to-hyperqwens-qwen4-2026-12-15)); fits next to Qwen4's images and videos (peak 10.8 GiB) |
| **Default:** [`config-qwen3-vl-embedding-2b-rerank.yaml`](config-qwen3-vl-embedding-2b-rerank.yaml) + reranker [`config-qwen3-vl-reranker-2b.yaml`](config-qwen3-vl-reranker-2b.yaml) | Qwen3-VL-Embedding-2B (no videos) + Qwen3-VL-Reranker-2B FP16 | 4096 each | ~11.5 GiB together | | 5607 t/s | | 0.16 s; 4.3 s per question to rerank 20 chunks | **R@1 0.777** with the top 20 reranked; text and images (both servers, [up to 8 per input](#several-images-per-input-2026-12-19)); fits next to Qwen4's images and videos (peak 15.2-15.3 GiB, also with images to both servers); the reranker needs [`qwen3-vl-reranker.jinja`](qwen3-vl-reranker.jinja) |
| **Next to Mistral 5 Nano:** [`docker-compose.ram.yml`](docker-compose.ram.yml) with [`config-qwen3-vl-embedding-2b-ram.yaml`](config-qwen3-vl-embedding-2b-ram.yaml) + reranker [`config-qwen3-vl-reranker-2b-ram.yaml`](config-qwen3-vl-reranker-2b-ram.yaml) | the same pair, the weights in pinned RAM, all 60 compute units while Mistral is idle, 40 while it generates | 4096 each | ~2.8 GiB together, 3.3 GiB peak | 7.2 + 8.4 GB (resident) | 5526-5574 t/s (4356-4384 t/s on 40 compute units) | | 0.21 s; 1.66-1.72 s to rerank 20 chunks of ~500 tokens (2.1 s on 40) | the same embeddings and scores as in VRAM, [up to 8 images per input](#several-images-per-input-2026-12-19); Mistral keeps 77-83 of 92-97 t/s while both work without a pause (41-44 t/s on all compute units) ([below](#weights-in-ram-next-to-mistral-5-nano-2026-12-18)) |
| [`config-embeddinggemma2.yaml`](config-embeddinggemma2.yaml) + reranker [`config-qwen3-reranker-4b.yaml`](config-qwen3-reranker-4b.yaml) | EmbeddingGemma 2 + Qwen3-Reranker-4B int8 | 8192 / 4096 | ~8.0 GiB together | | 28585 t/s | | 8.7 s per question to rerank 20 chunks | R@1 0.763 with the top 20 reranked; text only; fits (peak 12.1 GiB) |
| [`config-qwen3-embedding-4b-rerank.yaml`](config-qwen3-embedding-4b-rerank.yaml) + reranker [`config-qwen3-reranker-4b.yaml`](config-qwen3-reranker-4b.yaml) | Qwen3-Embedding-4B int8 without CUDA graphs + Qwen3-Reranker-4B int8 | 4096 each | ~11.8 GiB together | | 1912 t/s | | 0.42 s; 9.2 s per question to rerank 20 chunks | R@1 0.765 with the top 20 reranked (measured with config-qwen3-embedding-4b.yaml, the same model and chunks of up to ~1000 tokens); text only; barely fits (peak 15.6 GiB); with the 8192-token config and CUDA graphs, the embedding server ran out of memory |
| [`config-qwen3-vl-embedding-8b.yaml`](config-qwen3-vl-embedding-8b.yaml) | Qwen3-VL-Embedding-8B, int8 weights in groups of 32: text and images | 4096 | ~11.8 GiB | | 1121 t/s | | 0.53 s, an image 2.8-4 s | R@1 0.584; barely fits next to Qwen4's images and videos (peak 15.6 GiB of 16.0) |

The VRAM is that of the Radeon VII minus Qwen4's idle vision service (1.7 GiB); "peak" is the whole Radeon VII while
Qwen4 encoded new images and a video during the load (see the fit test). The embeddings match FP32 CPU servers: cosine
similarity 0.999999-1.000000 for EmbeddingGemma 2, 0.99965-0.99984 for the int8 Qwen3-Embedding-4B (FP16:
0.999997-0.999999), 0.99967-0.99984 for the int8 Qwen3-Embedding-8B and 0.99954-0.99984 for the int8
Qwen3-VL-Embedding-8B, for 10 texts of 5 to ~3000 tokens in several languages and code
([`../agx_ai/benchmark/embedding_compare.py`](../agx_ai/benchmark/embedding_compare.py)). On the GPU, EmbeddingGemma 2's
bidirectional attention is right in v0.33.0 (on the CPU, v0.32.0 and v0.33.0 made it causal).

## Hardware

| | |
|---|---|
| Computer | Desktop computer with an ASUS ROG Zenith II Extreme (TRX40) motherboard |
| OS | Ubuntu 26.04.1 LTS (Kubuntu), kernel 7.0.0-48-generic |
| CPU | AMD Ryzen Threadripper 3970X (Zen 2, 32 cores, 64 threads) |
| RAM | 128 GB DDR4-2666 (8 x 16 GB Kingston 9965745-002.A00G unbuffered DIMMs, ECC), 125.6 GiB visible to the OS |
| NPU | none |
| GPU | AMD Radeon VII, shared with Qwen4's expert worker and vision service (the RTX 3090 runs Qwen4 itself) |
| GPU architecture | GCN 5.1 (Vega 20, gfx906), 60 CUs, PCIe 3.0 x16 |
| VRAM | 16 GB HBM2 (16368 MiB) |

## Measurements (2026-12-12)

With `bench_http.py --tests embedding --embed-texts 64 --embed-tokens 500`, next to Qwen4 262k-rvii, which used
3902 MiB of the Radeon VII when idle. "Peak" is the whole Radeon VII.

**The budget.** Qwen4's vision service needs another ~3.1 GB of the Radeon VII while it encodes an image (2.2 GB of
the vision tower and a 924 MiB activation), ~7 GB with the expert worker; Qwen4's README gives 6.2 GiB for the worker and
the vision tower. That leaves ~9 GB for the embedding server. The check sends images with new random pixels to Qwen4
during the embedding benchmark: the benchmark's own image test sends the same image every time, which Qwen4 then takes
from its cache (168 ms instead of 1.4 s) without running the vision tower. A refused allocation does not show in a peak
VRAM log either; Qwen4's log says "Radeon VII vision service failed" when it falls back to the CPU.

**Qwen3-Embedding-4B in int8 (2026-12-13).** The checkpoint rounds the projections' BF16 weights to int8 (symmetric,
a scale per 32 weights, no calibration; the token embedding stays BF16) with
[`../agx_ai/vllm/quantize/qwen35_dense_w4a16.py`](../agx_ai/vllm/quantize/qwen35_dense_w4a16.py):

```sh
cd agx_ai/vllm/quantize
docker run --rm -v ~/.cache/huggingface:/root/.cache/huggingface -v ~/.cache/vllm-models:/models -v $PWD:/work -w /work \
    -e HF_HUB_OFFLINE=1 --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-gfx906:latest qwen35_dense_w4a16.py \
    --bits 8 --group-size 32 --device cpu \
    /root/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-4B/snapshots/5cf2132abc99cad020ac570b19d031efec650f2b \
    /models/Qwen3-Embedding-4B-W8A16-g32
```

vLLM ran its int8 weights with exllama, whose kernels sum in fp16: for up to 50 tokens its own kernel, which
overflowed (NaN embeddings for all texts of up to 50 tokens: the model has a few activation channels in the
thousands), and for more tokens the dequantized weights with `hipblasHgemm` (relative error 1.3e-2 instead of 1e-3;
cosine similarity 0.9982-0.9994). The image now dequantizes symmetric int8 weights in PyTorch and multiplies them with
fp32 sums ([`../vllm-radeon-vii/vllm-gfx906.patch`](../vllm-radeon-vii/vllm-gfx906.patch)), 12 % slower than exllama
but right. Next to Qwen4 262k-rvii with 6 new random images during the benchmark (none fell back to the CPU):

| Checkpoint | Speed | Radeon VII peak (with Qwen4's images) | Cosine similarity with the FP32 CPU server |
|---|---|---|---|
| groups of 128, exllama's fp16 sums | 2282-2290 t/s | 11385 MiB | NaN for texts of up to 50 tokens, else 0.9982-0.9994 |
| groups of 128 | 2014-2024 t/s | 11357 MiB | 0.99949-0.99977 (mean 0.99964) |
| **groups of 32 (the config)** | **2000-2026 t/s** | **11615 MiB** | **0.99965-0.99984 (mean 0.99979)** |

**Qwen3-Embedding-4B in FP16 (7.54 GiB of weights, 2026-12-12):**

| Variant | Speed | Radeon VII peak (with Qwen4 idle) | Notes |
|---|---|---|---|
| prefill chunks of 8192 tokens, 1.16 GiB KV cache | 1808 t/s | 14572 MiB | |
| chunks of 4096 | 1771 t/s | 13948 MiB | |
| chunks of 2048 (the config) | 1504 t/s | 13556 MiB | Qwen4's images fell back to the CPU (out of memory) |
| chunks of 2048, context 4096 (0.6 GB KV cache) | 1513 t/s | 13024 MiB | Qwen4's images fell back to the CPU: 6 of 6 |
| chunks of 8192, int8 KV cache (`int8_per_token_head`, 0.6 GB) | 1717 t/s | 14006 MiB | cosine similarity down to 0.9973 (mean 0.9993) |
| the fork's gfx906 FA attention instead of Triton's | | | out of memory at the first batch: a 2.62 GiB query buffer padded to the longest text |

Without Qwen4's images (e.g. with its vision tower on the CPU), the 8192-token chunks are the fastest.

**EmbeddingGemma 2 (0.51 GiB of weights):** 13259 t/s with chunks of 8192 tokens (the minimum: the bidirectional
attention needs the whole text in one chunk), 13428 t/s with 16384 (+448 MiB at the peak). The Radeon VII peaked at
6450 MiB alone and at 8718 MiB while Qwen4 encoded 6 new images (1.4-3.5 s each, on the Radeon VII), with 10400-11400 t/s
during the images.

## Retrieval (2026-12-14)

[`../agx_ai/benchmark/embedding_retrieval_eval.py`](../agx_ai/benchmark/embedding_retrieval_eval.py) on a corpus of this
repository's Markdown files and ten packages of the Python 3.14 standard library, as in
[`../llama-cpp-zen2-qwen3-embedding`](../llama-cpp-zen2-qwen3-embedding/README.md#retrieval-test), in chunks of 2500
characters: 2063 chunks now (1013 in October, so the numbers are not comparable with those there). Qwen4-35B-A3B wrote
one question for each of 300 random chunks (299 questions). Each server ran alone on the Radeon VII (the int8
checkpoints' configuration as it is; FP16 with `gpu-memory-utilization: 0.95`). The results are in
[`../benchmark/results/agx-z2e-kubuntu-embedding.jsonl`](../benchmark/results/agx-z2e-kubuntu-embedding.jsonl).

| Model | R@1 | R@5 | R@10 | MRR | Time for the 2063 chunks |
|---|---|---|---|---|---|
| Qwen3-Embedding-4B FP16 | 0.492 | 0.823 | 0.896 | 0.634 | 869 s |
| **Qwen3-Embedding-4B int8, groups of 32 (the config)** | **0.495** | **0.819** | **0.893** | **0.633** | **754 s** |
| Qwen3-Embedding-4B int8, groups of 128 | 0.492 | 0.823 | 0.893 | 0.633 | 753 s |
| EmbeddingGemma 2 (the default config) | 0.361 | 0.719 | 0.799 | 0.520 | 157 s |

- The int8 checkpoints retrieve as well as FP16: they differ by at most one of the 299 questions (0.003) at every k.
- Qwen3-Embedding-4B finds the right chunk among the top 10 for 9 more questions in 100 than EmbeddingGemma 2, at 5
  times the time.
- The corpus was made from the working tree, which included 276 chunks of the copies of this repository in
  `.claude/worktrees` (53 of them identical to other chunks). Near-duplicates lower R@1 for all models alike, so the
  comparison holds, but the absolute numbers are lower than on a clean corpus. The corpus is now made by
  [`../agx_ai/benchmark/embedding_corpus.py`](../agx_ai/benchmark/embedding_corpus.py) from a git commit, without
  them (1774 chunks at commit 243fd95, Python 3.14.4, no duplicates); its chunks are deterministic, the questions
  depend on the LLM that writes them.

Not tried: an int4 or GPTQ-calibrated checkpoint of Qwen3-Embedding-4B (int8 already matches FP16), FP32 for EmbeddingGemma 2 (FP16 already matches the FP32 CPU server), and a video in Qwen4 next to the embedding server.

## More models next to HyperQwen's Qwen4 (2026-12-15)

Qwen4-35B-A3B of [`../vllm-rtx3090-hyperqwen-qwen4`](../vllm-rtx3090-hyperqwen-qwen4/README.md) (agx-z2e's default)
used the Radeon VII only for its vision service until 2026-12-16 (now `QWEN4_VISION_DEVICE=rvii`): 1.7 GiB when idle, up to 4.7 GiB while it encodes an image or a video.
That leaves ~11 GiB for embedding models and rerankers.

**The retrieval test.** [`../agx_ai/benchmark/embedding_retrieval_eval.py`](../agx_ai/benchmark/embedding_retrieval_eval.py)
on a corpus of this repository at commit f1d48ef and ten packages of the Python 3.14 standard library
([`embedding_corpus.py`](../agx_ai/benchmark/embedding_corpus.py): 1825 chunks of 224 files). Qwen4 wrote one
question for each of 1200 random chunks; 898 questions remained after the cleaning, about 3 times as many as on
2026-12-14, so these numbers are not comparable with the ones above. Every model used the prompt of its model card
(see [`../agx_ai/benchmark/README.md`](../agx_ai/benchmark/README.md)). The rerankers reordered the top 20 chunks of an
embedding run. With 898 questions, R@1 of a single run has a standard error of ~1.6 points; `compare` gives the paired
differences with bootstrap intervals. The servers ran one at a time, next to Qwen4. The results are in
[`../benchmark/results/agx-z2e-kubuntu-embedding.jsonl`](../benchmark/results/agx-z2e-kubuntu-embedding.jsonl).

| Model | Prompt | R@1 | R@5 | R@10 | MRR | Time for the 1825 chunks (or the reranking) |
|---|---|---|---|---|---|---|
| EmbeddingGemma 2 FP16 | none | 0.389 | 0.677 | 0.752 | 0.512 | 138 s |
| EmbeddingGemma 2 FP16 | card (`task: search result \| query: `, `title: none \| text: `) | 0.476 | 0.763 | 0.832 | 0.603 | 141 s |
| Qwen3-VL-Embedding-2B FP16 | none, plain text without the chat template | 0.465 | 0.728 | 0.803 | 0.584 | 344 s |
| Qwen3-VL-Embedding-2B FP16 | card: chat template with the instructions, `add_special_tokens` | 0.549 | 0.802 | 0.856 | 0.664 | 381 s |
| Qwen3-Embedding-4B int8 | none | 0.533 | 0.771 | 0.827 | 0.639 | 661 s |
| Qwen3-Embedding-4B int8 | card (`Instruct: Given a web search query, ...\nQuery:`) | 0.595 | 0.816 | 0.859 | 0.692 | 653 s |
| Qwen3-Embedding-8B int8 | card | 0.602 | 0.837 | 0.876 | 0.701 | 1229 s |
| Qwen3-VL-Embedding-8B int8 | card, as the 2B | 0.584 | 0.841 | 0.885 | 0.693 | 1438 s |
| EmbeddingGemma 2 + Qwen3-Reranker-4B int8 | card | 0.763 | 0.876 | 0.878 | 0.815 | 7785 s (8.7 s per question) |
| Qwen3-Embedding-4B + Qwen3-Reranker-4B int8 | card | **0.765** | **0.886** | 0.890 | **0.821** | 8256 s (9.2 s per question) |
| Qwen3-Embedding-4B + Qwen3-VL-Reranker-2B FP16 | card | **0.781** | 0.885 | 0.890 | **0.829** | 4023 s (4.5 s per question; the unit tests ran against the server for ~30 s of it) |
| **Qwen3-VL-Embedding-2B + Qwen3-VL-Reranker-2B FP16** | card | 0.777 | 0.884 | 0.889 | 0.827 | 3847 s (4.3 s per question) |

- **The prompts matter more than the model.** The card's prompts raised R@1 by 0.06-0.09 for every model.
  - A paraphrase of Qwen3-Embedding's instruction ("Given a question, retrieve passages that answer the question")
    lowered R@1 of the 4B to 0.316.
  - Qwen3-VL-Embedding through the `messages` of `/v1/embeddings` needs `"add_special_tokens": true`: the tokenizer
    appends the `<|endoftext|>` that the card's implementation pools, but vLLM leaves it out of conversations. Without it,
    R@1 was 0.352 (2B) and 0.391 (8B), below plain text. The requests then give the card's input exactly (cosine
    similarity 1.000000 with the template sent as plain text).
- **Larger embedding models gain little.** Qwen3-Embedding-8B vs 4B: R@1 +0.008 (-0.017 to +0.032), R@10 +0.018
  (+0.002 to +0.033), at twice the time. Qwen3-Embedding-4B vs EmbeddingGemma 2: R@1 +0.119 (+0.085 to +0.154).
  Qwen3-VL-Embedding-8B retrieves text like Qwen3-Embedding-8B (R@1 -0.019, -0.046 to +0.008; R@10 +0.009, -0.006 to
  +0.023) and also embeds images.
- **The reranker gains most.** Qwen3-Reranker-4B raised R@1 by 0.170 (+0.144 to +0.198) after Qwen3-Embedding-4B and
  by 0.287 after EmbeddingGemma 2; Qwen3-VL-Reranker-2B by 0.186 (+0.155 to +0.217) after Qwen3-Embedding-4B and by
  0.228 after Qwen3-VL-Embedding-2B. The VL reranker was as good as the 4B text reranker (R@1 +0.016, -0.008 to
  +0.039) at half the time. After a reranker the embedders were equal (EmbeddingGemma 2 vs Qwen3-Embedding-4B: R@1 +0.002, -0.019 to +0.023;
  Qwen3-VL-Embedding-2B vs Qwen3-Embedding-4B: -0.003, -0.018 to +0.010):
  what remains is whether the chunk is in the top 20 at all (88 % for EmbeddingGemma 2, 89 % for the 4B, 90 % for the 8B).
  The price is the time: 4.3-9 s per question for 20 chunks of ~600 tokens.
- **The int8 checkpoints** of Qwen3-Embedding-8B, Qwen3-VL-Embedding-8B and Qwen3-Reranker-4B were made as
  Qwen3-Embedding-4B's (the command above, with their snapshots and `/models/<name>-W8A16-g32`; the vision tower and
  the token embedding stay FP16), and the files other than the weights (tokenizer, templates, pooling configs) copied
  from the snapshots.
- **Checks of the quantized checkpoints** against FP32 CPU servers (`embedding_compare.py`, 10 texts of 5 to ~3000
  tokens): Qwen3-Embedding-8B int8 0.99967-0.99984 (mean 0.99980), Qwen3-VL-Embedding-8B int8 0.99954-0.99984 (mean
  0.99974). The rerankers' scores were compared with `/classify` of the reference prompt (see below).

**The rerankers' templates.** vLLM v0.33 builds a wrong prompt for both rerankers unless told otherwise:
- Qwen3-Reranker-4B: the generic chat template of `tokenizer_config.json` wins over the checkpoint's
  `chat_template.jinja`, and an irrelevant document scored 0.86 instead of 0.00. The config sets `chat-template`.
- Qwen3-VL-Reranker-2B: `/rerank` and `/score` render the template without `add_generation_prompt`, so the
  checkpoint's `additional_chat_templates/reranker.jinja` leaves out `<|im_start|>assistant\n`. The scores were
  0.987 / 0.209 / 0.429 instead of the reference's 0.855 / 0.133 / 0.351. [`qwen3-vl-reranker.jinja`](qwen3-vl-reranker.jinja)
  always appends it (then 0.856 / 0.133 / 0.351).

**Speed** (`bench_http.py --tests embedding --embed-texts 64 --embed-tokens 500`, Qwen4 idle):

| Model | 500-token texts | Single text |
|---|---|---|
| Qwen3-VL-Embedding-2B FP16 (8192 tokens) | 3789 t/s | 0.17 s |
| Qwen3-VL-Embedding-2B FP16 (`-rerank`: 4096 tokens, next to the idle reranker) | 5607 t/s | 0.16 s |
| Qwen3-Embedding-4B int8 (`-rerank`: eager, 4096 tokens, next to the idle reranker) | 1912 t/s (2316-2330 with CUDA graphs) | 0.42 s |
| Qwen3-Embedding-8B int8 | 1046 t/s | 0.67 s |
| Qwen3-VL-Embedding-8B int8 (the config: 4096 tokens; 1045 t/s with 8192) | 1121 t/s | 0.53 s |
| Qwen3-Reranker-4B int8 (reranking) | ~1500-1900 t/s of prompts | 9 s per question (20 chunks) |
| Qwen3-VL-Reranker-2B FP16 (reranking) | ~3500 t/s of prompts | 4.3-4.5 s per question (20 chunks) |

An image (1600x1200 pixels) took 1.5-1.8 s with Qwen3-VL-Embedding-2B, 3-4 s with the 8B.

**Fit next to Qwen4's images and videos.** Each server was loaded with 500-token texts (and with new random images to
the VL embedding models, and 40 questions of reranking to the rerankers) while Qwen4 encoded 4 new random images and a
10-s video. A fallback is Qwen4's "Radeon VII vision service failed" (it then encodes on the CPU).

| Servers on the Radeon VII | Radeon VII, Qwen4 idle | Peak | Qwen4's fallbacks to the CPU |
|---|---|---|---|
| Qwen3-Embedding-4B int8 (2026-12-15, before) | 7.8 GiB | 10.4 GiB | 0 |
| Qwen3-Embedding-8B int8 | 12.3 GiB | 14.5 GiB | 0 |
| Qwen3-VL-Embedding-8B int8, 8192 tokens, videos, 1.16 GiB KV cache | 15.1 GiB | 15.9 GiB | 5 of 5 |
| **Qwen3-VL-Embedding-8B int8, 4096 tokens, no videos (the config)** | 13.5 GiB | 15.6 GiB | 0 (one image of the embedding server took 34 s) |
| Qwen3-VL-Embedding-2B FP16 alone (the config, 8192 tokens, videos) | 8.5-8.8 GiB | 10.8 GiB | 0 |
| Qwen3-VL-Embedding-2B (the config) + Qwen3-VL-Reranker-2B | 14.5 GiB | 15.7 GiB | 4 of 5 |
| **Qwen3-VL-Embedding-2B, 4096 tokens, no videos ([`config-qwen3-vl-embedding-2b-rerank.yaml`](config-qwen3-vl-embedding-2b-rerank.yaml)) + Qwen3-VL-Reranker-2B** | 13.1 GiB | 15.2 GiB; 15.3 GiB with images to the reranker too | 0 |
| Qwen3-Embedding-4B int8 (8192 tokens, CUDA graphs) + Qwen3-Reranker-4B int8 | ~14 GiB | | the embedding server ran out of memory under load (HTTP 500, EngineDeadError) |
| Qwen3-Embedding-4B int8 ([`config-qwen3-embedding-4b-rerank.yaml`](config-qwen3-embedding-4b-rerank.yaml): eager, 4096 tokens) + Qwen3-Reranker-4B int8 | 13.5 GiB | 15.6 GiB | 0 |
| **EmbeddingGemma 2 (the config) + Qwen3-Reranker-4B int8** | 9.7 GiB | 12.1 GiB | 0 |

**Qwen4's speed while the Radeon VII is busy** (Qwen3-VL-Embedding-2B and Qwen3-VL-Reranker-2B embedding texts and
images and reranking without pause; `bench_http.py --tests chat depth --depth 32000 --long-requests 1`, alternating):

| Radeon VII servers | Chat | Generation at 32k | Prompt of 32k |
|---|---|---|---|
| idle | 304.3 / 301.3 t/s | 391.4 / 390.3 t/s | 7058 / 7026 t/s |
| busy (junction 80 °C instead of 43 °C) | 292.6 / 297.3 t/s | 389.1 / 389.8 t/s | 7013 / 7018 t/s |

The text speeds are the same within the noise (chat -1 to -4 %, the 32k request -0.3 %), as the default runs only
Qwen4's vision tower on the Radeon VII.

**The RoPE fix.** The image's `VLLM_ROPE_ON_DEMAND` (on by default, [`../vllm-radeon-vii/kernels.patch`](../vllm-radeon-vii/kernels.patch))
computes the cos/sin values of the current positions instead of keeping a table, but Qwen3-VL's vision tower reads the
table through `get_cos_sin`, which then crashed at startup (`'NoneType' object is not subscriptable`). `get_cos_sin`
now computes its rows too; the image embeddings are the same as with the table (cosine similarity 1.000000 for 4 images).

## Kernels (2026-12-14)

Profiled with the torch profiler (one request of 64 texts of ~480 tokens, 30518 tokens in all, the Radeon VII alone):

| GPU time per batch | EmbeddingGemma 2 before | after | Qwen3-Embedding-4B int8 |
|---|---|---|---|
| GEMMs (rocBLAS) | 669 ms (31 %, 11 TFLOPS) | 498 ms with tuned solutions | 11.1 s (80 %, ~20 TFLOPS; 27 in theory) |
| Attention | 1401 ms (65 %): Triton's prefill kernel, 1.2 TFLOPS | 379 ms: SDPA (FP32 GEMMs 204 ms; softmax, masks and copies 175 ms) | 2.3 s (17 %): Triton's unified attention |
| Rest (norms, RoPE, dequantization) | 90 ms | 92 ms | 0.4 s |
| GPU time span of the request | 2243 ms | 1065 ms | 13.9 s |

**EmbeddingGemma 2: attention with GEMMs.** vLLM computes bidirectional attention with the prefill kernel of
`triton_prefill_attention.py`, slow on gfx906 with Gemma's heads of 256: 1.2 TFLOPS, 2.4 at best with other tiles (a
sweep of 72 tile configurations, some of which did not fit the shared memory). PyTorch's SDPA (on gfx906 only its
math backend: rocBLAS GEMMs in FP32 and a softmax) took a quarter of the time in a microbenchmark. [`agx_gfx906/encoder_attn.py`](../vllm-radeon-vii/agx_gfx906/encoder_attn.py)
of the image groups the texts of a step by length (padded with a key mask; at most 25 % padding), splits long texts into
query chunks so that no call holds more than 8 M scores (32 MiB in FP32; with 32 M the peak on the retrieval corpus
was 4085 MiB instead of 2888, for 1 % more speed), and gives the sliding-window layers only the keys within the window. Against Triton's kernel and an FP32 reference
([`test_encoder_attn.py`](../vllm-radeon-vii/test_encoder_attn.py): 1 to 8192 tokens, mixed lengths, with and without
the window), its error was the same or smaller, and it was 1.5-3.2 times faster in every case, also for 64 texts of 100
tokens (once the grouping was cached for all layers of a step). `VLLM_GFX906_ENCODER_SDPA=0` turns it off.

**EmbeddingGemma 2: rocBLAS solutions.** rocBLAS's default choice for the projections (K = 512-2048) reached 11 TFLOPS;
another of its solutions 16-19 TFLOPS. PyTorch's TunableOp finds them, but only for the exact token count it was tuned
for, while the count changes with every step. A solution chosen for one count also computes the others (up to the
summation order: the same error as F.linear for 1-8192 tokens), and it is faster from ~2000 tokens:
[`agx_gfx906/rocblas_tuned.py`](../vllm-radeon-vii/agx_gfx906/rocblas_tuned.py) times all ~164 solutions of each
weight shape on random inputs of 8192 tokens at its first call with at least 2048 tokens, and keeps the best if it is at
least 5 % faster. The choices are saved in the compile cache volume (`agx_rocblas_tuned.json`), so only the first large
request after the first start of the image waits for them: 10.3 s instead of 1.1 s for EmbeddingGemma 2's 8 shapes.
For 8192 tokens: o_proj 0.79 -> 0.49 ms, gate_up 3.10 -> 1.78 ms, down 1.64 -> 1.05 ms; qkv_proj was already at its best. Opt-in with `VLLM_GFX906_ROCBLAS_TUNE=1` (set in
[`docker-compose.yml`](docker-compose.yml)): the other configurations of the image were not measured with it.

| EmbeddingGemma 2, Radeon VII alone | 64 x ~480 tokens, 2-3 requests | `bench_http` 64 x 500 tokens | Single text | Radeon VII peak (benchmark) | Peak (retrieval corpus) |
|---|---|---|---|---|---|
| Before | 13362-13550 t/s | 13421 t/s | 0.07 s | 2709 MiB | 2707 MiB |
| Attention with GEMMs (32 M scores per call) | 24098-24283 t/s | | | 2378-2394 MiB | |
| And the tuned rocBLAS solutions | 28357-28817 t/s | 28442 t/s | 0.04 s | 2411 MiB | 4085 MiB |
| **With 8 M scores per call (the image)** | **28251-28555 t/s** | **28585 t/s** | **0.04 s** | **2104 MiB** | **2888 MiB** |

The embeddings are the same: cosine similarity 0.999999-1.000000 with the old path for the 10 texts of
`embedding_compare.py` (5 to ~3000 tokens, beyond the window of 512) and 0.999998-1.000000 for texts of every length from
1 to 200 words (in one batch and alone), without NaN. In the retrieval test above, the old path gave R@1 0.351-0.361,
R@5 0.719, R@10 0.799-0.803, MRR 0.515-0.520 (two runs), the new one 0.361-0.368 / 0.719 / 0.803 / 0.520-0.524 (four),
with the chunks embedded in 65-67 s instead of 157 s. The texts of mixed lengths need 181 MiB more at the peak; next to
Qwen4's images (~9 GB left for the embedding server) this was not measured again.

**Qwen3-Embedding-4B: the GEMMs.** Its GEMMs (dequantized int8 weights) already run at ~20 TFLOPS, and TunableOp
found only 1-5 % more. With the image of the kernels above, 2010 t/s as before (no FP16 projections to tune).

**Qwen3-Embedding-4B: the tiles of the unified attention.** Its causal attention runs in Triton's unified attention
kernel, over the paged KV cache (texts split between prompt chunks of 8192 tokens see their first part there). On gfx906
the fork launches it for prompt chunks with 16 rows per program, i.e. 4 query tokens of a group of 4 heads, 16 keys per
tile, 4 warps and one stage: 1.9 TFLOPS. A sweep of 144 configurations (16-256 rows, 16-64 keys, 4 or 8 warps, 1 or 2
stages, `waves_per_eu` 0-2) found 64 rows (16 tokens) with 16 keys and two stages best, for every batch tried; larger
tiles and 8 warps were slower (register pressure). The patched launcher (`kernels.patch`) uses them on gfx906 for prompt
chunks (`max_seqlen_q > 1`, the 2D kernel) with 4 query heads per KV head of 128 and an FP16 cache, i.e. not for the
int8 KV caches of the image's other models. Same error as before against an FP32 reference for every query length
1-200, with and without earlier context, and in mixed batches ([`test_prefill_tiles.py`](../vllm-radeon-vii/test_prefill_tiles.py),
worst 1.6-1.7e-3 in both):

| Batch (32/8 heads of 128) | 4 tokens per program | 16 tokens, two stages |
|---|---|---|
| 17 texts of 480 tokens | 17.0 ms (1.9 TFLOPS) | 8.3 ms (3.9 TFLOPS) |
| 16 texts of 480 and one after 180 tokens of context | 16.0 ms | 7.9 ms |
| 2048 tokens after 6000 | 121 ms | 54 ms (4.4 TFLOPS) |
| 8 texts of 100 tokens | 0.58 ms | 0.37 ms |
| 64 texts of 20 tokens | 0.44-0.50 ms | 0.40-0.41 ms |
| 10 tokens | 0.08 ms | 0.08 ms |

Attention with GEMMs, as for EmbeddingGemma 2, was slower here: 25.7 ms with SDPA (FP32) and 17.5 ms with FP16 batched
GEMMs and an FP32 softmax for the 17 texts of 480 tokens (the full square for 32 heads, then a mask), and the fork's SDPA
prefill for decoders (`VLLM_TORCH_SDPA_PREFILL=1`, query chunks of 256 tokens) was 27 % slower served (1587 vs
2189 t/s).

| Qwen3-Embedding-4B int8, Radeon VII alone, alternating | 64 x ~480 tokens, 3 requests | `bench_http` 64 x 500 tokens | Single text | Radeon VII peak |
|---|---|---|---|---|
| 4 tokens per program (before) | 2161-2191 t/s | 2030-2047 t/s | 0.36 s | 8005-8007 MiB |
| **16 tokens per program, two stages** | **2377-2392 t/s** (+9 %) | **2191-2199 t/s** (+7.5 %) | **0.34 s** | 7796-8089 MiB |

The first request after the first start compiles the new tile (2257 t/s). The embeddings are the same: cosine similarity
0.999997-1.000000 with the old tiles for texts of every length from 1 to 200 words in one batch (25k tokens, so texts
split between prompt chunks) and 0.999998 alone, without NaN. In the retrieval test above: R@1 0.495, R@5 0.819, R@10 0.893, MRR 0.633, exactly as with the old
tiles, with the chunks embedded in 662 s instead of 754 s.

**Qwen3-Embedding-4B: a HIP kernel for the attention.** [`agx_gfx906/attn16.hip`](../vllm-radeon-vii/agx_gfx906/attn16.hip)
of the image computes the causal attention of prompt chunks over the FP16 cache with the structure of the int8 prefill
kernel of [`attn.hip`](../vllm-radeon-vii/agx_gfx906/attn.hip): a wave holds 64 query rows (16 tokens of the 4 query
heads of a KV head), one per lane, the keys are broadcast from scalar registers, Q K^T and P V run on
`v_dot2_f32_f16` (FP32 sums; P rounded to FP16 as in Triton's kernel), and a small kernel first writes the values of the
step's blocks in words of two keys (and K, see below). Any number of sequences per launch (query blocks found from `cu_seqlens_q`, as in
Triton's kernel). 8 waves per workgroup over tiles of 32 keys were the fastest: 4 waves (64 or 128 keys) took 5.2 ms for
the 17 texts of 480 tokens, 16 waves 3.5-4.9 ms, 8 waves with 64 keys 3.2 ms (the shared memory allows two workgroups
per CU). `kernels.patch` calls it from `unified_attention()` for prompt chunks (`max_seqlen_q > 1`) with heads of 128,
an FP16 cache, a block size of 16 and no window, before the tiles above; `VLLM_GFX906_ATTN16=0` turns it off. Same error
as Triton's kernel against an FP32 reference ([`test_attn16.py`](../vllm-radeon-vii/test_attn16.py): 420 batches, worst
1.7e-3 in both), in the cache layout of the Triton backend (K and V side by side):

| Batch (32/8 heads of 128) | Triton, gfx906 tiles | HIP kernel, K from the cache | **HIP kernel, K copied per head** |
|---|---|---|---|
| 17 texts of 480 tokens | 8.4 ms | 3.3 ms (2.5x) | **3.1 ms** (2.7x; 10 TFLOPS) |
| 16 texts of 480 and one after 180 tokens of context | 7.9 ms | 3.2 ms | **3.0 ms** |
| 2048 tokens after 6000 | 54 ms | 25 ms (2.1x) | **18.8 ms** (2.9x) |
| 8 texts of 100 tokens | 0.33 ms | 0.19 ms | **0.21 ms** |
| 64 texts of 20 tokens | 0.41 ms | 0.28 ms | **0.27 ms** |
| 10 tokens | 0.105 ms | 0.027 ms | **0.029 ms** |

**The layout of vLLM's cache.** The first version read K straight from the cache, and was slower there than with K and V
in separate tensors (25 instead of 20 ms for 2048 tokens after 6000). The Triton backend stores K and V of a token side
by side for all 8 heads, so that the keys of a head are 4 KiB apart (strides of 64 KiB per block, 4 KiB per token,
512 bytes per head). Timed with the same data in other layouts (the attention alone, without the copy of V):

| K and V: bytes per head, per token | 17 texts of 480 tokens | 2048 tokens after 6000 |
|---|---|---|
| 256, 2048 (separate tensors) | 2.92 ms | 20.0 ms |
| 512, 4096 (vLLM; also with K and V in separate tensors of these strides) | 3.13 ms | 25.2 ms |
| 256, 4096 | 3.12 ms | 24.7 ms |
| 512, 4096 + 512 | 2.97 ms | 19.0 ms |
| 288, 2304 | 2.96 ms | 18.9 ms |
| 544, 4352 (a larger span than vLLM's) | 2.98 ms | 19.0 ms |
| 256, 2048 + 256 | 2.93 ms | 18.7 ms |

The order of the blocks (shuffled or in order) did not matter, nor the span of the addresses: the power-of-two stride
of the keys did (2 KiB a little, 4 KiB a lot), i.e. the reads of a head's keys fell on the same memory channels or cache
sets. The copy of V into words of two keys now also copies K into a mirror with the keys of a head side by side
(256 bytes apart; 17 MiB for the 529 blocks of this configuration): 0.27 instead of 0.21 ms for the copies of 17 texts
of 480 tokens, and every layout is then as fast as the best one. Reading V in the cache's order for its copy was slower
(the writes scattered instead).

| Qwen3-Embedding-4B int8, Radeon VII alone, same image, alternating | 64 x ~480 tokens, 3 requests | `bench_http` 64 x 500 tokens | Single text | Radeon VII peak |
|---|---|---|---|---|
| Triton, gfx906 tiles (`VLLM_GFX906_ATTN16=0`) | 2349-2401 t/s | 2175-2197 t/s | 0.35 s | 7794-8094 MiB |
| HIP kernel, K from the cache | 2470-2505 t/s (+5 %) | 2312-2313 t/s (+6 %) | 0.33 s | 8067 MiB |
| **HIP kernel, K copied per head** | **2506-2518 t/s** (+6 %) | **2316-2330 t/s** (+6.5 %) | **0.33-0.34 s** | 7767-8059 MiB |

These texts have no earlier context, so the copy gains ~1 % here; long texts split between prompt chunks gain more.

The embeddings are the same: cosine similarity 0.999995-1.000000 with the tiles for the texts of 1 to 200 words in one
batch and 0.999998 alone, without NaN (both versions). In the retrieval test (K from the cache): R@1 0.492, R@5 0.819, R@10 0.893, MRR 0.631 (with the
tiles: 0.495 / 0.819 / 0.893 / 0.633, one question of the 299 at R@1, as between int8 and FP16), with the chunks
embedded in 614 s instead of 662 s.

**Not adopted: int8 activations (W8A8).** gfx906 multiplies int8 values with `v_dot4_i32_i8` at 26.6 TMAC/s, twice
`v_dot2_f32_f16` (13.3 TMAC/s, measured), and the GEMMs are ~80 % of the GPU time. With the activations rounded to int8
per token (simulated in the served model), the embeddings changed far too much: cosine similarity down to 0.950 (mean
0.978) with all projections, 0.990 with only qkv_proj, 0.968 with only down_proj, 0.9994 with only o_proj; the model
has activation channels in the thousands. With a scale per token and group of 32 activations: 0.9990-0.9993 (mean
0.99974; the int8 weights themselves cost 0.99965 against FP32), and in the retrieval test R@1 0.482, R@5 0.823, R@10
0.890, MRR 0.626 against 0.495 / 0.819 / 0.893 / 0.633 (4 of the 299 questions fewer at R@1). The prototype GEMMs with
`v_dot4` (scales per group of 32 for both the weights and the activations, in the weights' GPTQ layout) reached 22-23
TFLOPS-equivalent against rocBLAS's 19-21 (the dequantization and `torch.matmul` of the image): 77.7 instead of 81.2 ms
for the four projections of a layer with 8192 tokens. Without reloading the tiles (no global loads, shared-memory stores
or barriers), the same loop reached 30 TFLOPS-equivalent, and its bare `v_dot4` loop 32 (60 % of the peak), so even a
perfectly pipelined kernel would have been at most ~1.5 times faster for a measurable loss of retrieval. Other layouts
(the activations broadcast from scalar registers; 8 x 8, 8 x 4 and 4 x 8 outputs per thread; two groups per stage) were
as fast or slower. FP16 GEMMs are at rocBLAS's ceiling: 19-21 TFLOPS for every projection in the layout of the image,
and none of its 204 solutions was more than 3 % faster.

## Weights in RAM next to Mistral 5 Nano (2026-12-18)

Mistral 5 Nano ([`../vllm-rtx3090-mistral5`](../vllm-rtx3090-mistral5/README.md)) generates faster the more of its
experts the Radeon VII holds instead of the CPU (on the whole card 20-30 % faster than in the 4.6 GiB that the pair
left with its weights in VRAM), so the default pair takes as little of it as possible there
([`docker-compose.ram.yml`](docker-compose.ram.yml)), as on the RTX A4000s
([`../vllm-rtx-a4000-hyperqwen-qwen4`](../vllm-rtx-a4000-hyperqwen-qwen4/README.md#qwen3-vl-embedding-2b-and-qwen3-vl-reranker-2b-2026-12-17)):

| Part (each server) | In VRAM | How |
|---|---|---|
| The 28 decoder layers, 2.8 GB | 2 layers, 0.2 GB | vLLM's prefetch offloading (`offload-backend: prefetch` in the YAML files) |
| The token embedding, 0.6 GB | - | `VLLM_EMBED_TOKENS_UVA=1`: the GPU reads the rows of a batch from pinned RAM |
| The vision tower, 0.8 GB | only during an image | `VLLM_STREAM_VISION_TOWER=1`: copied module by module while it computes |
| KV cache | 0.47 / 0.51 GiB | 4352 / 4784 tokens, as before |

The image of [`../vllm-radeon-vii`](../vllm-radeon-vii) had v0.33.0 then, which had the prefetch offloading but not the rest:
`weights-in-ram.patch` adds the hooks of [`streamed_tower.py`](../agx_ai/vllm/patches/streamed_tower.py) to Qwen3-VL, and
pinned RAM of exactly each weight's size (`empty_pinned` of v0.35, here with `hipHostRegister`): PyTorch's pinned
allocator rounds every block up to the next power of two, and each server locked 8.9 GB for 4.2 GB of weights (now 4.4 GB).

**Same results, same speed.** Against the servers with the weights in VRAM (2026-12-18, both on the Radeon VII at
once): cosine similarity 1.000000 for 10 texts of 5 to ~3000 tokens and 3 images, the same reranker scores (0.8553 /
0.3522 / 0.1407 / 0.4569 / 0.3591 for three texts and two images), 5579 instead of 5607 t/s for 64 x 500 tokens, 1.65-1.72 s
for 20 chunks to rerank (9986 tokens) both ways. The PCIe 3.0 link (~12 GB/s) carries the 2.8 GB of a forward pass in
~0.25 s, hidden behind ~0.7 s of computing for a batch of 4096 tokens. A single short text takes 0.21 instead of 0.16 s.

**VRAM.** 1.36 GiB for the embedding server, 2.8 GiB for both at rest, 3.3 GiB at their peak: with Mistral's worker
at 136 experts per block, the Radeon VII peaked at 16055-16234 MiB of 16368 while both servers embedded texts and images
and reranked without a pause, so the worker has 132 per block (the peak then 15752 MiB with four image streams at once,
next to two 1540 x 1540 images to Mistral).

**Compute units.** While the servers compute, their long GEMMs occupy the Radeon VII and Mistral's expert kernels
wait behind them. ROCm's `HSA_CU_MASK` limits the queues of a process to some compute units. With Mistral generating
(chat test, 6 requests) and both servers loaded without a pause (2 threads of 32 texts of 500-3000 tokens, 2 of 20
chunks to rerank, 1 of images):

| Compute units of the pair | Embeddings, 64 x 500 tokens (Mistral idle) | Rerank 20 chunks | Mistral's chat while the pair works |
|---|---|---|---|
| all 60 | 5567-5579 t/s | 1.66 s | 41.1 / 43.8 t/s |
| 48 | 4682 t/s | 1.89 s | 70.2 t/s |
| **40** | 4384 t/s | 2.09 s | 76.3 / 76.6 t/s |
| 30 | 3250 t/s | 2.79 s | 84.6 t/s |

With the pair idle, Mistral generates 89-95 t/s in the chat test. 40 compute units (`EMBEDDING_CU_LAST=39`) cost the
pair 21-27 % and keep 83 % of Mistral's speed while it works; its own speed does not depend on Mistral (the same requests
per second with Mistral generating as alone).

Since the same day, the 40 units apply only while Mistral generates
([`../vllm-radeon-vii/cu_switch.c`](../vllm-radeon-vii/cu_switch.c), preloaded by `docker-compose.ram.yml`): Mistral's
CPU expert server counts its requests in `/dev/shm/nemochonk-busy`, and the library sets the mask of the servers'
queues at run time to 40 units while that counter changed in the last 300 ms, to all 60 otherwise. The pair alone is
then as fast as on all units (5526-5574 t/s, reranking 1.66-1.72 s), and Mistral generates 77-83 t/s while the pair
works (78-85 t/s with the fixed mask, ~3 % more on average; same session, table in
[`../vllm-rtx3090-mistral5/README.md`](../vllm-rtx3090-mistral5/README.md#split-by-measured-times-and-compute-units-by-load-2026-12-18)).
With the switch, 30 instead of 40 units while Mistral generates gave Mistral 87.1 / 85.7 instead of 83.7 / 84.8 t/s
under load (within the noise), and the pair 3295-3320 instead of 4317-4324 t/s and reranking 2.7-2.9 instead of 2.1-2.3 s
while Mistral generated, so the pair keeps 40
([why the worker needs the units](../vllm-rtx3090-mistral5/changelog.md#the-workers-wait-under-load-2026-12-18)).
Since 2026-12-20, Mistral's worker avoids the compute pipes on which the pair's kernels run
([`../vllm-rtx3090-mistral5`](../vllm-rtx3090-mistral5/README.md#one-kernel-per-request-on-the-radeon-vii-2026-12-20)):
next to the working pair, a decode step takes 13.9 instead of 19.1 ms, against 13.3 ms with the pair idle. The pair was as
fast as before while Mistral generated (the 40 units stay).

The log shows `cu_switch: watching /nemochonk-busy` once Mistral has started. For the fixed mask instead: set
`HSA_CU_MASK=0:0-39` and an empty `CU_SWITCH_SHM` for both services in an override file.

**RAM.** 7.2 and 8.4 GB resident for the two servers (the reranker more after images), ~4.4 GB of it pinned per server.
The vision tower's buffers stay with PyTorch's pinned allocator: vLLM's exactly sized `empty_pinned` took 0.8 GB more
for them on CUDA (the allocator reuses blocks that the loading had pinned).

## Several images per input (2026-12-19)

The Qwen3-VL-Embedding-2B and Qwen3-VL-Reranker-2B configurations take up to 8 images per input
(`limit-mm-per-prompt`, before: 1), with texts between them, each scaled down to 1 megapixel (`max_pixels` 1048576, before:
1310720), as big-machine ([`../vllm-rtx-a4000-hyperqwen-qwen4`](../vllm-rtx-a4000-hyperqwen-qwen4/README.md)): LiteLLM balances the load between
the two, so a request has to work on both, with the same number of tokens. For the reranker, the 8 images are those of
the query and one document together. More give HTTP 400.

- **The context is the limit for large images.** A 1-megapixel image takes up to 1024 tokens, so 4 images of 1600x1200
  pixels (3922 tokens) fit in the 4096 tokens of the pair, or 8 of 640x480 (2442 tokens).
  `config-qwen3-vl-embedding-2b.yaml` (8192 tokens, with videos) takes 8 of 1600x1200 (7812 tokens).
- **Correct:** against transformers in FP32 on the CPU
  ([`check_reference.py --multi-image`](../vllm-zen2-epyc-qwen3-embedding/check_reference.py)), inputs with 2 to 8 images
  have a cosine similarity of 0.9984-0.9996 (one image: 0.9979; texts: 0.999998), 0.9949 with an image that is scaled
  down, and the reranker's scores are 0.467 / 0.583 instead of 0.465 / 0.583 for 2 and 8 images. The weights in RAM and in
  VRAM give the same embeddings (cosine similarity 1.000000), and images of up to 1 megapixel and texts the same as before.
- **The order of images and texts counts**, for the reranker only since the image of 2026-12-19: vLLM v0.33's `/rerank` and
  `/score` put all images before the texts, so a caption between two images scored the same as one after them (0.456;
  now 0.497 / 0.465 / 0.456 with the caption first, between and last, transformers 0.498 / 0.465 / 0.457).
  A patch (`score-order.patch`) kept the order of the request until the update to v0.36.0; vLLM has had its own fix since
  v0.35.0 ([vllm-project/vllm#67058](https://github.com/vllm-project/vllm/pull/67058)).
- **The VRAM hardly changes:** a step encodes at most `max-num-batched-tokens` tokens of images, from one input or from
  several. At least 427 MiB of the 16368 stayed free next to Mistral 5 Nano (not tested with images to Mistral at the
  same time).

| Radeon VII with 4 streams of embeddings and 3 of reranking, 40 s each | Images per input | Peak | Images per second |
|---|---|---|---|
| Next to Mistral 5 Nano, weights in RAM, before (1.3 megapixels) | 1 | 15827 MiB | 2.0 |
| Next to Mistral 5 Nano, weights in RAM | 1 / 2 / 3 (1600x1200) | 15721 / 15941 / 15821 MiB | 2.6-2.8 |
| | 8 (640x480) | 15839 MiB, 15721 MiB while Mistral generates | 10, 7.8 while Mistral generates |
| Next to Qwen4 (its vision on the RTX 3090), weights in VRAM | 1 / 3 (1600x1200), 8 (640x480) | 14304 MiB | 2.6-2.9, 10 |

A single input takes 0.8 s with one 1600x1200 image, 2.1-2.2 s with 3, 2.7-2.9 s with 4 and 1.4 s with 8 of 640x480. The
int8 Qwen3-VL-Embedding-8B still takes one image per input (not tested with more).

## LiteLLM and other clients with plain `input`

Both models are in [`../litellm/config.yaml`](../litellm/config.yaml) as `agx-z2e-rocm/Qwen/Qwen3-VL-Embedding-2B` and
`agx-z2e-rocm/Qwen/Qwen3-VL-Reranker-2B`. Their credentials `agx-z2e-vllm-embedding` (API base `http://<host>:9933/v1`) and
`agx-z2e-vllm-reranker` (`http://<host>:9934/v1`) have to be added in LiteLLM's UI. A plain `input` lacks the model's
chat format, which vLLM applies only to `messages`. Clients with configurable prefixes should use these (`\n` is a line
break):

- Queries: `<|im_start|>system\nRetrieve text relevant to the user's query.<|im_end|>\n<|im_start|>user\n`
- Documents: `<|im_start|>system\nRepresent the user's input.<|im_end|>\n<|im_start|>user\n`

Clients that can also append text should end both with `<|im_end|>\n<|im_start|>assistant\n`: the embeddings are then
the same as with `messages` (cosine similarity 0.999998-1.000000 for two texts; 0.951-0.955 with the prefix alone).

| Qwen3-VL-Embedding-2B (the corpus above) | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| `messages` (the whole chat format) | 0.549 | 0.802 | 0.856 | 0.664 |
| plain `input` with the prefixes | 0.513 | 0.772 | 0.835 | 0.628 |
| plain `input` | 0.465 | 0.728 | 0.803 | 0.584 |

## Commands

The pair next to Mistral 5 Nano, with the weights in RAM (`uv run agx-ai start vllm-rtx3090-mistral5` does this first;
until the image with `weights-in-ram.patch` is published, build it locally and start with `--no-pull`):

```sh
docker compose -f docker-compose.yml -f docker-compose.ram.yml up -d
```

```sh
# Qwen4 (agx-z2e's default), Qwen3-VL-Embedding-2B and Qwen3-VL-Reranker-2B
uv run agx-ai start
# Only the embedding model and the reranker (which waits until the embedding model is ready)
docker compose up -d
# Other models: an embedding model alone, or with a reranker
docker compose stop reranker; EMBEDDING_CONFIG=config-qwen3-embedding-8b.yaml docker compose up -d vllm
EMBEDDING_CONFIG=config-embeddinggemma2.yaml RERANKER_CONFIG=config-qwen3-reranker-4b.yaml docker compose up -d
# An embedding of Qwen3-VL-Embedding (the instruction as the system message, the tokenizer's <|endoftext|> at the end)
curl -s http://localhost:9933/v1/embeddings -H "Authorization: Bearer $LLAMA_API_KEY" -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen3-VL-Embedding-2B", "add_generation_prompt": true, "add_special_tokens": true,
         "messages": [{"role": "system", "content": [{"type": "text", "text": "Retrieve text relevant to the user'"'"'s query."}]},
                      {"role": "user", "content": [{"type": "text", "text": "How do I start the embedding server?"}]}]}'
# Reranking
curl -s http://localhost:9934/rerank -H "Authorization: Bearer $LLAMA_API_KEY" -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen3-VL-Reranker-2B", "query": "What is the capital of Finland?",
         "documents": ["Helsinki is the capital of Finland.", "Finland has many lakes."]}'
# Correctness against the CPU server (saved with --save from ../vllm-zen2-embeddinggemma2 on port 9933)
uv run -m agx_ai.benchmark.embedding_compare --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env \
    --reference ref-embeddinggemma2.json
# Retrieval test (see ../agx_ai/benchmark/README.md): embedding, reranking, paired comparison
uv run -m agx_ai.benchmark.embedding_retrieval_eval eval --chunks chunks.jsonl --questions questions.jsonl \
    --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env --chat --label "..." --candidates-out emb.json
uv run -m agx_ai.benchmark.embedding_retrieval_eval rerank --chunks chunks.jsonl --questions questions.jsonl \
    --candidates emb.json --url http://localhost:9934 --env-file llama-cpp/llama-cpp.env --rerank-k 20 \
    --label "..." --candidates-out rerank.json
uv run -m agx_ai.benchmark.embedding_retrieval_eval compare emb.json rerank.json
# Speed
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env --tests embedding \
    --embed-texts 64 --embed-tokens 500 --server-config vllm-radeon-vii-embedding/config-embeddinggemma2.yaml --label "..."
```

The first start of a configuration compiles its kernels in a temporary server and takes 2-4 min; later starts ~1-2 min.
