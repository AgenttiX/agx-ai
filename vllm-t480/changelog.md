# Changelog: vLLM on the ThinkPad T480

The changes of this configuration with their measurements, newest first (sections of several days by their last
date, and within a section oldest first). The current configuration is in the [README](README.md).

## 2026-12-31: the image of the CI, calibrated hyper-connections, and the TODO's untried ideas

- **The image of the CI with vLLM v0.36.0** (`8318502`, built in 40 min): the same sources and library versions as the local build.
  `agx-ai start`'s configuration with it: chat 15.7 t/s, a 6.4k-token prompt 134.2 t/s and 14.6 t/s after it, an image 18.8 s and a
  20-s video 66.8 s to the first token, all answers right, peak VRAM 1917 MiB, no errors in the log.
- [Why Qwen4's answers differ](#why-qwen4s-answers-differ-2026-12-31) between v0.35.0 and v0.36.0: rounding.
- **Calibrated hyper-connections in the checkpoint** ([below](#calibrated-hyper-connections-2026-12-31)): GPTQ instead of rounding to the
  nearest, in the same int4 format. The next-token loss is now that of the BF16 projections, where it was 0.022 higher, at the same
  speed and memory use
- Of the TODO's untried ideas, no other was adopted ([below](#untried-ideas-looked-into-2026-12-31)).

### Calibrated hyper-connections (2026-12-31)

The hyper-connection projections (81 modules, in front of each attention and MoE and at the end) mix the four streams of the
hidden state. Until now, the converter rounded them to int4 without calibration, which cost quality ([2026-12-05](#quality)).
[`qwen4_hc_gptq.py`](../agx_ai/vllm/quantize/qwen4_hc_gptq.py) chooses the same int4 values and scales with GPTQ: hooks in the
server recorded the projections' real inputs for 21760 tokens (equal parts of English and Finnish Wikipedia, chats, and Python
code), and each column's rounding error is compensated in the later columns. The format, size and kernels stay the same.
On the calibration text, the error of the gates fell from 7.5 to 3.8 % (mean of the modules, lower in all 81). On other text, in
a pilot of three modules, the error of the mixed streams fell from 6.9 to 4.2, 9.1 to 4.6 and 6.2 to 3.2 %.

**The int4 hyper-connections no longer cost anything measurable.** The next-token loss over 17404 other tokens of the same four
sources (4 prompts of one prefill chunk each), against the BF16 projections of the original checkpoint, streamed from the RAM for
this test:

| Hyper-connections | Loss | Change (standard error) | KLD: mean | Median | 99 % |
|---|---|---|---|---|---|
| BF16 (reference) | 2.1576 | | | | |
| int4, rounded to the nearest (until now) | 2.1798 | **+0.0223** (0.0051) | 0.113 | 0.0297 | 1.29 |
| int4, GPTQ, computed in FP16 | 2.1558 | -0.0018 (0.0040) | 0.072 | 0.0165 | 0.85 |
| **int4, GPTQ, the server's kernels** (two runs) | 2.1518, 2.1532 | **-0.0058, -0.0044** (0.0042) | 0.073, 0.074 | 0.0169, 0.0168 | 0.86, 0.87 |

(The KLD includes the server's own noise, as Qwen4 amplifies any [change of the rounding](#why-qwen4s-answers-differ-2026-12-31).)

In production: retrieval 40/44 at 9.4k and 40/44 at 61k tokens (39-40 before at 9.4k, and 37 at 61k on 2026-12-22, within the
noise of the 12 two-step questions), chat 15.7 t/s, a 32k-token prompt 134.2 t/s and 14.5 t/s after it, an image 21.3 s and a
20-s video 69.5 s to the first token, peak VRAM 1917 MiB. The FP8 configuration uses the same checkpoint and was not tested with it.

GPTQ takes 11 s per module on the MX150 (15 min in all; ~25 s on the CPU), the recording 4 min and 29 GB of disk. The tensors were
swapped in the existing checkpoint ([commands](README.md#qwen4-35b-a3b)).

### Untried ideas looked into (2026-12-31)

- **Fewer threads for the CPU attention: no.** One server, the threads switched between the requests, 80 tokens each, mean of 3
  requests per value (from the prefix cache, in alternating order):

  | Threads of the attention | 300 tokens | 16k tokens | Attention per layer at 16k tokens |
  |---|---|---|---|
  | **4 (the configuration)** | 16.2 t/s | **14.7 t/s** | 0.39-0.43 ms |
  | 3 | 16.2 t/s | 14.1 t/s | 0.49-0.58 ms |
  | 2 | 15.7 t/s | 13.7 t/s | 0.66-0.71 ms |

  The idle threads spin until the next layer anyway, so fewer of them save little power.
- **The prefill attention's decode of the NVFP4 values without conversions: no.** The magnitude bits of a nibble moved into the
  exponent of an FP32 (the value x 2^-126, whose factor goes into the query and the scales) replace `F2F` by shifts and masks:
  110.9 instead of 105.2 ms per layer for 1088 rows over 2048 keys. The kernel is bound by the instructions it issues, not by the
  conversions. (The variant's outputs also had NaNs, which were not looked into.)
- **The prefill attention's register tiles over several query rows: no.** A key's load and decode are shared by the 8 (row, head)
  pairs whose queries and accumulators fill the registers (255). 4 heads of 2 rows share them among 8 pairs too, and only where both
  rows selected the key.
- **int4 for the layers in FP16: done, or too little.** Most of the 3.7 ms per token of 2026-12-07 were the PLE's and the
  indexer's projections, in int4 since [2026-12-11](#vram-for-larger-copies-of-the-kv-pages-2026-12-11), and the routers, which must stay
  in FP16 ([2026-12-22](#the-decode-routing-in-one-kernel-2026-12-22)). The Gated DeltaNet's `in_proj_a/b` are left: 0.5 ms, under 1 %.
- **MTP: not tried again, as the estimate got worse.** A draft token to verify doubles the experts' work on the CPU (~0.9 ms per
  layer, ~36 ms), and its step can use neither the GPU's copy of the Gated DeltaNet states nor the CPU's attention, which take one
  token. A step takes ~65 ms now (~90 ms when MTP 1 lost), so at 72 % accepted drafts it may cost at most ~47 ms more. MTP 2 and 3
  accept a smaller share for the same cost each.
- **What does not fit:** the PLE table in RAM (20 GB in int8 next to the pinned experts), and the indexer's keys in VRAM (84 MB in
  FP8, ~34 MiB are free).

## vLLM v0.36.0 (2026-12-30)

The image went from vLLM v0.35.0 to v0.36.0, still with PyTorch 2.14.0 and CUDA 12.6, and transformers from 5.25.1 to 5.27.1. The
generic patch is now [`../vllm/v0.36.patch`](../vllm/v0.36.patch), which the T550's update had made from the three patches of
v0.35.0. Compiling vLLM took 20 min on this laptop.

**As fast as v0.35.0 (EmbeddingGemma 2 within 3 %), with the same scores and memory use.** Short tests on a warm laptop, whose
numbers are not comparable to those of the README's table (`bench_http.py --chat-n-predict 256 --long-requests 1`), both images
back to back, except for EmbeddingGemma 2 (see its repeats):

| | v0.35.0 | v0.36.0 |
|---|---|---|
| **Qwen4-35B-A3B, NVFP4 (the default):** chat | 14.6 t/s | 15.3 t/s |
| 32k-token prompt / generation after it | 131.8 / 13.5 t/s | 130.9 / 14.1 t/s |
| edits | 14.0 t/s | 14.3 t/s |
| image (1280x960) / 20-s video to the first token | 20.2-21.3 / 72.5 s | 20.1-22.2 / 72.0 s, all answers right |
| retrieval at 9.4k tokens (3 servers each) / 91k (2 each) | 39, 39, 38 / 33, 33 of 44 | 40, 39, 40 / 33, 37 of 44 |
| peak VRAM (the GPU), least available RAM | 1967 MiB, 5.2 GiB | 1967 MiB, 5.3 GiB |
| **Qwen4-35B-A3B, FP8:** chat | 15.1 t/s | 15.5 t/s |
| 32k-token prompt / generation after it | 125.6 / 14.3 t/s | 128.0 / 14.7 t/s |
| retrieval at 9.4k tokens | 39/44 | 41/44 |
| peak VRAM (the GPU) | 1965 MiB | 1945 MiB |
| **Gemma 4 26B-A4B:** chat | 12.3 t/s | 12.3 t/s |
| 14k-token prompt / generation after it | 73.9 / 9.2 t/s | 73.6 / 9.2 t/s |
| retrieval at 9.4k tokens | 35/44 | 35/44 (mean KLD 0.0023) |
| peak VRAM (the GPU) | 1919 MiB | 1915 MiB |
| **Gemma 4 E2B:** chat | 37.4 / 36.7 t/s | 37.9 t/s |
| 6.4k-token prompt / generation after it | 766 / 29.4, 720 / 28.5 t/s | 739 / 30.5 t/s |
| 32k-token prompt / generation after it | 360 / 17.6, 340 / 17.1 t/s | 352 / 20.0 t/s (draft acceptance 47 instead of 34 %) |
| edits | 50.7 / 49.9 t/s | 50.2 t/s |
| image (1280x960), speech of 1.4 s | 7.7 / 8.1 s, 0.6-0.7 s (2026-12-02) | 7.9 s, 0.6 s |
| retrieval at 9.4k tokens | 38/44 | 38/44, the same answers (mean KLD 0.0003) |
| peak VRAM (the GPU) | 1931 MiB | 1931 MiB |
| **EmbeddingGemma 2:** 500-token texts | 1794, 1693, 1728 t/s | 1673, 1704, 1691 t/s |
| 8000-token texts | 761, 714, 739 t/s | 720, 730, 734 t/s |
| **Qwen3-Embedding-0.6B:** 500-token / 8000-token texts | 604 / 151 t/s | 603 / 153 t/s |

Both embedding models give the embeddings of sentence-transformers as before (cosine similarity at least 0.999997). The KV caches
hold as many tokens as before. 200 prompts of 1-200 tokens each and a tool call worked with all four language models. In E2B's
video, both versions name the wrong direction of a moving square, as on the T550. Qwen3.6-35B-A3B was not tested, as its
checkpoint is deleted.

Prompts near the maximum context work with all four language models, without errors in the logs (one request each with v0.36.0
only; the earlier numbers are from the README and from other days):

| | Prompt / generation after it | Earlier | Peak VRAM (the GPU) |
|---|---|---|---|
| Qwen4-35B-A3B, NVFP4, 255k tokens (the production server, after images and a video) | 112.7 / 13.1 t/s | 113.8 / 13.3 t/s | 1917 MiB |
| Qwen4-35B-A3B, FP8, 129.5k tokens | 114.5 / 14.0 t/s | 118.7 t/s | 1945 MiB |
| Gemma 4 26B-A4B, 14.8k tokens | 75.1 / 9.2 t/s | 65 t/s | 1889 MiB |
| Gemma 4 E2B, 64k tokens | 215.7 / 14.4 t/s | 164 t/s | 1931 MiB |

**Qwen4's answers differ slightly from v0.35.0's, without a loss that these tests can measure.** The mean KLD between the versions
was 0.060 and 0.071 in the first comparisons (NVFP4 and FP8), more than between earlier changes, so both were repeated with NVFP4:

| 9.4k tokens, KLD of the answers' distributions | Mean | Median of the first tokens |
|---|---|---|
| v0.35.0 against itself (4 runs) | 0.022-0.037 | 0.011-0.019 |
| v0.36.0 against itself (3 runs) | 0.033-0.056 | 0.011-0.016 |
| v0.35.0 against v0.36.0 | 0.033-0.073 | 0.022-0.057 |

The mean depends on a few answers, but the median shows a small systematic difference. The first token of the right answer to
the lookups got a probability of 0.94-0.98 with v0.36.0 and 0.93-0.96 with v0.35.0 at 9.4k tokens, and 0.82 and 0.89 against 0.90 and 0.94 at
91k tokens, where v0.36.0 answered 7 instead of 2 of 24 two-step questions. [Below](#why-qwen4s-answers-differ-2026-12-31): it is
rounding. Gemma 4 26B-A4B's answers to the prompts of 1-200
tokens differed more between two servers with v0.35.0 (41 of 200) than between the versions (32).

**What Pascal needed**, beyond the T550's port (each found by a server that did not start or by a failed request):

- **The new top-k/top-p kernel**, which `v0.36.patch` enabled only from sm_75 on, also here: 0.2 instead of 7.4 ms for the 3 rows
  of a verification step of E2B and 0.15 instead of 1.8 ms per token of Qwen4, against PyTorch's sort of the whole vocabulary. It
  keeps the same tokens ([test](../tests/vllm/patches/test_vllm_topk_topp.py)). v0.35.0's kernel had no such limit.
- **E2B's drafter:** its sparse output head is now compiled with `torch.compile`, which refuses GPUs below sm_70. Below that, it
  computes as in v0.35.0.
- **The FP8 indexer keys:** upstream refuses them below sm_89 now, before our kernels for them are asked.
- **The streamed vision tower:** transformers 5.27 renamed the vision model's `rotary_pos_emb` to `rotary_emb`, so the first image
  stopped the engine. [`cpu_vision.py`](../agx_ai/vllm/patches/cpu_vision.py) takes both names. Its test is now
  [among those](../tests/vllm/patches/test_vllm_cpu_vision.py) that `agx_ai.vllm.kernel_tests` runs in an image.
- **`streamed_tower.py`** in the image, as the patched Qwen3 models import it.
- Two roundings to FP16 in Qwen4's fused QSA prepare, which the port had turned back into BF16. No configuration runs that kernel
  (`VLLM_QSA_FUSED_PREPARE`, off by default), so it does not explain the difference above.
- `embedding.patch` lost its part for Qwen3's token embedding: vLLM moves it to the RAM itself now (0.82 GiB on the GPU and 8320
  tokens of KV cache, as before).
- `VLLM_EXLLAMA_MAX_SCRATCH_MB` and `VLLM_EXLLAMA_ROW_CHUNK` are gone from [docker-compose.yml](docker-compose.yml): v0.36.0 has
  no exllama kernel. No layer of these configurations used it.

### Why Qwen4's answers differ (2026-12-31)

**v0.36.0 rounds one sum less, and Qwen4's answers amplify it.** Hooks around each part of the 40 layers recorded the inputs and
outputs of v0.35.0 for a 300- and a 3000-token prompt (one prefill chunk each, NVFP4), and then gave the same inputs to each part
of v0.35.0 again and of v0.36.0, so that the errors of the earlier layers do not add up. Relative error of a part's output
(median of the layers):

| | v0.35.0 again | v0.36.0 |
|---|---|---|
| Gated DeltaNet, PLE, QSA with 300 tokens | bit-identical | bit-identical |
| QSA with 3000 tokens | 1.1e-4 | 1.2e-4 |
| Hyper-connections: the combined streams / the block's input | bit-identical | bit-identical / 2-4e-5 (0.2 % of the values) |
| **MoE with 3000 tokens (all on the GPU)** | bit-identical | **2.3e-4 (23 % of the values), unbiased (1e-6)** |
| MoE with 300 tokens (the CPU computes a part) | 4.4e-4 | 2.7e-4 |

- **The MoE:** upstream adds the shared expert to the routed ones in FP32 now, where it was rounded to FP16 first. The error is
  below one rounding step of FP16 (up to 9.8e-4), and the new sum is the more exact one.
- **The hyper-connections:** the norm of the combined streams sums in another order (other tiles and warps).
- **This is enough for the answers' differences.** Turning only the first change off within v0.36.0 moved the first tokens' median
  KLD by 0.030-0.041 from v0.36.0's own runs, as much as the change of version (0.022-0.057). The noise floor within a version is
  smaller only because nearly all of the prefill is bit-identical between two runs. Prompts of 1-200 tokens differ as much within
  v0.36.0 as between the versions (the median change of the first token's log-probability 0.0030 against 0.0033-0.0038).

Only the prefill was compared, which determines the first tokens. So there is nothing to fix, and a KLD like this is to be expected
from any change of the rounding.

## The README's summary until 2026-12-22

The overview and the summary table of the README with the earlier results of each model, before they were moved here.

vLLM v0.35.0 built for the NVIDIA GeForce MX150 (2 GB, Pascal GP108, sm_61) of the ThinkPad T480, with the patches
of the generic image ([`../vllm`](../vllm/README.md)), for Qwen4-35B-A3B
([`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml), the default since 2026-12-21: an NVFP4 KV
cache for 262144 tokens, images and video; with an FP8 KV cache, 131072 tokens and text only,
[`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml), the default from 2026-12-05 to 2026-12-20), Qwen3.6-35B-A3B
([`config-qwen3.6-35b-a3b.yaml`](config-qwen3.6-35b-a3b.yaml), its checkpoint deleted on 2026-12-05), Gemma 4 26B-A4B QAT
([`config-gemma-4-26b-a4b-qat.yaml`](config-gemma-4-26b-a4b-qat.yaml)) and E2B QAT
([`config-gemma-4-e2b-qat.yaml`](config-gemma-4-e2b-qat.yaml)).

| Model | Context | VRAM | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| `qwen/qwen4-35b-a3b` with an **NVFP4 KV cache, FP8 indexer keys, images and video** ([`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml), **the default since 2026-12-21**): as below, the QSA layers' K/V in Qwen4's QAT NVFP4 format and the indexer's keys in FP8, the vision tower on the GPU with its weights streamed from RAM (the CPU as its fallback) | **262144** (278091 KV tokens) | 1941-1963 MiB the whole GPU (1898 MiB the server), 1637 MiB idle; ~34 MiB left at the tightest point ([below](#vram-for-4352-token-prefill-chunks-2026-12-22)) | limited to 26 GiB ([below](#the-ram-limit-2026-12-22)): ~22.6 GiB in use (of which the vision tower 0.85 GB) and 2.4 GiB of its cold pages in the swap, the rest page cache; 5.7-6.9 of the 31 GiB still available | chat **15.5 t/s**, 16.7 t/s (generation test), edits 14.5 t/s, **14.7 / 14.5 / 14.1 t/s at 6.4k / 32k / 100k tokens**, **13.3 t/s** at 255k ([2026-12-22](#the-full-benchmark-of-2026-12-22)) | **129-141 t/s** (6.4k-32k), 131.5 t/s (100k), 113.8 t/s (255k: 37 min); a 1-megapixel image **18 s** to the first token, a 20-s video **70 s** ([streamed vision tower](#the-streamed-towers-kernels-2026-12-22)) | **Twice the context of the FP8 configuration at its speed or faster**, with CUDA-core and AVX2 kernels for the NVFP4 rows and FP8 keys ([NVFP4](#nvfp4-kv-cache-2026-12-20), [FP8 keys](#fp8-indexer-keys-and-the-cpus-indexer-scores-2026-12-21)). Prefill chunks of 4352 tokens since 2026-12-22. **The changes of 2026-12-22 need the next image** ([TODO](TODO.md)); before them, 135 t/s at 6.4k-32k on a faster day, an image 23 s and a video 81 s. Retrieval 41/44 at 9.4k tokens, 37/44 at 61k, mean KLD 0.032 against FP8 (noise floor 0.013-0.019), the same scores on 2026-12-22. One stall in a benchmark of 2026-12-20, not reproduced since ([NVFP4](#nvfp4-kv-cache-2026-12-20)) |
| `qwen/qwen4-35b-a3b` with an FP8 KV cache, text only ([`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml), the default from 2026-12-06 to 2026-12-20): Qwen4-35B-A3B, processreap's GPTQ int4 regrouped to group 32 for the dp4a kernels, int4 lm_head, embedding, hyper-connections and PLE and indexer projections, PLE table read from the disk, experts and **KV cache in RAM**, FP8 KV cache, no MTP | **131072** | 1979 MiB the whole GPU (with 32k-129.5k tokens, [below](#decode-kernels-2026-12-12)) | 21.1 GiB, +0.47 GiB with the compact scales of the CPU experts (~19 GiB of it pinned: the experts, the embedding and the 1.58 GiB KV cache; the rest mostly the page cache of the 41 GB PLE file) | chat **15.3 t/s**, 16.4 t/s (generation test), edits 14.2 t/s, **14.2 / 14.0 / 13.2 t/s at 6.4k / 32k / 100k tokens** ([full benchmark of 2026-12-14](#the-full-benchmark-of-2026-12-14); 2026-12-13, before the compact scales of the CPU experts: chat 14.8, 13.4 / 13.7 / 12.8 t/s) | **128-129 t/s** (6.4k-32k), 118.2 t/s (100k), 118.7 t/s (129.5k: 18 min) (2026-12-12: 116 / 118 / 108.5 / 114.5 t/s) | Measured on a warm laptop with the CPU limited to 72 °C and undervolted ([below](#the-cpus-temperature-limit-and-undervolt-2026-12-10)) and the fan at `full-speed` since 2026-12-13 (level 7 before, [below](#the-fan-2026-12-10)), both of which made the earlier configurations faster. Chunks of 3264 tokens since 2026-12-12 ([below](#3264-token-prefill-chunks-2026-12-12): the hyper-connection combine in place, the MoE's SiLU in its GEMM and a 128 KiB cuBLAS workspace made room for them; 48 MiB of KV page copies), decode kernels of 2026-12-12 ([below](#decode-kernels-2026-12-12): a GEMV for rows of K <= 512, the hyper-connection mix in one kernel, the convolution states on the GPU), the CPU experts' rows in pairs with software prefetches and the sampling parameters on the GPU since 2026-12-13, their compact scales in the image since 2026-12-14 ([below](#the-cpu-experts-compact-scales-2026-12-13)), the n-gram rows read with direct I/O since 2026-12-11 ([below](#larger-prefill-chunks-and-the-n-gram-rows-2026-12-11)), and the int4 PLE and indexer projections, which make room for larger copies of the KV pages ([below](#vram-for-larger-copies-of-the-kv-pages-2026-12-11)). Decode: the experts and the QSA attention on the CPU ([below](#qsa-decode-attention-on-the-cpu-2026-12-07)), a GPU copy of the Gated DeltaNet states ([below](#the-gated-deltanet-states-on-the-gpu-2026-12-06)); prefill: the experts copied over PCIe, the QSA attention and its indexer on CUDA cores over GPU copies of the KV pages and keys ([below](#qsa-prefill-the-pages-on-the-gpu-and-a-cuda-core-kernel-2026-12-06), [below](#where-the-time-goes-now-2026-12-07)), 3264-token chunks. The KV cache in pinned RAM (`kv_cache_host`, [below](#context-in-ram-2026-12-06)): 16 times the context of the KV cache on the GPU at the same chat speed. Needs `v0.34.patch` of 2026-12-06 and `triton-pascal.patch` ([below](#qwen4-35b-a3b-2026-12-05-to-2026-12-14)). The int4 hyper-connections cost a little quality (mean KLD 1.4 times the noise floor, [below](#quality)). **Generates about twice and processes prompts 1.7 times as fast as llama.cpp** ([`../llama-cpp-t480`](../llama-cpp-t480/README.md#qwen4-35b-a3b-2026-12-05): chat 5.7-5.9 t/s, prompts 60 t/s, before the CPU's temperature limit, with which llama.cpp has not been measured) **with 3 times the context** (41984 tokens) |
| `google/gemma-4-26b-a4b-qat`: Gemma 4 26B-A4B QAT q4_0 (bit-exact from Google's GGUF), int4 embedding and lm_head, experts in RAM, no MTP | 16384 | 1941 MiB peak (whole GPU) | 16.1 GiB (12.4 GiB of it the pinned experts and embedding) + 4 GiB of CPU KV cache | **11.1 t/s** (generation test), chat **10.1 t/s**, 8.6-8.8 t/s at 6.4k tokens | 78.3 t/s (4k-token prompt), 72.2 t/s (6.4k), 64.8 t/s (14.8k) | Decode: the experts on the CPU (4 threads); prefill: the experts copied to the GPU over PCIe. A conversation evicted from the GPU comes back from RAM in 2.4 s instead of 84 s (6k tokens). Text only; images (~42 s each, +6.7 GiB of RAM) and async scheduling (+2-4 %, 9216 tokens) as [alternatives](#images-2026-12-03). **Generates 1.5-1.9 times as fast as llama.cpp** ([`../llama-cpp-t480`](../llama-cpp-t480/README.md): 7.4 t/s, chat 5.4 t/s), which processes 4k-token prompts ~6 % faster (83 t/s) and holds 26624 tokens |
| `google/gemma-4-e2b-qat`: Gemma 4 E2B QAT W4A16, int8 embeddings, int4 lm_head, MTP 2, fast prefill of the KV-shared layers | 65536 | 1923 MiB peak | 9.4 GiB (2.7 GiB of it the pinned embeddings, 3.5 GiB the vision and audio towers on the CPU) + 2 GiB of CPU KV cache | chat **34.0-35.2 t/s**, **27.3-28.2 / 21.2-21.7 / 16.3-16.6 t/s** at 6.4k / 16k / 32k tokens | **658-720 t/s (4k), 578-619 t/s (6.4k), 399-422 t/s (16k), 271 t/s (32k), 164 t/s (64k)** | The KV-shared layers skip the prompt tokens ([below](#fast-prefill-of-the-kv-shared-layers-2026-12-02)). Images (10.6 s for 1280x960), audio and video with the vision and audio towers on the CPU ([below](#images-audio-and-video-2026-12-02)). A conversation evicted from the GPU comes back from RAM in 0.7 s instead of 62 s (12k tokens). MTP 1 or 3 [as alternatives](#draft-tokens-2026-12-03) (MTP 3: edits +14 %). Prompt processing as fast as llama.cpp (658 t/s at 4k, 344 at 16k), which holds 32768 tokens; vLLM generates 15-30 % faster (llama.cpp with MTP: chat 26.6 t/s, 22.7 / 19.0 t/s at 6.4k / 16k), [below](#vllm-or-llamacpp-2026-11-30-to-2026-12-03) |
| `qwen/qwen3.6-35b-a3b`: Qwen3.6-35B-A3B, int4 (group 32) from BF16 for the dp4a kernels, experts in RAM, no MTP (the checkpoint deleted on 2026-12-05, superseded by Qwen4) | 35840 | 1943 MiB peak | 21.3 GB (17.4 GiB of it the pinned experts and embedding) + 2 GiB of CPU KV cache | chat **12.2-13.1 t/s**, 11.0-11.4 / 9.9-10.3 t/s at 6.4k / 14k tokens | 93-94 t/s (6.4k), 83 t/s (14k), 63 t/s (34k) | Decode: the experts on the CPU; prefill: the experts copied over PCIe, the Gated DeltaNet layers with the recurrent kernel of `v0.34.patch`. A conversation evicted from the GPU comes back from RAM in 8.7 s instead of 68 s (8k tokens). **Generates 1.8 times as fast as llama.cpp** ([`../llama-cpp-t480`](../llama-cpp-t480/README.md#qwen36-35b-a3b-2026-12-01): chat 7.2 t/s), processes prompts about as fast, and holds 46 % more tokens (35840 with 1088-token prefill chunks; 26624 or 16384 with faster prompts, [below](#a-smaller-activation-peak-and-1088-token-chunks-2026-12-03)) |

This was the production configuration of this laptop from 2026-12-01 to 2026-12-05 (Qwen3.6-35B-A3B by default,
Gemma 4 26B-A4B as the alternative), as it generates both 1.5-1.9 times as fast as
[`../llama-cpp-t480`](../llama-cpp-t480/README.md), which holds more context for 26B-A4B (26624 instead of 16384
tokens) and takes images with these two models. On 2026-12-05, llama.cpp with Qwen4-35B-A3B ran instead, as vLLM
then held only 8192 tokens of it. **Since 2026-12-06, this is the production configuration again, with Qwen4-35B-A3B**:
with the KV cache in RAM, vLLM holds 131072 tokens instead of llama.cpp's 41984, generates Qwen4 about twice as fast and
processes its prompts 1.7 times as fast. vLLM's Gemma 4 E2B
configuration takes images, audio and video. vLLM and llama.cpp use the same port (9931), so
only one of them runs at a time.

## 2026-12-22

- The published image of `e083f0f` has all changes of the day and works without mounted files, as fast as with them: chat
  15.8 t/s, 32k-token prompts 136.3 t/s, an image 17.8 s and a 20-s video 65-66 s to the first token, peak VRAM 1963 MiB
  ([below](#the-image-of-2026-12-22)).
- Full benchmark with all changes of the day: chat 15.5 t/s, 14.7 / 14.5 / 14.1 / 13.3 t/s at 6.4k / 32k / 100k / 255k
  tokens, prompts 129-141 t/s up to 32k, 131.5 t/s at 100k and 113.8 t/s at 255k, edits 14.5 t/s, peak VRAM 1941 MiB
  ([below](#the-full-benchmark-of-2026-12-22)). The changes of the day need a new image.
- The container is limited to 26 GiB of RAM ([below](#the-ram-limit-2026-12-22)).
- **The routing of a decode token in one kernel** (the router's GEMV, the top-k and the hand-off to the CPU's experts;
  `VLLM_DP4A_CPU_MOE_ROUTE`, default 1): with the chunks below, edits and generation at 32k tokens +2-3 %, chat unchanged
  ([below](#the-decode-routing-in-one-kernel-2026-12-22)). Not adopted: routers in int8 (another set of experts
  in 8 % of the cases), a row-blocked CPU attention and another top-k and top-p kernel (no gain)
  ([below](#decode-candidates-not-adopted-2026-12-22)).
- **Prefill chunks of 4352 instead of 3264 tokens** (`max-num-batched-tokens` of
  [`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml)): 32k-token prompts 130-131 instead of 126.5-127
  t/s in an alternating comparison. The VRAM for them comes from tensors that a chunk kept without needing them, the QSA
  selection and two projections in slices (`VLLM_QWEN4_SLICE_ROWS=1088`), the RoPE table in RAM
  (`VLLM_ROPE_CACHE_IN_RAM=1`, now without its cost in decode) and the MoE's workspace shared by the layers' other parts:
  the same results, and ~34 instead of 15-17 MiB left ([below](#vram-for-4352-token-prefill-chunks-2026-12-22)).
- The streamed vision tower on kernels of its own (`cc_gemm_bf16w` and `cc_attn_fp32` in
  [`cc_gemm.cu`](../vllm/patches/cc_gemm.cu), FP32 as before) and with its weights in BF16 in RAM: a 1-megapixel image in
  8.2 instead of 13.2 s, at most 118 instead of 148 MiB of VRAM, 0.85 instead of 1.7 GB of RAM, the same error against
  the CPU tower (1.6e-5); in the server an image 18.0 s (22.5) and a 20-s video 69.9 s (81.1) to the first token
  ([below](#the-streamed-towers-kernels-2026-12-22)).
- The image of `6adeecd` (the streamed vision tower, the CPU attention's row scales): an image 22.5 s and a 20-s video
  81.1 s to the first token, peak VRAM 1981 MiB, as with the mounted files
  ([below](#the-image-of-the-evening-of-2026-12-21)).

### The image of the evening of 2026-12-21

The published image of `6adeecd` has the streamed vision tower and the row scales (its `cpu_vision.py`,
`dp4a_w4a8_cpu.cpp` and `dp4a_w4a8.cu` are the repository's). After `agx-ai start` (470 s, as it compiled the changed
kernels), `media_check.py image repeat video`: an image 22.5 s to the first token (cached 9.4 s), a 20-s video 81.1 s
(4849 tokens), all answers right, peak VRAM 1803 MiB (image) and 1981 MiB (video).

### The streamed tower's kernels (2026-12-22)

The [streamed vision tower](#the-streamed-vision-tower-2026-12-21) spent 7.7 of its 13.2 s per image in cuBLAS's SGEMM
(~440 GFLOPS) and 5.5 s in PyTorch's FP32 attention (~390). Both are replaced by kernels of
[`../vllm/patches/cc_gemm.cu`](../vllm/patches/cc_gemm.cu) on the CUDA cores, which compute in FP32 like those before:

- **`cc_gemm_bf16w`**: the tiles of `cc_gemm` (128 x 128 outputs, 8 x 8 per thread) with FP32 activations, sums and
  outputs. The weights are read in BF16, the checkpoint's own format, and converted while loading (a shift), so nothing is
  lost. FP16 inputs, as `cc_gemm` has them, are not needed.
- **`cc_attn_fp32`**: tiles of 64 queries x 64 keys, 8 x 4 scores and 4 x 9 outputs per thread instead of 4 x 2 and 4 x 5
  (`cc_attn`): fewer reads of the shared memory per FMA, which limited it. Its 48 KiB hold Q, K or V in FP32, and the
  probabilities in 24-bit fixed point. With FP16 probabilities it was 6-10 % faster, but with 25 times the error. Only for
  the head size 72 of this tower: with 64, PyTorch's kernel was faster (2.0 vs. 2.2 ms for 1024 tokens).

| Offline, random inputs | cuBLAS / PyTorch | New | Error against FP64 (both) |
|---|---|---|---|
| qkv of 4 heads, 4096 x 864, K 1152 | 20.4 ms, 399 GFLOPS | **8.8 ms, 930 GFLOPS** | 7.1e-6 |
| proj, 4096 x 1152, K 1152 | 25.4 ms, 428 | **11.2 ms, 968** | 8.1e-6 |
| MLP fc1, 512 x 4304, K 1152 | 11.7 ms, 433 | **5.4 ms, 948** | 7.2e-6 |
| MLP fc2, 512 x 1152, K 4304 | 9.7 ms, 524 | **5.2 ms, 968** | 2.5e-5 |
| Attention, 4 heads, 4096 tokens | 48-50 ms, 387-399 | **35-36 ms, 541-551** | 2e-5 |
| Attention, 4 heads, 768 tokens | 1.5 ms, 442 | **1.3 ms, 530** | 1.7e-5 |

As the kernel takes BF16, the weights also stay in BF16 in RAM: 0.85 instead of 1.7 GB of pinned memory, half the bytes
over PCIe and half the VRAM for the pieces. The CPU tower (the fallback without GPU memory) uses the same buffer:
each block gets FP32 copies of its weights while it computes, with the same output as before, bit for bit.

The tower standalone (the real weights, random pixels; the error is the largest against the CPU tower in FP32):

| | 2026-12-21 | cuBLAS replaced | **Both replaced** | Peak VRAM | Error |
|---|---|---|---|---|---|
| Image, 1024 patches | 2.3 s | 1.36 s | **1.32 s** | 92 -> 63 MiB | 8.6e-6 |
| **Image, 4096 patches (1 megapixel)** | 13.2 s | 8.9 s | **8.2 s** | 148 -> 118 MiB | 1.6e-5 |
| Video, 4 frames of 768 patches | 6.9 s | 4.05 s | **3.9 s** | 125 -> 96 MiB | 1.7e-5 |

In the server (`media_check.py image repeat video`, the files mounted into the image of `6adeecd`):

| Time to the first token | Image (1012 tokens) | Cached image | 20-s video | Shared (pinned) memory of the container |
|---|---|---|---|---|
| The image of `6adeecd` | 22.5 s | 9.4 s | 81.1 s (4849 tokens) | 2099 MiB |
| **New kernels, BF16 weights** | **18.0 s** | 9.6 s | **69.9 s** (5307 tokens) | **1075 MiB** |

All answers right, peak VRAM 1761 MiB (image) and 1981 MiB (video). Tests:
[`../tests/vllm/patches/test_vllm_cpu_vision.py`](../tests/vllm/patches/test_vllm_cpu_vision.py) (both kernels against FP64, the tower with and
without them, the CPU fallback). Needs the next image; with the present one, the tower runs as on 2026-12-21.

### VRAM for 4352-token prefill chunks (2026-12-22)

With 3264-token chunks, 15-17 MiB of VRAM were left. Snapshots of PyTorch's allocations at the failing allocations of a
larger chunk ([`memprobe.py`](../agx_ai/benchmark/vllm/memprobe.py)) showed what a chunk keeps in memory without needing
it. These changes in [`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch) free it, all with the same results:

| | Freed with 4352 tokens per chunk | Peak of |
|---|---|---|
| **The QSA selection in slices** (`VLLM_QWEN4_SLICE_ROWS=1088`): the selected token indices, 8 KB per row, expanded from the block indices for 1088 rows at a time, and the attention of these rows | 25.5 MiB, also while idle | QSA |
| **The RoPE table in RAM** (`VLLM_ROPE_CACHE_IN_RAM=1`): the rows of a step's positions are now copied to the GPU before the fused norm and RoPE kernel, which read them over PCIe for each head and value on 2026-12-12 (89 instead of 4 µs per call) | 32 MiB, also while idle (262144 positions) | all |
| The QSA layers release their projection (q, gate, k, v and the indexer's part, 82 MiB) after its use; the slices of v and of the indexer's part had kept all of it alive | 72 MiB | QSA |
| **The MoE's workspace (68 MiB) used by the other parts of a layer**, which leave it idle: the hyper-connections' norm, the PLE's output, the Gated DeltaNet's convolution output and then its z, and the QSA's query and gate | 34-68 MiB | each |
| The Gated DeltaNet keeps only z, a third of its projection, for its norm and output projection | 68 MiB | Gated DeltaNet |
| The hyper-connections' gates and the PLE's projections in slices of `VLLM_QWEN4_SLICE_ROWS` rows | 51 and 64 MiB | hyper-connections, PLE |
| The layer with the PLE combines its streams in place and writes the PLE's output back into them | 68 MiB | PLE, Gated DeltaNet |

[`test_vllm_qsa_nvfp4.py`](../tests/vllm/patches/test_vllm_qsa_nvfp4.py) checks the slices and the RoPE rows bit for
bit. (The server's own answers cannot show it: the logprobs of two identical runs differ too, the known noise floor.)

**Chunks of 4352 tokens** (four KV blocks) now fit; 5440 ran out of memory. The tightest case is a video, whose
embeddings stay on the GPU next to the chunk (up to 24 MiB). PyTorch takes whatever memory there is before it gives back
its cache, so the peak of ~1980 MiB says nothing about the margin. It was measured by limiting PyTorch to 36 MiB less
(`per_process_memory_fraction:0.92`): images passed, and the video then failed at an allocation of 1 MiB. So about 34 MiB
are left, twice as much as before.

| One request each, 2026-12-22 (before the workspace was shared by all parts) | Prompt | Generation |
|---|---|---|
| 32k tokens | 140.7 t/s | 14.3 t/s |
| 100k tokens, 48 MiB of KV page copies (**the configuration**) | **134.1 t/s** | 13.9 t/s |
| 100k tokens, 64 MiB of copies | 134.2 t/s | 14.0 t/s |
| 100k tokens, 32 MiB of copies | 128.3 t/s | 13.4 t/s |

`VLLM_QSA_STAGE_MAX_MB` stays at 48: 32 MiB (58k NVFP4 tokens) made a 100k-token prompt slower and would free memory that
is no longer needed, and 64 gained nothing.

**Speed.** The published image (3264-token chunks) and the new version (4352, with the
[routing](#the-decode-routing-in-one-kernel-2026-12-22) of the next section) in the order image, new, new, new, image,
new; a new server for each (`--tests generation chat edit depth --depth 32000 --long-requests 1`). In the third and last
row, the CPU's experts were computed in two calls of the thread pool as before 2026-12-13
(`VLLM_DP4A_CPU_MOE_PIPELINE=0`) instead of one, which made no difference on this CPU:

| | Generation | Chat | 32k tokens: prompt / generation | Edits |
|---|---|---|---|---|
| Image | 16.4 t/s | 15.2 t/s | 126.5 / 14.2 t/s | 14.0 t/s |
| New | 16.2 t/s | 15.2 t/s | **131.2 / 14.5 t/s** | **14.5 t/s** |
| New, two calls | 16.0 t/s | 15.2 t/s | **130.6 / 14.4 t/s** | **14.4 t/s** |
| New | 15.5 t/s | 15.2 t/s | **130.2 / 14.3 t/s** | **14.3 t/s** |
| Image | 16.3 t/s | 15.2 t/s | 127.0 / 14.0 t/s | 14.1 t/s |
| New, two calls | 16.5 t/s | 15.5 t/s | **130.2 / 14.3 t/s** | **14.5 t/s** |

Prompts +3 %, generation in long contexts and edits +2-3 %, chat unchanged. (Measured before the workspace was shared by
all parts, which changes neither the kernels nor their number.)

**Quality** (retrieval, `--depth 8000 60000 --logprobs 20`, against the configuration of 2026-12-21, with both changes):
the same 78/88 (32/32 and 9/12 at 9.4k tokens, 32/32 and 5/12 at 61k), mean KLD 0.027 and 0.023, a little above the
noise floor (0.013-0.019). `media_check.py image video repeat images=2 video`: all right, an image 18.5 s, 2 images 35.7 s
and 20-s videos 68-71 s to the first token.

### The decode routing in one kernel (2026-12-22)

For each MoE layer of a decode step, three launches ran in a chain before the CPU could start on the experts: the router's
GEMV (cuBLAS), `topkGating`, and the post to the CPU (44, 13 and 13 µs in the server's profile of
[2026-12-13](#the-cpu-experts-kernel-2026-12-13)). `cpu_moe_route_kernel` of
[`dp4a_w4a8.cu`](../vllm/patches/dp4a_w4a8.cu) does all of it in one (`VLLM_DP4A_CPU_MOE_ROUTE`, default 1): a warp per
row of the router, and the last block to finish computes the softmax and the top 8, writes them to the CPU's mailbox and
posts the call. The first blocks copy the hidden states to the RAM meanwhile.

| 40 real routers in a CUDA graph, random hidden states | µs per layer |
|---|---|
| cuBLAS's GEMV | 32.9 |
| cuBLAS's GEMV and `topk_softmax` (without the post) | 39.0 |
| **One kernel** (without the post) | **32.0** |
| One kernel, router in int8 (group 32) | 21.2 |

- **The router stays in FP16.** The sums are in FP32 and rounded to FP16 as cuBLAS's: the same largest error against FP64
  (4.8e-4), 609 of 512000 logits one FP16 step apart, and the same 8 experts in the same order in 2000 of 2000 cases. The
  exact order of cuBLAS's sums was not reproduced. That is not needed: two runs of the same server differ more.
- **Routers in int8** would save 20 MiB, but chose another set of experts in 8 % of the cases (error 4 %): not used.
- [`test_vllm_dp4a_route.py`](../tests/vllm/patches/test_vllm_dp4a_route.py) compares it with the three kernels, eagerly
  and in a CUDA graph.

In the server, together with the 4352-token chunks: [above](#vram-for-4352-token-prefill-chunks-2026-12-22).

### Decode candidates not adopted (2026-12-22)

- **The CPU attention with its rows decoded first**: 8 or 12 K or V rows decoded into the L1 cache, then the FMAs in
  larger register blocks (12 independent chains for Q K^T, 8 accumulators for P V). Bit-identical, but no faster in the
  harness: 0.26-0.29 ms per layer as before (from the RAM 0.68-0.71 ms, also as before). Another NVFP4 decode (a lookup
  with `vpermps`) made no difference either.
- **The sampler's top-k and top-p kernel** (~0.34 ms per sampled token, 0.5 % of a step): PyTorch's `topk` with a softmax
  and a scatter takes 0.33 ms. A kernel of its own might save ~0.2 ms, 0.3 % of a step: not worth it.
- **A smaller weight format for the experts** (fewer than 4 bits): not tried. The CPU reads the experts at the RAM's
  speed, so it would make them faster in proportion to its size, but it needs a new quantization from the original
  checkpoint and new kernels for the CPU and the GPU.

### The RAM limit (2026-12-22)

[`docker-compose.yml`](docker-compose.yml) limits the container to 26 GiB (`mem_limit`), so that unexpected use of RAM
cannot take the rest of the laptop with it. In the full benchmark below:

- The processes use 21-21.5 GiB of anonymous memory and 1.1 GiB of shared (pinned) memory. 2.4 GiB of their cold pages
  are in the swap, as without a limit.
- The rest of the limit is page cache (4.2-4.8 GiB), mostly what is left of the checkpoint. It fills the container up to
  its limit from the start, and the kernel takes it back when needed: nothing was killed by the limit.
- The n-gram rows are read with direct I/O (`VLLM_PLE_DIRECT_IO=1`), so they do not need the page cache. The speeds were
  as expected ([below](#the-full-benchmark-of-2026-12-22)), and so were the start (260-280 s) and a 255k-token context.

A limit without swap (`memswap_limit` of the same size) was not tried: the 2.4 GiB would have to fit into it too.

### The full benchmark of 2026-12-22

The configuration with all changes of the day: the [tower's kernels](#the-streamed-towers-kernels-2026-12-22),
[4352-token chunks](#vram-for-4352-token-prefill-chunks-2026-12-22), the
[routing kernel](#the-decode-routing-in-one-kernel-2026-12-22) and the [RAM limit](#the-ram-limit-2026-12-22) (the files
mounted into the image of `6adeecd`; the same tests as on [2026-12-21](#the-full-benchmark-of-2026-12-21)):

| | 2026-12-21, morning | 2026-12-21, evening | **2026-12-22** |
|---|---|---|---|
| Generation (256 tokens) | 16.1 t/s | | **16.7 t/s** |
| Chat | 15.5 t/s | 15.0 t/s | **15.5 t/s** (14.8-15.9) |
| 6.7k-token prompt | 140.4 t/s | 136.5 t/s | **140.7 t/s** |
| Prompt / generation after 6.4k tokens | 135.2 / 14.4 t/s | 132.4 / 13.8 t/s | 129.4 / **14.7 t/s** |
| After 32k tokens | 134.6 / 14.6 t/s | 132.9 / 13.7 t/s | 133.6 / **14.5 t/s** |
| After 100k tokens | 130.8 / 13.7 t/s | 128.9 / 13.8 t/s | **131.5 / 14.1 t/s** |
| 255k tokens (one request) | 114.1 / 13.0 t/s | 115.2 / 13.0 t/s | 113.8 / **13.3 t/s** |
| Edits | 14.4 t/s (prompt 131.4 t/s) | 14.2 t/s (prompt 128.7 t/s) | **14.5 t/s** (prompt 127.3 t/s) |
| Peak VRAM (the GPU) | 1981 MiB | 1985 MiB | **1941 MiB** |

The prompts look no faster than the day before, although the new chunks gained 3 % in the
[alternating comparison](#vram-for-4352-token-prefill-chunks-2026-12-22): on 2026-12-22, the published image was slower too
(126.5-127.0 t/s at 32k tokens). A 6.4k-token prompt takes two chunks with either size, so it gains nothing.

After the 255k-token context, a new image took 21.1 s and a 20-s video (5307 tokens) 76.3 s to the first token, both
right, at 1963 MiB. (After a start: 18.5 s and 68-71 s.)

### The image of 2026-12-22

The published image of `e083f0f` has all changes of the day. Its files are those that were mounted for the measurements above
(except two that `embedding.patch` also changes, for the embedding models). In it, without mounted files:

- The GPU tests ([`test_vllm_qsa_nvfp4.py`](../tests/vllm/patches/test_vllm_qsa_nvfp4.py),
  [`test_vllm_dp4a_route.py`](../tests/vllm/patches/test_vllm_dp4a_route.py),
  [`test_vllm_cpu_vision.py`](../tests/vllm/patches/test_vllm_cpu_vision.py)): 14 passed, 1 skipped.
- `agx-ai start`: healthy after 680 s, as the first start with new kernels compiles them.
- `media_check` after the start and again after the benchmark, all answers right: an image 17.8 and 20.9 s to the first
  token (cached 9.8 s), 2 images 33.1 s, 20-s videos 64.9-66.4 s (4620-5078 tokens).
- No out-of-memory errors, peak VRAM 1963 MiB. A 255k-token context was not repeated.

| One request per context | Mounted files | **The published image** |
|---|---|---|
| Generation (256 tokens) | 16.7 t/s | 16.4 t/s |
| Chat | 15.5 t/s (14.8-15.9) | **15.8 t/s** (15.2-16.0) |
| Prompt / generation after 32k tokens | 133.6 / 14.5 t/s | **136.3 / 14.7 t/s** |
| After 100k tokens | 131.5 / 14.1 t/s | **134.4** / 13.9 t/s |
| Edits | 14.5 t/s (prompt 127.3 t/s) | 14.3 t/s (prompt 132.2 t/s) |

## 2026-12-21 (evening): the image, the streamed vision tower, the CPU attention's row scales

- The image of `ee9d418` (the NVFP4 default): `agx-ai start`, 255k-token depth test 115.2 / 13.0 t/s, peak VRAM 1979
  MiB, as with the mounted files ([below](#the-image-of-2026-12-21)).
- The vision tower on the GPU with its FP32 weights streamed from pinned RAM (`QWEN38_VISION_DEVICE=stream`, new in
  `cpu_vision.py`, the CPU tower as its fallback): a 1-megapixel image in 13.2 s instead of 23 s, at most 148 MiB of
  VRAM, outputs within 2e-5 of the CPU's; in the server, an image 22.9-24.1 s to the first token (was 33-35 s), a
  20-s video 82-91 s (was 164 s), all answers right. The tower allocates from a memory pool of its own: in PyTorch's
  main pool, its freed tensors left a video's next prefill chunk out of memory, which stopped the engine
  ([below](#the-streamed-vision-tower-2026-12-21)).
- The CPU attention over NVFP4 rows decodes each row's scales once: bit-identical, 0.278 -> 0.255 ms in a harness,
  0.42-0.445 -> 0.39-0.42 ms per layer in the server ([below](#the-cpu-attentions-nvfp4-rows-2026-12-21)).
- Not adopted: 8 x 4 dense GEMM tiles (register-bound: one block per SM, 25-30 % slower; at 128 registers as fast as
  4 x 4), double-buffered GEMM loads (no gain), the CUDA-core attention in the streamed tower (6 % faster, 80 times
  the error) ([below](#the-prefill-gemms-2026-12-21-not-adopted)).
- Full benchmark of the evening: chat 15.0 t/s, 13.8 / 13.7 / 13.8 t/s at 6.4k / 32k / 100k tokens, prompts 129-136
  t/s, edits 14.2 t/s, peak VRAM 1985 MiB: 1-6 % below the morning's, but an A/B (A B B A) of the same evening found
  the image and the new files equal within the spread (generation 16.2-16.3, chat 15.0-15.2, edits 13.9-14.1 t/s, one
  slower run of the new files) ([below](#the-full-benchmark-of-the-evening-of-2026-12-21)).
- Measured with the changed files mounted into the image of `ee9d418`; the image needs a rebuild (until then, the
  image's `cpu_vision.py` does not know `QWEN38_VISION_DEVICE=stream`).

### The image of 2026-12-21

The image built from the commit of the NVFP4 default (`ee9d418`, published by the workflow on 2026-12-21) has
everything that the measurements of the morning (below) took from mounted files. `agx-ai start` with it, then the 255k-token depth test
(one request, `--long-requests 1`): prompt **115.2 t/s**, generation **13.0 t/s**, peak VRAM 1979 MiB, as with the
mounted files (114.1 / 13.0 t/s). The stall of 2026-12-20 did not recur.

### The CPU attention's NVFP4 rows (2026-12-21)

The CPU's decode attention over the 2048 selected tokens (`qsa_decode_cpu` in
[`../vllm/patches/dp4a_w4a8_cpu.cpp`](../vllm/patches/dp4a_w4a8_cpu.cpp)) took more with NVFP4 rows than with FP8 ones.
In a standalone harness (its items copied, 2 KV heads x 4 splits of 512 tokens, 4 threads, the rows in the cache), FP8
took 0.235 ms and NVFP4 0.278 ms: the decode of each 16 values also converted the group's E4M3 scale with a scalar F16C
conversion, a multiply and a broadcast. Now `nv_row_scales` decodes a row's 16 scales once (one vector decode, as the
FP8 values'), and `decode16_nv` reads its group's scale with a broadcast load: **0.255 ms**, bit-identical (the same
products, in the same order). Another 1-2 % of a token, as the TODO hoped, is not there:

- the scale cannot be applied after the sums (per group, the 8 heads' partial sums would take 8 FMAs instead of 2
  multiplies), and the values cannot be decoded without the int-to-float conversions (a table of FP16 or FP32 bit
  patterns takes as many shuffles);
- the rows from the RAM: with the caches flushed by reads between the calls, the same items took 0.55-0.7 ms, but the
  reads alone (one load per cache line of the selected rows) only 0.15 ms. Prefetching the rows 8-64 tokens ahead
  instead of 4, the V rows during the QK pass, or 2 MiB pages changed nothing.

In the server (`VLLM_QSA_CPU_PROFILE=100`, one 32k-token depth request each, the image of 2026-12-21 against the same
image with the new file mounted), per layer and token:

| | Scores | Top-k | Attention | Merge | Generation |
|---|---|---|---|---|---|
| Image | 0.100-0.104 ms | 0.037-0.038 ms | 0.420-0.445 ms | 0.023 ms | 14.4 t/s |
| **Row scales** | 0.100-0.107 ms | 0.035-0.040 ms | **0.390-0.421 ms** | 0.023 ms | 14.1 t/s |

-6 % for the attention, ~0.3 ms of a ~70 ms token, below the noise of one request's generation speed.

### The streamed vision tower (2026-12-21)

The whole vision tower on the GPU in FP32 took 13.6 s per 1-megapixel image instead of 23 s on the CPU, but 334 MiB of
VRAM ([images](#the-default-with-images-and-video-2026-12-21)). `QWEN38_VISION_DEVICE=stream` (new in
[`../agx_ai/vllm/patches/cpu_vision.py`](../agx_ai/vllm/patches/cpu_vision.py), now set in
[docker-compose.yml](docker-compose.yml)) runs it there in at most 148 MiB:

- **Weights:** the tower's FP32 parameters move into one pinned buffer in RAM, which the CPU tower uses too (no
  extra RAM). Each frame batch copies the small parameters (norms, biases, the patch and position embeddings) to the
  GPU, and the matrices piece by piece through 3 buffers of 20 MB (a block's MLP matrix, the largest piece): the
  next pieces are copied on a side stream while the current ones compute, so the 1.7 GB per image (0.57 s at 3 GB/s)
  cost almost nothing. (BF16 copies would halve the bytes, but not the FP32 matrix that the GEMM needs.)
- **Activations:** the attention takes 4 of the 16 heads at a time (their rows of the qkv matrix are one piece), the
  MLPs and the position embeddings 512 patches at a time, the merger's matrices slices of output rows. The frames of
  a video and the images are computed in batches of up to 4096 patches (the tower attends only within a frame).
- **Memory:** the tower allocates only from a memory pool of its own (`torch.cuda.MemPool`), which is given back to
  the driver after it, and its embeddings come to the GPU from the CPU in BF16, as the CPU tower's do: the language
  model's prefill then finds PyTorch's main pool as it would after the CPU tower. In the main pool, the tower's freed
  tensors left pages partly in use (the expandable segments map 20 MiB pages here), and a 20-s video's next prefill
  chunk ran out of memory (92-108 MiB cached, a 52 MiB allocation failed), which stopped the engine: once with the
  tower in the main pool, and once more (in four videos) with the cache emptied before and after the tower. If the
  tower itself finds no memory, it computes on the CPU (as before, its attention on the GPU).

Standalone (the image, the real weights, random pixels; against the CPU tower in FP32):

| | Streamed tower | Peak VRAM | CPU tower | Error (max abs, outputs up to ~1.2) |
|---|---|---|---|---|
| Image, 1024 patches | 2.3 s | 92 MiB | 4.7 s | 8.6e-6 |
| **Image, 4096 patches (1 megapixel)** | **13.2 s** | **148 MiB** | 29.6 s | 1.6e-5 |
| Video, 4 frames of 768 patches | 6.9 s | 125 MiB | 15.4 s | 1.7e-5 |

Of the 13.2 s, the SGEMMs take 7.7 s (cuBLAS, ~440 GFLOPS), the attention 5.5 s (PyTorch's memory-efficient FP32
kernel), the copies 0.57 s (overlapped). The CUDA-core attention of [`../agx_ai/vllm/patches/cc_tower.py`](../agx_ai/vllm/patches/cc_tower.py)
(FP16 inputs, FP32 sums; 1.4-1.6 times PyTorch's FP32 SDPA on the T550) took 12.4 s here, with 80 times the error
(1.3e-3): not used. (Replaced by an FP32 kernel on 2026-12-22, [above](#the-streamed-towers-kernels-2026-12-22).) [`../tests/vllm/patches/test_vllm_cpu_vision.py`](../tests/vllm/patches/test_vllm_cpu_vision.py) checks the streamed tower
against transformers' tower with a small random model (head size 72, several head groups and merger slices, a video
split into two batches).

In the server (`media_check.py`, the files mounted into the image of 2026-12-21):

| | Image (1280 x 960, 1012 tokens): time to the first token | Cached image | 20-s video (640 x 360) | Peak VRAM |
|---|---|---|---|---|
| Tower on the CPU, its attention on the GPU (before) | 33.0-35.3 s | 9.9 s | 164 s (5078 tokens) | 1739 MiB (image), 1979 MiB (video) |
| **Streamed tower** | **22.9-24.1 s** | 9.6-9.8 s | **82-91 s** (4620-5307 tokens) | 1781-1985 MiB (image), 1983 MiB (video) |

All answers right. An image now takes 10-12 s less, a video about half the time. With the tower's own memory pool
(the final version), images and videos passed in two rounds after a start and after a 32k-token prompt.

### The full benchmark of the evening of 2026-12-21

The same tests as in [the morning](#the-full-benchmark-of-2026-12-21), with the streamed vision tower and the row
scales (the files mounted into the image of 2026-12-21; the generation test overlapped a lint run and is not counted):

| | Morning (image of 2026-12-20, files mounted) | Evening (image of 2026-12-21, files mounted) |
|---|---|---|
| Chat | 15.5 t/s (15.1-15.7) | 15.0 t/s (14.3-15.6) |
| 6.7k-token prompt | 140.4 t/s | 136.5 t/s |
| Prompt / generation after 6.4k tokens | 135.2 / 14.4 t/s | 132.4 / 13.8 t/s |
| After 32k tokens | 134.6 / 14.6 t/s | 132.9 / 13.7 t/s |
| After 100k tokens | 130.8 / 13.7 t/s | 128.9 / 13.8 t/s |
| Edits | 14.4 t/s (prompt 131.4 t/s) | 14.2 t/s (prompt 128.7 t/s) |
| Peak VRAM (the GPU) | 1981 MiB | 1985 MiB |

1-6 % less in the evening, also for the prompts, which neither change touches. An A/B of the same evening (the image
of 2026-12-21 alone, vision on the CPU, against the same image with the new files, in the order A B B A, `--tests
generation chat edit`) puts this on the day, not on the changes:

| | Generation | Chat | Edits |
|---|---|---|---|
| Image | 16.3 t/s | 15.2 t/s | 13.9 t/s |
| New files | 15.2 t/s | 14.7 t/s | 13.7 t/s |
| New files | 16.2 t/s | 15.1 t/s | 14.1 t/s |
| Image | 16.3 t/s | 15.0 t/s | 14.1 t/s |

Equal within the spread of single runs (the first run of the new files was the slowest of all four in every test).
After the benchmark, `media_check.py image video` passed again (an image 22.9 s to the first token, the video 84 s): the
tower still found its memory after the 100k-token prompts. (A later video after a start ran out of memory in the
prefill, which led to the tower's own memory pool, [above](#the-streamed-vision-tower-2026-12-21).) RAM: the engine's resident set is 23.58 GB with the
streamed tower (its pinned weights counted as shared memory) and 23.66 GB with the CPU tower.

## 2026-12-21: the NVFP4 configuration as the default, with images and video and FP8 indexer keys

- [`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml) is the default of
  [docker-compose.yml](docker-compose.yml) (`agx-ai start`), with images (up to 2 per request, 1 megapixel each) and
  video (1 per request): the vision tower on the CPU in FP32, its attention on the GPU
  (`QWEN38_VISION_GPU_ATTENTION=1`, new in `cpu_vision.py`): a 1-megapixel image 33-35 s to the first token (tower on
  the CPU alone: 38.5 s), a 20-s video ~2.5 min ([below](#the-default-with-images-and-video-2026-12-21)).
  `../litellm/config.yaml` lists the model with image and video input.
- The indexer's keys in FP8 (`indexer_kv_dtype: fp8`, written from PyTorch below sm_89 and read by the CUDA-core
  prefill scores and the CPU decode): 278091 instead of 267185 KV tokens; retrieval 41/44 and 37/44, mean KLD 0.032
  against FP8 ([below](#fp8-indexer-keys-and-the-cpus-indexer-scores-2026-12-21)).
- The CPU decode's indexer scores were bound by the core, not by the RAM: two keys per pass, 0.43 -> 0.26 ms per layer
  at 100k tokens in a harness.
- Full benchmark: chat 15.5 t/s, 14.4 / 14.6 / 13.7 t/s at 6.4k / 32k / 100k tokens (+1.5-5 % at 32k-100k), 13.0 t/s at
  255k (12.3); prompts 135 t/s (6.4k-32k), 130.8 t/s at 100k (+4-6 %, partly the newer image); edits 14.4 t/s; peak VRAM 1981
  MiB ([below](#the-full-benchmark-of-2026-12-21)).
- Not adopted: two bit-identical changes to the prefill's dp4a GEMMs, which are bound by instruction issue (2-10 %
  slower; [below](#the-prefill-gemms-2026-12-21-not-adopted)).
- Measured with the changed files mounted into the image of 2026-12-20; the image needs a rebuild.

### The default, with images and video (2026-12-21)

[`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml) is now the default of
[docker-compose.yml](docker-compose.yml) (and so of `agx-ai start`), with images and video: up to 2 images (each scaled
to at most 1 megapixel, ~1000 tokens) and 1 video (64 frames at 2 per second, at most 12.6 megapixels in total) per
request, as on the L14 ([`../vllm-l14`](../vllm-l14/config-qwen4-35b-a3b-vision.yaml)). The vision tower (0.42 B
parameters, 0.85 GiB in BF16) does not fit next to the language model on the GPU, so it runs on the CPU in FP32
(`QWEN38_VISION_DEVICE=cpu`, [`../agx_ai/vllm/patches/cpu_vision.py`](../agx_ai/vllm/patches/cpu_vision.py), already in
the image): 1.7 GB of RAM, no VRAM, and no processor cache in the API server (`mm-processor-cache-gb: 0`).

The tower on the CPU, standalone (a 1024 x 1024 image, 4096 patches, in the image; the torch profiler):

| | Time per image | Notes |
|---|---|---|
| CPU, 4 threads | 29.2 s | GEMMs 14.0 s (~240 GFLOPS, MKL), attention 12.6 s (~165 GFLOPS), GELU 1.7 s |
| CPU, 8 threads | 30.2 s | the hyperthreads do not help |
| **CPU, its attention on the GPU** (`QWEN38_VISION_GPU_ATTENTION=1`) | **23.2 s** | PyTorch's SDPA in FP32 (memory-efficient kernel) on the GPU, the queries, keys and values copied over PCIe; 72 MiB of VRAM at most; outputs within 3e-6 of the CPU's |
| The whole tower on the GPU, its weights streamed from RAM | 13.6 s | FP32 (the MX150's FP16 runs at 1/64 rate): SGEMM 7.7 s (~440 GFLOPS), attention 5.6 s; but 334 MiB of VRAM at its peak, about all that the server leaves free; in 148 MiB [since the evening](#the-streamed-vision-tower-2026-12-21) |

`QWEN38_VISION_GPU_ATTENTION=1` is set in [docker-compose.yml](docker-compose.yml) (off by default in `cpu_vision.py`,
as other GPUs may have no room). In the server (`media_check.py`, the first request after a start ~10 s slower as its
memory is faulted in):

| | Image (1280 x 960, 1012 tokens): time to the first token | Cached image (the same request again) | 20-s video (640 x 360) |
|---|---|---|---|
| Tower on the CPU | 38.5 s (51 s the first after a start) | 9.7-9.9 s | 140 s (4620 tokens) |
| **Its attention on the GPU** | **33.0-35.3 s** | 9.9 s | 164 s (5078 tokens) |

All answers were right (the random number and shapes of each image, the colour and direction of the moving square of
the video); the peak VRAM stayed at 1739 MiB with an image and 1979 MiB with a video (its 5078 tokens in two prefill
chunks), as for text. A cached image takes only its prompt (~8 s).

### FP8 indexer keys and the CPU's indexer scores (2026-12-21)

The QSA indexer's compressed keys (128 values per 4 tokens and layer, scored over the whole context in every decode
step) are now FP8 E4M3 instead of FP16 (`attention-config: {"indexer_kv_dtype": "fp8"}` in
[`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml), as upstream offers for GPUs with FP8). Below
sm_89, where Triton has no FP8, [`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch) writes them from PyTorch
(saturated to +-448 as Triton's conversion; PyTorch's gives NaN past 464) as bytes, and two kernels read them:

- the indexer's prefill scores (`qsa_idx_logits` in [`../vllm/patches/qsa_cc.cu`](../vllm/patches/qsa_cc.cu)): each
  32-bit word gives two `half2` with integer bit moves (sign to bit 15, exponent and mantissa to bits 13-7: the value x
  2^-8, exact), the 2^8 on the sums; the keys staged on the GPU take half the VRAM;
- the CPU decode's scores (`dp4a_w4a8_cpu.cpp`, with the K/V's FP8 decode), the 2^8 folded into the query.

The query stays FP16 (upstream rounds it to FP8 too for its FP8 x FP8 dot products). Both kernels give scores
bit-identical to those of FP16 keys holding the same values
([`../tests/vllm/patches/test_vllm_qsa_nvfp4.py`](../tests/vllm/patches/test_vllm_qsa_nvfp4.py), which also checks the CPU's top-k and output
against PyTorch). The KV cache now holds **278091 instead of 267185 tokens** in the same 1.85 GB.

**But decode was not faster**: at 100k tokens the CPU's scores still took 0.45-0.46 ms per layer
(`VLLM_QSA_CPU_PROFILE`), as with FP16 keys (0.455 ms on 2026-12-14), and generation stayed at 13.5 t/s. A standalone
harness of `qsa_decode_cpu` (in the image, 25000 compressed keys, 4 threads) showed the same 0.43 ms with FP16 and FP8
keys, also with the keys in the L3 cache: the loop was bound by the core, not by the RAM, as assumed on 2026-12-14.
Each key's 4 heads accumulated in 4 chains of 16 dependent FMAs, and each key loaded all 64 query vectors again, took
4 horizontal sums and an integer division for its page: ~72 cycles per key in a single-threaded copy on the host, for
~45 cycles of µops. The new loop goes page by page and scores two keys per pass: each query vector is loaded once for
both, into 8 independent FMA chains, and the 2 x 4 dot products are reduced together:

| Harness, 100k tokens, per layer | Scores, FP16 keys | Scores, FP8 keys |
|---|---|---|
| Before | 0.43-0.45 ms | 0.43-0.44 ms |
| One key per pass, 8 chains, one lookup per page | 0.32 ms | 0.35 ms |
| **Two keys per pass** | 0.26-0.27 ms | **0.26 ms** |

(The FP8 decode costs about as many µops as the query loads that the second key saves, so the two formats end up
equal when the keys are in the cache; from the RAM in the server, the FP8 keys read half the bytes.) The sums are in
another order than before, so near-equal scores can rank differently (the top-k may pick other blocks among nearly
tied ones); the test checks the selection and the output against PyTorch.

Quality of the FP8 keys (`quality_http.py --tests retrieval --depth 8000 60000 --logprobs 20`, before the new score
loop, against the FP8 configuration of 2026-12-12):

| | Retrieval at 9.4k tokens | At 61k tokens | Same answers (9.4k) | Mean KLD | 99 % KLD | Top-token flips |
|---|---|---|---|---|---|---|
| NVFP4, FP16 indexer keys (2026-12-20) | 39/44 (32/32, 7/12) | 38/44 (32/32, 6/12) | 40/44 | 0.039 | 1.00 | 4 of 278 |
| **NVFP4, FP8 indexer keys** | 41/44 (32/32, 9/12) | 37/44 (32/32, 5/12) | 41/44 | **0.032** | 0.55 | 3 of 281 |

No loss: the distributions are as close to the FP8 reference as before (the two-step lookups vary by 1-2 between runs).

### The full benchmark of 2026-12-21

The configuration as committed (the NVFP4 KV cache, FP8 indexer keys, the two-key score loop, the vision tower on the
CPU with its attention on the GPU) in a test container: the image of 2026-12-20 with the changed files mounted
(`v0.35-offload.patch`'s Python files, `qsa_cc.cu/.py`, `dp4a_w4a8_cpu.cpp`, `cpu_vision.py`), the same tests as on
2026-12-20 (`--tests generation prompt chat depth edit --depth 6400 32000 100000 --prompt-tokens 6700`), fan at
`full-speed`:

| | NVFP4 (2026-12-20, image of 2026-12-14) | **NVFP4, FP8 indexer keys, new score loop (2026-12-21)** |
|---|---|---|
| KV cache | 1.72 GiB, 267185 tokens | 1.72 GiB, **278091 tokens** |
| Generation (256 tokens) | 16.4 t/s | 16.1 t/s |
| Chat | 15.4 t/s (15.0-15.5) | **15.5 t/s** (15.1-15.7) |
| 6.7k-token prompt | 134.7 t/s | **140.4 t/s** |
| Prompt / generation after 6.4k tokens | 127.9 / 14.4 t/s | **135.2** / 14.4 t/s |
| After 32k tokens | 129.0 / 13.9 t/s | **134.6 / 14.6 t/s** |
| After 100k tokens | 126.0 / 13.5 t/s | **130.8 / 13.7 t/s** |
| After 255k tokens (one request: 37 min) | 109.9 / 12.3 t/s | **114.1 / 13.0 t/s** |
| Edits | 14.1 t/s (prompt 125.3 t/s) | **14.4 t/s** (prompt 131.4 t/s) |
| Peak VRAM (the GPU) | 1979 MiB | 1981 MiB |
| Mean temperatures | | GPU 69 °C, CPU package 72 °C |

Generation at 32k-255k tokens +1.5-6 % (the CPU's scores; +6 % at 255k, where they took ~12 ms of a token), the same
up to 6.4k tokens (where they are small) within the spread. Prompts +4-6 % at all depths: part of it is the newer image (other changes of 2026-12-14 to 2026-12-20 in
it), part the FP8 keys (the indexer's prefill copies half the bytes to the GPU); the two were not measured apart.

### The prefill GEMMs (2026-12-21, not adopted)

A prompt's prefill is bound by the GPU's compute, not by the copies of the experts: in a profile of a 5.7k-token
prompt (two chunks, 39.5 s under the profiler), the GPU computed for 38.0 s and copied the experts for 10.3 s (3.1
GB/s), nearly all of it overlapped. Of the compute, the experts' dp4a GEMMs took 15.8 s, the dense dp4a GEMMs 10.8 s,
the QSA attention (`qsa_cc`) 5.6 s and the Gated DeltaNet 1.9 s. In a standalone benchmark (3264 rows, the image,
1.8 GHz), the dense GEMM reaches 2.1 int8 TOPS (12288 x 2048: 77 ms) and the experts' 1.3-1.5 TOPS without their
padding. The SASS of the dense GEMM's loop explains its speed: per 4 blocks of K, 512 `IDP` (dp4a) of ~1160
instructions, 44 %, which at one instruction per scheduler and clock gives the measured ~2.1 TOPS. The rest: 130
`LOP32I` and 79 `SHR` that unpack the int4 weights (each thread for its own 4 columns), 128 `FFMA`, 64 `I2F`, 60
`LDS`. Two changes, both bit-identical, were slower:

- the blocks' integer sums converted with an integer add and a float subtraction (1.5 x 2^23) instead of `I2F`, which
  runs at a quarter of the FP32 rate on sm_61: 2-4 % slower (one more instruction where issue is the limit);
- the weights unpacked once when they are staged in shared memory (8 instead of 4 words per block): 6-10 % slower, the
  extra shared-memory loads cost more than the masks and shifts.

Three more on the same day, with the image of 2026-12-21 (the standalone benchmark above; all bit-identical; the
clock varied the base's 12288 x 2048 between 73 and 79 ms, so the 2048 x 4096 GEMM is the better comparison):

| Dense GEMM (3264 rows) | 12288 x 2048 | 2048 x 4096 | Registers | Notes |
|---|---|---|---|---|
| The kernel (4 x 4 outputs per thread) | 73.2-79.5 ms | **25.1 ms** | 103 | two blocks of 256 threads per SM |
| 8 x 4 outputs per thread (128-row tiles), the weights unpacked once per block of K | 99.6 ms | 33.1 ms | 157 | **one** block per SM, whose waits at `__syncthreads` nothing hides |
| 8 x 4, at most 128 registers (two blocks per SM) | 79.8 ms | 25.7 ms | 128 + 80 bytes of stack | as fast as 4 x 4: fewer instructions per `IDP`, but spills |
| 4 x 4, the next stage's global loads into registers before the current stage computes (double buffering) | 79.4 ms | 26.1 ms | 123 | the second block per SM already hides the loads |
| 8 x 4 with double buffering, at most 128 registers | 92.9 ms | 29.7 ms | 128 + 128 bytes of stack | |

So the GEMMs stay as they are. The TODO's other idea, the scales applied once per 2 blocks of K, would sum two blocks'
integers before their scales, which differ per block (the weights' and the activations'), so it is not exact.

## 2026-12-20: an NVFP4 KV cache for Qwen4-35B-A3B, 262144 tokens

- [`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml): the QSA layers' K/V in Qwen4's QAT NVFP4
  format, with new CUDA-core (prefill attention, store) and AVX2 (CPU decode attention) kernels in
  [`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch), [`../vllm/patches/qsa_cc.cu`](../vllm/patches/qsa_cc.cu)
  and [`../vllm/patches/dp4a_w4a8_cpu.cpp`](../vllm/patches/dp4a_w4a8_cpu.cpp)
  ([below](#nvfp4-kv-cache-2026-12-20)).
- 267185 KV tokens in 1.85 GB of pinned RAM (FP8: 144179 in 1.7 GB): 262144 tokens of context instead of 131072.
- Chat 15.4 t/s (FP8 15.3), 14.4 / 13.9 / 13.5 / 12.3 t/s after 6.4k / 32k / 100k / 255k tokens; prompts 128-129
  t/s up to 32k, 126.0 t/s at 100k (FP8 118.2), 109.9 t/s at 255k. Peak VRAM 1979 MiB as with FP8.
- Retrieval 39/44 at 9.4k tokens (as FP8), 38/44 at 61k; mean KLD 0.039 against FP8 (noise floor 0.013-0.019).
- Tested with the patched files mounted into the image of 2026-12-14; the image needs a rebuild.

### NVFP4 KV cache (2026-12-20)

[`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml): the K/V of the 10 QSA layers in NVFP4 instead
of FP8, for **262144 tokens of context** (the FP8 configuration holds 131072) in about the same RAM. Qwen4 was trained
with this cache (QAT): per head and token, 128 bytes of E2M1 pairs and 16 E4M3 scales (one per 16 values, no global
scale), 288 bytes for K and V instead of 512. With the indexer's keys and the Gated DeltaNet states, the KV cache now
takes 6.9 instead of 11.8 KB per token: 1.85 GB (1.72 GiB) hold 267185 tokens, where the FP8 cache's 1.7 GB held
144179.

vLLM v0.35.0 has no NVFP4 cache for Qwen4 (upstream added it later, read only through FlashInfer on sm_89+, and
HyperQwen's Triton kernel for sm_80/86 needs tensor cores to be fast), so
[`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch) adds `kv-cache-dtype: nvfp4` for GPUs without tensor
cores, with three new kernels:

- **The store** (`qsa_store_nvfp4` in [`../vllm/patches/qsa_cc.cu`](../vllm/patches/qsa_cc.cu)): one warp per token
  and head, each lane 8 values (half a scale group: the group's maximum with one shuffle); the E4M3 scale rounded to
  nearest even in integer arithmetic (Pascal has no FP8 conversion), the E2M1 codes through the scaled midpoints of
  upstream's `_store_qat_row`. Bit-identical to that reference, also for zero, tiny, NaN and infinite groups. It
  writes the rows over PCIe into the cache in pinned RAM.
- **The prefill attention** (the CUDA-core kernel of [QSA prefill](#qsa-prefill-the-pages-on-the-gpu-and-a-cuda-core-kernel-2026-12-06),
  now also for NVFP4 rows): each lane reads one 32-bit word of the row (its 8 dimensions: nibble k is dimension k) and
  its scale byte, and decodes two nibbles per `half2` with integer bit moves (magnitude to FP16 bits 11-9, sign to bit
  15: exact values x 2^-14, 0.5 included as a subnormal) and one exact conversion to FP32. The lane's 8 dimensions
  share one scale, so it multiplies the partial dot product (and the probability for P V) instead of the values; the
  host folds the 2^22 of the decode into the scales. The same kernel reads the pages from their GPU copies or from
  RAM; it also takes fewer than 16 query rows and runs in CUDA graphs, as no other kernel reads the format here.
- **The CPU decode attention** (`decode16_nv` in [`../vllm/patches/dp4a_w4a8_cpu.cpp`](../vllm/patches/dp4a_w4a8_cpu.cpp)):
  8 bytes give 16 nibbles in dimension order (mask, shift, interleave), one `pshufb` maps them to their values x 2 as
  signed bytes, two widening conversions to FP32 and one multiply by the scale (x 2^-1).

[`../tests/vllm/patches/test_vllm_qsa_nvfp4.py`](../tests/vllm/patches/test_vllm_qsa_nvfp4.py) checks them in the image against a PyTorch
reference: the store bit for bit (8192 rows); the prefill attention, with the cache in VRAM or in pinned RAM and with
all, some or none of the pages copied to the GPU, in each variant, and the CPU decode, both within two FP16 steps of
FP32 attention over the dequantized rows. Standalone, with the rows on the GPU, the prefill kernel takes 327 instead
of 310 ms per layer for a 3264-token chunk over 2048 keys (+5 %: the nibbles take a few more integer operations than
the FP8 bytes); it reads 44 % fewer bytes, which matters where the pages are read from RAM.

The full benchmark (the same tests as [on 2026-12-14](#the-full-benchmark-of-2026-12-14), a test container with the
patched files mounted, fan at `full-speed`):

| | FP8, 131072 tokens (2026-12-14) | **NVFP4, 262144 tokens** |
|---|---|---|
| KV cache | 1.58 GiB, 144179 tokens | 1.72 GiB, **267185 tokens** |
| Generation (256 tokens) | 16.4 t/s | 16.4 t/s |
| Chat | 15.3 t/s (14.9-15.5) | 15.4 t/s (15.0-15.5) |
| Prompt / generation after 6.4k tokens | 128.2 / 14.2 t/s | 127.9 / 14.4 t/s |
| After 32k tokens | 128.8 / 14.0 t/s | 129.0 / 13.9 t/s |
| After 100k tokens | 118.2 / 13.2 t/s | **126.0** / 13.5 t/s |
| After 255k tokens (one request: 39 min) | (129.5k-token prompt: 118.7 t/s) | 109.9 / 12.3 t/s |
| 6.7k-token prompt | | 134.7 t/s |
| Edits | 14.2 t/s (prompt 122.8 t/s) | 14.1 t/s (prompt 125.3 t/s) |
| Peak VRAM (the GPU) | 1979 MiB | 1979 MiB |

- **The same speed** up to 32k tokens, within the run-to-run spread.
- **Prompts at 100k tokens are 7 % faster**: the 48 MiB of KV page copies on the GPU (`VLLM_QSA_STAGE_MAX_MB`) now
  hold 80 pages (87k tokens) instead of 45 (49k), so fewer of the selected keys are read from RAM.
- **Generation at depth** is unchanged: decode reads 44 % fewer bytes of the 2048 selected tokens, but its time at
  depth goes to the indexer's FP16 compressed keys (256 bytes per 4 tokens and layer, read at the RAM's speed,
  [below](#the-cpus-qsa-decode-attention-at-depth-2026-12-14)), which NVFP4 does not change. At 255k tokens they take
  an estimated ~12 ms of a token's 81 ms (from the 100k profile): 12.3 t/s ([TODO](TODO.md): FP8 indexer keys).
- **The full context works**: a 255038-token code context (the KV cache 91 % full) at 109.9 t/s and then 12.3 t/s,
  the VRAM peak as at 6.4k tokens. Prompts slow down past the ~87k tokens that the GPU copies of the pages hold, as
  more of the selected keys are read from RAM over PCIe.
- **The VRAM** peaked as before (1979 MiB the GPU, 1938 MiB the server's processes), although the RoPE table on the
  GPU doubles with the context (16 -> 32 MiB for 262144 positions): it took most of the ~16 MiB that were left
  ([TODO](TODO.md)). No buffer on the GPU depends on the KV format. The block size stays 1088 tokens (vLLM sizes it
  with 512 bytes per head and token, as for FP8; with the block-outermost layout this only pads the Gated DeltaNet
  pages of each block, it does not make them overlap), so the prefill chunks stay at 3264 tokens.

Quality (`quality_http.py --tests retrieval --depth 8000 60000 --logprobs 20`), against the FP8 configuration of
2026-12-12 (routers on cuBLAS, the last full quality run, [below](#decode-kernels-2026-12-12)):

| | Retrieval at 9.4k tokens | At 61k tokens | Same answers (9.4k) | Mean KLD | 99 % KLD | Top-token flips |
|---|---|---|---|---|---|---|
| FP8 (reference) | 39/44 (32/32, 7/12) | | | | | |
| Noise floor: FP8 runs that change nothing or only FP16 rounding | | | 39-40/44 | 0.013-0.019 (0.047) | 0.47-0.48 (1.19) | 4-5 (8) |
| **NVFP4** | 39/44 (32/32, 7/12) | 38/44 (32/32, 6/12) | 40/44 | 0.039 | 1.00 | 4 of 278 |

The same retrieval score, and the answers' distributions 2-3 times as far from FP8 as the noise floor of runs that
change nothing, but closer than the fused QSA prepare, which changes only the rounding of some FP16 values: a small,
measurable loss, as on the RTX A4000 ([`../vllm-rtx-a4000-hyperqwen-qwen4`](../vllm-rtx-a4000-hyperqwen-qwen4/README.md#nvfp4-kv-cache-262144-tokens-next-to-the-embedding-model-2026-12-15):
mean KLD 2 times the floor at 32k tokens, equal at 120k). Upstream measured the next-token NLL over 100k-token texts
at +0.0015 against FP8 (HyperQwen). The two-step lookups at 61k tokens are hard for this model in any format
([below](#context-in-ram-2026-12-06): 4/12 with FP8 in the configuration of 2026-12-06).

**A stall.** In the first run of the full benchmark, the server stopped making progress in the prefill of the second
32k-token context (after the generation, prompt, chat and 6.4k tests): the GPU at 100 % for over 15 min, the engine's
main thread blocked in a kernel launch (the GPU's queue full), the CPU MoE's mailbox thread idle. Two more passes of
the same tests (the 32k test alone, then the full benchmark) and the quality and long-context tests did not stall.
The GPU's two wait kernels that poll pinned memory for a CPU thread (the CPU MoE's mailbox, the PLE rows read from
the SSD with direct I/O) are the suspects; the FP8 configuration uses the same ones. The next stall gets a diagnosis:
the thread states, their kernel wait channels and a native `py-spy dump` (as in [Commands](README.md#commands)).

## vLLM v0.35.0 (2026-12-11 to 2026-12-14)

The image went from vLLM v0.34.0 to v0.35.0, still with PyTorch 2.14.0 and CUDA 12.6. The generic patch is now
[`../vllm/v0.35.patch`](../vllm/v0.35.patch) and, on top of it,
[`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch) with the parts that only this laptop uses with v0.35.0 so far (Qwen4Exp,
the experts on the CPU, the recurrent Gated DeltaNet prefill). The sections below name `v0.34.patch`, where these parts
were developed. The MX150 needs one more fallback in [pascal.patch](pascal.patch): a new convolution kernel uses the
`tanh` instruction of sm_75.

Both images back to back on a warm laptop (fan level 7, 72 °C, -90 mV), with short tests, whose numbers are not comparable to
those of the summary table (`bench_http.py --chat-n-predict 256 --long-requests 1`, Gemma 4 E2B `--repeat 2`):

| | v0.34.0 | v0.35.0 |
|---|---|---|
| **Qwen4-35B-A3B:** chat | 12.7 t/s | 12.3 / 12.5 t/s |
| after 32k tokens | 10.9 t/s | 11.2 / 10.7 t/s |
| 32k-token prompt | 86.4 t/s | 87.7 / 88.7 t/s |
| retrieval at 9.4k tokens | 40/44 | 40/44 (mean KLD 0.013, noise floor 0.018) |
| peak VRAM (the GPU), least available RAM | 1847 MiB, 7.5 GiB | 1887 MiB, 7.5 / 7.9 GiB |
| **Gemma 4 26B-A4B:** chat | 11.0 t/s | 10.7 / 10.7 t/s |
| after 14k tokens | 7.5 t/s | 8.0 / 8.1 t/s |
| 14k-token prompt | 64.1 t/s | 68.4 / 68.2 t/s |
| retrieval at 9.4k tokens | 35/44 | 35/44 (mean KLD 0.0024) |
| peak VRAM (the GPU) | 1961 MiB | 1961 MiB |
| **Gemma 4 E2B:** chat | 35.1-35.5 t/s | 35.4 / 35.4 t/s |
| after 6.4k tokens | 28.8-29.1 t/s | 29.3 / 29.1 t/s |
| 6.4k-token prompt | 649-660 t/s | 685 / 656 t/s |
| edits | 47.1-47.4 t/s | 47.6 / 47.5 t/s |
| image (1280x960) | 7.8-8.0 s | 7.9 / 7.8 s |
| retrieval at 9.4k tokens | 38/44 | 38/44, all log-probabilities identical |
| peak VRAM (the GPU) | 1921-1923 MiB | 1921-1923 MiB |

(Gemma 4 26B-A4B ran before the two fixes below, as did the first value of Qwen4 with v0.35.0.) Qwen4's KV cache holds 139875 instead
of 144179 tokens, as the prefill checkpoints of the Gated DeltaNet states take a block more per request; a
129.5k-token prompt took ~26 min (~82 t/s, from the server's log), 1865 MiB of the GPU at its end. Qwen3.6-35B-A3B was not
tested, as its checkpoint is deleted.

**Two regressions, found with E2B and fixed.** Out of the box, E2B's chat was 5 % slower, its prompts 7-12 % and images
13 %, in two alternating pairs of runs, but single requests on an equally warm laptop were not:

- **A busy CPU core heats the GPU.** vLLM v0.35.0 waits for the GPU with `torch.Event(blocking=True)` instead of
  `torch.cuda.Event(blocking=True)`, and PyTorch 2.14.0 ignores `blocking` there on CUDA: the engine's thread
  polls (100 % of a core while it waits, against 0 %, measured with a single event), also in vLLM's main branch of this day. In
  E2B's benchmark, the CPU was at 72.0 instead of 68.3 °C and the GPU at 1258 instead of 1353 MHz. `v0.35.patch` uses the
  CUDA event again (for the RTX 3090 too): 45 instead of 102 % of a core while generating. The bug is already known upstream, and
  fixed in PyTorch 2.16 (not released yet): [report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md).
- **glibc's adaptive limits** made the vision tower on the CPU return its buffers to the system after each operation
  (4-6 % system time per thread): `MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_` in
  [docker-compose.yml](docker-compose.yml), an image in 7.9 instead of 8.5 s.

Other changes: `renderer-num-workers: 1` (v0.35.0 takes 4 by default, each with a copy of the tokenizer), and the
warmup of vLLM's new checkpoint kernel is skipped where the recurrent kernel replaces it (it autotuned for ~2 min
and kept VRAM). **The image built from this directory between 2026-12-05 and 2026-12-11 could not load Gemma 4**, as
the Dockerfile did not copy `cc_tower.py`, which the patch imports; fixed. The comparison added it to the old image.

### Larger prefill chunks and the n-gram rows (2026-12-11)

**Chunks of 2176 instead of 1088 tokens.** Each prefill chunk copies all experts (17 GiB) over PCIe, so fewer and larger
chunks are faster. With prefix caching, vLLM ends the chunks at the blocks of the KV cache, 1088 tokens here, so
`max-num-batched-tokens: 2048` gave chunks of 1088 tokens (seen in the log with `enable-logging-iteration-details: true`).
2176 is two blocks. The same had been found for Qwen3.6-35B-A3B on this laptop and for Qwen4 on the T550, but was missed
here.

**The n-gram rows with direct I/O** (`VLLM_PLE_DIRECT_IO=1`, [`../vllm/README.md`](../vllm/README.md)): a thread reads each
step's rows (16 per token) from the 41 GB table on the SSD while the GPU computes the layers before they are needed. Until
then, the GPU waited for the reads.

A new server for each run, in the order 1, 2, 3, 1, 3, each after the same warm-up (short tests, not comparable with the
summary table: `--tests chat depth --depth 32000 --chat-n-predict 256 --long-requests 1`):

| | 1. Before (`2048`) | 2. `2176` | 3. `2176` and direct I/O |
|---|---|---|---|
| Prompt, 6.4k tokens (in the warm-up) | 95.7 / 87.8 t/s | 112.3 t/s | 108.9 / 106.7 t/s |
| Prompt, 32k tokens | 93.3 / 88.0 t/s | 110.4 t/s | 108.3 / 105.5 t/s (**+18 %**) |
| Chat | 12.7 / 12.4 t/s | 12.5 t/s | 13.1 / 13.0 t/s (**+4 %**) |
| After 6.4k tokens (in the warm-up) | 11.9 / 11.1 t/s | 11.6 t/s | 12.2 / 12.0 t/s |
| After 32k tokens | 11.3 / 11.4 t/s | 11.0 t/s | 11.5 / 11.5 t/s |
| Peak VRAM (the GPU) | 1887 MiB | 1967 MiB | 1969 MiB |

Direct I/O did not speed up the prompts, unlike on the T550.

Both with `VLLM_QSA_STAGE_MAX_MB=64`, as before (`--tests generation chat depth edit --depth 6400 32000 100000`, and a prompt of 129500 tokens),
on a warm laptop with the fan at level 7, against the numbers of 2026-12-10 (a cooler laptop, the firmware's fan control):

| | 2026-12-10 | 2026-12-11, 64 MiB | 2026-12-11, 32 MiB (the configuration, one request per context) |
|---|---|---|---|
| Generation (256 tokens) | 14.1 t/s | 13.3 t/s | |
| Chat | 12.4 t/s | 12.9 t/s | **12.8 t/s** |
| After 6.4k / 32k / 100k tokens | 11.2 / 10.8 / 10.3 t/s | 11.9 / 11.8 / 11.3 t/s | **12.2 / 11.2 / 11.7 t/s** |
| Edits | 11.1 t/s | 12.1 t/s | **12.3 t/s** |
| Prompts at 6.4k / 32k / 100k tokens | 80.6 / 80.3 / 76.4 t/s | 103.1 / 106.0 / 103.3 t/s | **104.2 / 110.0 / 95.9 t/s** |
| 129.5k-token prompt | 78.4 t/s (28 min) | 101.4 t/s (21 min) | **93.6 t/s (23 min)** |
| Peak VRAM (the GPU) | 1897 MiB | 1991 MiB | **1969 MiB** |

The container took 21.3 GiB of RAM, with at least 7.2 GiB available on the laptop.

**Quality** (`quality_http.py --tests retrieval --depth 8000 --logprobs 20`, 9.4k tokens, with 64 MiB) against the configuration
before: 40/44 as before, 43 of 44 answers the same, mean KLD 0.015 (noise floor 0.017-0.018), 1 of 292 top tokens
changed.

**VRAM: `VLLM_QSA_STAGE_MAX_MB=32`** (64 again since the next section). With 64, the GPU reached 1985 MiB with the 129.5k-token prompt and 1991 MiB in the full
benchmark, of the 1994 MiB that CUDA has. Little of that is cache that PyTorch could give back: limited to 1835 MiB
(`per_process_memory_fraction:0.92` in `PYTORCH_CUDA_ALLOC_CONF`, 74 MiB free on the GPU), the same prompt ran out of
memory at the 40 MiB copy of the KV pages, and the copy grows to 64 MiB. So the margin was ~10 MiB, and running out stops the
server. With copies of up to 32 MiB (~32k tokens, the older pages read from RAM), the peak is 1967-1969 MiB for
any context, for 7-8 % slower prompts at 100k-129.5k tokens.

### VRAM for larger copies of the KV pages (2026-12-11)

To find 32 MiB for `VLLM_QSA_STAGE_MAX_MB=64`, PyTorch's allocations were recorded with their code
([`../agx_ai/benchmark/vllm/memprobe.py`](../agx_ai/benchmark/vllm/memprobe.py)), with PyTorch capped at 1835 MiB, so that
the snapshot came from the out-of-memory error at ~40k tokens of a 50k-token prompt. Of the 1994 MiB that CUDA has:

| | MiB |
|---|---|
| Outside vLLM (the driver) | 36-41 |
| vLLM outside PyTorch (CUDA context, kernels, cuBLAS) | ~83 |
| Weights | 1393, of which 113 in FP16: the PLE layer's key and value projections 40, the routers 40, the indexer's projections 25, the Gated DeltaNet's `in_proj_a/b` 7.5 |
| Buffers sized for a chunk of 2176 tokens: the QSA top-k indices 17, the PLE rows 8.5, the RoPE table for 131072 positions 16 | 42 |
| The GPU copy of the Gated DeltaNet states | 30 |
| Working memory of the chunk: MoE workspace 51, the hyper-connection streams 2 x 34, the outputs of the projections, the copy of the KV pages | ~220 |
| Reserved by PyTorch but not usable | 105 |

The 105 MiB that PyTorch held but could not use: 36 MiB between the chunk's activations, ~38 MiB in the segments of the
weights, and ~32 MiB in two segments of 20 MiB (and four of 2 MiB) that side streams keep for one 8 MiB output each (the
shared experts and the Gated DeltaNet's `in_proj_ba`, overlapped with the main stream).

**The PLE and indexer projections in int4** (group 32, as the hyper-connections; [checkpoint](README.md#qwen4-35b-a3b)): the weights 1.31
instead of 1.36 GiB, and vLLM now fuses each indexer projection with its layer's q/k/v projection, as both have the same
quantization. With `VLLM_QSA_STAGE_MAX_MB=64`, the GPU peaks at 1969 MiB again, as with 32 before. Short tests (one
server, after the quality test; the column before from the section above):

| | Before (`VLLM_QSA_STAGE_MAX_MB=32`) | int4 projections, 64 |
|---|---|---|
| Chat | 13.0-13.1 t/s | 13.5 t/s |
| Prompt, 32k tokens | 105.5-110.0 t/s | 113.2 t/s |
| After 32k tokens | 11.2-11.5 t/s | 11.6 t/s |
| 129.5k-token prompt | 93.6 t/s | 103.2 t/s |
| Peak VRAM (the GPU) | 1967-1969 MiB | 1969 MiB |

The full benchmark (`--tests generation chat depth edit --depth 6400 32000 100000`, the production server), against the same
with the BF16 projections and 64 MiB in the section above, whose peak left only ~10 MiB:

| | BF16 projections | int4 projections |
|---|---|---|
| Generation (256 tokens) | 13.3 t/s | 13.5 t/s |
| Chat | 12.9 t/s | 13.0 t/s |
| After 6.4k / 32k / 100k tokens | 11.9 / 11.8 / 11.3 t/s | 12.4 / 12.1 / 11.5 t/s |
| Edits | 12.1 t/s | 12.0 t/s |
| Prompts at 6.4k / 32k / 100k tokens | 103.1 / 106.0 / 103.3 t/s | 104.4 / 108.1 / 103.7 t/s |
| Peak VRAM (the GPU) | 1991 MiB | **1969 MiB** |

**Quality** (`--depth 8000 --logprobs 20` against the configuration with the BF16 projections): 42/44 instead of 40/44,
42 of 44 answers the same, mean KLD 0.021 (noise floor 0.017-0.018, 1.2 times), 99 % KLD 0.61 (noise floor 1.21), 2 of
283 top tokens changed: a small loss, like that of the int4 hyper-connections.

Not done: the routers in int4 (40 -> 11 MiB, but a rounding error changes which experts are chosen), the side streams
off (`VLLM_DISABLE_SHARED_EXPERTS_STREAM=1` for one of them), and the QSA top-k buffer and the RoPE table (33 MiB).

### 3264-token prefill chunks (2026-12-12)

Every prefill chunk copies all experts (17 GiB) over PCIe, so the 2176-token chunks of 2026-12-11 were faster than 1088
(+18 %). The next size is 3264 tokens (three KV blocks), which ran out of memory in the warm-up: a 51 MiB output of a
dp4a projection with 54 MiB free. The allocations at that error ([`memprobe.py`](../agx_ai/benchmark/vllm/memprobe.py),
3264-token chunk) besides the weights:

| | MiB |
|---|---|
| MoE workspace (the gate/up output and the activation) | 76.5 |
| The hyper-connection streams: the residual, the combined streams and their norm, [tokens, 4 x 2048] each | 3 x 51 |
| The QSA top-k indices, the PLE rows, the RoPE table | 25.5, 12.8, 16 |
| Two segments of 20 MiB on the side streams (shared experts, the Gated DeltaNet's `in_proj_ba`), each holding an 8.1 MiB cuBLAS workspace | 40 |
| Reserved by PyTorch but not usable | 135 |

Four changes, each in [`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch) or the dp4a kernels
([`../vllm/README.md`](../vllm/README.md)):

- **The hyper-connection combine in place** (`hc_combine_norm`, `VLLM_HC_COMBINE_INPLACE`, default 1): the combined
  streams overwrite the residual, which the callers replace with them anyway (-51 MiB at 3264 tokens).
- **SiLU in the MoE GEMM** (`VLLM_DP4A_MOE_SILU_MUL`, default 1): the first GEMM of a prefill chunk writes
  `silu(gate) * up` instead of the [tokens x 8, 1024] gate and up outputs (-25.5 MiB of workspace at 3264 tokens; the
  GEMM and activation 2-3 % faster, 75.5 -> 73.4 ms for 3264 tokens with the experts on the GPU; 1 in ~400000 values
  one FP16 ulp from vLLM's `silu_and_mul`).
- **The RoPE table in pinned RAM** (`VLLM_ROPE_CACHE_IN_RAM=1`, -16 MiB): each token reads its row over PCIe.
- **A cuBLAS workspace of 128 KiB** (`CUBLAS_WORKSPACE_CONFIG=:16:8`): below Ampere, PyTorch gives every stream that
  calls cuBLAS an 8 MiB workspace, each in its own memory segment: the main stream and the side streams of the shared
  experts and the Gated DeltaNet's `in_proj_ba` (both only for decode-sized batches). The FP16 GEMMs left (the routers,
  `in_proj_ba`, the shared experts' gate) are small. First measured with the side streams off instead
  (`VLLM_DISABLE_SHARED_EXPERTS_STREAM=1`, and the same for `in_proj_ba`: -40 MiB), which the small workspace
  replaced, as it frees the main stream's workspace too.

The idle GPU then holds 1615 instead of 1741 MiB with 3264-token chunks (production with 2176: 1699 MiB), and the
prompts fit. (The RoPE table is on the GPU again since the [next section](#decode-kernels-2026-12-12), as reading it
over PCIe slowed decode.)

| One prompt (a new test server each, with the memory probe) | Chunks of 2176 (2026-12-11) | 3264, side streams off, without the fused SiLU | 3264, side streams off, all others |
|---|---|---|---|
| 70k tokens | | 124.4 t/s | |
| 129.5k tokens | 103.2 t/s (21 min) | | **109.8 t/s** (19.7 min) |
| Peak VRAM (the GPU) | 1969 MiB | 1981 MiB | **1961 MiB** |

At 129.5k tokens the gain is smaller (+7 %): the QSA attention and its indexer, whose work per token grows with the
context, take a larger share of each chunk there, and the larger chunks do not reduce it.

The full benchmark (`--tests generation chat depth edit --depth 6400 32000 100000`, one server, 1.5 h, with the side
streams off), against the production configuration of 2026-12-11:

| | Chunks of 2176 (2026-12-11) | Chunks of 3264 (2026-12-12) |
|---|---|---|
| Generation (256 tokens) | 13.5 t/s | 12.9 t/s |
| Chat | 13.0 t/s | 12.4 t/s |
| After 6.4k / 32k / 100k tokens | 12.4 / 12.1 / 11.5 t/s | 11.6 / 11.5 / 11.1 t/s |
| Edits | 12.0 t/s | 11.5 t/s |
| Prompts at 6.4k / 32k / 100k tokens | 104.4 / 108.1 / 103.7 t/s | 103.1 / 108.4 / 105.6 t/s |
| Peak VRAM (the GPU) | 1969 MiB | 1963 MiB |

In this long run, prompts were no faster than with 2176-token chunks of the day before, and generation 4-6 % slower,
unlike the single prompts above, which were measured first on a new server. The same short tests on the same day, one
server after the other, show no loss in decode and +10 % for prompts (`--tests generation chat`):

| `--tests generation chat`, 2026-12-12 | Generation | Chat | The idle GPU |
|---|---|---|---|
| A: 3264, side streams off | 13.7 t/s | 12.2 t/s (11.5-12.4) | 1657 MiB |
| B: 3264, side streams on, cuBLAS workspace 128 KiB (the configuration) | 13.3 t/s | 12.7 t/s (12.0-13.0) | 1615 MiB |
| C: the production configuration of 2026-12-11 (2176) | 14.1 t/s | 12.7 t/s (11.6-13.1) | 1699 MiB |

And a 32k-token prompt (`--tests prompt --prompt-tokens 32000`, three times) right after, on new servers:

| 32k-token prompt, 2026-12-12 | Prompt processing | Peak VRAM (the GPU) |
|---|---|---|
| C: the production configuration of 2026-12-11 (2176) | 106.0 t/s | 1989 MiB |
| B: 3264, cuBLAS workspace 128 KiB (the configuration) | **117.0 t/s (+10 %)** | **1939 MiB** |

The production configuration came within 5 MiB of the 1994 MiB that CUDA has here; the new one leaves 55 MiB.

**Quality** (`quality_http.py --tests retrieval --depth 8000 --logprobs 20` against the configuration of 2026-12-11):
41/44 instead of 42/44, mean KLD 0.017 (noise floor 0.017-0.018), 99 % KLD 0.25 (noise floor 1.21), 2 of 281 top
tokens changed: within the noise floor.

Not done: the QSA top-k buffer (25.5 MiB at 3264 tokens: the QSA layers' queries in sub-chunks), chunks of 4352 tokens
(four blocks; another ~85 MiB), and the routers in int4 or int8 (40 MiB). (The first two since 2026-12-22,
[above](#vram-for-4352-token-prefill-chunks-2026-12-22).)

### Decode kernels (2026-12-12)

The torch profiler over 149 decode steps of a 150-token answer (`profiler-config: {"profiler": "torch", ...}` in a copy
of the YAML, `/start_profile` and `/stop_profile` around one request), summed per kernel with
[`../agx_ai/benchmark/vllm/profile_kernels.py`](../agx_ai/benchmark/vllm/profile_kernels.py) (the steps counted by the
Gated DeltaNet's decode kernel, 30 per step). Per step, with the configuration of the section above:

| | µs per step | Launches |
|---|---|---|
| dp4a int4 GEMVs (the 1.31 GiB on the GPU, 39-42 GB/s for most shapes) | 34054 | 324 |
| Waiting for the CPU (the experts and the QSA attention) | 27694 | 50 |
| cuBLAS FP16 GEMVs (the routers, 45 µs each at 23 GB/s; `in_proj_ba` on a side stream) | 2660 | 70 |
| Gated DeltaNet: the recurrence 1958, the convolution 1116 (36 µs per layer) | 3074 | 60 |
| `_fused_qk_rmsnorm_rope_gate` (the QSA layers' norm and RoPE) | 897 | 10 |
| The rest (~1400 small kernels: activation quantization 676, hyper-connection 1059, routing 560, ...) | ~8800 | ~1400 |
| **All** | **77181** | **1918** |

**Launches are not the problem**: in the CUDA graph, one kernel follows another after ~0.6 µs, so the ~1400 small
kernels cost about their own run time (2-6 µs each, ~6 ms per step), not ~14 ms as estimated on 2026-12-07. A layer
is a chain of ~1.1 ms on the GPU (mostly GEMVs near the memory bandwidth) and ~0.7 ms on the CPU (its 8 experts), which
cannot overlap within one token. What was slower than it needed to be:

- **The hyper-connections' up projection** (K = 256 -> N = 8192, 81 per step: 52 µs each, 23 GB/s): `gemv_kernel` splits
  the 32 lanes of a warp over the blocks of 32 values of a row, and a row of K = 256 has 8, so 24 lanes were idle. A
  GEMV for rows of 2-16 blocks (`gemv_smallk_kernel` in [`../vllm/patches/dp4a_w4a8.cu`](../vllm/patches/dp4a_w4a8.cu),
  `AGX_GEMV_SMALLK_P` rows per lane, default 2) gives each lane one (row, block) pair: 52.9 -> 31.7 µs (in a CUDA
  graph of 40 weight sets, with the quantization of the activations), the shared experts' down projection (K = 512)
  21.0 -> 17.4 µs, bit-identical outputs (each lane's block is its only term, and the sum over the row's lanes is the
  end of the old butterfly, whose other rounds added zeros).
- **The convolution state of the Gated DeltaNet layers** was read and written in pinned RAM over PCIe (36 µs per layer
  for 48 KB): `gdn_state_cache.py` keeps a GPU copy of it too, like the recurrent state (1.4 MiB): 8.7 µs.
- **The routers on cuBLAS** (`gemv2T`, 45 µs for 256 x 2048 in FP16, on the critical path before the CPU's experts):
  `VLLM_CUDA_CORE_LINEAR=qwen4_exp_text` (the T550's setting, [`../vllm/README.md`](../vllm/README.md)) puts them and the
  other FP16 projections on the CUDA-core GEMV and GEMM of `cc_tower.py` (FP32 on Pascal). Measured below, but not
  used: its sums in another order change some expert choices (mean KLD 0.0186 instead of 0.0126), for ~1 % of decode.
- **The RoPE table in RAM** (`VLLM_ROPE_CACHE_IN_RAM=1` of the section above): the QSA layers' fused norm and RoPE kernel
  took 89 instead of 4 µs per call reading it over PCIe, 0.85 ms per step, more than its 16 MiB were worth; it is on
  the GPU again.

Profiled again with all four (one 150-token answer): 72.1 instead of 77.2 ms of GPU time per step (-6.6 %). In the
server (`--tests chat edit`, a new server each, one after the other on the same day; D still with the routers on the
CUDA cores):

| | Chat | Edits |
|---|---|---|
| D: the four changes, run 1 | 13.7 t/s (12.6-14.1) | 12.2 t/s (12.0-12.4) |
| B: the configuration of the section above (commit 2adb5a1) | 13.0 t/s (12.4-13.9) | 12.1 t/s (12.1-12.2) |
| D: the four changes, run 2 | 13.2 t/s (11.7-13.8) | 12.4 t/s (11.9-12.8) |

Chat +3.5 %, edits +1.7 %: about half of what the GPU time promised (+7 %), as the CPU's part of each step (its experts
and the QSA attention, ~27 ms) did not shrink.

**The hyper-connection mix of a decode step in one kernel** (`dp4a_hc_up_mix`, `VLLM_HC_UP_MIX`, default 1): `hc_silu`,
the quantization of its output, the up projection and `hc_gate_mix` were four launches per module (81 per step). One
kernel with the same roundings (the FP16 outputs, Triton's sigmoid as `ex2.approx` and `div.full`, the mix's FMAs) is
bit-identical (102400 of 102400 values over 50 inputs). Its first version quantized the activation in every lane, ~1M
sigmoids per call: 54.7 instead of 35.6 µs; once per block of 8 warps into shared memory: 32.0 µs with 4 columns per warp
(2: 38.2, 8: 32.8, 16: 33.3), ~0.3 ms per step. The checks of the new kernels:
[`../agx_ai/vllm/check_dp4a_kernels.py`](../agx_ai/vllm/check_dp4a_kernels.py).

**The final configuration** (the image with these changes, the production YAML and environment, a new test server
for each column):

| | With the routers on the CUDA cores (full run) | Without (64 MiB of KV page copies) | **Without, 48 MiB of copies (the configuration)** |
|---|---|---|---|
| Generation (256 tokens) | 14.0 t/s | | **14.6 t/s** |
| Chat | 13.6 t/s (12.5-13.8) | | **13.4 t/s** (12.4-13.8) |
| After 6.4k / 32k tokens | 12.2 / 12.5 t/s | | |
| Edits | 12.3 t/s | | **12.3 t/s** (11.9-12.6) |
| Prompts at 6.4k / 32k tokens | 106.3 / 110.6 t/s | | |
| 129.5k-token prompt | out of memory at ~60k tokens | out of memory | **104.3 t/s** (20.7 min) |
| Peak VRAM (the GPU) | 1979 MiB | 1979 MiB | **1977-1979 MiB** |
| Retrieval (`--depth 8000 --logprobs 20`, against 2026-12-11) | 38/44, mean KLD 0.0186, 99 % 0.47, 5 of 270 top tokens changed | 39/44, mean KLD 0.0126, 99 % 0.48, 4 of 273 | (the same kernels) |

The RoPE table and the convolution states on the GPU took the idle GPU from 1615 to 1653 MiB (16 + 1.4 MiB, each in a
memory segment of its own), so the 64 MiB copies of the KV pages no longer fit at the end of a long prompt; with 48 MiB
(~49k tokens on the GPU, the older pages read from RAM) it peaks at 1977 MiB, 17 MiB below what CUDA has (the
configuration of 2026-12-11: 1989 MiB with a 32k-token prompt on the same day). The routers stay on cuBLAS: their
CUDA-core GEMV saved ~1 % of decode at a KLD at the noise floor's edge (0.017-0.018), and the 99th percentile and the
accuracy were the same in both. The two-step lookups (6-7 of 12 instead of 9-10) varied with the decoding of the CPU
threads: all the kernels of the last column are bit-identical to those of the configuration before.

Not done (each ~0.5-1 % of a step): a faster `topkGating` (11 µs per layer) or one with the router GEMV, and the
hyper-connection combine with the quantization of its output. The QSA indexer's small ops:
[below](#the-qsa-prepare-in-one-kernel-2026-12-12).

### The full benchmark of 2026-12-12

The published image with the changes of the two sections above, the production container (`--tests generation prompt
chat depth edit --depth 6400 32000 100000 --prompt-tokens 129572 --repeat 2`, ~3 h on a laptop warm from the tests
before):

| | 2026-12-11 (chunks of 2176) | **2026-12-12** |
|---|---|---|
| Generation (256 tokens) | | **15.0 t/s** |
| Chat | 12.7 t/s | **13.8 t/s** (13.2-14.0) |
| Prompt / generation after 6.4k tokens | 104.4 / 12.4 t/s | **116.0 / 12.9 t/s** |
| After 32k tokens | 108.1 / 12.1 t/s | **117.7 / 12.9 t/s** |
| After 100k tokens | 103.7 / 11.5 t/s | **108.5 / 12.1 t/s** |
| 129.5k-token prompt | 103 t/s | **114.5 t/s** |
| Edits | | 12.6 t/s (prompt 106.7 t/s) |
| Peak VRAM (the GPU) | | 1979 MiB |

### The QSA prepare in one kernel (2026-12-12)

In decode, a QSA layer prepared its query and keys with ~30 launches, 136 µs per layer in the profile above (1.4 ms per
step): the main attention's norm and RoPE (`_fused_qk_rmsnorm_rope_gate`), the indexer's query and compressed key
through ~25 small PyTorch ops (Gemma RMSNorm, MRoPE, the pooling of the compressed group), three row stores and the
FP8 K/V write (`reshape_and_cache_flash`, 17 µs into the pinned RAM). vLLM has all of it in one Triton kernel
(`qsa_prepare`), but takes it only from sm_89 on, as its K/V writer converts to `tl.float8e4nv`, which Triton lowers
only there, and it rounds to BF16 where the unfused path rounds to the activation dtype.

[`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch) makes it work for FP16 models below sm_89
(`VLLM_QSA_FUSED_PREPARE=1`, **default 0**): the roundings in the activation dtype (FP16 here), the main Q kept in FP16
(the CPU's decode and the CUDA-core kernels take it), and the FP8 cache's uint8 storage written by `_agx_e4m3_bits`, the
conversion with bit operations (rounded to nearest even, saturated to ±448, NaN as 0x7f). Against
`reshape_and_cache_flash` (`__nv_cvt_float_to_fp8` with `__NV_SATFINITE`), all 63490 finite FP16 values give the same
byte at 5 scales.

In the server (a debug copy of the indexer that ran both paths on the same step and compared what they wrote, 69 calls
of decode, short prompts and prefill rows with compressed groups): the indexer's query, the compressed keys, the raw key
ring and the K/V cache bytes bit-identical, the main Q 1-3 of 4096-45056 values one FP16 step apart (its RMSNorm sums in
another order). The profile: **12.8 µs per layer instead of ~136**, 1408 instead of 1980 launches per step. But in the
server (a new test server each, one after the other):

| | Chat | Edits | 32k-token prompt / generation |
|---|---|---|---|
| Fused, run 1 | 13.6 t/s (12.0-14.2) | 12.3 t/s | 112.7 / 13.0 t/s |
| Unfused (the configuration) | 13.4 t/s (12.4-14.1) | 12.3 t/s | 112.2 / 12.6 t/s |
| Fused, run 2 | 13.4 t/s (12.2-14.2) | 12.1 t/s | |

The fused kernel also ran a 129.5k-token prompt (104 t/s, 1977 MiB peak). Retrieval (`--depth 8000 --logprobs 20`,
against the configuration's run of the morning): 41/44, mean KLD 0.047 (median 1.5e-5, 8 of 249 top tokens changed),
above the noise floor (0.017-0.018). So it stays off: the ~1.2 ms per step it saves on the GPU are not measurable in
tokens/s, as the CPU's experts and QSA attention set the pace of a step, and its few changed roundings cost more KLD
than a lossless change should. With the experts on the GPU (on sm_75-sm_86 with an FP8 cache and FP16), it would be
worth measuring again.

### The CPU experts' kernel (2026-12-13)

Profiled with the tools of 2026-12-13 (`perf` with `kernel.perf_event_paranoid=0` for the memory controller's counters,
the torch profiler), in a standalone harness of the decode kernel (the real shapes: 8 of 600 experts per layer on huge
pages, so that they come from the RAM, 4 threads) and in the server.

**The CPU's experts.** A MoE layer took 0.63 ms (gate/up 0.46, down 0.17), reading the weights at 22-23 GB/s; `perf`
gave 0.88 instructions per cycle, half of the cycles stalled, and ~41 % of the gate/up loop's samples on the first load
of each weight cache line. The memory controller read just the weights' bytes, so nothing was read twice, but the
streams stalled: the L2 prefetcher stops at every 4 KiB boundary (also on huge pages), and gate/up read two rows 512 KiB
apart one after the other. The new kernel (`multi_row_dot` in
[`../vllm/patches/dp4a_w4a8_cpu.cpp`](../vllm/patches/dp4a_w4a8_cpu.cpp)) computes an expert's gate and up row in one
loop and the down rows in pairs, sharing the activation's loads, and with `VLLM_DP4A_CPU_MOE_PREFETCH=1024` (set in
[docker-compose.yml](docker-compose.yml); off by default, as the T550 has not been measured) prefetches each row 1 KiB
ahead. Its outputs are bit-identical (16000 of 16000 against the old `row_dot`, and the same checksum in the harness).
In the harness (warm, the CPU at its 72 °C limit):

| | ms per MoE layer | Read speed |
|---|---|---|
| The old kernel | 0.634 (gate/up 0.463, down 0.171) | 22.3 GB/s |
| Row pairs | 0.585 (0.403, 0.182) | 24.2 GB/s |
| **Row pairs, prefetches 1 KiB ahead** | **0.499** (0.340, 0.160) | **28.4 GB/s** |
| A plain streaming read of the RAM (1 / 2 / 4 / 8 threads) | | 21.0 / 26.8 / 24.4 / 31.1 GB/s |

So the kernel now reads at the RAM's speed; more would need fewer bytes (e.g. the FP16 scales, 11 % of the weights).
Other prefetch distances and the non-temporal hint were not faster, and 5-8 threads about the same (0.50 ms). In the server (a new test
server for each column, alternating; an earlier A/B was discarded, as thinkfan had failed after a reboot and the
fan ran on the firmware's level):

| | New kernel, run 1 | Old kernel, run 1 | New kernel, run 2 | Old kernel, run 2 |
|---|---|---|---|---|
| Generation (256 tokens) | **15.4 t/s** | 13.9 t/s | **15.3 t/s** | 14.4 t/s |
| Chat | **14.6 t/s** (14.2-14.9) | 13.7 t/s (12.6-14.0) | **14.1 t/s** (13.2-14.4) | 13.5 t/s (12.7-13.8) |
| After 32k tokens (prompt / generation) | 121.6 / **13.2 t/s** | 114.8 / 12.8 t/s | 113.4 / **13.1 t/s** | 112.4 / 12.2 t/s |
| Edits (prompt / generation) | 112.9 / **13.5 t/s** | 107.9 / 12.8 t/s | 104.1 / **13.0 t/s** | 100.8 / 12.5 t/s |

Generation +8 %, chat +5 %, at 32k tokens +5 %, edits +4 % (the prompts, which the kernel does not change, drifted down
over the 2.8 h by the laptop's warmth). In the server, the kernel's phases (`VLLM_DP4A_CPU_MOE_PROFILE`) take 0.60 ms per
layer instead of the harness's 0.50: the CPU runs at ~2.2 GHz there, held at 72 °C next to the GPU
([below](#the-cpus-temperature-limit-and-undervolt-2026-12-10)). The hand-off through the mailbox adds only ~20 µs (the
GPU waits ~620 µs per layer). Not faster: letting the pool's threads sleep between layers instead of spinning
(`VLLM_DP4A_CPU_MOE_SPIN_US=200`: 0.62-0.67 ms per layer, the package at the same 11.4 W, as Kaby Lake has no `umwait`
and a sleeping thread wakes late).

**The GPU's kernels** (the torch profiler over a 150-token answer with the new CPU kernel, per step, with
[`../agx_ai/benchmark/vllm/profile_kernels.py`](../agx_ai/benchmark/vllm/profile_kernels.py)): 74.8 ms of GPU time,
of which 25.9 ms waiting for the CPU (the experts and the QSA attention); the dp4a GEMVs at 36-42 GB/s (the 12288 x 2048
projection of the Gated DeltaNet 351 µs, 40 GB/s; the lm_head 6.6-6.8 ms, 42 GB/s) of the MX150's ~43 GB/s in practice;
the cuBLAS routers 44 µs each, `topkGating` 13 µs and the post to the CPU 13 µs per layer on the path to the CPU's
experts. Nsight Compute does not support Pascal (Turing and newer only), so the profiler's times were the tool. What
stood out was the sampler: `_gumbel_sample_kernel` took **0.83 ms per token** for a greedy request, against 28 µs alone.
Its 243 blocks each read the request's temperature and seed, which vLLM keeps in pinned host memory
(`UvaBackedTensor`), over the PCIe 3.0 x4 link. `v0.35-offload.patch` keeps a GPU copy of the sampling parameters
(`UvaBackedTensor(..., on_gpu=True)` for the temperature, top-k, top-p, min-p, seeds and the three penalties; one small
copy when the requests change; the same values, so the same samples):

| Per token | Before | After |
|---|---|---|
| Greedy: `_gumbel_sample_kernel` | 826 µs | **21 µs** |
| Temperature 0.7, top-p 0.95, top-k 20, presence penalty 1.5: penalties / temperature / top-k and top-p / Gumbel | 171 / 146 / 304-363 / 60 µs | **86 / 49** / 354 / 72 µs |

That is ~1.1 % of a greedy step and ~0.2 % of a sampled one (GPU time 74.8 -> 70.8 ms per step in the greedy
profiles, part of it the variation between runs), too little to see in tokens/s; the benchmarks are greedy, real
clients usually sample. The top-k and top-p kernel (one block over the 248320 tokens, 0.35 ms) is next for sampled
requests.

Not kept:

- **The shared experts after the router** (`VLLM_SHARED_EXPERTS_AFTER_GATE=1` in a copy of vLLM's `moe_runner.py`): vLLM
  starts the shared expert on its auxiliary stream before the router, and the two GEMVs share the memory. After the
  router, it took 36 instead of 44 µs, but `topkGating` then overlapped the shared expert and took 24 instead of 13
  µs: -4 µs per layer (-0.16 ms per step), within the variation. Stream priorities, which would let the routing kernels
  go first, are not used inside CUDA graphs (PyTorch does not instantiate them with node priorities).
- A bit-identical router GEMV (cuBLAS's `gemv2T_kernel_val<..., 128, 16, 2, 4>` sums each row of 2048 over 16 threads
  in an order a replacement would have to reproduce: ~0.8 ms per step) and `topkGating` fused with the post to the CPU
  (~0.4 ms): not done, each ~1 % of a step. (Both in one kernel since 2026-12-22, without the exact order of the sums,
  [above](#the-decode-routing-in-one-kernel-2026-12-22).)

### The full benchmark of 2026-12-13

The published image with the changes of the section above (built after 2026-12-13), the production container, with
the fan at `full-speed` instead of level 7 since the same day ([below](#the-fan-2026-12-10); `--tests generation
prompt chat depth edit --depth 6400 32000 100000 --prompt-tokens 129572 --repeat 2`, ~2 h). Both changed, so the
gains are of the two together; the fan alone gave +4-12 % over level 7 on 2026-12-10:

| | 2026-12-12 (fan level 7) | **2026-12-13 (`full-speed`)** |
|---|---|---|
| Generation (256 tokens) | 15.0 t/s | **15.9 t/s** |
| Chat | 13.8 t/s (13.2-14.0) | **14.8 t/s** (14.5-15.0) |
| Prompt / generation after 6.4k tokens | 116.0 / 12.9 t/s | **128.6 / 13.4 t/s** |
| After 32k tokens | 117.7 / 12.9 t/s | **129.4 / 13.7 t/s** |
| After 100k tokens | 108.5 / 12.1 t/s | **118.7 / 12.8 t/s** |
| 129.5k-token prompt | 114.5 t/s | **117.6 t/s** |
| Edits | 12.6 t/s (prompt 106.7 t/s) | **13.8 t/s** (prompt 124.2 t/s) |
| Peak VRAM (the GPU) | 1979 MiB | 1979 MiB |
| Mean temperatures | GPU 69 °C, CPU package 72 °C | GPU 69 °C, CPU package 72 °C |

The chips stay at their limits (GPU 69-71 °C, the CPU package at throttled's 72 °C), so the faster fan buys clocks
rather than temperature.

### The CPU experts' compact scales (2026-12-13)

With the CPU experts' kernel at the RAM's speed ([above](#the-cpu-experts-kernel-2026-12-13)), only fewer bytes make it
faster. The FP16 scales are 2 of every 18 bytes (11 %), and the checkpoint repeats each of them 4 times: processreap's
GPTQ has one scale per 128 values, regrouped losslessly to 32 for the dp4a kernels (`convert_qwen4_gptq_dp4a.py`). On
its first call, [`dp4a_w4a8_cpu.cpp`](../vllm/patches/dp4a_w4a8_cpu.cpp) checks every expert tensor's scales and keeps
a copy with one per 128 values (`compact_scales`; 0.47 GiB of RAM, as the GPU's prefill still reads the full ones), and
decode reads that copy (`multi_row_dot<R, 4>`): 8 % fewer bytes, the same products in the same order, so bit-identical
(0 of 32000 outputs differ offline; the greedy answers of the servers are identical). Offline 0.506 -> 0.479 and 0.552
-> 0.490 ms per MoE layer. In test servers with the working tree's file mounted on the image of 2026-12-13, alternating
(compact, full, compact, full; `--tests generation chat edit`, fan at `full-speed`):

| | Compact scales | Full scales (`VLLM_DP4A_CPU_MOE_COMPACT_SCALES=0`) |
|---|---|---|
| MoE layer on the CPU (server timers) | **0.56-0.59 ms** | 0.61-0.63 ms |
| Generation (256 tokens) | **16.0 / 16.1 t/s** | 15.2 / 15.7 t/s |
| Chat | **15.2 / 15.2 t/s** | 14.8 / 14.8 t/s |
| Edits | **14.3 / 14.2 t/s** | 13.8 / 13.7 t/s |

Chat +3 %, edits +4 %. On by default where the scales repeat; needs the image built after this commit.

### The full benchmark of 2026-12-14

The image built from the commit of the compact scales (f748331), the production container, fan at `full-speed`, the
same tests as on 2026-12-13 (~2 h):

| | 2026-12-13 | **2026-12-14 (compact scales)** |
|---|---|---|
| Generation (256 tokens) | 15.9 t/s | **16.4 t/s** |
| Chat | 14.8 t/s (14.5-15.0) | **15.3 t/s** (14.9-15.5) |
| Prompt / generation after 6.4k tokens | 128.6 / 13.4 t/s | 128.2 / **14.2 t/s** |
| After 32k tokens | 129.4 / 13.7 t/s | 128.8 / **14.0 t/s** |
| After 100k tokens | 118.7 / 12.8 t/s | 118.2 / **13.2 t/s** |
| 129.5k-token prompt | 117.6 t/s | 118.7 t/s |
| Edits | 13.8 t/s (prompt 124.2 t/s) | **14.2 t/s** (prompt 122.8 t/s) |
| Peak VRAM (the GPU) | 1979 MiB | 1979 MiB |
| Mean temperatures | GPU 69 °C, CPU package 72 °C | GPU 69 °C, CPU package 71.9 °C |

Generation +3-6 %, as in the test servers; prompts unchanged (the prefill reads the full scales on the GPU).

### The CPU's QSA decode attention at depth (2026-12-14)

The phases of `qsa_decode_cpu` ([below](#qsa-decode-attention-on-the-cpu-2026-12-07)) in a test server
(`VLLM_QSA_CPU_PROFILE=100`, `bench_http.py --tests depth`), per layer and token (10 layers):

| Context | Scores | Top-k | Attention | Merge | Generation |
|---|---|---|---|---|---|
| 6.4k, image of 2026-12-13 | 0.039 ms | 0.045 ms | 0.371 ms | 0.024 ms | 14.4 t/s |
| 6.4k, new | 0.038 ms | **0.026 ms** | **0.350 ms** | 0.023 ms | 14.2 t/s |
| 32k, image | 0.154 ms | 0.081 ms | 0.375 ms | 0.024 ms | 13.9 t/s |
| 32k, new | 0.154 ms | **0.036 ms** | **0.360 ms** | 0.024 ms | 14.2 t/s |
| 100k, image | 0.452 ms | 0.148 ms | 0.374 ms | 0.024 ms | (13.2 t/s, full benchmark) |
| 100k, new | 0.455 ms | **0.047 ms** | **0.368 ms** | 0.024 ms | 13.5 t/s (one request) |

- **The scores** read the indexer's compressed keys at ~14 GB/s, near the RAM's speed: nothing to gain there.
- **The top-k** was single-threaded: its scan of the histograms walked ~1000 empty bins (above the highest score) of 16
  per-thread histograms, 8 KiB apart, and two scalar passes went over all scores. Now the scan starts at the highest
  score's bin, and one vectorized pass collects the blocks above the threshold's bin and the candidates in it: 3 times
  as fast at 100k tokens.
- **The attention** over the 2048 selected tokens is bound by the core's execution ports (`perf stat`: ports 0, 1 and 5
  busy, few memory stalls; the same time with the data in the cache): the FP32 FMAs are under half of its vector uops,
  the FP8 decode most of the rest. The decode now takes 3 integer operations instead of 5 (an arithmetic shift puts the
  sign at bits 15 and 14, one mask clears bit 14): -2-6 %. Hyperthreads (8 threads) are not faster. The rest would need
  a new micro-kernel for P V (now ~2.7 times its FMA bound in a standalone test) for ~1 % of a token.
- Both changes are bit-identical (the same outputs in a standalone test with random, all-zero and coarse indexer
  queries, the latter two with many equal scores; the decode for all 256 bytes). They save ~1.2 ms per token at 100k
  tokens and ~0.4 ms at 6.4k, within the noise of the generation speed of single runs. In the image since then.

## Qwen4-35B-A3B (2026-12-05 to 2026-12-14)

[`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml), added on 2026-12-05: vLLM v0.34.0 runs Qwen4-35B-A3B as
Qwen4Exp (`models/qwen4_exp`, Qwen3.8-Flash-Next, the same architecture with other sizes). 40 layers: 30 Gated
DeltaNet and 10 QSA layers (sparse attention whose indexer selects the keys of each query); 256 routed experts of
which 8 per token, plus a shared expert; 4 hyper-connection streams instead of one residual stream, mixed by a
low-rank projection before and after each layer; and a PLE n-gram embedding table of 41 GB. As for Qwen3.6, the
experts (17 GiB) and the token embedding are in pinned RAM, decode computes the selected experts on the CPU
(`VLLM_DP4A_CPU_MOE=1`) and prefill copies all experts of a layer to the GPU over PCIe.

### What vLLM v0.34.0 needed (2026-12-05)

In `v0.34.patch` ([`../vllm/README.md`](../vllm/README.md)) and [`triton-pascal.patch`](triton-pascal.patch):

- **FP16 in the QSA attention and its indexer**, which accepted only BF16: Pascal has no BF16, and the dp4a and Gated
  DeltaNet kernels take FP16. The indexer's RMSNorm in PyTorch (FP32) below sm_75, as FlashInfer needs sm_75.
- **Smaller Triton tiles below sm_70**: the QSA kernel asked for 160 KiB and the indexer's 64-72 KiB of shared memory
  per block; Pascal has 48 KiB.
- **Triton's cache eviction hints removed from the PTX** (`.L1::evict_first`, `.L2::evict_last`, `.L1::no_allocate`
  etc. in `triton-pascal.patch`): ptxas accepts them only from sm_70, and the QSA kernels use them.
- **The quantization config for the hyper-connection projections and the token embedding**, which Qwen4Exp created
  in BF16 regardless of the checkpoint; the low-rank projection (256 + 4 outputs) padded to 320 instead of 272
  columns for the dp4a kernel (at 272, it fell back to the exllama kernel, which computes in half2: a third of a
  prefill).
- `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=16`: the workspace of the indexer's logits (512 MiB by default; 64 MiB ran out
  of memory).

### Context and memory (2026-12-05)

On the GPU: 1.32 GiB of weights (the attention, Gated DeltaNet and hyper-connection projections, the shared experts,
the routers, the indexer and the int4 lm_head), 0.25 GiB more than Qwen3.6, so the KV cache gets less. A token takes
~12.6 KB (the FP8 cache of the 10 QSA layers and the indexer's FP16 keys), plus ~100 MB for the Gated DeltaNet states
of the blocks (1088 tokens each, as for Qwen3.6):

| `kv-cache-memory-bytes`, `max-num-batched-tokens` | KV tokens | Longest prompt | Peak VRAM | Prompt processing |
|---|---|---|---|---|
| 200 MB, 1024 | | out of memory in the MoE of the first chunk | | |
| 200 MB, 512 (`max-model-len: 6144`) | 6553 | 4000 tokens | 1902 MiB | 53 t/s |
| **215 MB, 512 (the configuration)** | **8673** | 6700 tokens | 1918 MiB | 50.6 t/s |
| 240 MB, 512 | | 7700 tokens: out of memory | | |

`max-model-len: 8192`. A prefill chunk's activations are large for this model (the 4 hyper-connection streams, 16 KB
per token in FP16), and each chunk copies all experts of each layer over PCIe (~6 s per chunk), so the prompts are slow
whatever the chunk: 512 tokens are the largest that fit next to a useful context.

### Speed (2026-12-05)

`bench_http.py --tests generation prompt chat depth edit --depth 6400 --prompt-tokens 6700 --repeat 2`, against
llama.cpp with the same model ([`../llama-cpp-t480`](../llama-cpp-t480/README.md#qwen4-35b-a3b-2026-12-05), UD-IQ4_XS):

| | vLLM (this configuration) | llama.cpp |
|---|---|---|
| Generation (256 tokens) | **11.6 t/s** | |
| Chat (12 requests) | **10.9 t/s** (10.5-11.3) | 5.7-5.9 t/s |
| Generation after a 6.4k-token code context | **10.7 t/s** | 5.5 t/s |
| Edit (2235 tokens copied with a change) | **10.8 t/s** | |
| Prompt processing, 6.4-6.7k tokens | 49-50 t/s | **60 t/s** |
| Context | 8192 tokens | **41984 tokens** |
| Peak VRAM | 1920 MiB (the process), 1957 MiB (the GPU) | 1868 MiB |
| RAM | 23.7 GiB for the container (~17.3 GiB pinned: the experts and the int4 embedding; the rest mostly the page cache of the PLE file) | ~6 GB + ~20 GB page cache |

vLLM generates 1.9 times as fast, as for Qwen3.6, but processes prompts ~20 % slower and holds a fifth of the
context. Startup: 4.4 min (2.7 min to load the weights).

Where the prefill time goes (torch profiler, a 4000-token prompt): the dp4a MoE GEMMs, the copies of the experts over
PCIe and the QSA attention, each a large part. Before the hyper-connection projection was padded for the dp4a kernel,
the exllama fallback took a third of it.

### Quality

`quality_http.py --tests retrieval --depth 6000 --logprobs 20` (7373 tokens of context), against the hyper-connection
projections in BF16 as in the GPTQ checkpoint (in pinned RAM, as they do not fit on the GPU; the rest the same):

| Variant | Retrieval | Answers identical | Mean KLD | 99 % KLD | Top-token flips | Time |
|---|---|---|---|---|---|---|
| BF16 hyper-connections in RAM (reference) | 43/44 (32/32 single, 11/12 two-step) | | | | | 1685 s |
| The same, chunks of 256 (noise floor) | 43/44 | 44/44 | 0.018 | 1.21 | 0 of 292 | 1890 s |
| **int4 hyper-connections on the GPU (the configuration)** | 40/44 (32/32, 8/12) | 41/44 | 0.026 | 0.46 | 3 of 279 | 893 s |

The int4 hyper-connections cost a little measurable quality: mean KLD 1.4 times the noise floor (its 99 % is lower),
3 top tokens changed, and three more two-step lookups wrong. The alternatives cost more: in BF16 they take 654 MiB,
which do not fit on the GPU, and from pinned RAM they make the model about half as fast (the same run took 1685
instead of 893 s); int8 would take 0.16 GiB more VRAM than int4, 13k tokens of KV cache, more than the whole context.
The KV cache is FP8, which was within ~1.1 times the noise floor on the RTX 3090
([`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/changelog.md#quality)).

### Context in RAM (2026-12-06)

With the KV cache on the GPU, 8192 tokens were all that fit next to the weights and a prefill chunk's activations.
`v0.34.patch` can now put the whole KV cache, with the Gated DeltaNet states, in pinned RAM (`additional-config:
{"kv_cache_host": true}`): one buffer that the GPU reads and writes over PCIe (UVA). This suits Qwen4, which reads
little of its cache per token: QSA attends only to the 2048 keys that the indexer selects, the indexer scores the
compressed keys (a quarter of the tokens), and the Gated DeltaNet states are the same size at any context. The VRAM
that the KV cache had used now goes to 1024-token prefill chunks instead of 512.

`bench_http.py --tests generation prompt chat depth`; the KV cache on the GPU as in [Speed](#speed-2026-12-05). Edits
(2235 tokens copied with a change): 9.0 instead of 10.8 t/s.

| KV cache, `max-model-len`, chunks | KV tokens | Chat | Generation after 6.4k / 32k / 100k tokens | Prompt processing | Peak VRAM (process) |
|---|---|---|---|---|---|
| GPU, 215 MB, 8192, 512 | 8673 | **10.9 t/s** | **10.7** / - / - t/s | **49-50 t/s** (6.7k) | 1920 MiB |
| RAM, 500 MB, 32768, 512 | 34406 | 9.1 t/s | 8.4 / - / - t/s | 40-42 t/s (6.4-6.7k) | 1700 MiB |
| RAM, 1 GB, 65536, 1024 | 78643 | 8.9 t/s | 8.3 / 7.7 / - t/s | 44 t/s (6.4k-64k) | 1800 MiB |
| RAM, 1.9 GB, 131072, 1024 | 161319 | 8.7 t/s | - / - / 7.2 t/s | 42 t/s (100k-129.5k) | 1800 MiB |
| **RAM, 1.7 GB, 131072, 1024 (the configuration)** | **144179** | 8.6 t/s | 8.1 / 7.8 / - t/s | 44-45 t/s (6.4-32k) | 1800 MiB (1839 MiB the GPU) |

- **Generation is 17-20 % slower** than with the KV cache on the GPU, at any context: each decode step moves the
  Gated DeltaNet states (~1.6 MB per layer in FP16) and the selected keys over PCIe 3.0 x4. It then slows only
  slightly with depth (7.2 t/s at 100k tokens): the indexer reads the compressed keys of the whole context (~2 MB per
  QSA layer at 100k).
- **The peak VRAM no longer depends on the context**: 1800 MiB both at 32k and with a 129.5k-token prompt, as the
  indexer's prefill logits are scored in passes of at most 16 MiB (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=16`). 1024-token
  chunks (1800 MiB) are 5-10 % faster than 512 (1700 MiB); 2048 were not tried here, as they would come within ~100 MiB
  of the 1.95 GiB that CUDA gives (they fit, and pay off with the QSA kernel on CUDA cores, [below](#threads-mtp-and-prefill-chunks-2026-12-06)).
- **RAM:** 1.58 GiB pinned for 144k tokens, next to the ~17.3 GiB of pinned experts and embedding; the container
  took 21.0 GiB after the benchmark, and 7-8 GB of RAM stayed available (the page cache of the 41 GB PLE file gets
  what is left).
- **Long prompts are slow**: a 129.5k-token prompt took 51 min, 64k 24 min. Prefix caching keeps a conversation's
  context between turns.

Quality (`quality_http.py --tests retrieval --logprobs 20`), against the configuration with the KV cache on the GPU
(int4 hyper-connections, 512-token chunks, [above](#quality)), whose noise floor was a mean KLD of 0.018 and a 99 %
KLD of 1.21:

| Variant | Retrieval at 7.4k tokens | At 61k tokens | Same answers | Mean KLD | 99 % KLD | Top-token flips |
|---|---|---|---|---|---|---|
| KV cache on the GPU, chunks 512 (reference) | 40/44 (32/32, 8/12) | | | | | |
| KV cache in RAM, chunks 512 (the same arithmetic) | 41/44 (32/32, 9/12) | | 41/44 | 0.017 | 0.49 | 3 of 279 |
| **KV cache in RAM, chunks 1024 (the configuration)** | 43/44 (32/32, 11/12) | 36/44 (32/32, 4/12) | 39/44 | 0.029 | 1.16 | 5 of 269 |

The KV cache in RAM is the same arithmetic as on the GPU and stays within the noise floor (vLLM's runs are not
bit-identical, e.g. because of the CPU experts' threads). The 1024-token chunks, lossless in principle, move the mean
KLD to 1.6 times the noise floor, but the 99 % KLD stays below it and the retrieval is better (43/44); kept for the
5-10 % faster prompts. The two-step lookups at 60k tokens are hard for this model also in BF16 on the RTX 3090
([`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/changelog.md#quality), and with llama.cpp,
[`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md)).

### The Gated DeltaNet states on the GPU (2026-12-06)

With the KV cache in RAM, each decode step read and wrote the 30 Gated DeltaNet states (1 MiB each in FP16) over
PCIe, ~60 MB per token: most of the 17-20 % that generation had lost. `v0.34.patch` now keeps a GPU copy of the
running request's states (`gdn_state_cache`, [`../vllm/README.md`](../vllm/README.md)), 30 MiB in all, which the
packed decode kernel reads and writes in place inside the CUDA graph. The copy is filled from RAM when the request's
state block changes and written back before a prefill, a new request, or a block boundary of prefix caching (every
1088 tokens) that copies the state to the next block. Only with one sequence and without speculative decoding;
`additional-config: {"gdn_state_cache": false}` turns it off.

`bench_http.py --tests generation prompt chat depth --depth 6400 --prompt-tokens 6700`, the 2026-12-05 image with the
patches mounted, the rest as the configuration:

| GPU copy of the states | Generation (256 tokens) | 3000 tokens | Chat | After 6.4k tokens | Prompt processing (6.7k) | Peak VRAM (process) |
|---|---|---|---|---|---|---|
| No (as on 2026-12-06 before) | 9.8 t/s | 9.0 t/s | 8.6-9.1 t/s | 8.1 t/s | 42-44 t/s | 1800 MiB |
| **Yes (the configuration)** | **11.0-11.6 t/s** | **11.1 t/s** | **10.2-11.0 t/s** | **9.8-10.0 t/s** | 42-43 t/s | ~1830 MiB (+30 MiB of states) |

This wins back nearly all of the speed of the KV cache on the GPU (chat 10.9 t/s with 8192 tokens) at 16 times its
context. A greedy 3000-token answer stayed coherent across its two block boundaries, and its continuation (a prefix
hit on those blocks) answered correctly. Quality (`quality_http.py --tests retrieval --logprobs 20`, 7.4k tokens),
against the same server without the copy: 44/44 against 43/44, mean KLD 0.017 (the noise floor was 0.018), 1 of the
top tokens changed. vLLM's greedy outputs diverge after 50-100 tokens from run to run also without the copy (the CPU
experts' threads), so a token-exact comparison of long answers says nothing.

### Threads, MTP and prefill chunks (2026-12-06)

**CPU threads for the experts** (`VLLM_DP4A_CPU_MOE_THREADS`), with the GPU copy of the states:

| Threads | Generation | Chat | Prompt (6.4k) | After 6.4k tokens |
|---|---|---|---|---|
| 3 | 11.0 t/s | 10.6 t/s | 42.9 t/s | 9.8 t/s |
| **4 (the configuration)** | 11.3 t/s | 10.6 t/s | 42.1 t/s | 9.9 t/s |
| 6 | 11.6 t/s | 10.2 t/s | 42.3 t/s | 10.0 t/s |

All within the noise, so 4 stays (one per core). A decode step takes ~91 ms, of which the experts on the CPU ~0.9 ms
per layer (`VLLM_DP4A_CPU_MOE_PROFILE`, ~40 %) and the GPU ~1.4 ms per layer between them.

**MTP 1** (the drafter added by [`../agx_ai/vllm/convert_qwen4_gptq_dp4a.py`](../agx_ai/vllm/convert_qwen4_gptq_dp4a.py)
`--mtp`: 463 MiB, its experts in int4 in pinned RAM, its hyper-connection mixer in FP16; `speculative-config: {"method":
"mtp", "num_speculative_tokens": 1}`, capture sizes [1, 2], 1.9 GB of KV cache, as the drafter's layer needs blocks
too; without the GPU copy of the states, which does not support speculative decoding):

| | MTP 1 | Without MTP, without the GPU copy | Without MTP, with it (the configuration) |
|---|---|---|---|
| Generation (256 tokens) | 10.9 t/s | 9.8 t/s | 11.0-11.6 t/s |
| Chat | 9.8 t/s (72.5 % of the drafts accepted) | 8.6-9.1 t/s | **10.2-11.0 t/s** |
| After 6.4k tokens | 9.2 t/s | 8.1 t/s | **9.8-10.0 t/s** |
| Edit | 10.9 t/s (99.9 % accepted) | 9.0 t/s | |
| Peak VRAM (process) | 1930 MiB | 1800 MiB | 1830 MiB |

MTP helps 10-15 % without the GPU copy of the states, but a step with a draft takes ~177 instead of ~111 ms: the
draft token's experts double the CPU's work, and the drafter's layer reads its own states and KV cache over PCIe. The
GPU copy of the states is faster on its own, and MTP on top of it (which would need two state copies per layer for
the verified and rejected tokens) could win at most ~5 % at 72 % acceptance. It also leaves only ~20 MiB of headroom.

**2048-token prefill chunks** (`max-num-batched-tokens: 2048`) with vLLM's Triton QSA kernel: peak 1816 MiB for the
process (1855 MiB the GPU), which fits, but prompts at 22.6 t/s (6.7k) and 20.3 t/s (32k) instead of 42-44: half the
speed, as the kernel's configuration for more than 2048 programs is slower. With the CUDA-core kernel below, 2048 are
faster than 1024.

### QSA prefill: the pages on the GPU and a CUDA-core kernel (2026-12-06)

The torch profiler over a 3779-token prompt (1024-token chunks, the KV cache in RAM) showed where a chunk's ~11-22 s
went: ~4.9 s copying the experts over PCIe, ~3.5 s of MoE GEMMs, ~1.8 s of other GEMMs, and the QSA attention, which
took 0.35 s per layer in the first chunk and **1.35 s per layer** in the second: each of the 1024 queries reads its
2048 selected keys and values from pinned RAM, in scattered 256-byte rows over PCIe.

- **The pages on the GPU** (`v0.34.patch`, `agx_stage_host_kv` in `models/qwen4_exp/nvidia/ops/qsa.py`): with
  `kv_cache_host`, a prefill chunk first copies its request's pages of the layer to a temporary GPU tensor in one
  gather (3.1 GB/s, as fast as a DMA copy: ~10 ms per layer at 32k tokens) and the kernel reads them there. Prompts
  57 t/s at 6.7k and 49 t/s at 32k instead of 42-44. The copy grows with the context (1.06 MiB per 1088 tokens and
  layer): with all pages copied, the GPU reached 1949 MiB partway into a 129.5k-token prompt, so the copy is capped
  at `VLLM_QSA_STAGE_MAX_MB` (64: ~65k tokens), and beyond that the CUDA-core kernel below reads the most recent
  pages from the copy and the older ones from RAM.
- **The QSA kernel on CUDA cores** (`qsa_cc`, [`../agx_ai/vllm/patches/qsa_cc.py`](../agx_ai/vllm/patches/qsa_cc.py),
  [`../vllm/patches/qsa_cc.cu`](../vllm/patches/qsa_cc.cu)): with the pages in VRAM, a profile of one chunk at 31k
  tokens still spent 0.38 s per layer, 38 % of the chunk, in vLLM's Triton kernel, whose `tl.dot` runs as FMA loops
  on Pascal (~90 GFLOPS). The new kernel gives each warp a query row and KV head, keeps the 8 query heads' slices
  and accumulators in registers (8 dimensions per lane), decodes the FP8 bytes through FP16 bit operations, and sums
  the dot products with a reduce-scatter over the lanes: 96 instead of 440 ms for 1024 rows (4.6 times), the same
  output within FP16 rounding (max difference 6e-5 on random data). Used below sm_70 from 16 query rows; decode
  keeps the Triton kernel.
- Copying the indexer's compressed keys to the GPU the same way made no measurable difference (its prefill kernel
  reads them once per 8 query rows, 2 MB per layer at 32k tokens), so it was left out.

`bench_http.py --tests prompt chat depth --depth 32000 --prompt-tokens 6700`, with the GPU copy of the states:

| QSA prefill | Prompt (6.7k) | Prompt (32k) | Chat | After 32k tokens | Peak VRAM (process) |
|---|---|---|---|---|---|
| Triton, pages read from RAM (before) | 42-44 t/s | 44 t/s | 10.6 t/s | | 1800 MiB |
| Triton, pages on the GPU | 57.2 t/s | 49.0 t/s | 10.6 t/s | 9.0 t/s | 1820 MiB |
| CUDA cores, pages on the GPU | 83.6 t/s | 72.0 t/s | 10.5 t/s | 9.1 t/s | 1790 MiB |
| **CUDA cores, pages on the GPU, 2048-token chunks (the configuration)** | **89.9 t/s** | **81.0 t/s** | 10.6 t/s | 9.1 t/s | 1808 MiB |

Prompts are now about twice as fast, and faster than llama.cpp's 60 t/s. The page copy takes the first
`cdiv(max_seq_len, 1088)` pages of each block table row, which needs no host sync in the middle of the step (a first
version listed the distinct pages with `torch.unique`). Quality (`quality_http.py --tests retrieval --depth 6000 --logprobs
20`, 7.4k tokens) against the configuration before (Triton, pages read from RAM, with the GPU copy of the states):
40/44 (32/32, 8/12) against 44/44, 39/44 answers the same, mean KLD 0.028, 99 % KLD 1.19, 5 of 267 top tokens
changed. The kernel computes in FP32 where Triton's dots take FP16 inputs, so it is no less exact; the mean KLD is
1.6 times the noise floor (0.017-0.018) and the 99 % KLD below it (1.21), as for the 1024-token chunks, and the
two-step lookups vary between 8 and 12 of 12 from run to run of the same configuration.

The final configuration (`bench_http.py --tests generation prompt chat depth edit --depth 6400 32000 100000
--prompt-tokens 129500`; the GPU copy of the states, the QSA prefill on CUDA cores with up to 64 MiB of copied pages,
2048-token chunks), against the configuration of the morning of 2026-12-06:

| | 2026-12-06 morning | Final |
|---|---|---|
| Generation (256 tokens) | 9.8 t/s | 11.3 t/s |
| Chat | 8.6-9.1 t/s | 10.5 t/s (10.3-10.8) |
| After 6.4k / 32k / 100k tokens | 8.1 / 7.8 / 7.2 t/s | 9.8 / 8.9 / 8.1 t/s |
| Edits | 9.0 t/s | 10.2 t/s |
| Prompts at 6.4k / 32k / 100k tokens | 44 / 44 / 42 t/s | 81 / 82 / 75 t/s |
| 129.5k-token prompt | 42 t/s (51 min) | 72 t/s (30 min) |
| Peak VRAM | 1800 MiB (1839 MiB the GPU) | 1830 MiB (1869 MiB the GPU) |
| RAM of the container | 21.0 GiB | 21.1 GiB |

### QSA decode attention on the CPU (2026-12-07)

With the KV cache in RAM, generation still slowed with the context (11.3 t/s at the start, 8.9 at 32k, 8.1 at 100k
tokens): each decode step's QSA layers read the indexer's compressed keys (256 bytes per 4 tokens: ~6.4 MB per layer at
100k tokens) and the 2048 selected tokens' K/V (2 MB) over PCIe. Timed alone with the caches in pinned RAM (vLLM's
decode kernels, `qsa_select_paged_decode`, `expand_qsa_block_indices` and `qsa_sparse_paged_attention`): 0.98 ms per
layer at 6.4k tokens, 1.50 ms at 32k, 2.88 ms at 100k (2.1 ms of it the indexer), 3.47 ms at 129k.

The CPU reads RAM several times as fast as the GPU over PCIe, and it is idle during the attention (its MoE layer comes
next), so `v0.34.patch` now has the GPU only prepare the queries and write the caches, and the CPU compute the rest
(`qsa_decode_cpu` in [`../vllm/patches/dp4a_w4a8_cpu.cpp`](../vllm/patches/dp4a_w4a8_cpu.cpp), through the mailbox of
the CPU MoE, inside the CUDA graph; [`../vllm/README.md`](../vllm/README.md)): the indexer's scores (AVX2, ~20 GB/s),
the top 512 blocks (a histogram of the scores, then `nth_element` within one bin) and the sparse attention (4 threads).
Per layer: 0.57 ms at 6.4k, 0.77 ms at 32k, 1.23 ms at 100k, 1.37 ms at 129k, with outputs equal to the GPU's within
FP16 rounding. Two things made the CPU kernel 4 times as fast as its first version: flushing denormals (with random
test data, the attention's tiny probabilities made it 3 times slower) and the scores stored per token for all 8 heads
of a KV head (a vectorized exp2, the values accumulated four tokens at a time, the rows prefetched).

`bench_http.py --tests generation chat depth edit --depth 6400 32000` (A/B on the same image, one run each) and
`--depth 100000`:

| | GPU (`VLLM_QSA_CPU_DECODE=0`) | CPU (the configuration) |
|---|---|---|
| Generation (256 tokens) | 11.0 t/s | 11.7 t/s |
| Chat | 10.7 t/s | 10.7 t/s |
| After 6.4k / 32k / 100k tokens | 10.0 / 9.0 / 8.1 t/s (100k: 2026-12-06) | 9.9 / **9.6** / **8.5** t/s |
| Edits | 10.1 t/s | 9.8 t/s |
| Peak VRAM (process) | 1810 MiB | 1808-1824 MiB |

From ~32k tokens on, generation is 5-7 % faster; below, the time saved (~4 ms per token at 6.4k) is lost again: the
4 threads' extra work (~1.6 ms per layer and token in all) probably takes from the CPU's power and cooling budget,
which the experts share on this laptop. Less than the timings alone promised at 100k (16 ms of ~123 per token), for the same reason.
Quality (`quality_http.py --tests retrieval --depth 6000 --logprobs 20` against the QSA prefill on CUDA cores above):
42/44 (32/32, 10/12), mean KLD 0.021, 99 % KLD 0.98, 5 of 268 top tokens changed, within the noise floor
(0.017-0.018 and 1.21).

### Where the time goes now (2026-12-07)

(The "2048-token chunks" of 2026-12-06 and 2026-12-07 were mostly chunks of 1088 tokens, as found on 2026-12-11:
[above](#larger-prefill-chunks-and-the-n-gram-rows-2026-12-11).)

**Decode** (the torch profiler over 48 steps without CUDA graphs, which leaves the kernels as they are): the dp4a
GEMVs of the 1.32 GiB of weights on the GPU take 36.5 ms per token (~38 GB/s of the MX150's 48), waiting for the CPU
(the experts, ~0.9 ms per layer, and the QSA attention) ~34 ms, the layers the GPTQ checkpoint leaves in FP16 3.7 ms
(the routers 1.5 ms, the PLE layer's `kv_proj` 2048 -> 10240 1.0 ms, the indexer's `index_qk_proj` 0.75 ms, the Gated
DeltaNet's `in_proj_a/b` 0.5 ms), the Gated DeltaNet kernels 3 ms, ~1800 small kernels the rest. The GEMV's tile on
Pascal is now 4 rows per warp and 1 block per lane at a time (`dp4a_w4a8.cu`): 5 % faster for the large projections
(12288 x 2048: 351 -> 333 us, 42.5 GB/s), ~1.5-2 ms per token, too little to see in the serving benchmark. int4 for
the FP16 leftovers would gain ~1-2 % more (not done).

**Prefill** (one 2048-token chunk and its remainder at 31k tokens, 32 s): the experts' copies over PCIe 14.2 s
(overlapped with their GEMMs, 10.9 s), the dense GEMMs 5.6 s, the QSA attention (`qsa_cc`) 3.1 s, and the indexer's
scores 2.2 s in vLLM's Triton kernel: on Pascal its 8-row tiles read every compressed key again for every 8 rows, from
RAM, with `tl.dot` as FMA loops. A CUDA-core kernel (`qsa_idx_logits` in [`../vllm/patches/qsa_cc.cu`](../vllm/patches/qsa_cc.cu)),
64 x 64 FP32 tiles over the request's keys copied to the GPU once, takes per layer and 2048-token chunk:

| Context | Triton | CUDA cores |
|---|---|---|
| 4.4k | 29 ms | 4.2 ms |
| 30k | 163 ms | 21 ms |
| 98k | 519 ms | 67 ms |

The same scores within 1e-7 (FP32 sums in another order).

**The CPU's share of long prefill chunks** (`VLLM_DP4A_CPU_MOE_MAX_TOKENS=2048`, so that the CPU computes some experts
of a 2048-token chunk while the GPU copies the others; default 512): prompts 83.0 / 79.9 t/s at 6.4k / 32k instead of
85-89 / 83-85, as on the T550: the busy CPU slows the rest of the step. Left at 512.

**n-gram speculative decoding** (`speculative-config: {"method": "ngram", "num_speculative_tokens": 3,
"prompt_lookup_max": 4, "prompt_lookup_min": 2}`, without the GPU copy of the Gated DeltaNet states and the CPU
attention, which need one query row): edits 11.7 instead of 9.8-10.1 t/s (85 % of the drafts accepted), but chat 4.2
and generation after 6.4k tokens 3.9 t/s (5-7 % accepted; each draft adds its experts' work on the CPU). Only for a
server that mostly edits.

The configuration with the QSA decode attention on the CPU, the indexer's prefill on CUDA cores and the Pascal GEMV
tile (`bench_http.py --tests generation prompt chat depth edit --depth 6400 32000 100000 --prompt-tokens 129500`),
against the final configuration of 2026-12-06:

| | 2026-12-06 | 2026-12-07 |
|---|---|---|
| Generation (256 tokens) | 11.3 t/s | 12.3 t/s |
| Chat | 10.5 t/s (10.3-10.8) | 10.9 t/s (10.4-11.2) |
| After 6.4k / 32k / 100k tokens | 9.8 / 8.9 / 8.1 t/s | 9.9 / **9.7** / **8.8** t/s |
| Edits | 10.2 t/s | 10.1 t/s |
| Prompts at 6.4k / 32k / 100k tokens | 81 / 82 / 75 t/s | 83 / 82 / 79 t/s |
| 129.5k-token prompt | 72 t/s (30 min) | **79 t/s (27 min)** |
| Peak VRAM | 1830 MiB (1869 MiB the GPU) | 1828 MiB (1867 MiB the GPU) |

### The CPU's temperature limit and undervolt (2026-12-10)

The CPU and the MX150 share a heatpipe, so a hotter CPU slows down the GPU. The MX150's driver keeps it at 70 °C: above
that it reports `SW Thermal Slowdown` (`nvidia-smi -q -d PERFORMANCE`) and lowers the clock from up to 1911 MHz to as
little as 139 MHz. This target cannot be changed (`nvidia-smi -gtt` and `-lgc` are not supported on this GPU). As the
experts on the CPU take ~40 % of a decode step and read the RAM at only ~16 GB/s, a faster CPU looked like the largest
gain left, but what matters is how the two share the cooling. Measured with
[throttled](https://github.com/erpalma/throttled), on AC:

| PL1 / PL2, trip point, undervolt | Without throttled (2026-12-07) | 44 / 44 W, 95 °C, none (throttled's defaults) | 15 / 20 W, 85 °C, -100 mV | **15 / 20 W, 72 °C, -80 mV** |
|---|---|---|---|---|
| Generation (256 tokens) | 12.3 t/s | 5.8 t/s | 5.6 t/s | **14.1 t/s** |
| Chat | 10.9 t/s (10.4-11.2) | 5.5 t/s | 5.5 t/s | **12.4 t/s** (11.9-12.9) |
| After 6.4k / 32k / 100k tokens | 9.9 / 9.7 / 8.8 t/s | 5.3 t/s / - / - | 5.4 t/s / - / - | **11.2 / 10.8 / 10.3 t/s** |
| Edits | 10.1 t/s | 5.5 t/s | 5.5 t/s | **11.1 t/s** (10.5-11.6) |
| Prompts at 6.4k / 32k / 100k tokens | 82.6 / 82.1 / 79.4 t/s | 15.6 t/s / - / - | 21.2 t/s / - / - | 80.6 / 80.3 / 76.4 t/s |
| 129.5k-token prompt | 78.8 t/s (27 min) | not finished in 2 h | - | 78.4 t/s (28 min) |
| CPU package | 67-72 °C | 95 °C (up to 99 °C) | 85 °C | 72 °C, 1.9-2.5 GHz |
| GPU | 59-71 °C, clock not logged | 139 MHz | 194 MHz on average | 69 °C, ~1100-1450 MHz |

- **The trip point matters most.** With PL1 at 15 W, the CPU still ran up to a trip point of 85 °C and the GPU was
  throttled nearly as much as at 44 W. At 72 °C, the speed held for the 2.8 h of the long-context benchmark. The GPU is
  still throttled lightly, in about half of the samples.
- **Generation is 10-17 % faster than without throttled, prompts 1-4 % slower.** The trip point, the power limits and the
  undervolt changed together, so their shares are not known. Without throttled, the CPU also stayed at about 70 °C in
  every run, probably held there by the firmware (not verified), so the 15 W limit alone does not explain those speeds.
- **The undervolt: not -100 mV.** With the core and the cache at -100 mV, the laptop crashed twice with a machine
  check (an L1 data cache read error on core 3), both times late in a benchmark. At -80 mV, 20 minutes of checked AVX2 and
  integer work, alternating between full load and idle, gave no errors in 1.9 million checks, and the kernel logged no
  hardware errors in 4.5 h. That does not prove that it is stable on every chip or at every temperature: if a machine
  check appears, set the offsets to 0.
- **-90 mV on the core and the cache is not faster** (the other offsets still at -80 mV, the same server process): no
  errors in the same check (2.0 million) or in 5 h with the benchmarks, but also no gain. The first short run matched
  -80 mV, the second and the long contexts were 2-8 % slower in nearly all tests, at lower clocks and the same
  temperatures, probably as the laptop was warmer ([the next section](#the-fan-2026-12-10) shows how much that matters).
  It is used
  since 2026-12-10, as a lower voltage should need less energy for the same work (not measured); if the laptop crashes, -80
  mV has more margin to the -100 mV that crashed:

  | | -80 mV | -90 mV |
  |---|---|---|
  | Generation (256 tokens) | 14.1 t/s | 14.0 / 14.1 t/s |
  | Chat | 12.4 t/s | 12.4 / 11.7 t/s |
  | After 6.4k / 32k / 100k tokens | 11.2 / 10.8 / 10.3 t/s | 11.2 and 10.3 / 10.2 / 9.8 t/s |
  | Edits | 11.1 t/s | 11.1 / 10.8 t/s |
  | Prompts at 6.4k / 32k / 100k tokens | 80.6 / 80.3 / 76.4 t/s | 80.3 and 74.4 / 77.7 / 75.0 t/s |
  | 129.5k-token prompt | 78.4 t/s | 73.6 t/s |

- **Quality** at -80 mV (`quality_http.py --tests retrieval`): 42/44 (32/32, 10/12) and 40/44 (32/32, 8/12) in two runs,
  mean KLD 0.018, 99 % KLD 0.56 against the configuration of 2026-12-07, within the noise floor (0.017-0.018 and 1.21).

The settings in `/etc/throttled.conf` (the rest are the defaults; they apply to everything that runs on the laptop;
the whole file is [throttled.conf](https://github.com/AgenttiX/overclocking/blob/main/t480/throttled.conf) in the overclocking repository):

```ini
[AC]
PL1_Tdp_W: 15
PL1_Duration_s: 28
PL2_Tdp_W: 20
Trip_Temp_C: 72

[UNDERVOLT.AC]
CORE: -90
GPU: -80
CACHE: -90
UNCORE: -80
ANALOGIO: 0
```

Not measured: trip points between 72 and 85 °C or below 72 °C, other power limits at 72 °C, and 72 °C without the
undervolt.

### The fan (2026-12-10)

Under load, both chips sit at their temperature limits (CPU 72 °C, GPU 69-70 °C), so more cooling gives higher clocks.
The firmware controls the fan, and it stays at ~3600 rpm, below its fastest regular level (7) and well below its maximum.
Neither throttled nor TLP controls it on this laptop. Measured with the settings above after a warm-up of 10 minutes, in
the order automatic, 7, full speed, full speed, 7, automatic (both runs of each level are given):

| Fan level | Automatic (the firmware) | **7** | `full-speed` |
|---|---|---|---|
| Fan | 3590 / 3570 rpm | 3990 / 3980 rpm | 4920 / 4930 rpm |
| Chat | 10.9 / 10.6 t/s | 11.7 / 11.4 t/s (**+7 %**) | 12.2 / 12.4 t/s (+14 %) |
| After 6.4k tokens | 9.9 / 9.9 t/s | 11.0 / 11.0 t/s (**+11 %**) | 11.2 / 11.7 t/s (+16 %) |
| 6.4k-token prompt | 76.8 / 72.1 t/s | 82.0 / 81.2 t/s (**+10 %**) | 91.4 / 91.5 t/s (+23 %) |
| GPU clock (mean) | 1138 / 998 MHz | 1213 / 1175 MHz | 1348 / 1375 MHz |
| CPU clock (mean) | 2.03 / 2.00 GHz | 2.05 / 2.05 GHz | 2.17 / 2.17 GHz |

- **Level 7 for everyday use.** `full-speed` is faster still, but it runs the fan outside its specification and wears
  it (`man thinkfan.conf`).
- **Compare runs only on a warm laptop.** The warm-up itself, on a laptop that had been idle and with the fan on automatic,
  reached 12.6 t/s in chat, 11.1 t/s after 6.4k tokens and 87 t/s for the prompt; 10 minutes later, the same settings gave 10.9,
  9.9 and 77 t/s. The short runs of the previous section started on a cooler laptop too (GPU at 1440-1500 MHz in
  their first four minutes, 1050-1220 MHz here), so their 12.4 t/s in chat is not what a long session gets.

[thinkfan.yaml](https://github.com/AgenttiX/overclocking/blob/main/t480/thinkfan.yaml) (in the overclocking repository) sets level 7 when the CPU package reaches 70 °C and returns the fan to the firmware below 62 °C.
In use since 2026-12-10 (thinkfan 2.0.0). In a benchmark of 47 minutes including the warm-up, it switched to level 7
within 8 s of the start, stayed there until the end and returned the fan to the firmware about half a minute later, with no switching back and
forth. On the warm laptop, it was as fast as with level 7 set by hand: chat 11.7 t/s (11.0-12.3), generation 12.4 t/s,
after 6.4k tokens 10.8 t/s, edits 11.1 t/s, prompts 81-87 t/s; the kernel logged no hardware errors. To install it:

```bash
sudo apt install thinkfan
echo "options thinkpad_acpi fan_control=1" | sudo tee /etc/modprobe.d/thinkfan.conf
sudo modprobe -r thinkpad_acpi && sudo modprobe thinkpad_acpi  # or reboot
sudo install -m 644 ../overclocking/t480/thinkfan.yaml /etc/thinkfan.yaml  # git@github.com:AgenttiX/overclocking.git
sudo systemctl enable --now thinkfan
```

Since 2026-12-13 the fan runs at `full-speed` instead of level 7 under load (the same trip points), for the speed, at the
cost of its wear ([the full benchmark of 2026-12-13](#the-full-benchmark-of-2026-12-13)). Since 2026-12-14 it switches
to `full-speed` at 66 °C instead of 70 °C and back below 58 °C instead of 62 °C, which the trip point of 69 °C needed
([below](#trip-points-of-69-and-75-c-with-the-fan-at-full-speed-2026-12-14)).

#### Trip points of 69 and 75 °C with the fan at `full-speed` (2026-12-14)

The full benchmark with the same image (f748331), once at each trip point. The fan goes to `full-speed` from 70 °C at
72 and 75 °C, and from 66 °C (back to auto below 58 °C) at 69 °C:

| Test | 69 °C | 72 °C | 75 °C |
|---|---|---|---|
| Generation test | 16.6 t/s | 16.4 t/s | 16.7 t/s |
| Chat | 14.8 t/s (14.0-15.1) | 15.3 t/s (14.9-15.5) | 15.3 t/s (14.8-15.5) |
| Generation at 6.4k / 32k / 100k | 14.0 / 13.7 / 13.0 t/s | 14.2 / 14.0 / 13.2 t/s | 14.3 / 14.4 / 13.6 t/s |
| Prompt at 6.4k / 32k / 100k | **137.5 / 135.8 / 124.0 t/s** | 128.2 / 128.8 / 118.2 t/s | 121.8 / 124.3 / 114.5 t/s |
| Prompt of 129.5k tokens | 119.1 t/s | 118.7 t/s | 118.6 t/s |
| Edits: generation / prompt | 13.8 / **134.5 t/s** | 14.2 / 122.8 t/s | 14.5 / 113.8 t/s |
| End to end: 6.4k / 32k context, 512 tokens | 6.1 / 1.9 t/s | 5.9 / 1.8 t/s | 5.8 / 1.7 t/s |
| End to end: chat / edits | 14.3 / 12.5 t/s | 14.8 / 12.7 t/s | 14.8 / 12.9 t/s |
| CPU package, mean / max | 69 / 70 °C | 71.9 / 74 °C | 74.9 / 77 °C |
| GPU, mean / max | 68.9 / 72 °C | 69 / 71 °C | 68.9 / 71 °C |

- **A lower trip point trades generation for prompts, monotonically over the three points:** from 75 to 69 °C,
  prompts of 2-100k tokens get 8-18 % faster and generation 2-5 % slower. The GPU ran equally hot in all three, so the
  heat pipe did not decide it. The prompt of 129.5k tokens, whose time goes mostly to the GPU's QSA prefill, is the
  same in all three. The cause was not profiled.
- **End to end, 69 °C wins whenever the prompt is long:** a 32k-token context with a 512-token answer takes ~4 %
  less time than at 72 °C. Chat and edits, with short prompts, are 1-3 % slower.
- No machine checks with the -90 mV undervolt at 69-77 °C.
- 78 °C is not worth trying.
- **Kept at 72 °C**, the balance of the two, with the fan's thresholds of the 69 °C run (`full-speed` from 66 °C, back
  below 58 °C), so the fan reaches `full-speed` a little earlier in each load than in the 72 °C run above. This
  combination was not benchmarked separately.

#### The GPU alone (2026-12-14)

Why the GPU stops at 69-70 °C: a GPU-only load (FP32 matmuls of 2048 x 2048 in PyTorch for 15 min) with the vLLM
server stopped and the CPU idle, logged once a second with `nvidia-smi` (driver 580.196.11, vBIOS 86.08.3B.00.38):

| Time under load | GPU | SM clock | Reason the driver reports | CPU package (idle) | Fan |
|---|---|---|---|---|---|
| 0-13 s | 46 -> 69 °C | 1759-1721 MHz | `SW Power Cap` | 59 -> 73 °C | auto, 2860 -> 3960 rpm |
| 15 s-1 min | 68-70 °C | 1720 -> 1490 MHz | `SW Thermal Slowdown` | 72 °C | `full-speed` (thinkfan), ~4930 rpm |
| 1-6 min | 69 °C | 1490 -> 1300 MHz | `SW Thermal Slowdown` (74 % of the samples), none in the rest | 72 °C | ~4940 rpm |
| 6-15 min | 69 °C | 1250-1300 MHz | the same | 72 °C | ~4950 rpm |

- **The limit is the GPU's temperature target of 70 °C** (`GPU Target Temperature` in `nvidia-smi -q -d TEMPERATURE`),
  set in the vBIOS: GPU Boost lowers the clock to hold the chip just below it and reports it as `SW Thermal Slowdown`.
  It is not a limit of the silicon: the hardware slowdown is at 97 °C and the shutdown at 102 °C, and neither was
  reached. The range of the target is `N/A` (`nvidia-smi -q -d SUPPORTED_GPU_TARGET_TEMP`), so it cannot be raised.
  Why Lenovo chose 70 °C is not documented; the shared heat pipe and the surface temperature of the chassis are likely
  reasons.
- **The cooling cannot carry the GPU's own heat at full clocks, even with the CPU idle and the fan at `full-speed`**:
  the clock settles at 1250-1300 MHz, 29 % below the 1759 MHz of the first seconds, and the matmuls slow down by as much
  (1.05 -> 0.79 TFLOP/s). The 1911 MHz of `Max Clocks` was never reached: the power limit (not readable on this GPU)
  stops it at ~1760 MHz while the chip is still cold.
- **The GPU heats the idle CPU to its trip point** (72 °C within 10 s), through the shared heat pipe. With the vLLM
  load, the GPU ran at ~1100-1450 MHz, so the CPU's heat costs the GPU only a little on top of its own.
- The remaining lever is the GPU's efficiency: an undervolt with a clock offset
  ([instructions](https://github.com/AgenttiX/overclocking/blob/main/t480/gpu-undervolt.md), not applied yet) would
  give a higher clock at the same heat. Better cooling (a cleaned heatsink, new thermal paste, a cooling pad) would
  too.

## Qwen3.6-35B-A3B (2026-12-01 to 2026-12-03)

[`config-qwen3.6-35b-a3b.yaml`](config-qwen3.6-35b-a3b.yaml): Qwen's hybrid MoE model (40 layers: 30 Gated DeltaNet
and 10 full-attention layers with a gated output; 256 routed experts of which 8 per token, plus one shared expert;
3B active parameters) like 26B-A4B below: the experts (17.1 GiB) and the embedding (0.27 GiB) in pinned RAM, decode
with the selected experts on the CPU (`VLLM_DP4A_CPU_MOE=1`, 4 threads), prefill with all experts of a layer copied
to the GPU over PCIe. Everything else, 1.05 GiB, is on the GPU in int4.

### What vLLM v0.34.0 needed (2026-12-01)

In `v0.34.patch` and the generic image, for all GPUs unless noted:

- **The previous Qwen3.5 implementation on GPUs older than sm_75**: since v0.34.0, `vllm.models.qwen3_5` uses a new
  NVIDIA-only implementation (`models/qwen3_5/nvidia/model.py`, eager with breakable CUDA graphs and fused kernels),
  which calls FlashInfer kernels (`gemma_rmsnorm`) that need sm_75 ("FlashInfer requires GPUs with sm75 or higher").
  Pascal now gets the previous one (`model_executor/models/qwen3_5.py`), which the other platforms still use.
- **The quantized embedding and the CPU vision tower in the new implementation too**: `v0.34.patch` passed the
  quantization config to the embedding (int4 embeddings of `quantize/qwen35_moe_w4a16.py`) and built the CPU vision
  tower (`QWEN38_VISION_DEVICE=cpu`) only in the previous file, which v0.34.0 no longer uses on NVIDIA GPUs; the new
  one created a 1 GiB FP16 embedding. Both files now have them, as does the new MTP module.
- **The embedding created in pinned RAM** with `cpu-offload-params: [embed_tokens]` and UVA (as Gemma 4 does), so that
  it never has to fit on the GPU; it stayed on the GPU before, and with it the last layers' experts did not fit there
  for the moment between their creation and their offloading.
- **The Gated DeltaNet prefill on CUDA cores** ([below](#gated-deltanet-prefill)).
- **64-row MoE tiles on Pascal** ([below](#prefill-chunks-and-moe-tiles)).
- The lm_head is no `Linear` module in vLLM, so it needs a config group of its own in the checkpoint
  (`re:.*lm_head$`, like `re:.*embed_tokens$`), else vLLM creates it unquantized.

### Gated DeltaNet prefill

vLLM runs the prefill of the Gated DeltaNet layers with FLA's chunked algorithm (`chunk_gated_delta_rule`, Triton),
built from `tl.dot`, which Triton compiles to slow FMA loops on GPUs without tensor cores: on the MX150 its state
recurrence kernel (`chunk_gated_delta_rule_fwd_kernel_h`, 74 % of the time) reached ~18 GFLOPS, and autotuning the
kernels took ~12 min on the first start. The recurrence itself is cheap (about 3 x 128 x 128 FMAs per token and value
head) and parallel over the 32 heads and the 128 value columns of each head's state, so
[`../vllm/patches/gdn_rec.cu`](../vllm/patches/gdn_rec.cu) runs it token by token with the state in FP32 registers:
each column split over 4 threads of 32 keys, two warp shuffles per dot product, q and k staged in shared memory, and
the decay applied lazily (the registers hold S / c with c the product of the decays, folded back below 1e-20).
`VLLM_GDN_RECURRENT_PREFILL=1` makes the FLA backend of vLLM's `ChunkGatedDeltaRule` call it (FP16, head sizes 128,
already normalized q and k), and it writes its output straight into the layer's output buffer, as FlashInfer does.

Microbenchmark (`chunk_gated_delta_rule` against an FP32 reference recurrence, Qwen3.6's 16 key and 32 value heads,
3 sequences of 100, 1 and 299 tokens with random initial states):

| Kernel | Error of the output | Error of the final state | 30 layers, 2048 tokens | 30 layers, 8192 tokens |
|---|---|---|---|---|
| FLA chunked (Triton) | 4.3e-4 | 1.5e-4 | 8.91 s (230 t/s) | 35.9 s (228 t/s) |
| Recurrent (`gdn_rec.cu`) | **2.1e-4** | **8e-8** | **0.68 s** (3030 t/s) | **2.22 s** (3690 t/s) |

In the server, the 30 layers took 1.0 s for a 3150-token prompt (3130 t/s). The recurrent kernel is also more exact:
FLA rounds the state to FP16 for its matrix products. With FLA, the Gated DeltaNet layers alone would have limited
prompts to ~230 t/s, and the whole model to ~75 t/s.

### Prefill chunks and MoE tiles

A prefill chunk copies all 17.1 GiB of experts over PCIe 3.0 x4 (5.8 s at 3.1 GB/s), so larger chunks are faster,
but with prefix caching vLLM cuts the chunks at the 1088-token blocks of the hybrid KV cache (`mamba-cache-mode:
align`, in which the Gated DeltaNet states are checkpointed per block): `max-num-batched-tokens: 2048` gave chunks of
1088 tokens. A profile of a 3150-token prompt (2176 + 974 tokens):

- the copies of the experts, overlapped with the expert GEMMs, 5.8 s per chunk;
- the expert GEMMs: with 256 experts, a 2176-token chunk gives each expert ~68 rows, so the 128-row tiles that the
  heuristic of `dp4a_w4a8.py` chose (tuned for Gemma's 128 experts) were half padding and took 9.7 s, more than the
  copies. 64-row tiles took 6.3 s; per padded row, they were also faster on Pascal (1.17 vs. 0.85 TOPS), so Pascal
  now takes them up to 256 rows per expert;
- the dense dp4a GEMMs 1.5 ms per token (~1.9 TOPS), the attention 0.6 ms per token at ~3k tokens, the Gated
  DeltaNet layers 0.3 ms, the rest (norms, convolutions, activations) ~1 ms.

| Prefill chunk | MoE tiles | Prompt 14.8k | Code 6.4k | Edit (2.3k) | Peak VRAM |
|---|---|---|---|---|---|
| 1088 (`max-num-batched-tokens: 2048`) | 64 | 87.2 t/s | 97.9 t/s | 83.0 t/s | 1759 MiB |
| 3264 | 128 (heuristic) | 96.2 t/s | 103.1 t/s | | 1955 MiB |
| **3264** | **64** | **110.5-113.0 t/s** | **119.5-120.8 t/s** | 98.1 t/s | 1943-1967 MiB |
| 4352 | 64 | out of memory in a Gated DeltaNet layer; with a third of the KV cache (6144 tokens): 113.4 t/s at 4.6k | | | 1941 MiB |

### CPU KV-cache offloading

[`../agx_ai/benchmark/vllm/prefix_return.py`](../agx_ai/benchmark/vllm/prefix_return.py) `--tokens 8000 --evict 2
--evict-tokens 7000`:

| `kv-offloading-size` | Cold | Again (GPU cache) | After eviction | Same answer |
|---|---|---|---|---|
| none | 65.7 s | 8.5 s | 68.3 s | yes |
| **2 GiB** | 66.3 s | 8.8 s | **8.7 s** | yes |

A hit costs 8.5-8.8 s rather than Gemma's 0.7-2.4 s: the prefix cache of a hybrid model resumes at the last
1088-token block boundary, and the rest of the prompt (here 414 tokens) goes through all experts, copied over PCIe.
The first measurements (2026-12-01) seemed to show a cost in generation speed (chat 12.2 instead of 13.7 t/s, with a
wide spread); the repeated A/B [below](#decode-speed-cpu-kv-cache-huge-pages-and-threads-2026-12-02) shows none, so
that was interference.

### Decode speed: CPU KV cache, huge pages and threads (2026-12-02)

With the published image of 2026-12-02 (whose experts are on transparent huge pages since `v0.34.patch` of
2026-12-01) and the three Qwen fixes that the image lacked mounted (see [`../vllm/v0.34.patch`](../vllm/v0.34.patch)),
`bench_http.py --tests generation chat`, 18 chats each, two rounds in alternating order. "Compaction" is the CPU time
of the kernel's memory compaction thread (`kcompactd0`) during the run:

| Variant | Generation | Chat | Compaction |
|---|---|---|---|
| No CPU KV cache | 12.5 / 13.4 t/s | 12.7 / 13.0 t/s | 11 / 0.2 s |
| `kv-offloading-size: 1` | 14.0 / 14.2 t/s | 13.0 / 13.1 t/s | 0.1 s |
| **`kv-offloading-size: 2`, 4 expert threads (the configuration)** | **13.4-14.3 t/s** (4 runs) | **13.0-13.1 t/s** | 0-8 s |
| Experts without huge pages (no `MADV_HUGEPAGE`) | 13.4 / 13.0 t/s | 12.6 / 12.8 t/s | 0.2 / 34 s |
| 3 expert threads (`VLLM_DP4A_CPU_MOE_THREADS`) | 13.5 / 12.9 t/s | 12.5 / 12.3 t/s | 0 / 29 s |
| 6 expert threads | 14.3 / 13.1 t/s | 13.1 / 12.7 t/s | 0 / 85 s |

- **The CPU KV cache costs nothing**: 13.0-13.1 t/s with 0, 1 or 2 GiB. The 2 GiB stay.
- **Memory compaction disturbs the runs**: with ~8 GB of the RAM available, the kernel compacts memory to form the
  2 MiB pages of the experts, most of all right after a server that used small pages; the runs with tens of seconds
  of compaction are the slower ones. A production server starts once, after which it settles.
- **Huge pages help a little** (chat 13.0-13.1 vs. 12.6-12.8 t/s without them), and **4 expert threads** stay the
  fastest (3: 12.3-12.5 t/s; 6: no faster).
- The first run without the CPU KV cache also had a stray `clinfo` process at 100 % of a core.

### Quality

`quality_http.py --tests retrieval --depth 12000` (13362 tokens of context, top-20 log-probabilities), against the
configuration:

| Variant | Retrieval | Answers identical | Mean KLD | 99 % KLD | Top-token flips |
|---|---|---|---|---|---|
| The configuration (FP16 Gated DeltaNet states, chunks of 3264) | 39/44 (31/32 single, 8/12 two-step) | | | | |
| Chunks of 2176 (noise floor) | 39/44 | 41/44 | 0.0032 | 0.052 | 3 |
| FP32 states (the model's default), chunks of 2112 (its block size) | 40/44 (31/32, 9/12) | 40/44 | 0.0046 | 0.126 | 4 |

FP16 states differ from the model's FP32 ones a little more than the noise floor (mean KLD 1.4 times, 99 % 2.4
times, one more two-step answer right with FP32). They stay: with FP32, the blocks of the hybrid cache are 2112
tokens long, so the chunks are 2112 instead of 3264 tokens, and 16384 tokens of context need 0.34 instead of 0.3 GB.

### Settings

- **Context**: 545 MB of KV cache hold 44110 tokens (int8 attention ~10 KB per token, plus the Gated DeltaNet states
  of each 1088-token block); `max-model-len: 35840` with prefill chunks of 1088 tokens keeps the peak at 1937 MiB with
  a 34300-token prompt ([below](#a-smaller-activation-peak-and-1088-token-chunks-2026-12-03)). FP32 states would leave
  a third less.
- **No MTP** (its experts would run on the CPU for every draft token, see `../vllm/OPTIMIZATIONS.md`), no vision
  tower (0.9 GiB; the CPU vision tower of `cpu_vision.py` was not tried).
- RAM: 21.3 GB for the container, of which 17.4 GiB are the pinned experts and embedding, plus the 2 GiB of CPU KV
  cache.

### Context (2026-12-03)

Where the VRAM goes during a long prompt, measured in the server with a temporary probe around each layer
(`torch.cuda.max_memory_allocated`) and a memory snapshot with stack traces (`torch.cuda.memory._snapshot`):

| | MiB |
|---|---|
| Weights on the GPU (attention and Gated DeltaNet projections, shared experts, routers, int4 lm_head) | 1088 |
| KV cache (`kv-cache-memory-bytes: 300000000`) | 281 |
| MoE workspace (vLLM's modular kernel, sized for the chunk) | 77 |
| Residual stream and small buffers | ~75 |
| Activations of a Gated DeltaNet layer / a full-attention layer / an MoE layer, 3264-token chunk | +210 / +188 / +129 |
| Allocated at the peak / reserved by PyTorch / `nvidia-smi` (with the CUDA context) | 1709 / 1814 / 1935 |

The peak is the activations of one chunk, in the Gated DeltaNet layers (the fused q/k/v/z projection, 80 MB, stays
alive next to the convolution's output and the q/k/v copies) and, nearly as high, in the full-attention layers (the
q/gate/k/v projection and its copies). Shrinking only one of them gains nothing, and patching both would gain ~50-80
MB. Smaller chunks shrink all three: at 2176 tokens (2 blocks of the hybrid cache), the peak fell by 96 MiB, which
holds 10k more tokens (0.4 GB of KV, 29660 tokens):

| `max-num-batched-tokens`, context | Prompt 2.3k / 6.4k / 14k tokens | Chat | Generation at 14k | Edit | Peak VRAM |
|---|---|---|---|---|---|
| 3264, 16384 (before) | 98 / 121 / 96-111 t/s | 12.4-13.2 t/s (4 runs) | 10.2 t/s | 12.2 t/s | 1943 MiB (14.8k prompt) |
| **2176, 24576** | **117** / 100-103 / 92-98 t/s | 12.8-12.9 t/s (4 of 5 runs; one 11.6) | 9.9-10.3 t/s | 11.6-12.1 t/s | 1941 MiB (23k prompt, 82 t/s) |

Generation is the same within the noise (alternating A/B; in the runs without memory compaction, chat 12.9 vs.
13.1-13.2 t/s, at most 2 % apart; the slowest run of each, 12.4 with 144 s of compaction during the run and 11.6,
are outliers as in [Decode speed](#decode-speed-cpu-kv-cache-huge-pages-and-threads-2026-12-02)); prompts of several chunks are 6-15 % slower, as each chunk copies all
experts over PCIe, and short ones faster (a 2.3k prompt is one chunk either way). As the default model is for agents
and code, the configuration took the context: 24576 tokens, as much as llama.cpp
([`../llama-cpp-t480`](../llama-cpp-t480/README.md)).

#### A smaller activation peak and 1088-token chunks (2026-12-03)

`v0.34.patch` now frees what kept the peak of the Gated DeltaNet and full-attention layers high, without changing the
arithmetic (`fused_gdn_prefill_post_conv.py`, `qwen_gdn_linear_attn.py`, `qwen3_next.py`; see
[`../vllm/README.md`](../vllm/README.md)):

- **Gated DeltaNet**: `fused_post_conv_prep` wrote q, k and v as copies (16 KB per token) next to the convolution's
  output; now it normalizes q and k in place there and leaves v as a view, which the recurrent prefill kernel reads
  with its token strides.
- **Full attention**: the q/gate/k/v projection (9216 columns, 18 KB per token) stayed alive through the attention
  only because v was a slice of it; now v is copied out (2 KB per token) and the projection freed, for chunks of more
  than 256 tokens.

Against the image without it (2176-token chunks, 24576 tokens, alternating):

| | Without | With the patch |
|---|---|---|
| Peak VRAM, 23000-token prompt | 1941 MiB | **1921 MiB** |
| Prompt processing at 23k / 6.4k tokens | 83.3 / 101.3 t/s | 82.1 / 103.0 t/s |
| Generation at 6.4k tokens | 11.4 t/s | 11.4 t/s |
| Retrieval at 13k tokens (top-20 log-probabilities) | 39/44 | 39/44, 43/44 answers identical, mean KLD 0.00105, 99 % 0.030, 1 top-token flip |

The KLD is a third of the noise floor of a lossless change ([Quality](#quality-1): 0.0032), the gain 20 MiB instead of
the estimated 35 (not probed further). Then the chunk sizes again,
each with its context raised to the same headroom (prompts of `max-model-len` - 1500 tokens):

| `max-num-batched-tokens` | Context (KV in `kv-cache-memory-bytes`) | Peak VRAM | Prompt processing | Generation at 6.4k |
|---|---|---|---|---|
| 2176 | 26624 (31777 tokens in 420 MB) | 1941 MiB (25.1k prompt) | 80.4 t/s (25.1k), 101-103 t/s (6.4k) | 11.4 t/s |
| **1088 (the configuration)** | **35840** (44110 tokens in 545 MB) | 1937 MiB (34.3k prompt) | 63.0 t/s (34.3k), 64.4 t/s (31.2k), 92.8 t/s (6.4k) | 11.8 t/s |
| 1088 | 32768 (38967 tokens in 500 MB) | 1899 MiB (31.2k prompt) | | |

The final configuration with the full benchmark: generation 13.7 t/s, chat 12.2 t/s (13.0-13.1 in the A/B of
2026-12-02; decode does not depend on the chunk size), 11.4 / 10.3 t/s at 6.4k / 14k tokens (prompts 93.8 / 82.7
t/s), edit 12.1 t/s, a 34300-token prompt 62.6 t/s, peak 1943 MiB.

1088-token chunks hold 46 % more context than the 24576 tokens before (and 35 % more than 2176 with the patch), for
prompts of several chunks ~9 % slower (6.4k tokens: 93 instead of 101-103 t/s) and the same generation; a prompt of
one chunk is now 1088 tokens instead of 2176. The configuration takes the context, as before; the 2176- and
3264-token chunks are alternatives in [`config-qwen3.6-35b-a3b.yaml`](config-qwen3.6-35b-a3b.yaml) (26624 and
16384 tokens). Without the patch (an image built before it), the peak is ~20 MiB higher.

## Images, audio and video (2026-12-02)

E2B's vision and audio towers (0.47B parameters, 0.9 GiB in 16 bits) do not fit next to the model on the GPU, so the
configuration was text only (`language-model-only`). Now they run on the CPU in FP32, with the generic image's
`GEMMA4_VISION_DEVICE=cpu` ([`../agx_ai/vllm/patches/cpu_vision_gemma4.py`](../agx_ai/vllm/patches/cpu_vision_gemma4.py)
and `gemma4_mm.py` in [`../vllm/v0.34.patch`](../vllm/v0.34.patch), new): transformers' towers, the same modules that
vLLM runs on the GPU, are built on the CPU, compute there through vLLM's own encode code, and only their output goes
to the GPU, to the embedders. The image now also has vLLM's `audio` extra (av, scipy, soundfile, soxr), which the
official image has; without it, audio requests failed ("Please install vllm[audio]").

Tests (`mmtest.py`-style requests, temperature 0, without thinking):

| Input | Time | Prompt tokens | Answer |
|---|---|---|---|
| Image 640x480, a red and a blue rectangle | 10.7-11.2 s | 289 | Colours right, positions only "horizontally" (they are diagonal) |
| Image 1280x960 (`bench_http.py --tests image`) | 10.6 s prompt, 11.6 s in all | 284 | |
| Speech, 1.4 s ("Front center") | 0.6-0.7 s | 52 | "front center" |
| Music, 30 s | 6.4-6.9 s | 768 | A plausible description |
| Video, 4 s: red, then blue (6 frames) | 13.4 s | 456 | Red at 00:00, blue at 00:03 (correct) |

The vision tower's threads (`GEMMA4_VISION_THREADS`), 1280x960 image: **4: 10.6 s**, 8: 11.4 s, 2: 15.5 s.

Against the text-only configuration (same image, alternating, two rounds each):

| | Text only | With the towers on the CPU |
|---|---|---|
| Chat | 34.2-34.5 t/s | 34.3-34.6 t/s |
| Generation at 6.4k / 16k tokens | 27.2-27.3 / 20.9-21.1 t/s | 27.1-27.2 / 21.0 t/s |
| Prompt processing at 4k / 6.4k / 16k tokens | 688-692 / 544-546 / 362-367 t/s | 641-648 / 542-547 / 362-364 t/s |
| 64000-token prompt | | 142 t/s |
| KV cache, peak VRAM | 88275 tokens, 1923 MiB | 88275 tokens, 1921 MiB (also with the 64k prompt) |
| RAM (the container's anonymous memory) | 6.4 GB | 10.1 GB |

- **No VRAM and the same speed**, except ~0.4 s more for a 4k-token request (the 4k prompt test; the longer prompts
  do not show it), probably vLLM's multimodal input processing, which text requests also go through.
- 30 s of audio (768 tokens) worked with prefill chunks of 512 tokens. A video is limited to 6 frames, as Gemma 4
  needs it in one chunk (~78 tokens per frame).
- llama.cpp ([`../llama-cpp-t480`](../llama-cpp-t480/README.md)) runs E2B's vision encoder on the CPU too
  (`no-mmproj-offload`; its image time was not measured).

### The towers on the GPU with their weights in RAM (2026-12-03, rejected)

The alternative to the CPU: the towers on the GPU (`GEMMA4_VISION_DEVICE=gpu`) in FP16 with their weights in pinned
RAM (`vision_tower` and `audio_tower` in `cpu-offload-params` with the UVA backend, as on the T550), and
`VLLM_ENCODER_EMPTY_CACHE=1` to give their activations back after each encode. On Pascal, the first image failed
first: vLLM's fused input normalization (`mm_input_norm.py`, a Triton kernel) loads and stores with `evict_first`,
which needs sm_70 or newer, so [`../vllm/v0.34.patch`](../vllm/v0.34.patch) now uses its PyTorch reference below sm_70.
Then (same requests, temperature 0, the same answers):

| | Towers on the GPU, weights in RAM | **Towers on the CPU (the configuration)** |
|---|---|---|
| Image 640x480 | 28.5-28.9 s | **9.1-9.5 s** |
| Music, 30 s | 8.6 s | **5.4 s** |
| Video, 6 frames | 24.0 s | **11.9 s** |
| Speech, 1.4 s | 1.3 s | 0.6 s |
| Peak VRAM | 1967 MiB | **1923 MiB** |
| RAM (`docker stats`) | 10.8 GiB | 11.6 GiB |

The MX150 computes FP16 at 1/64 of its FP32 rate, so the towers in FP16 are 2-3 times slower than on the four CPU
cores in FP32, and their activations take 44 MiB more VRAM, which the 1923 MiB peak does not have to spare. They save
only ~0.8 GiB of RAM. FP32 towers on the GPU were not tried: the attention over the ~2500 patches of an image alone
would take ~300 MB in FP32, and the weights in RAM would cross PCIe once per GEMM tile.

## Fast prefill of the KV-shared layers (2026-12-02)

**Why llama.cpp processed E2B's prompts 2.1-2.5 times as fast.** Split into a part per token and a part that grows
with the context (the benchmarks' prompts of 4k-32k tokens), vLLM took ~2.7 ms per prompt token plus ~0.37 ms per
1k tokens of context, llama.cpp ~1.1 ms plus ~0.21 ms. E2B's linear layers need ~1.88 G multiply-adds per token;
at vLLM's 2.0 TOPS that alone is 1.9 ms, so llama.cpp would have needed 3.4+ TOPS of the MX150's ~5.4 for the
same work. It does less work instead: the last 20 of E2B's 35 layers (`num_kv_shared_layers`) read the KV cache of
earlier layers and write none of their own, so in a prefill only the token that is sampled needs them, and
llama.cpp drops the other prompt tokens before the first of them (`prune_shared` in `src/models/gemma4.cpp`). These
layers hold ~68 % of the linear layers' work (their MLPs are double-wide, 12288) and 4 of the 7 full-attention
layers. (Nsight Systems 2025.3 records no kernels on Pascal, so neither engine could be traced.)

vLLM has the same optimization (`kv-sharing-fast-prefill`, YOCO-style; Gemma 4's model splits into a self-decoder
for all tokens and a cross-decoder for the tokens that need logits), off by default. It refuses it with speculative
decoding that uses the target's hidden states, which includes Gemma 4's MTP. But Gemma 4's drafter is Q-only: it
reads the target's KV cache and writes none, and after a prefill it uses only the hidden state of each request's
last token, a logits position, which the cross-decoder computes exactly (verification steps compute all of their
tokens). So `v0.34.patch` allows the combination for Gemma 4's MTP.

Without MTP (the drafter's prompt pass is not needed then):

| E2B, no MTP | Regular prefill (2026-11-30) | Fast prefill |
|---|---|---|
| Prompt of 4096 tokens | ~280 t/s | **788 t/s** |
| Prompt processing at 6.4k / 16k / 32k tokens | 234 / 158 / ~110 t/s | **622 / 423 / 280 t/s** |
| Generation at 6.4k / 16k / 32k tokens | 22.0 / 18.7 / - t/s | 21.6 / 18.2 / 14.3 t/s |
| Peak VRAM | | 1805 MiB |

With MTP 2 (the configuration), alternating in the same thermal state (the laptop was warmer than in the earlier
measurements, so both are below the summary table's generation numbers):

| E2B, MTP 2 | Regular prefill (2 runs) | Fast prefill (2 runs) |
|---|---|---|
| Prompt of 4096 tokens | 240-250 t/s | **642-645 t/s** (677 t/s in an earlier, cooler run) |
| Prompt processing at 6.4k / 16k tokens | 196-197 / 146-149 t/s | **472-489 / 345-347 t/s** |
| Edit: prompt of 2.4k tokens | 220-233 t/s | **578-613 t/s** |
| Chat | 30.7-31.0 t/s | 31.1-31.2 t/s |
| Generation at 6.4k / 16k tokens | 25.1-25.5 / 19.8 t/s | 24.9-25.1 / 19.7-19.8 t/s |
| Edit: generation | 40.9-41.1 t/s | 40.5-41.0 t/s |
| Draft acceptance (chat, 6.4k, 16k, edit) | 47.5 / 46.1 / 41.9 / 94.3 % | the same |
| Peak VRAM | 1919 MiB | 1923 MiB |

- **Prompt processing 2.4-2.6 times as fast**, as fast as llama.cpp ([below](#vllm-or-llamacpp-2026-11-30-to-2026-12-03)); 32k tokens 241 t/s
  (112-115 before), 64000 tokens 144 t/s (70 before), with a peak of 1919 MiB (the same as before) and the same KV
  cache (88275 tokens).
- **Generation and the drafts are unchanged:** the identical draft acceptance shows that the drafter gets the same
  hidden states.
- **The drafter's pass over the prompt** cost ~15 % of the shorter prefill (788 vs. 677 t/s for 4096 tokens without
  and with MTP): the Q-only drafter still ran over all prompt tokens, although only the last one is used. Since
  2026-12-03 it runs only there ([below](#the-drafters-prompt-pass-2026-12-03)).
- **Quality** (without MTP, `quality_http --tests retrieval --depth 4000 12000 --logprobs 20`, against the regular
  prefill with the same chunks): retrieval answers identical (88/88, 79/88 correct), mean KLD 2.5e-5 (99 %: 0.00087),
  no changed top tokens. The cross-decoder's attention runs the general kernel for fewer queries, so the results are
  not bit-identical, but the difference is a sixth of the int4 lm_head's (0.00015).
- **Only E2B** of the three models has KV-shared layers (26B-A4B and Qwen3.6-35B-A3B have none).

### The drafter's prompt pass (2026-12-03)

vLLM ran Gemma 4's MTP drafter over every prompt chunk: over each chunk that drafts nothing (all but the prompt's
last) only "to keep the drafter KV in sync", and over the whole last chunk to sample from its last token. The Gemma 4
drafter is Q-only: it writes no KV cache, and of a chunk only the last token's output is used. `v0.34.patch`
(`v1/worker/gpu/spec_decode/gemma4/speculator.py`) now skips the drafter for the chunks that draft nothing and runs
it for the last chunk on each request's last token alone, as one decode step over the target's KV cache
(`VLLM_GEMMA4_MTP_FULL_PREFILL=1` restores vLLM's behaviour). A first version only did the latter and gained nothing
measurable, as the chunks before the last were the cost.

| E2B, MTP 2, towers on the CPU (alternating, 2 runs each) | Drafter over all prompt tokens | Last token only |
|---|---|---|
| Prompt of 4096 tokens | 629-633 t/s | **658-691 t/s** |
| Prompt processing at 6.4k / 16k tokens | 528-536 / 359-361 t/s | **578-580 / 399-401 t/s** |
| Edit: prompt of 2.4k tokens | 655-668 t/s | **701-713 t/s** |
| Chat, generation at 6.4k / 16k, edit | 34.3 / 27.0-27.1 / 20.9-21.0 / 44.3-44.9 t/s | 34.3 / 27.1-27.2 / 20.7-21.0 / 44.8 t/s |
| Draft acceptance (chat, 6.4k, 16k, edit) | 47.5 / 46.1 / 41.9 / 94.3 % | the same |
| Peak VRAM | 1921 MiB | 1921 MiB |

Prompts 4-11 % faster (the more chunks, the more), generation and drafts unchanged (identical acceptance: the drafter gets the same hidden state
and sees the same KV cache), images and audio as before. Re-measured with long prompts in the image of 2026-12-03:
32000 tokens 271 instead of 241 t/s, 64000 tokens 164 instead of 142-144 t/s (+13-15 %, 125 chunks of 512 tokens),
generation at 32k tokens 16.3 t/s, peak VRAM 1923 MiB.

### Draft tokens (2026-12-03)

`num_speculative_tokens` 1, 2 and 3 (with CUDA graphs for 1 + the drafts), alternating, two rounds each, the image of
2026-12-03 (`--tests prompt chat depth edit --prompt-tokens 4096 --depth 6400 16000 --repeat 2`):

| E2B, towers on the CPU | MTP 1 | **MTP 2 (the configuration)** | MTP 3 |
|---|---|---|---|
| Chat | 35.6-35.8 t/s (median 34.8-35.2) | 34.2-35.2 t/s (median 33.5-34.6) | 34.7-35.1 t/s (median 33.3-33.7) |
| Generation at 6.4k tokens | 28.1-28.2 t/s | 27.4-28.2 t/s | 27.3-27.5 t/s |
| Generation at 16k tokens | 22.4-22.9 t/s | 21.2-21.7 t/s | 21.5-21.7 t/s |
| Edit (2.4k tokens of code copied with a change) | 37.9-38.4 t/s | 45.2-45.8 t/s | **51.7-52.2 t/s** |
| Draft acceptance (chat, 6.4k, 16k, edit) | 61 / 58 / 58 / 96 % | 48 / 46 / 42 / 94 % | 41 / 39 / 38 / 92 % |
| Prompt processing at 4k / 6.4k / 16k tokens | 725-785 / 604-611 / 406-421 t/s | 720-721 / 583-619 / 408-422 t/s | 694-737 / 585-613 / 409-417 t/s |
| KV cache, peak VRAM | 88275 tokens, 1923 MiB | 88275 tokens, 1921 MiB | 88275 tokens, 1923 MiB |

- Each draft token makes the drafting and the verification step longer. In prose, the second and third ones are
  accepted too rarely to pay for that; with copied code (the edit test, 92-96 % accepted), each one does.
- **MTP 2 stays** as the one within ~2 % of the best in every test. The other two are in
  [`config-gemma-4-e2b-qat.yaml`](config-gemma-4-e2b-qat.yaml) as commented-out alternatives: **MTP 1** for chat and
  long contexts (+2-5 %, edits -17 %), **MTP 3** for editing code (+14 %).
- The prompt speeds of this image are higher than in the table above (720 instead of 658-691 t/s at 4k), within the
  run-to-run spread of this laptop.

## Gemma 4 26B-A4B QAT (2026-11-30 to 2026-12-03)

The configuration of the T550 ([`../vllm-t550`](../vllm-t550/changelog.md#gemma-4-26b-a4b-qat-2026-11-28)) on 2 GB:
the experts (11.2 GiB) and the embedding in pinned RAM; decode computes the 8 selected experts of each layer on the
CPU straight from RAM (`VLLM_DP4A_CPU_MOE=1`, AVX2), prefill copies the experts of each layer to the GPU over PCIe
3.0 x4 for the dp4a MoE GEMM.

### Settings (2026-11-30)

| Variant | Generation | Chat | Gen. 6.4k | Prompt processing | Peak VRAM |
|---|---|---|---|---|---|
| 4 CPU expert threads (the configuration) | 10.6-11.2 t/s | **10.1-10.2 t/s** | 8.6 t/s | 74.6 t/s (4k), 68-69 t/s (6.4k), 61.5 t/s (14.8k) | 1933 MiB |
| 6 threads | 10.7 t/s | 9.8 t/s | 8.7 t/s | 68 t/s (6.4k) | |
| 8 threads (all hardware threads) | 10.4 t/s | 9.3 t/s | 8.1 t/s | 68 t/s (6.4k) | |

- **4 CPU threads**, one per core, generate fastest; vLLM's own threads need the rest.
- **Context**: 350 MB of int8 KV cache hold 16966 tokens: the 25 sliding-window layers reserve their window and one
  prefill chunk (~165 MB), the 5 full-attention layers take ~8 KB per token. 330 MB held 15488 tokens. The peak is
  1933 MiB with a 14800-token prompt, 64 MiB below the 1997 MiB of the GPU.
- **Prefill chunks of 512 tokens and no async scheduling**: each prefill chunk copies all experts over PCIe (11.2 GiB,
  ~3.5 s), so larger chunks would process prompts faster, but each sliding-window layer reserves one chunk (two with
  async scheduling) of KV cache, which costs context: ~55 MB, ~6.5k tokens, per 512 tokens.
- RAM: 16.1 GiB for the container, of which 12.4 GiB are the pinned experts and embedding.

### Images (2026-12-03)

The checkpoint has the vision tower (it was text only: `language-model-only`, as the tower does not fit on the GPU).
With E2B's CPU towers (`GEMMA4_VISION_DEVICE=cpu`, FP32, 4 threads, [above](#images-audio-and-video-2026-12-02)) and
`limit-mm-per-prompt` / `skip-mm-profiling` instead of `language-model-only`, in the same session as the text-only
configuration:

| | Text only (the configuration) | Vision tower on the CPU |
|---|---|---|
| Generation / chat / generation at 6.4k tokens | 10.2 / 9.3 / 7.9 t/s | 9.7 / 9.1 / 8.0 t/s |
| Prompt processing, 14.8k tokens | 63.7 t/s | 64.1 t/s |
| Image 1280x960 (288 tokens) / 640x480 (293 tokens) | | 42.4 s / 45-48 s |
| KV cache, peak VRAM | 16966 tokens, 1941 MiB | 16966 tokens, 1941 MiB |
| RAM (`docker stats`, with the 4 GiB of CPU KV cache) | 19.6 GiB after the benchmark | 21.0 GiB after one image, **26.3 GiB** after the benchmark (3 more images) |

- The same VRAM, context and text speed (these runs were slower than those of 2026-11-30 for both, as the laptop
  swapped), and the answers were right (a red rectangle upper left, a blue square lower right).
- But up to **6.7 GiB more RAM**: 26.3 GiB of the 31 GiB, and the laptop swapped next to its desktop session. Images take
  ~4 times as long as with E2B.
- No video: Gemma 4 needs a video in one prefill chunk, and vLLM samples 6 frames of 168 tokens for this model
  (1008 tokens) whatever `num_frames` the limit gives, more than the 512-token chunks.
- So the configuration stays text only, with images (`"video": 0`) as a commented-out alternative in
  [`config-gemma-4-26b-a4b-qat.yaml`](config-gemma-4-26b-a4b-qat.yaml). For images on this laptop, E2B is the better
  choice (10.6 s per image, 3.5 GiB of RAM for its towers).

### Async scheduling (2026-12-03)

With async scheduling, vLLM schedules the next step while the GPU computes the current one, but each sliding-window
layer reserves two prefill chunks of KV cache instead of one. Alternating, in the same session:

| | **No async scheduling (the configuration)** | Async scheduling |
|---|---|---|
| KV cache in 350 MB, `max-model-len` | **16966 tokens, 16384** | 10188 tokens, 9216 |
| Generation / chat / generation at 6.4k tokens | 10.1-10.2 / 9.2-9.3 / 7.9-8.0 t/s | 10.5 / 9.5 / 8.2 t/s |
| Prompt processing, 7.7k tokens | 71.0 t/s | 70.7 t/s |
| Peak VRAM (7.7k-token prompt) | 1941 MiB | 1921 MiB |

Async scheduling generates 2-4 % faster (~8 % on the T550), for 40 % less context. The
configuration keeps the context; async scheduling is a commented-out alternative in the YAML (delete
`no-async-scheduling` and set `max-model-len: 9216`).

## vLLM or llama.cpp? (2026-11-30 to 2026-12-03)

Gemma 4 E2B QAT on the same GPU with llama.cpp b12843 (`server-cuda-b12843`, Unsloth's UD-Q4_K_XL, the per-layer
embedding on the CPU, all other weights on the GPU, flash attention, ubatch 512, 32768 tokens of context):

| | vLLM (this configuration) | llama.cpp, MTP 2 | llama.cpp, no MTP |
|---|---|---|---|
| Chat | **34.0 t/s** | 26.8 t/s | 22.1 t/s |
| Generation at 6.4k / 16k tokens of context | **27.3 / 21.4 t/s** | 22.7 / 19.0 t/s | 19.4 / 17.2 t/s |
| Edit (copying a file with a change) | **44.7 t/s** | 33.3 t/s | 20.4 t/s |
| Prompt processing at 4k / 6.4k / 16k / 30-32k tokens | **658-691 / 578-580 / 399-401** / 241 t/s | 658 / 511 / 344 / 230 t/s | 659 / 517 / 344 / 237 t/s |
| Peak VRAM / context | 1923 MiB / **65536** | 1691 MiB / 32768 | 1595 MiB / 32768 |
| Images, audio, video | all three, towers on the CPU (a 1280x960 image 10.6 s, [above](#images-audio-and-video-2026-12-02)) | images, encoder on the CPU (not measured) | |

vLLM generates 15-30 % faster (its MTP drafter and CUDA graphs) and holds twice the context; both process prompts
about as fast since vLLM's fast prefill of the KV-shared layers (2026-12-02,
[above](#fast-prefill-of-the-kv-shared-layers-2026-12-02)). Until then, llama.cpp processed them 2.1-2.3 times as
fast (vLLM: 287 / 231 / 164 / ~115 t/s), mostly because it skipped the KV-shared layers for the prompt tokens, not
because of its kernels. Conversations that come back after other long prompts are fast with vLLM's CPU KV cache
([below](#cpu-kv-cache-offloading-2026-11-30)).

Qwen3.6-35B-A3B with llama.cpp b12843 on the same laptop ([`../llama-cpp-t480`](../llama-cpp-t480/README.md#qwen36-35b-a3b-2026-12-01):
bartowski's IQ4_XS, FFNs, embedding and output matrices in RAM, ubatch 2048, 24576 tokens of context):

| | vLLM (this configuration) | llama.cpp |
|---|---|---|
| Chat | **13.0-13.1 t/s** ([above](#decode-speed-cpu-kv-cache-huge-pages-and-threads-2026-12-02)) | 7.2 t/s |
| Generation at 6.4k / 14k tokens of context | **11.0 / 9.9 t/s** | 6.8 / 6.6 t/s |
| Edit (copying a file with a change) | **11.9 t/s** | 6.9 t/s |
| Prompt processing at 2.3k / 6.4k / 14k tokens | 94 / 93-94 / 83 t/s (1088-token chunks; 2176: **117 / 100-103 / 92-98 t/s**) | 94 / 98 / 87 t/s |
| Retrieval at 13k tokens | 39/44 | 41/44 |
| Peak VRAM / context | 1943 MiB / **35840** | 1864 MiB / 24576 |

Both run the experts on the CPU for decode and copy them over PCIe for prefill; vLLM's decode is faster with its CPU
kernels and CUDA graphs, and its prefill with its CUDA-core kernels (and larger chunks, if the context is smaller). With Unsloth's
UD-Q4_K_XL (Q8_0 attention), llama.cpp reached only chat 6.5 t/s and 51-54 t/s for prompts.

## Prefill kernels (2026-12-01)

The head-size-512 attention and the dp4a GEMM took 32 % and 46 % of E2B's prefill
([below](#where-the-prefill-time-goes)). Microbenchmarks in a container on the idle GPU (`torch.utils.cpp_extension`,
the kernels against an FP32 reference; synthetic int8 K/V in vLLM's row layout, scattered pages, 8 query heads per KV
head).

**Attention: two blocks per SM.** The general (prefill) variant of
[`../vllm/patches/attn_i8.cu`](../vllm/patches/attn_i8.cu) ran one block of 8 warps per SM, whose three barriers per
16-key tile left the SM idle. Pascal's 96 KiB of shared memory per SM hold two of its blocks (37.4 KiB for head size
512, 45.8 KiB for 256), so it is now compiled for two (at most 128 registers per thread, no spills); GPUs with more
shared memory per block (the T550) keep their variant. The outputs are bit-identical:

| Prefill chunk of 512 tokens | Before | Two blocks per SM |
|---|---|---|
| Head size 512, 4k / 8k / 16k / 32k tokens of context | 111 / 200 / 407 / 818 ms | **88 / 155 / 313 / 630 ms** |
| Head size 256, 512-token window (E2B) | 5.93 ms | **4.56 ms** |
| Head size 256, 1024-token window, 16 query / 8 KV heads (26B-A4B) | 22.2 ms | **17.2 ms** |
| Head size 512, 16 query / 2 KV heads (26B-A4B), 8k | 402 ms | **302 ms** |

In the server (the E2B configuration with CPU KV offloading, `bench_http --tests prompt depth`; two runs with the new
kernel):

| E2B | Before | Two blocks per SM |
|---|---|---|
| Prompt of 4096 tokens | 279 t/s | 286-315 t/s |
| Prompt processing at 6.4k / 16k / 32k tokens | 220 / 150 / 98 t/s | **237-251 / 168-171 / 114-115 t/s** (+8-14 / +12-14 / +16-18 %) |
| Generation at 6.4k / 16k / 32k tokens | 26.5 / 20.2 / 15.1 t/s | **27.7-28.5 / 21.7-22.0 / 16.8-16.9 t/s** |

Generation gains too: the verification of the MTP drafts (3 tokens x 8 heads) runs on the general variant.

| 26B-A4B (with CPU KV offloading) | Before | Two blocks per SM |
|---|---|---|
| Prompt of 4096 tokens | 76.1 t/s | **78.3 t/s** |
| Prompt processing at 6.4k / 14.8k tokens | 69.5 / 60.7 t/s | **72.2 / 64.8 t/s** (+4 / +7 %) |
| Generation at 6.4k / 14.8k tokens | 8.8 / 8.0 t/s | 8.7 / 7.9 t/s (decode is unchanged) |

26B-A4B's prefill is dominated by copying its experts over PCIe, so it gains less. Both models: the same peak memory
(E2B 1908 MiB, 26B-A4B 1906 MiB for the server process), and the outputs of the old and new kernel are bit-identical
(prefill and MTP verification shapes of both models).

Where the time of the head-size-512 kernel goes (8k tokens of context, 155 ms): without P V it took 88 ms, without
Q K^T 115 ms, so P V ~65 ms, Q K^T ~38 ms, and ~50 ms for the K/V tile loads, the softmax and the barriers. Each block
holds only 4 tokens (32 query rows), so it reads all keys of the context for 4 tokens.

Rejected:

- **P V with dp4a** (P with the V scale folded in, as uint8 with a scale per row and tile; V transposed to 4 keys per
  word with byte permutes): 164 instead of 155 ms at 8k, and a larger error (0.95 instead of 0.87 %). The FP32 FMAs of
  P V are not the limit.
- **dp4a GEMM variants** (`bench_gemm`: E2B's and 26B-A4B's shapes with 512 rows; all with the same error):

  | GEMM kernel | TOPS (all shapes) |
  |---|---|
  | The current one: 64 x 64 tile, 4 x 4 outputs per thread, int4 weights unpacked in the inner loop | **2.00-2.04** |
  | Weights unpacked to int8 in shared memory once per tile (no nibble masks or -8 correction in the loop), 4 x 8 outputs per thread | 1.95 |
  | The same, 4 x 4 | 1.76 |
  | Warps over the rows and lanes over the columns (each activation load is a broadcast to the warp), 8 x 4 | 2.04 |
  | The same, 16 x 2 / 8 x 2 / 4 x 2 / 8 x 1 | 1.74 / 2.00 / 1.50 / 1.29 |
  | 8 x 4 with the next stage's loads in flight, 32-bit offsets and a 3-operation int4-to-int8 conversion | 1.86 (spills at 128 registers), 1.80 with one block per SM |
  | 8 x 4 with the integer sum started at the bits of 2^23 + 2^22 (one FADD instead of a quarter-rate I2F) | 1.93 |
  | 8 x 4 without global loads after the first stage (compute only, wrong results) | 2.46 |

  The compute-only ceiling is 2.46 TOPS: per 8 dp4a, each output needs a float conversion and two FP32 operations for
  the scales of the block of 32 (weights and activations), and the global loads cost another ~20 %. The MoE GEMM with
  the weights unpacked in shared memory: w13 6 % slower, w2 15 % faster, ~1 % overall (26B-A4B's shapes, 32 rows per
  expert).

## The Intel iGPU (not used, 2026-12-01)

Measured on 2026-12-01 with the probe of [`../vllm-t550/igpu`](../vllm-t550/igpu/README.md), to see whether the UHD
620 could help any of the three models. Under Linux, none of the T550's obstacles apply: there is no cap on the pinned
memory, a kernel launch takes 37 µs, and the iGPU does not fall asleep between the layers. The limit here is the
package's power budget (25 W sustained, 29 W short term), which the iGPU shares with the CPU cores.

- **Runtime:** Intel's current OpenCL runtime (`intel-opencl-icd` 26.05) no longer supports Gen 9. The last one that
  does, `intel-opencl-icd-legacy` 24.35.30872.45 (Ubuntu 26.04's package; also the newest tag of Intel's legacy
  branch), works on the host and in the probe's container.
- **The iGPU** (`clpeak`): 419 GFLOPS FP32, 801 GFLOPS FP16, 123 GIOPS int32, 367 GIOPS int16, 138 GIOPS int8, and
  25-30 GB/s of the 38.4 GB/s of the DDR4-2400. Gen 9 has no DP4A, so the probe's kernel uses 16-bit multiply-adds
  (`-DNO_DP4A`), which give the CPU reference's results within 3e-7.

**Decode.** One MoE layer of Gemma 4 26B-A4B for one token (8 experts, 26.8 MB of q4_0 weights read from RAM), on the
CPU (the dp4a CPU kernel of the server, 4 threads, `agx_ai/vllm/bench_dp4a_cpu_moe.py`) and on the iGPU (zero-copy
from host memory):

| Per layer | Alone | With the other one running |
|---|---|---|
| CPU, 8 experts | 1.3-1.5 ms (1.8-1.9 ms sustained over 20 s) | 3.2-3.4 ms (4.5 ms sustained), the iGPU computing back to back |
| iGPU, 8 experts | 1.27-1.43 ms of kernels; 1.6 ms per call back to back, 1.8 ms with 1.7 ms pauses (the GPU's part of a decode layer), ~2.0 ms sustained | 2.2-2.5 ms |
| Split, CPU's 5 experts | 0.9-1.0 ms (1.2 ms sustained) | **1.5-1.7 ms (2.2 ms sustained)** |
| Split, iGPU's 3 experts (1.7 ms pauses) | 0.88-0.99 ms | 1.03-1.17 ms |

A layer split between the two thus takes 1.5-2.2 ms, more than the CPU alone (1.3-1.9 ms): while the iGPU computes,
it runs at 700-900 of its 1150 MHz, and the CPU cores fall from 2.1-3.4 to 1.5-1.6 GHz. Both together read only ~17
GB/s sustained, less than the RAM gives, so the power budget sets the limit, not the RAM. The iGPU also has a fixed
cost of ~0.35 ms per call (its 3 experts took half the time of all 8), which would weigh more in Qwen3.6-35B-A3B's
smaller layers (0.7-0.8 ms on the CPU, 40 layers).

**Prefill** (not measured, estimated): the GPU copies the experts over PCIe, so the iGPU could only take a share of
them, computed in place. Without DP4A, its peak of ~180 G 16-bit multiply-adds per second (at 1150 MHz; 700-900 MHz
under load) would give each 512-token chunk of 26B-A4B a share like the CPU's, which already takes one in these chunks
and would lose its power to the iGPU. Each of Qwen's 3264-token chunks uses every weight ~100 times, so even an
iGPU at half of its peak would take ~10 % of the experts, ~5 % of the prefill, at the cost of a batched OpenCL MoE
GEMM, a third share in the balance of `dp4a_w4a8_cpu.cpp`, and the OpenCL runtime and `/dev/dri` in the container.

**E2B** runs entirely on the MX150, which beats the iGPU in compute and in memory bandwidth (48 GB/s), and a handoff
between them in every layer would cost more than the iGPU could give.

So the iGPU is not used. It still helps by driving the display, which leaves all of the MX150's memory to vLLM.

## CPU KV-cache offloading (2026-11-30)

Prompt processing is slow on this GPU, so a conversation that other prompts have pushed out of the GPU's KV cache
(an agent resumed after others have worked on the server) took a minute or more to process again. With
`kv-offloading-size` and `kv-offloading-backend: native`, vLLM keeps the evicted prefix-cache blocks in pinned RAM
and loads them back ([`../agx_ai/benchmark/vllm/prefix_return.py`](../agx_ai/benchmark/vllm/prefix_return.py): the
conversation, the same again, other prompts that evict it, the conversation again; greedy answers compared with the
first):

| Model | Conversation | Evicted by | Cold | Again (GPU cache) | After eviction (CPU cache) | Same answer | Loaded |
|---|---|---|---|---|---|---|---|
| E2B | 12027 tokens | 2 x 50000 tokens | 62.3 s | 0.56 s | **0.67 s** | yes | 40 MB (3.3 KB per token) |
| 26B-A4B | 6031 tokens | 2 x 12000 tokens | 83.9 s | 2.37 s | **2.42 s** | yes | 169 MB (28 KB per token) |

- **No cost on the GPU or in prefill speed**: the startup memory and the KV cache size were unchanged (88275 and
  16966 tokens), and the cold prompts ran at the usual speed (E2B 193 t/s for 12k tokens, 26B-A4B 72 t/s for 6k).
  The Gemma 4 offloading fix of `v0.34.patch` (MTP drafter and sliding-window groups) works here too.
- **Size**: 2 GiB for E2B (~650k tokens) and 4 GiB for 26B-A4B (~150k tokens), a few full-context conversations each.
  The region is a shared-memory file (`/dev/shm`, 4.29 GB for 4 GiB), on top of the RAM in the summary table.
- 26B-A4B returns in 2.4 s rather than 0.7 s because the last, partial block of the prompt and the first token run
  through all experts (copied over PCIe), like the GPU-cache hit.

## vLLM on Pascal (2026-11-30)

(The image has vLLM v0.35.0 since 2026-12-11, [above](#vllm-v0350-2026-12-11-to-2026-12-14); the reasons are the same.) The latest official
release then (v0.34.0) cannot run on Pascal: its wheels and images are built with CUDA 13
(`libcudart.so.13`), which can no longer compile for Pascal, and its PyTorch (2.14.0+cu130) has kernels only for
sm_75 and newer (`no kernel image is available for execution on the device` on the MX150). The
[installation guide](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) offers no CUDA 12 wheels for
v0.34.0 either. So the [Dockerfile](Dockerfile) builds it:

- **PyTorch 2.14.0 (the version that vLLM v0.34.0 requires) from the CUDA 12.6 index**, whose kernels include sm_60
  (which runs on sm_61). cuBLAS FP16 GEMMs compute in FP32 on Pascal (1.06 TFLOPS for 2048 x 2048 x 2048, FP32
  0.95), so PyTorch's own FP16 operations are not slowed down by Pascal's FP16 rate.
- **vLLM v0.34.0 from its release source with CUDA 12.6 for sm_61**: its CMakeLists.txt accepts only 7.0 and newer
  with CUDA < 12.8, so 6.0 and 6.1 are added; the kernels for newer GPUs (Marlin, CUTLASS, FlashAttention, FP8, ...)
  are left out by vLLM's own per-kernel checks. Two kernel files use sm_70+ instructions unconditionally
  ([pascal.patch](pascal.patch)): the acquire/release accesses of decode context parallelism (multi-GPU, never used
  here) and the 16-bit `atomicAdd` of the `moe_wna16` GEMM. The CUDA 12 variants of `nvidia-cutlass-dsl` and
  `humming-kernels` replace the CUDA 13 ones. The build took ~1.8 h on this laptop (4 jobs) and 85 min on GitHub's
  runner, 64 min of it for the FlashAttention 3 kernels that only Hopper GPUs use (for sm_61 they have no GPU code at
  all), so `_vllm_fa3_C` is left out of the build since 2026-12-03 (vLLM imports it in a `try` block).
- **Triton 3.8 works on sm_61, but its atomics did not compile**: Triton puts a memory-order qualifier (`acq_rel` by
  default) on every atomic, which PTX supports only from sm_70 on (`Feature '.acq_rel' requires .target sm_70 or
  higher`), so any vLLM Triton kernel with atomics failed (e.g. the penalties of the sampler).
  [triton-pascal.patch](triton-pascal.patch) rewrites them in the PTX for sm_6x: plain atomics (and volatile loads and
  stores) with `membar` fences before (release) and after (acquire) them. Checked with `atomic_add`, `or`, `max`,
  `cas` and `xchg`.
- **No `torch.compile`**: PyTorch's compiler (Inductor) does not support GPUs older than sm_70. The configuration
  uses `"mode": 0` (no compilation) with CUDA graphs for the decode steps (`FULL_DECODE_ONLY`).
- **vLLM refused the compressed-tensors checkpoints** (minimum capability 7.0, and 7.5 for the W4A16 scheme, which
  only Marlin needs). `v0.34.patch` lowers both to 6.0, as the kernel is chosen by vLLM's kernel selection, which
  checks each kernel's own minimum (dp4a sm_61, exllama sm_60, Marlin sm_75).

The smoke test with Qwen3-0.6B in FP16 (no patches needed): 28.0 t/s generation (the memory bandwidth for its 1.2 GB
of weights), prompt processing 486 t/s.

### The kernels of the generic image on Pascal

The CUDA-core kernels of `v0.34.patch` (written for the T550, Turing without tensor cores) compile for the detected GPU
and use `dp4a`, which Pascal (sm_61) has. Two changes for Pascal, both in
[`../vllm/patches/attn_i8.cu`](../vllm/patches/attn_i8.cu) and inactive on newer GPUs:

- **P V in FP32 instead of half2**: the GeForce Pascal GPUs run FP16 arithmetic at 1/64 of the FP32 rate. The
  prefill attention of a head-size-512 layer (512 queries over 2048 keys, 8 query heads per KV head): 54.7 instead of
  435.8 ms; head size 256 with a 512-token window: 6.2 instead of 66.3 ms.
- **Tiles of 16 keys for head size 512** when the GPU has less shared memory per block than the 55.75 KiB of the
  32-key tiles (Pascal: 48 KiB): 37.4 KiB.

Both were checked against an FP32 reference (relative error 0.7-0.8 %, from the int8 Q, as before). The dp4a GEMM
only stores half2 and computes in FP32, so it needed no change.

### Memory: what had to move off the GPU

E2B's weights are 1.19 GiB on the GPU, but loading needed more than the 1.88 GiB free at first:

1. **The PLE was created on the GPU** (2.2 GiB in int8) and only then offloaded. `v0.34.patch` now creates the
   embeddings that `cpu-offload-params` lists directly in pinned host memory when the UVA backend is used
   (`creates_on_host` of the offloader), so they never touch the GPU.
2. **The int8 lm_head (exllama)** needs 2-3 times its 384 MiB on the GPU while its weights are repacked and split
   into column chunks, and its kernel computes in FP16. The int4 lm_head runs on the dp4a kernel instead and takes
   half the memory ([below](#lm_head)).
3. **The RoPE tables** had one row per position for all 131072 positions of Gemma 4 (140 MiB), and the MTP drafter
   computed its own in FP32 (256 MiB at once), which ran out of memory; `hf-overrides` does not reach the drafter.
   `v0.34.patch` now caps the tables of the plain RoPE types (and Gemma 4's proportional one) at `max-model-len`.
4. **The drafter's lm_head** (262144 x 256, 128 MiB) is in pinned RAM (`lm_head` in `cpu-offload-params`, which only
   the drafter passes to the offloader): it uses only the rows of the 32 selected token clusters (~4096 rows) per
   draft step, so this cost ~3 % of the generation speed (chat 33.9 vs. 35.1 t/s, 26.4 vs. 27.4 t/s at 6.4k tokens,
   within the noise) for 140 MiB less peak memory, ~35k tokens of context.

### lm_head

Retrieval at 4k and 12k tokens (`quality_http --tests retrieval --depth 4000 12000`, no MTP), the int4 lm_head against
the int8 one (the reference, which ran with the MLPs in pinned RAM to load at all):

| lm_head | Retrieval | Mean KLD | 99 % KLD | Changed top tokens |
|---|---|---|---|---|
| int8 (reference) | 78/88 | - | - | - |
| int4 | 79/88 | 0.00015 | 0.0027 | 1 of 599 |
| int4, prefill chunks of 512 instead of 1024 (noise floor) | 79/88 | 0.0 | 0.0 | 0 |

The noise floor is exactly zero (the prefill chunk size does not change the numerics here), so the int4 lm_head is a
measurable but very small change; the retrieval answers differ in 1 of 88.

### Settings

Measured with `bench_http` (single requests, chat = 6 requests of up to 512 tokens):

| Variant | Chat | Gen. 6.4k | Prompt processing | Peak VRAM | Context |
|---|---|---|---|---|---|
| No MTP, prefill chunks of 1024, 150 MB of KV | 25.6 t/s | 22.0 t/s | 232 t/s (8k), 111 t/s (30k) | 1859 MiB (1699 with the RoPE cap) | 32768 |
| MTP 2 (drafter on the GPU) | 35.1 t/s | 27.4 t/s | 106 t/s (30k) | 1937 MiB | 32768 |
| MTP 2, drafter lm_head in RAM | 33.9 t/s | 26.4 t/s | 106 t/s (30k) | 1797 MiB | 32768 |
| ... prefill chunks of 512 | 33.8 t/s | - | 104 t/s (30k) | 1737 MiB | 32768 (40.5k tokens in 150 MB) |
| ... prefill chunks of 2048 | - | - | - | - | did not fit in 150 MB of KV |
| **... 300 MB of KV (final)** | **33.8 t/s** | **26.3 t/s** | 217 t/s (6.4k), 60 t/s (64k) | 1917 MiB | **65536** (88k tokens in 300 MB) |

- **MTP 2** pays off on Pascal too: +32 % chat, +20 % at 6.4k tokens (acceptance ~47 %).
- **Prefill chunks of 512 tokens**: as fast as 1024, 60 MiB less peak memory, and the sliding-window layers reserve
  less KV cache.
- **Context**: the final configuration peaks at 1917 MiB with a 64000-token prompt, 80 MiB below the 1997 MiB of the
  GPU, which drives no display. The RoPE tables grow with `max-model-len` too (~1.6 MiB per 1k tokens).
- **CUDA graphs** for 1-3 tokens (one token plus up to two drafts).

### Where the prefill time goes

The torch profiler over a 6080-token prompt (12 chunks of 512 tokens, 24.8 s of GPU time):

| Kernel | Time | Share |
|---|---|---|
| dp4a GEMM (linear layers) | 11.5 s | 46 % |
| CUDA-core attention, head size 512 (7 full-attention layers, 16-key tiles) | 7.95 s | 32 % |
| CUDA-core attention, head size 256 (sliding window) | 2.26 s | 9 % |
| Quantization of the activations to int8 | 0.75 s | 3 % |
| Embedding and PLE lookups in pinned RAM (dequantizing gather) | 0.72 s | 3 % |
| Everything else (norms, activations, RoPE, sampling) | ~1.6 s | 7 % |

The dp4a GEMM reaches 1.7-2.2 TOPS for E2B's shapes with 512 rows, of the ~5.4 TOPS of `dp4a` on the MX150 (384
cores at the 1.67-1.80 GHz it runs at under load); the head-size-512 attention ~0.3 TFLOPS. llama.cpp's kernels do
better on this GPU ([above](#vllm-or-llamacpp-2026-11-30-to-2026-12-03)). Replacing the GEMM's int-to-float conversion (a quarter-rate
instruction on Pascal) by an exact integer add and float subtraction made it ~4 % slower, so it is not the
bottleneck. The attention became 1.3 times as fast since ([above](#prefill-kernels-2026-12-01)).

## Commands of the earlier experiments

With the test server and the benchmarks of the README's [commands](README.md#commands).

Test server and benchmarks (stop the production container first):

```sh
CACHE_VOLUME=vllm-t480_vllm-cache DOCKER_ARGS="-e HF_HUB_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e TRITON_CACHE_DIR=/root/.cache/vllm/triton -e TORCH_EXTENSIONS_DIR=/root/.cache/vllm/torch_extensions \
    -e VLLM_DP4A_W4A8=1 -e VLLM_CUDA_CORE_ATTN=1 -e VLLM_DISABLED_KERNELS=MarlinLinearKernel \
    -e VLLM_EXLLAMA_MAX_SCRATCH_MB=128 -e VLLM_EXLLAMA_ROW_CHUNK=50 \
    -e GEMMA4_VISION_DEVICE=cpu -e GEMMA4_VISION_THREADS=4" \
    uv run -m agx_ai.benchmark.vllm.test_server ghcr.io/agenttix/agx-ai/vllm-pascal:latest \
    vllm-t480/config-gemma-4-e2b-qat.yaml llama-cpp/llama-cpp.env
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth edit --depth 6400 16000 32000 --prompt-tokens 64000 --timeout 3600 \
    --server-config vllm-t480/config-gemma-4-e2b-qat.yaml
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env \
    --tests retrieval --depth 4000 12000 --label "..."
```

E2B's draft tokens: `--tests prompt chat depth edit --prompt-tokens 4096 --depth 6400 16000 --repeat 2` with the
alternatives of its YAML; the towers on the GPU: `-e GEMMA4_VISION_DEVICE=gpu -e VLLM_ENCODER_EMPTY_CACHE=1` and
`vision_tower, audio_tower` in `cpu-offload-params`.

Qwen4-35B-A3B, also with `-e VLLM_DP4A_CPU_MOE=1 -e VLLM_GDN_RECURRENT_PREFILL=1 -e
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=16` (the context in RAM: `--depth 6400 32000 100000 --prompt-tokens 129500`, ~1.5 h):

```sh
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth edit --depth 6400 32000 --prompt-tokens 6700 --timeout 7200 \
    --server-config vllm-t480/config-qwen4-35b-a3b.yaml
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env \
    --tests retrieval --depth 6000 60000 --logprobs 20 --timeout 7200 --label "..." \
    --reference "vLLM Qwen4 Pascal: int4 hyper-connections, chunks 512"
```

Qwen3.6-35B-A3B needs the CPU experts and the recurrent Gated DeltaNet prefill too (add
`-e VLLM_DP4A_CPU_MOE=1 -e VLLM_GDN_RECURRENT_PREFILL=1` to `DOCKER_ARGS`):

```sh
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth edit --depth 6400 14000 --prompt-tokens 34300 --timeout 3600 \
    --server-config vllm-t480/config-qwen3.6-35b-a3b.yaml
uv run -m agx_ai.benchmark.vllm.prefix_return --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env \
    --tokens 8000 --evict 2 --evict-tokens 7000
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env \
    --tests retrieval --depth 12000 --label "..."
```

Qwen4-35B-A3B (`-e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=16` as well):

```sh
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth edit --depth 6400 --prompt-tokens 6700 --repeat 2 \
    --server-config vllm-t480/config-qwen4-35b-a3b.yaml
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env \
    --tests retrieval --depth 6000 --logprobs 20 --label "..." --reference "..."
```

The quality reference used a copy of the checkpoint with the GPTQ checkpoint's BF16 hyper-connection tensors and
`attn_hyper_connection, mlp_hyper_connection` in `cpu-offload-params`.

Qwen4-35B-A3B with MTP (2026-12-06): the drafter added to the converted checkpoint, then a copy of the YAML with
`kv-cache-memory-bytes: 1900000000`, `"cudagraph_capture_sizes": [1, 2]` and `speculative-config: {"method": "mtp",
"num_speculative_tokens": 1}` (the GPU copy of the Gated DeltaNet states turns itself off with speculative decoding):

```sh
docker run --rm --gpus all -v ~/.cache/vllm-models:/models -v $PWD:/work -w /work -e PYTHONPATH=/work \
    --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-pascal:latest -m agx_ai.vllm.convert_qwen4_gptq_dp4a --mtp \
    processreap/Qwen4-35B-A3B-W4A16 /models/Qwen4-35B-A3B-int4-g32
```

The alternatives of 2026-12-06: `additional-config: {"kv_cache_host": true, "gdn_state_cache": false}` (no GPU copy
of the states), `-e VLLM_QSA_CUDA_CORE=0` (vLLM's Triton QSA kernel), `-e VLLM_QSA_STAGE_MAX_MB=0` (the pages read
from RAM), `-e VLLM_DP4A_CPU_MOE_THREADS=3` or `6`.

A checkpoint converted before 2026-12-11 gets the int4 PLE and indexer projections with `--update` (the repository
argument is not used; the five shards with them are rewritten one at a time):

```sh
docker run --rm --gpus all -v ~/.cache/vllm-models:/models -v $PWD:/work -w /work -e PYTHONPATH=/work \
    --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-pascal:latest -m agx_ai.vllm.convert_qwen4_gptq_dp4a --update \
    - /models/Qwen4-35B-A3B-int4-g32
```
