# Changelog

The changes of this configuration with their measurements, newest first (sections of several days by their last
date, and within a section oldest first). The current configuration is in [`README.md`](README.md).

## vLLM v0.36.0 and 4352-token prefill chunks (2026-12-29)

The image [`v0.36`](../vllm/README.md) (vLLM v0.36.0, still PyTorch 2.14.0), in turn with v0.35.0, at 30 W. In t/s; Gemma 4: chat with 6
prompts once or three times per server.

| | E4B v0.36.0 | v0.35.0 | E2B v0.36.0 | v0.35.0 | 26B-A4B v0.36.0 | v0.35.0 |
|---|---|---|---|---|---|---|
| Chat | 55.0 / 54.1 | 53.9 | 81.5 / 83.4 | 80.0 | 16.9 | 15.9 |
| Prompt of 4096 tokens | 743 / 729 | 766 | 2787 / 2846 | 2633 | 388 | 401 |
| 16k tokens: prompt / generation | 639 / 43.4 | - | 2095 / 67.6 | - | 318 / 16.0 | - |
| 32k tokens: prompt / generation | 559 / 37.9 | - | 1622 / 57.6 | - | 266 / 15.1 | - |
| Retrieval at 33k tokens | 37/44 | 37/44 | 38/44 | 38/44 | 39/44 | 40/44 |
| Mean KLD of its answers against v0.35.0 | 0.00036 | | 0 (identical) | | 0.0006 | |
| Peak VRAM while serving | 3665-3719 MiB | 3693-3777 MiB | 3397-3473 MiB | 3435-3445 MiB | 3283-3313 MiB | 3297 MiB |

- **As fast as v0.35.0, after two fixes in `v0.36.patch`.** At first, E4B's chat was 46.9 instead of 51-54 t/s and E2B's 65.8
  instead of 80-83. vLLM's new top-k/top-p kernel left out this GPU, so each verification step sorted the whole vocabulary (6.5 instead of
  0.3 ms); and a new function moved the drafter's output head to the RAM (47.1-48.5 t/s without that, but still with the sort).
- **A nearly empty battery looked like a regression, too.** The charger supplied less than the load took, so the battery fell from 54
  to 11 Wh in 8.5 hours. E2B's chat was then 54-57 t/s with both images. The measurements above are with at least 35 Wh.
- **Images and video:** the image questions were answered correctly with all models. In 7 videos of a moving square, E4B told the direction
  of 3 and E2B of none, with the same results in v0.35.0 for all but the wording: not a regression. 26B-A4B answered the one video it
  was asked about correctly.
- 200 prompts of 1-200 tokens each on the three models, and 400 on Qwen4: no failure, so the crash at a 107-token prompt did not recur.

### Qwen4-35B-A3B: the start's peak, larger chunks and more context

- **The peak of the start** (3849-3893 MiB for ~2 s): the dummy run of the profiling left two buffers of 514 MiB in PyTorch's
  cache when the KV cache was allocated. With an `empty_cache()` before it (`v0.36.patch`), the start peaks at 3507 MiB.
  Found with `memprobe --peak` ([`agx_ai/benchmark`](../agx_ai/benchmark/README.md)).
- **The same buffers while serving:** the QSA indexer's prefill scores get a buffer of `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (512) for
  every prompt, also for a short one, and PyTorch kept two. The peak depends on the order of the requests: with 4352-token chunks 3753 MiB
  if the first prompt is short, but 3881 MiB if it is long. The T480 has limited the buffer to 16 MiB since 2026-12-05.
- One server each with vLLM v0.36.0, `VLLM_QWEN4_SLICE_ROWS=1088` and `VLLM_ROPE_CACHE_IN_RAM=1` (except for the first two columns),
  in t/s:

| | v0.35.0 | v0.36.0 | 4352-token chunks | and 64 MiB of scores | and 16 MiB | 64 MiB, 1.8 GB of KV cache (**adopted**) | NVFP4, the same (**adopted**) |
|---|---|---|---|---|---|---|---|
| Context | 106496 | 106496 | 106496 | 106496 | 106496 | **143360** | **245760** |
| Prefill chunks | 3264 | 3264 | 4352 | 4352 | 4352 | 4352 | 4352 |
| Chat | 16.8 / 14.1 | 16.2 / 15.9 | 15.9 / 16.0 | 16.2 | 16.1 | 16.1 | 16.0 |
| Prompt of 4096 tokens | 325 / 297 | 321 / 315 | 407 / 358 | 320 | 365 | 385 | 379 |
| 16k tokens: prompt / generation | - | - | - | - | - | 340 / 16.9 | 342 / 16.5 |
| 32k tokens: prompt / generation | 336 / 17.3, 299 / 15.9 | 323 / 15.7, 322 / 16.5 | 343 / 15.8, 329 / 16.0 | 336 / 16.5 | 317 / 12.8 | 329 / 16.3 | 323 / 16.3 |
| 64k tokens: prompt / generation | 318 / 16.7 | - | - | - | - | 308 / 15.9 | 310 / 16.4 |
| Peak VRAM | 3711-3785 MiB | 3789 MiB | 3753-3881 MiB | 3285 MiB | 3323 MiB | 3721 MiB | 3723 MiB |

- **v0.36.0 is as fast as v0.35.0**, within the variation between servers.
- **4352-token chunks** make a prompt of 4096 tokens faster, as it fits in one chunk, and longer ones hardly.
- **More context for the freed VRAM:** 1.8 instead of 1.345 GB of KV cache hold 150280 tokens in FP8 and 258800 in NVFP4. Retrieval near the
  maximum: FP8 38/44 at 135373 tokens (all 32 single lookups, 6 of 12 two-step ones); NVFP4 38/44 at 231377 tokens (the same split).
- **Quality** at 6k and 60k tokens with 4352-token chunks: FP8 77 of 88, mean KLD 0.0197 against v0.35.0, as the noise floor (0.020); NVFP4 76
  of 88, 0.026.
- Prompts of 32k tokens were not slower after chats than on a fresh server (339 and 336 t/s with v0.35.0), unlike with the image of fe11358.

The README's rows until this day (vLLM v0.35.0):

| Model | Context | VRAM (peak) | RAM (pinned) | tg: chat / at 16k / at 32k / at 64k | pp: 4096 tokens / at 16k / at 32k / at 64k | Notes |
|---|---|---|---|---|---|---|
| Gemma 4 E4B QAT W4A16, int8 embeddings, int4 lm_head, MTP 3 (the default) | 71680 | 3751-3765 MiB | 4.2 GiB | **51.3-53.1 / 39.4-41.1 / 33.8-35.4 / 28.8-30.4** t/s | **680-729 / 578-618 / 512-552 / 417-450** t/s | Images (1280x960: 1.4-1.5 s to the first token), audio (6 s in 1.4-1.9 s) and video (4 s in 5.3-7.1 s), with the towers' weights in RAM. **Faster than llama.cpp** (30 W, 69632 tokens: 39.5 / 32.3 t/s, pp 262 / 210 t/s) |
| Gemma 4 E2B QAT W4A16, int8 embeddings, int4 lm_head, MTP 2 | 131072 (the model's maximum) | 3433 MiB (3881 MiB in the first start with an empty compile cache) | 2.6 GiB | **80.2-82.4 / 58.8-65.9 / 57.4 / 53.6** t/s | **2819-2844 / 2083-2113 / 1637 / 1107-1132** t/s | Images (1280x960: 0.95 s to the first token), audio (6 s in 0.9-1.1 s) and video (4 s in 3.7-5.3 s), with the towers on the GPU. **Faster than llama.cpp** (the same context, natively: 67.3 / 51.5 / 41.5 / 30.5 t/s, pp 835 / 606 / 451 / 294 t/s) |
| Gemma 4 26B-A4B QAT q4_0 (bit-exact from Google's GGUF), int4 embedding and lm_head, experts in RAM, no MTP | 86016 | 3309 MiB | 12.6 GiB | **15.2-16.9 / 14.9-16.2 / 15.2-15.6 / 13.2-14.6** t/s | **403 / 301-320 / 271 / 210** t/s | Images (1280x960: 4.7-5.0 s to the first token) and video of up to 24 frames (4 s in 17.5-20.5 s), with the tower's weights in RAM; up to 4 requests at once. Chat and 16k with the six servers of the prefetch comparison. **Faster than llama.cpp** (natively, 20 W, 73728 tokens, MTP 2: chat 6.2-7.9 t/s, pp 87-92 / 82 t/s) |
| Qwen4-35B-A3B, int4 (group 32) from the official FP8 checkpoint, experts in RAM, n-gram (PLE) table on the SSD, FP8 KV cache, no MTP | 106496 | 3625-3789 MiB | 13.5 GiB (+3.8 GiB pageable) | **17.3-18.7 / 17.4-18.7 / 16.1-18.1 / 16.3** t/s | **322-334 / 320-330 / 278-324 / 295** t/s | Text only. Uses ~20.4 GiB of the WSL 2 VM's RAM. One server of 2026-12-23 was slower for an unknown reason (chat 13.4 t/s; [in the changelog](changelog.md#the-gptq-checkpoint-of-qwen4-35b-a3b-2026-12-23-not-adopted)) |
| The same with an NVFP4 KV cache ([`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml)) | **184320** | 3561-3773 MiB | the same | **18.6 / 16.7-17.8 / 15.7-17.0 / 16.8** t/s, 15.5 at 178k | **321-328 / 316-332 / 256-323 / 277** t/s, 238 at 178k | 73 % more context for a small loss of quality (mean KLD 1.8-2.4 times the noise floor, retrieval 77-79 vs. 80 of 88) |

## The Gemma 4 models with vLLM v0.35.0 (2026-12-23)

The full benchmark, after only a shorter one [with the update](#vllm-v0350-2026-12-12). Two servers per model, 30 W, the
image of 8dd6af3 with this day's changed files mounted. Chat: 6 prompts twice per server; one request per depth; in t/s:

| | E4B (MTP 3) | E2B (MTP 2) | 26B-A4B |
|---|---|---|---|
| Chat | 51.3 / 53.1 | 82.4 / 80.2 | 15.2 / 16.8 |
| Generation at 16k tokens | 39.4 / 41.1 | 65.9 / 58.8 | 15.0 / 16.1 |
| Generation at 32k tokens | 33.8 / 35.4 | 57.5 / 57.4 | 15.6 / 15.2 |
| Generation at 64k tokens | 28.8 / 30.4 | 53.5 / 53.7 | 13.2 / 14.6 |
| Prompt of 4096 tokens | 680 / 729 | 2844 / 2819 | 403 / 403 |
| Prompt of 16k tokens | 578 / 618 | 2113 / 2083 | 317 / 320 |
| Prompt of 32k tokens | 512 / 552 | 1637 / 1639 | 271 / 271 |
| Prompt of 64k tokens | 417 / 450 | 1132 / 1107 | 210 / 211 |
| Image 1280x960, to the first token | 1.50 / 1.36 s | 0.94 / 0.96 s | 4.7 / 4.9 s (11.2 s for the first one, compiling) |
| Retrieval at 33k tokens | 37/44 | 38/44 | 40/44 |
| Peak VRAM while serving | 3751 / 3765 MiB | 3433 / 3435 MiB | 3309 / 3305 MiB |

- **No regression against v0.34.0**: all speeds are in or above the earlier ranges (below), or at most 6 % under them. E2B's prompts of 32k tokens are 1.6 times as fast as in the last measurement (1041 t/s), which was older than
  its later prefill kernels; 26B-A4B generates 10-20 % faster, as measured in short since 2026-12-12.
- E2B answered 42 of the 44 questions as before (36/44 then). E4B's earlier 39/44 are from another version of the test, so
  they cannot be compared.
- E2B's first start with an empty compile cache held 3879-3881 MiB for ~15 s, above the ~3870 MiB where Windows has frozen
  once. The second one peaked at 3451 MiB.

The README's rows until this day (vLLM v0.34.0, 2026-12-02 to 2026-12-06):

| Model | Context | VRAM (peak) | RAM (pinned) | tg: chat / at 16k / at 32k / at 64k | pp: 4096 tokens / at 16k / at 32k / at 64k | Notes |
|---|---|---|---|---|---|---|
| Gemma 4 E4B QAT W4A16, int8 embeddings, int4 lm_head, MTP 3 (the default) | 71680 | 3831 MiB | 4.2 GiB | **50.9-52.5 / 41.0-41.1 / - / 29.3-30.1** t/s | **708-717 / 589-609 / - / 442** t/s | Images (1280x960: 1.5 s to the first token), audio (6 s in 1.4-1.9 s) and video (4 s in 5.3-7.1 s), with the towers' weights in RAM. **Faster than llama.cpp** (30 W, 69632 tokens: 39.5 / 32.3 t/s, pp 262 / 210 t/s) |
| Gemma 4 E2B QAT W4A16, int8 embeddings, int4 lm_head, MTP 2 | 131072 (the model's maximum) | 3519 MiB | 2.6 GiB | **76.8 / 64.6 / 52.8 / 49.9** t/s | **2760 / 2064 / 1041 / 1116** t/s | Images (1280x960: 0.93 s to the first token), audio (6 s in 0.9-1.1 s) and video (4 s in 3.7-5.3 s), with the towers on the GPU. The numbers at 32k are older (2026-12-02). **Faster than llama.cpp** (the same context, natively: 67.3 / 51.5 / 41.5 / 30.5 t/s, pp 835 / 606 / 451 / 294 t/s) |
| Gemma 4 26B-A4B QAT q4_0 (bit-exact from Google's GGUF), int4 embedding and lm_head, experts in RAM, no MTP | 86016 | 3395 MiB | 12.6 GiB | **13.5-14.3 / 14.1 / 12.7 / 12.9** t/s | **387 / 323 / 265 / 218** t/s | Images (1280x960: 5.4 s to the first token) and video of up to 24 frames (4 s in 17.5-20.5 s), with the tower's weights in RAM; up to 4 requests at once. Chat 15.3-15.9 t/s in a shorter test of 2026-12-12. **Faster than llama.cpp** (natively, 20 W, 73728 tokens, MTP 2: chat 6.2-7.9 t/s, pp 87-92 / 82 t/s) |

## The CPU experts' prefetches with Gemma 4 26B-A4B (2026-12-23)

`VLLM_DP4A_CPU_MOE_PREFETCH=1024` is set for all models, but [was measured only with
Qwen4](#the-cpu-experts-prefetches-2026-12-22). Six servers with 26B-A4B in turn, in t/s (chat: 18 requests per server,
16k tokens: 2 requests):

| | 1024 | 0 (off) |
|---|---|---|
| Chat | 16.9 / 16.4 / 16.8 | 16.5 / 16.4 / 16.3 |
| 16k tokens: prompt | 318 / 313 / 302 | 315 / 302 / 301 |
| 16k tokens: generation | 14.9 / 15.8 / 16.0 | 15.8 / 15.9 / 16.2 |

No clear difference: chat is 1.8 % faster with them and the generation at 16k tokens 2.5 % slower, both within the
variation. So they stay on for all models, for Qwen4's 3 %.

## The GPTQ checkpoint of Qwen4-35B-A3B (2026-12-23, not adopted)

processreap's GPTQ checkpoint, which the T480 uses, converted with
[`convert_qwen4_gptq_dp4a.py`](../agx_ai/vllm/convert_qwen4_gptq_dp4a.py) `--ple-table` (this computer's FP8 n-gram table,
hard-linked) and `--keep` (the indexer and the PLE projections in BF16, as in the current checkpoint). It is calibrated,
and its scales repeat, so the CPU experts read the compact scales (8 % fewer bytes; the server's log confirms it).
Four servers in turn with the FP8 KV cache (106496 tokens), in t/s:

| | GPTQ | Current (round-to-nearest) |
|---|---|---|
| Chat (18 requests each) | 17.6 / 17.7 | 13.4 / 17.3 |
| Prompt of 4096 tokens | 320 / 320 | 314 / 334 |
| 16k tokens: prompt | 304 / 314 | 297 / 320 |
| 16k tokens: generation | 17.6 / 17.1 | 15.7 / 17.4 |
| 32k tokens: prompt | 298 / 327 | 301 / 324 |
| 32k tokens: generation | 16.0 / 15.8 | 13.9 / 16.1 |
| RAM of the container | 20.8 / 20.9 GiB | 20.8 / 20.4 GiB |
| Perplexity of 11 texts of 2000 tokens (geometric mean) | 2.800 | 2.807 |
| Retrieval at 6k and 60k tokens | 80 of 88 | 80 of 88 (2026-12-22) |

- **No measurable difference in speed.** The first server with the current checkpoint generated slowly in all tests, for
  an unknown reason (not swapping: the second one swapped more during its tests). Without it, the two are
  within 2 % in generation and ~4 % in prompts, less than the servers vary.
  Offline, the compact scales take 6 % less time per layer, but the experts are only a part of a decode step.
- **No measurable difference in quality**: the GPTQ's perplexity is 0.25 % lower, with a 95 % interval of +-1.4 %,
  and the retrieval score is the same. The answers differ more than the noise floor (79 of 88 identical instead of 82,
  mean KLD 0.067 instead of 0.020), as expected of other weights; this does not tell which ones are better.

So the current checkpoint stays, which is built from Qwen's own FP8 release.

**The CPU experts' block sums** are now added with `packs` and `madd` instead of `hadd` (`multi_row_dot` in
[`dp4a_w4a8_cpu.cpp`](../vllm/patches/dp4a_w4a8_cpu.cpp), bit-identical). Offline, this changes the time per layer by -2.3 %
(-3.4 to -1.2 %) with compact scales, as on the T480, whose CPU was not measured, and by +0.4 % (-0.6 to +1.4 %) with the
full ones used here. All servers above had it. Non-temporal prefetches were 4-10 % slower.

## NVFP4 prompts with FP16 pair products (2026-12-23)

The NVFP4 prefill attention of [`../vllm/patches/qsa_cc.cu`](../vllm/patches/qsa_cc.cu) can now use `half2` products as
the FP8 one, and does by default here. An E2M1 value times its E4M3 scale has at most 6 significant bits, so the decoded
values are exact in FP16; from there on it is the FP8 kernel. One layer of a 3264-token chunk over 2048 of 29k keys
(medians of 22 alternating rounds):

| | FP32 products, 4 heads per warp | `half2`, 4 heads per warp |
|---|---|---|
| NVFP4 | 114.4 ms (before) | **97.4 ms** |
| FP8 | 108.1 ms | 90.7 ms |

The outputs differ from the FP32 products' by at most 1.1e-2 (mean 3.2e-4), as with FP8 (1.1e-2, 3.3e-4).

**In the server, the gain is within the noise.** Four servers in turn (`VLLM_QSA_CC_VARIANT=3` and `=2`), prompts in t/s:

| | `half2` | FP32 |
|---|---|---|
| 4096 tokens | 328 / 325 | 316 / 327 |
| 16k tokens (2 requests each) | 332 / 316 | 301 / 305 |
| 32k tokens (2 requests each) | 310 / 323 | 308 / 326 |

17 ms in each of the 10 QSA layers are ~2 % of a chunk's ~10 s. So the FP32 products did not explain the up to 10 % by
which [NVFP4's prompts were slower than FP8's on 2026-12-22](#nvfp4-kv-cache-2026-12-22): with both kinds, they are now
as fast as FP8's were then (330 at 16k, 278 at 32k). That difference was variation between the servers.

**The quality stays the same**: the retrieval test of [2026-12-22](#nvfp4-kv-cache-2026-12-22) (6k and 60k tokens, against the
same FP8 run) gives 79 of 88 (40/44 and 39/44) instead of 77 with the FP32 products, 80 instead of 78 answers identical to
FP8's, and a mean KLD of 0.036 instead of 0.049 (noise floor 0.020). These differences are within the noise.

## The kernels compiled before the weights (2026-12-23)

All kernels of a new image are now compiled when the model is created (`compile_kernels_early` in
[`dp4a_w4a8.py`](../agx_ai/vllm/patches/dp4a_w4a8.py)); before, `cc_gemm`, `gdn_rec`, `qsa_cc` and the reader of the
n-gram rows (`ple_rows`) followed when Qwen4's experts already filled the RAM, which once
[thrashed for over an hour](#the-cpu-experts-prefetches-2026-12-22). Qwen4-35B-A3B with an empty kernel cache in a
container of 23 GiB: five kernels in 6.5 min with 4-6 GiB of RAM in use, then the weights in 128 s (`ple_rows` was still
late in this run, 55 s without thrashing; it has been moved since). With the kernels compiled, the server is ready
after ~3 min as before.

An image without this change needs the kernels compiled before the first start with Qwen4 (~2 min; the other models have
the RAM for it):

```sh
docker compose run --rm --entrypoint python3 vllm -c "from vllm.model_executor.models import cc_tower; from vllm.model_executor.layers.mamba.ops import gdn_rec; from vllm.v1.attention.ops import qsa_cc; cc_tower._load_ext(); gdn_rec._load(); qsa_cc._load()"
```

The VRAM peaks at 3887-3893 MiB for ~2 s of the warm-up, before the CUDA graph is captured, above the ~3870 MiB where
Windows has frozen once. It did so in all seven starts with the image of 8dd6af3, also with the old loading order. While
serving, the peak was 3669 MiB.

## MTP with Qwen4-35B-A3B (2026-12-22)

One drafted token (`speculative-config: {"method": "mtp", "num_speculative_tokens": 1}`, capture sizes [1, 2], 92160
tokens of context with the FP8 KV cache) does not pay off, so the configurations stay without MTP:

| | MTP 1 | Without MTP ([below](#nvfp4-kv-cache-2026-12-22)) |
|---|---|---|
| Chat | 18.9 t/s (16.4-21.7; 71.9 % of the drafts accepted) | 18.7 t/s (17.4-19.7) |
| After 16k tokens: prompt / generation | 285 / 18.4 t/s (71.7 % accepted) | 330 / 18.7 t/s |
| Edit after 18k tokens | 19.9 t/s (100 % accepted) | not measured |
| Peak VRAM | 3751 MiB | 3625-3789 MiB |

- **A step with a draft takes nearly twice as long**: with all drafts accepted, two tokens took ~100 ms, against ~53 ms
  for one token without MTP. The draft token selects its own experts, whose work on the CPU grows from 1.0 to 1.8 times
  ([below](#speculative-decoding-not-used), measured with 26B-A4B's experts), and the drafter's layer has 8 more to
  compute.
- **The RAM does not suffice**: the drafter's experts (432 MiB) and the rest of the drafter pushed 1.7 GB of the server
  into the swap (container limit 23 GiB), and prompts were 14 % slower.
- On the T480, MTP 1 gained 10-15 % over the same configuration without MTP, but lost against its GPU copy of the states
  ([`../vllm-t480`](../vllm-t480/changelog.md#threads-mtp-and-prefill-chunks-2026-12-06)).
- The checkpoint cannot be served with MTP as it is: `qwen4_dp4a.py` wrote the drafter's hyper-connection mixer in int4,
  which vLLM's drafter only loads unquantized ("no module or parameter named
  'hyper_connection_mixer.input_mix_weight_up.weight_packed'"). For the test, its two matrices were converted back to
  FP16 in a copy.

## NVFP4 KV cache (2026-12-22)

[`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml): the K/V of Qwen4-35B-A3B's 10 QSA layers in its
QAT NVFP4 format, as [on the T480](../vllm-t480/changelog.md#nvfp4-kv-cache-2026-12-20). The same 1.345 GB hold 188220
instead of 108414 tokens, so **184320 instead of 106496 tokens of context**. The indexer's keys stay FP16, as FP8 ones
need the KV cache in RAM and the QSA decode on the CPU.

**The split-key decode kernel.** At first, NVFP4 generated ~15 % slower at 16k-32k tokens than FP8 (15.0-16.5 and
14.7-16.0 vs. 18.1 and 16.7-18.0 t/s), at the same speed in chat. The only kernel that reads NVFP4 here
([`../vllm/patches/qsa_cc.cu`](../vllm/patches/qsa_cc.cu)) was written for prefill: one warp per head group walks the
2048 selected keys in sequence, however few the rows are. (The T480 does not see this, as its CPU computes that
attention.) Now up to 15 rows split their keys over 8-32 warps, whose sums a second small kernel adds, as Triton's
split-K. It is also 3.8 times as fast as Triton's kernel for FP8, so FP8 decode uses it too (on sm_70+). One layer over
2048 keys of 32k tokens, with the launch:

| | 1 row | 2 rows | 4 rows |
|---|---|---|---|
| FP8, Triton (before) | 0.167 ms | 0.306 ms | 0.586 ms |
| NVFP4, one warp per head group (before) | 0.656 ms | 0.698 ms | 0.721 ms |
| **FP8, split keys** | **0.044 ms** | 0.078 ms | 0.123 ms |
| **NVFP4, split keys** | **0.044 ms** | 0.077 ms | 0.129 ms |

The outputs differ from the unsplit kernel's by at most 1e-4, and are within 2 FP16 steps of a PyTorch reference for
1-15 rows, both formats, called directly and from a CUDA graph
([`../tests/vllm/patches/test_vllm_qsa_nvfp4.py`](../tests/vllm/patches/test_vllm_qsa_nvfp4.py)).

The full benchmark, with the new kernel mounted into the image of dd00b90 and the CPU experts' prefetches (3 requests
per depth, one at 178k; the ranges in parentheses):

| | FP8, 106496 tokens | **NVFP4, 184320 tokens** |
|---|---|---|
| Chat | 18.7 t/s (17.4-19.7) | 18.6 t/s (18.1-19.2) |
| Prompt of 4096 tokens | 322 t/s | 321 t/s |
| After 16k tokens: prompt / generation | 330 / 18.7 t/s (18.5-18.9) | 324 / 17.8 t/s (17.0-18.7) |
| After 32k tokens | 278 / 18.1 t/s (17.8-18.6) | 256 / 15.7 t/s (14.8-17.5) |
| After 64k tokens | 295 / 16.3 t/s (16.1-16.7) | 277 / 16.8 t/s (16.1-17.6) |
| After 178k tokens (one request: 12.5 min) | does not fit | 238 / 15.5 t/s (14.3 with the old kernel) |
| Peak VRAM | 3625 MiB (3753-3789 in other runs) | 3561 MiB (3625-3773 in other runs) |

- **The generation speeds are close, but NVFP4's vary more.** In a pair with the CPU experts' profile at 16k tokens
  (18.5 vs. 17.4 t/s), both took 1.33-1.36 ms per MoE layer when undisturbed; NVFP4's slower stretches were those in
  which the CPU's experts took 0.66-0.75 instead of 0.59-0.60 ms. No cause in the cache format was found: the indexer's
  selection takes 0.01 ms per layer more with the longer context, the store of a row 0.015 ms more.
- Prompts were up to 10 % slower. The cause was not the NVFP4 kernel's FP32 products, as assumed here at first, but
  variation between the servers ([above](#nvfp4-prompts-with-fp16-pair-products-2026-12-23)).
- FP8 gained little from the split keys, as Triton's kernel took only ~1.7 of a token's ~54 ms.

Quality (`quality_http --tests retrieval --depth 6000 60000 --logprobs 20`, against FP8 with the same chunks):

| | Retrieval at 7.4k tokens | At 61k tokens | Same answers | Mean KLD | 99 % KLD | Top-token flips |
|---|---|---|---|---|---|---|
| FP8 (reference) | 41/44 (32/32, 9/12) | 39/44 (32/32, 7/12) | | | | |
| Noise floor: FP8 with 2176-token chunks | 40/44 (32/32, 8/12) | 39/44 (32/32, 7/12) | 82/88 | 0.020 | 0.57 | 6 of 558 |
| **NVFP4** | 40/44 (32/32, 8/12) | 37/44 (31/32, 6/12) | 78/88 | 0.049 | 1.25 | 10 of 536 |

A small, measurable loss: the KLD is 2.4 times the noise floor, as on the T480 (2-3 times). So FP8 stays the
configuration for up to 106496 tokens, and NVFP4 is a separate one for longer contexts. (The quality was measured with
the unsplit kernel.)

**The test containers' RAM limit.** With `-m 22g` and no swap, Qwen4 leaves almost no room for the pages of the program
files, and a start whose kernels were not cached thrashed or died. `-m 23g --memory-swap 28g` had under 1 s
of memory stalls in each benchmark (`memory.pressure` of the container's cgroup).

## The CPU experts' prefetches (2026-12-22)

The image of dd00b90 (the kernel of 2026-12-13, which reads an expert's gate and up rows in one loop, and the one-call
pipeline) with Qwen4-35B-A3B. Offline, on random int4 weights of its experts' shape in RAM (256 experts per layer, 8
layers, 8 selected, 8 threads, one token), the variants in alternating blocks of 200 calls (42 blocks each):

| Variant | Median per MoE layer | Difference (median of the pairs, 95 % interval) |
|---|---|---|
| No prefetches (the default) | 0.539 ms | |
| `VLLM_DP4A_CPU_MOE_PREFETCH=512` | 0.527 ms | -2.1 % (-4.4 to -0.2 %) |
| **`VLLM_DP4A_CPU_MOE_PREFETCH=1024`** | 0.530 ms | **-3.9 %** (-5.5 to -1.3 %) |
| `VLLM_DP4A_CPU_MOE_PREFETCH=2048` | 0.557 ms | +3.0 % (-0.3 to +4.7 %) |
| Gate and up rows interleaved in memory | 0.559 ms | +2.7 % (-0.3 to +5.4 %) |
| Interleaved, prefetches 1024 bytes ahead | 0.524 ms | -3.4 % (-4.1 to +0.5 %) |

- **1 KiB ahead is now set** in [`docker-compose.yml`](docker-compose.yml), as on the T480. In the server, the chat test
  gained 3 % in both pairs: 18.6 instead of 18.1 t/s with the FP8 KV cache, 18.4 instead of 17.9 t/s with NVFP4 (18
  requests each, whose ranges overlap). At 16k tokens there was no clear difference. The T480 gained far more (0.63 ->
  0.50 ms together with the new kernel).
- **Interleaved gate and up rows gain nothing**, so the experts keep their layout. (Offline only, with a changed copy
  of the kernel.)
- **The image is faster than the README's numbers**: chat 18.1 t/s (16.3-16.6 before), 18.1 at 16k tokens (16.3) and
  16.7-18.0 at 32k (12.8-16.1), prompts 329 t/s for 4096 tokens, 338-339 at 16k and 313-315 at 32k. The slow
  32k prefill after chat requests did not recur.
- **The first start of a new image can hang in thrashing.** The image's kernels are compiled again when their sources
  are newer than the cache, three of them (`cc_gemm`, `gdn_rec`, `qsa_cc`) only after the weights are loaded. With
  Qwen4's experts in RAM, the CUDA compiler did not fit in the test container's 22 GiB: the compilation did not finish
  in 70 min and read 676 GB from the SSD, as the pages of its program files were evicted again and again. Compiled in
  a container without the model (up to 60 s per kernel) before the start, the server was ready in 135-166 s
  ([README](README.md#after-an-image-update-with-qwen4)).

## The compact scales do not apply here (2026-12-22)

The CPU experts can read a copy of their scales with one per 128 values where the checkpoint repeats each scale 4 times
([`../vllm-t480`](../vllm-t480/changelog.md#the-cpu-experts-compact-scales-2026-12-13): 8 % fewer bytes, chat +3 %). This
computer's Qwen4-35B-A3B checkpoint has its own least-squares scale for every 32 values (`qwen4_dp4a.py`): in 12 expert
tensors spread over the layers, none of the groups of 4 scales are equal. So the kernel keeps the full scales, and
`VLLM_DP4A_CPU_MOE_COMPACT_SCALES` changes nothing. Only the T480's checkpoint (GPTQ with one scale per 128 values)
would gain.

## The README's summary until 2026-12-22

The overview and the summary table of `README.md` with the earlier results of each model, before they were moved here.

The same port as [`../llama-cpp-t550`](../llama-cpp-t550/README.md) (9931), as only one of them fits on the GPU at a
time. **For Gemma 4 E4B, vLLM is now faster than llama.cpp** with more context (71680 vs. 69632 tokens):
29-33 % faster in chat, 2.7 times as fast prompt processing, and faster generation up to at least 32k tokens of context
(below). **For Gemma 4
E2B**, vLLM generates 14-31 % faster with the same context (131072 tokens), and processes prompts 2.3-2.8 times as fast
since the [fast prefill of the KV-shared layers](#fast-prefill-of-the-kv-shared-layers-2026-12-02). **For Gemma 4
26B-A4B, vLLM is now faster too**: with the experts computed on the CPU for decode, it generates 16.3-17.6 t/s in chat
(llama.cpp: 6.2-7.9), processes prompts 4 times as fast (370-392 vs. 87-92 t/s) and holds 86k (or 104k without
async scheduling) instead of 74k tokens of context ([below](#gemma-4-26b-a4b-qat-2026-11-28)), since 2026-12-04 with
images too ([below](#vision-for-gemma-4-26b-a4b-2026-12-04)) and since 2026-12-05 with videos ([below](#video-for-gemma-4-26b-a4b-2026-12-05)), which needs the WSL 2 VM's RAM raised to 18 GB
([`.wslconfig`](.wslconfig)). E2B and E4B take images, video and audio since 2026-12-02 (E2B with its vision and
audio towers on the GPU, E4B with their weights in RAM; [below](#images-video-and-audio-2026-12-02)), and since
2026-12-04 with the towers on the CUDA cores, an image of 1280x960 in 0.9-1.5 s to the first token (llama.cpp with
E2B: 6.0 s). **Qwen4-35B-A3B** runs too since 2026-12-06, with its experts in RAM, its n-gram table on the SSD and
106496 tokens of context: chat 15-16 t/s, prompts 282-346 t/s up to 32k tokens since the CUDA-core kernels of 2026-12-08 and the n-gram rows read with direct I/O of 2026-12-09, decode 5 % faster since the rows are read during the first layers of each step (2026-12-10) ([below](#qwen4-35b-a3b-2026-12-06)). llama.cpp remains
the choice for Qwen3.5, and it starts in seconds instead of 2.5-3 minutes.

Measured with vLLM v0.34.0 and [`../vllm/v0.34.patch`](../vllm/v0.34.patch), GPU power limit 30 W ("best performance"
power mode). Since 2026-12-12, the image has vLLM v0.35.0, as fast within the variation for all four models, with the
same quality and memory ([below](#vllm-v0350-2026-12-12)). See [below](#vllm-v0340-and-the-prefill-optimizations-2026-11-30)
for what changed since v0.33.0.
tg = generation, pp = prompt processing; "chat" = the chat test of [`bench_http.py`](../agx_ai/benchmark/README.md),
the realistic generation speed with MTP.

| Model | Context | VRAM (peak) | RAM (pinned) | tg: chat / at 16k / at 32k / at 64k | pp: 4096 tokens / at 16k / at 32k / at 64k | Notes |
|---|---|---|---|---|---|---|
| Gemma 4 E4B QAT W4A16, int8 embeddings, int4 lm_head, MTP 3, fast prefill, vision and audio towers in RAM on the CUDA cores (2026-12-06) | 71680 | 3831 MiB | 4.2 GiB | **50.9-52.5 / 41.0-41.1 / - / 29.3-30.1** t/s | **708-717 / 589-609 / - / 442** t/s | The default. 3 drafts instead of 2 since 2026-12-06: chat 6-9 % faster, the rest within the variation (A/B in a warm laptop; [below](#drafts-for-e4b-and-context-for-26b-a4b-2026-12-06)); with 2 drafts earlier that day: 48.6-50.0 / 41.3-42.4 / 36.9-38.4 / 29.9-31.6 and 707-757 / 621-659 / 546-581 / 443-469 t/s, 3817 MiB. Images (1280x960: 1.47 s to the first token with the half2 GEMM of the towers, 1.5-1.7 s before; [below](#the-half2-gemm-for-all-towers-2026-12-06)), audio (6 s in 1.4-1.9 s) and video (4 s in 5.3-7.1 s) ([below](#vision-for-gemma-4-26b-a4b-2026-12-04)). 71680 tokens with 0.64 GB of KV (2026-12-06, three runs; [below](#more-context-for-e4b-and-the-kernels-2026-12-06)); with 69632 tokens (0.63 GB) on 2026-12-05: 49.7 / 42.4 / 38.1 / 31.5 and 751 / 651 / 569 / 463 t/s, 3811 MiB, within the variation. vLLM's adaptive verification with 3 drafts: chat 4 % faster, prompts and long contexts slower ([below](#adaptive-verification-2026-12-06)). 69632 tokens with prefill chunks of 256 tokens and the towers' outputs in RAM ([below](#prefill-chunks-and-startup-2026-12-05), [below](#vram-after-images-2026-12-05)); with chunks of 512 tokens and 67584 tokens, prompts 2-3 % faster: 49.3 / 40.8 / 39.4 / 31.7 and 778 / 670 / 587 / 474 t/s, 3825 MiB. The two-block KV loads of the attention (2026-12-05, [below](#two-block-kv-loads-of-the-attention-2026-12-05)): prompts 7 % and generation at long contexts 4-5 % faster (A/B). Earlier on 2026-12-05 (67584 tokens): 48.2 / 38.9 / 37.3 / 28.9 and 681-705 / 586-605 / 511-529 / 408-421 t/s. On 2026-12-04 (65536 tokens, 3813 MiB): 47.9-48.8 / 39.1 / 34.5 / 27.5 (60k) and 698-727 / 600-611 / 519 / 422 (60k) t/s; generation with drafted tokens at long contexts is faster since 2026-12-05 ([below](#decode-steps-with-drafted-tokens-2026-12-05)), prompts within the run-to-run variation. With the dp4a P V of the prefill attention (2026-12-03): prompts 5-8 % faster (A/B with 69632 tokens: 741 / 623 / 543 / 430 vs. 682-704 / 576-586 / 500-507 / 400-403 t/s). On 2026-12-02 (69632 tokens, towers through cuBLAS): 43.4-45.1 / 36.3 / 33.3 / 25.9 and 683 / 548 / 458 / 338 t/s. Text only (`language-model-only`): 48.6 / 37.8 / 32.3 / 25.4 and 706 / 557 / 463 / 349 t/s, 3805 MiB. The fast prefill of the KV-shared layers: prompts 1.6-1.7 times as fast, generation within the noise ([below](#fast-prefill-of-the-kv-shared-layers-2026-12-02); the earlier run without it: 47.4 / 38.7 / 34.0 / 27.4 and 438 / 345 / 288 / 217 t/s, 3860 MiB). **Faster than llama.cpp** (same GPU, 30 W, 69632 tokens: 39.5 / 32.3 / 26.5 at 28k t/s, pp 262 / 210 / 186 at 28k t/s). v0.33.0: 47.1 / 37.4 / 30.6 / 23.3 and 374 / 288 / 228 / 162 t/s |
| Gemma 4 E2B QAT W4A16, int8 embeddings, int4 lm_head, MTP 2, fast prefill, vision and audio towers on the GPU on the CUDA cores (2026-12-05) | 131072 (the model's maximum) | 3519 MiB | 2.6 GiB | **76.8 / 64.6 / 52.8 / 49.9** t/s | **2760 / 2064 / 1041 / 1116** t/s | Images (1280x960: 0.93 s to the first token with the half2 GEMM of the towers since 2026-12-06 ([below](#the-half2-gemm-for-all-towers-2026-12-06)), 1.2 s before, 3.0-3.2 s through cuBLAS, llama.cpp 6.0 s), audio (0.9-1.1 s) and video (3.7-5.3 s) with the same context ([below](#vision-for-gemma-4-26b-a4b-2026-12-04)); at 32k from 2026-12-02. The two-block KV loads of the attention (2026-12-05, [below](#two-block-kv-loads-of-the-attention-2026-12-05)): prompts 6-14 % faster. Earlier on 2026-12-05: 77.2 / 65.6 / - / 47.8 and 2608 / 1920 / - / 981 t/s. On 2026-12-04: 76.0 / 64.6-64.7 / - / 46.7 and 2568-2634 / 1886-1952 / - / 964-977 t/s. The vision and audio towers cost no measurable prompt speed ([below](#prompts-with-the-towers-2026-12-05)). The dp4a P V of the prefill attention and the drafter only where it drafts (2026-12-03): prompts 1-3 % and ~7 % faster. On 2026-12-02: 75.6-81.1 / 58.5 / 52.8 / 39.1 and 2251-2326 / 1449 / 1041 / 661 t/s (text only, `language-model-only`: 83.0 / 62.1 / 47.4 / 40.0 and 2377 / 1504 / 1064 / 671 t/s, 2571 MiB). The fast prefill of the KV-shared layers: prompts 2.4-2.9 times as fast, generation within the noise, the same quality ([below](#fast-prefill-of-the-kv-shared-layers-2026-12-02); without it: 77.8 / 62.1 / 49.6 / 38.2 and 781 / 549 / 411 / 275 t/s). The int4 lm_head: ~5 % faster generation at short contexts, 206 MiB less VRAM, the same quality ([below](#int4-lm_head-for-e2b-2026-12-02)). **Faster than llama.cpp** (same context, natively: chat 67.3, 51.5 / 41.5 / 30.5 t/s, pp 835 / 606 / 451 / 294 t/s), and since 2026-12-02 with images, video and audio too ([`../llama-cpp-t550`](../llama-cpp-t550/README.md#gemma-4-e2b-qat-2026-12-02): images only). With the int8 lm_head (exllama) in the same session: 74.2 / 58.9 / 49.9 / 39.0 and 846 / 590 / 443 / 291 t/s; v0.33.0: 72.5 / 53.7 / 42.8 / 34.0 and 794 / 492 / 330 / 208 t/s |
| Gemma 4 26B-A4B QAT q4_0 (bit-exact from Google's GGUF), int4 embedding and lm_head, experts in RAM, no MTP, async scheduling, vision tower in RAM on the CUDA cores (2026-12-05) | 86016 | 3395 MiB | 12.6 GiB | **13.5-14.3 / 14.1 / 12.7 / 12.9** t/s | **387 / 323 / 265 / 218** t/s | Images (1280x960: 5.4 s to the first token with the half2 GEMM of the towers since 2026-12-06, equally correct answers ([below](#the-half2-gemm-for-all-towers-2026-12-06)), 5.8 s before, 6.3-6.5 s on 2026-12-04; [below](#vision-for-gemma-4-26b-a4b-2026-12-04), [below](#tower-attention-and-half2-gemm-2026-12-05)) and videos of up to 24 frames (4 s in 17.5-20.5 s; [below](#video-for-gemma-4-26b-a4b-2026-12-05)) with the same context, in the WSL 2 VM's 18 GB of [`.wslconfig`](.wslconfig). The two-block KV loads of the attention (2026-12-05, [below](#two-block-kv-loads-of-the-attention-2026-12-05)): prompts 3-7 % faster (chat 13.5-14.3 t/s in two runs of the day, within the variation). On 2026-12-04: 14.4-14.6 / 13.0-14.4 / 12.7 / 12.9 and 373-392 / 309-312 / 265 / 201-203 t/s, 3409 MiB. Text only in the same session: 14.2 / 13.8 and 370 / 295 t/s; the lower generation than on 2026-11-30 (16.3-17.6 / 15.9-16.0 / 15.5 / 13.7 and 374-385 / 289-297 / 235 / 172 t/s, 3905 MiB) came with the text-only configuration too (the CPU at 82-84 °C). Decode: the experts on the CPU (8 threads, AVX-VNNI), the dense MLP on the GPU meanwhile; prefill: the experts copied to the GPU over PCIe, prefills of up to 512 tokens split between the GPU and the CPU (first token after 0.2-2.4 instead of 0.5-2.6 s, [below](#prefills-split-between-the-gpu-and-the-cpu)); up to 4 requests at once; needs almost all RAM of the WSL 2 VM. **Faster than llama.cpp** (natively, 20 W, 73728 tokens, MTP 2: chat 6.2-7.9 t/s, pp 87-92 / 82 at 16k t/s). v0.33.0 (98304 tokens): 13.7 / 13.0 / 12.9 / 12.2 and 361 / 266 / 210 / 145 t/s |
| Qwen4-35B-A3B, int4 (group 32) from the official FP8 checkpoint, int4 hyper-connections, experts in RAM (9 of 40 layers pageable), PLE table on the SSD read with direct I/O by a thread during the first layers, FP8 KV cache, prefill chunks of 3264 tokens (since 2026-12-12, [below](#3264-token-prefill-chunks-2026-12-12); 2176 before), internal prefill checkpoints, CUDA-core QSA attention and FP16 linear layers, no MTP (2026-12-10) | 106496 | 3683-3781 MiB | 13.5 GiB (+3.8 GiB pageable) | **15.2-15.9 / 16.0 / 14.1** t/s (2026-12-09; 64k / 94k before the kernels: 12.5 / 11.1) | **338-346 / 282 / 286** t/s (2026-12-09; 64k / 94k before the kernels: 142 / 140) | [Below](#qwen4-35b-a3b-2026-12-06). The PLE rows read by a thread while the GPU computes layers 0-1, so that a decode step needs no host sync (2026-12-10): decode 5 % faster in an A/B in one server, prompts within the variation; the FP16 GEMVs of the decode on the CUDA cores (~1 %); the runs of that evening were 10-30 % slower for the control too ([below](#decode-steps-without-host-syncs-2026-12-10)). The rows of the n-gram (PLE) table read with direct I/O into a row cache (2026-12-09): 0.23 instead of 1.04 s per prefill chunk, prompts at 16k-32k tokens 1.2 times as fast (282-286 instead of 175-292 t/s; pp 4096 repeats its prompt, whose rows the page cache already held), 4.0 instead of 4.5 ms per decode step ([below](#the-n-gram-rows-2026-12-09)); the API server keeps 2 instead of 4 copies of the tokenizer and all processes trim their heaps: the API server 0.16-0.21 GiB less RAM ([below](#ram-of-qwen4-35b-a3b-2026-12-09)). On 2026-12-08: 15.8 / 15.9 / 16.4 and 343 / 238 / 292 t/s. The QSA sparse attention and the remaining FP16 linear layers of the prefill on the CUDA cores (2026-12-08): prompts 1.4-1.7 times as fast (pp 4096 305-343 instead of 206-216 t/s), the same quality ([below](#cuda-core-qsa-attention-and-linear-layers-2026-12-08)). Prefill chunks of 2 KV cache blocks (2176 tokens) instead of 1088 (2026-12-07): prompts 15-30 % faster at 4096 tokens and 28-43 % at 16k ([below](#prefill-chunks-of-2176-tokens-2026-12-07)); the recurrent Gated DeltaNet prefill emits vLLM's internal prefix-cache checkpoints (2026-12-08): pp 4096 +16 % (A/B), a chunk less for about half of all prompt lengths ([below](#internal-prefill-checkpoints-2026-12-08)). Chat 13.9-17.1 t/s and long prompts 10-20 % apart in the runs of 2026-12-07/08, which changed only the prefill. On 2026-12-06 (chunks of 1088 tokens): 14.5 / 13.8 / 13.9 / 11.6 and 146 / 105 / 123 / 115 t/s, 3699 MiB. Needs the WSL 2 VM's 24 GB of [`.wslconfig`](.wslconfig) (~20.4 GiB used) and `VLLM_UVA_PIN_MAX_GB` (Windows pins only ~15 GiB). Text only. The QSA prefill with 8 warps on Turing and the int4 hyper-connections made prompts 1.8 times as fast as the first run (80 t/s) and freed the VRAM for 106496 instead of 32768 tokens; the int4 hyper-connections cost measurable quality at long contexts (mean KLD 6 times the noise floor at 24k tokens, the same retrieval score; [below](#quality-of-the-int4-hyper-connections)). On the T480 (MX150, KV cache in RAM): 8.6-9.1 t/s and 44-45 t/s |
| 26B-A4B without async scheduling | 106496 | 3905 MiB | 11.6 GiB | 15.1 / 14.5 / 14.0 / 13.1 t/s | 361-386 / 277-299 / 229 / 168-182 t/s | 20k tokens more context for ~10 % slower generation ([below](#async-scheduling)); commented-out lines in the configuration |
| 26B-A4B with the experts copied over PCIe for decode too | 98304 | 3691 MiB | 11.6 GiB | 5.2 / 5.2 / 5.2 / 4.9 t/s | 359 / 270 / 210 / 146 t/s | PCIe-bound |
| E4B before the CUDA-core kernels (exllama, Triton attention) | 30720 | 3859 MiB | 3.3 GiB | 25.8 / 11.5 / 9.0 (28k) / - t/s | 115 / 68 / 50 (28k) / - t/s | |
| E2B before the CUDA-core kernels | 131072 | 3129 MiB | 2.6 GiB | 66.5 / 18.4 / 11.1 / 6.5 t/s | 199 / 94 / 56 / 31 t/s | |

Quality: the CUDA-core kernels give the same answers as vLLM's own kernels (all 88 retrieval answers identical at
9k and 32k tokens, mean KL divergence 0.00026, no top-token flips; [below](#quality-of-the-cuda-core-kernels-2026-11-27)). Not measured: the quality of
E2B against E4B, and E2B with llama.cpp on this GPU. 26B-A4B: the retrieval scores with the CPU experts are the
same as with the GPU kernels, and those of vLLM and llama.cpp agree within the noise up to 91k tokens
([below](#quality)).

## The CPU experts without the barrier (2026-12-13)

The decode kernel of the CPU experts (`dp4a_w4a8_cpu.cpp`) ran two calls of its thread pool per layer: the gate_up
rows of all selected experts, a barrier, then the down rows in items of 32 output rows that read all 8 experts. Now
(`VLLM_DP4A_CPU_MOE_PIPELINE`, on by default) it is one call: each expert's 16 gate_up items are followed, 6 experts
later in the claim order (`VLLM_DP4A_CPU_MOE_PIPELINE_LAG`), by its 16 down items of 128 contiguous rows of that
expert, which wait only for that expert's gate_up items. Each slot's down output goes to its own FP32 row, and the
thread that ends the last down item of a chunk of rows weights and sums them in the old order, so the output is
bit-identical (checked for 1-4 tokens with Qwen4's and Gemma 4 26B's shapes, SiLU and GELU). With the gate and up rows
in one loop of 20d91e0 (from the T480) in both arms.

Offline, Qwen4-35B-A3B's decode shapes (8 random experts of 256 per layer, 8 layers in turn, 8 threads), both paths
alternating call by call in one process, mean ms per layer over blocks of 2000 calls:

| Variant | Barrier | One call | Change |
|---|---|---|---|
| lag 1, the final sum on one thread | 0.55-0.62 | 0.68-0.77 | +23 % (the sum alone 0.16 ms) |
| lag 1 | 0.58-0.74 | 0.56-0.69 | -2 to -6 % (7.4 waits per call) |
| lag 2 | 0.59-0.65 | 0.56-0.63 | -3 to -7 % |
| lag 3 | 0.57-0.66 | 0.53-0.60 | -6 to -8 % (2 waits per call; a noisier second run -9 to +9 %) |
| lag 4 | 0.42-0.59 | 0.40-0.54 | -5 to -9 % |
| lag 5 / 6 / 7 | 0.54-0.71 | 0.51-0.64 | -6 to -8 % / -9 to -10 % / -9 to -10 % |
| lag 8 (all gate_up items first) | 0.45-0.61 | 0.43-0.56 | -5 to -9 % |
| lag 6, down items of 64 / 256 rows | 0.43-0.68 | 0.42-0.62 | -1 to -9 % / -6 to -9 % |

In the server (one Qwen4 server, the path toggled before each chat, 12 rounds of 256 tokens per arm): **19.14 vs.
18.58 t/s** (median; mean 19.04 vs. 18.39), the one-call path faster in 9 of 12 rounds. A layer still takes
~0.53 ms against a plain 0.40 ms read of its 14 MB.

These measurements had software prefetches 1 KiB ahead in both arms (20d91e0), which are off by default since
(`VLLM_DP4A_CPU_MOE_PREFETCH`). Repeated offline without them on 2026-12-21 (lag 6): 0.43-0.69 vs. 0.44-0.74 ms per
layer, 5-7 % less in 8 of 9 blocks of 4000 calls (2 % in the first). The one-call path reads the compact scales too;
bit-identical with and without them, not measured in the server.

## Pre-gating and the profilers (2026-12-13)

With the image of c219904 (the debugging tools of [`../vllm/Dockerfile`](../vllm/Dockerfile)), Qwen4-35B-A3B's decode
step in the torch profiler: the GPU waits for the CPU's experts for half of it or more (0.68-1.33 ms per layer, varying
with the CPU's power state), the dp4a GEMVs of the dense layers take 13-15 ms, the rest of the GPU's kernels ~7 ms.

**The GPU's GEMVs are at the memory's limit.** Offline in CUDA graphs (M = 1, the decode shapes), the dp4a GEMV reads
its weights at 81-91 GB/s for 2048-32768 rows (8192 x 2048: 107 us), against 86 GB/s of a device-to-device copy. Only
the narrow ones are slower (1024 / 512 x 2048: 68 / 51 GB/s, ~0.1 ms of a step).

**The CPU's experts: neither pre-gating nor reading ahead helps.**

- *Pre-gating* (implemented and reverted): after a layer's experts, the CPU thread applied the next layer's router
  (an FP16 copy of the 40 routers, 40 MB) to this layer's MoE input and read the predicted experts' weights with the
  thread pool until the next layer was posted. The top 8 predicted covered 56-66 % of the next layer's experts. In
  one server, alternating chats of 256 tokens (median t/s, 4-6 rounds per arm):

  | Off | 2 experts | 4 experts | 4, gate and up only | 8, gate and up only | 8 experts |
  |---|---|---|---|---|---|
  | **18.2 / 18.4** | 17.6 | 17.1 | 17.1 | 16.7 | 16.2 (the first server) |

  With 4 experts the reads were complete in 98 % of the layers, yet the experts took 0.73 instead of 0.64-0.66 ms per
  layer: weights read in advance by the pool's threads did not make the computation faster, and the extra reads cost
  RAM bandwidth and power. (The 0.19 ms "cached" time below was of one layer computed again by the same threads, with
  the weights in each thread's own L2.)
- *Reading the next work item ahead* (each thread claims its next item of 32 rows and prefetches it before computing
  the current one, `_mm_prefetch` T0 / T1 / T2), offline: 0.88-0.94 / 0.54-0.84 / 0.70-0.80 ms per layer against
  0.58-0.61 ms without it.

**Where the CPU's time goes:** a plain read of 14 MB bursts (one layer's experts) with 4-12 threads and work items of
32 KB from a shared counter, as the kernel's pool, reaches 36 GB/s (0.40 ms), the RAM's limit in the WSL 2 VM (one
thread 18 GB/s, 16 threads 23 GB/s as the host's other work competes). The kernel's 0.58 ms is about this read plus
its cached compute time (0.19 ms): its loads and its arithmetic overlap poorly, but prefetching in either form did not
change that. Left: the kernel's structure (the two phases with a barrier between them, the gate and up rows in separate
streams), which is not worth a second copy of the experts in another layout while the step's other half (the GPU's
work) is already at its limit.

## 3264-token prefill chunks (2026-12-12)

Qwen4-35B-A3B prefills in chunks of 3264 tokens (3 KV cache blocks) instead of 2176 since 2026-12-12, and all
configurations take a cuBLAS workspace of 128 KiB per stream (`CUBLAS_WORKSPACE_CONFIG=:16:8` of
[docker-compose.yml](docker-compose.yml)), as on the T480 ([`../vllm-t480`](../vllm-t480/changelog.md#3264-token-prefill-chunks-2026-12-12)).
3264 had been slower here on 2026-12-08 (pp 4096 310 vs. 343 t/s); with the image of bb3b4ba (the fused MoE activation,
the hyper-connection combine in place) it is faster at 16k-32k tokens and peaks lower. Alternating runs on the same
evening (`bench_http.py --tests chat prompt depth --prompt-tokens 4096 --depth 16000 32000`):

| | 2176, cuBLAS 128 KiB | 3264, cuBLAS 128 KiB | 2176, cuBLAS 8 MiB (before) |
|---|---|---|---|
| pp 4096 | 300 / 307 t/s | 295 / 319 t/s | 286 t/s |
| 16k-token code prompt | 281 / 259 t/s | 294 / 301 t/s | 254 t/s |
| 32k-token code prompt | 290 / 262 t/s | 294 / 305 t/s | 260 t/s |
| chat | 16.5 / 15.2 t/s | 16.3 / 16.6 t/s | 16.4 t/s |
| generation after 16k / 32k tokens | 16.4, 15.5 / 16.4, 15.1 t/s | 16.3, 16.3 / 16.1, 12.8 t/s | 16.4 / 16.2 t/s |
| peak VRAM in the benchmark (while loading) | 3789 MiB (3739) | 3625 MiB (3759) | 3825 MiB (3775) |

Prompts of 16k-32k tokens 9-10 % faster on average (each chunk copies all experts over PCIe once), at a peak 164 MiB
lower; the smaller cuBLAS workspace alone saved 36 MiB at the same speed. The 12.8 t/s after 32k tokens in the second
3264 run is the intermittent slowdown of the generation after the benchmark's chats
([below](#the-image-of-bb3b4ba-2026-12-12-the-t480s-decode-kernels)), not the chunks: the generation does not prefill.

The committed configuration in a full run (`run.sh`-style: smoke test, the 200-prompt sweep, `bench_http.py --tests
chat depth --depth 32000`, `quality_http.py --tests retrieval --depth 8000`): the same KV cache (108414 tokens), all
200 prompts answered, retrieval 39/44 with a mean KLD of 0.021 against the 2176-token chunks (noise floor 0.035-0.042).
Its speeds were lower (chat 15.3, the 32k-token prompt 222, generation after it 11.7 t/s), as in the full run with
2176-token chunks that afternoon (15.5, 234, 15.3 t/s): both after the 200 requests of the sweep and several minutes of
load, so either the slowdown after many requests or a hotter laptop, not the chunks.

The cuBLAS workspace changes nothing measurable for the Gemma models, whose FP16 GEMMs on cuBLAS are small too: E4B in
two alternating pairs chat 55.7 / 52.4 vs. 55.2 / 54.0 t/s, the 32k-token prompt 560 / 501 vs. 548 / 533 t/s, edits
79.0 / 77.2 vs. 79.2 / 79.1 t/s and an image 1682 / 1486 vs. 1456 / 1444 ms (8 MiB vs. 128 KiB); E2B and 26B-A4B in one
run each within their variation of the day (E2B chat 71.1, the 32k-token prompt 1578 t/s; 26B-A4B 15.2 and 251 t/s).

## The CPU experts on the i7-1260P (2026-12-12)

The CPU computes the 8 selected experts of each of the 40 layers in each decode step (the GPU waits for them for about
half of a step). The i7-1260P (Alder Lake: 4 performance cores with Hyper-Threading and 8 efficiency cores) has
AVX2 and AVX-VNNI but no AVX-512; the WSL 2 VM sees it as 8 cores with 2 threads each, which hides which are which.
The kernel ([`../vllm/patches/dp4a_w4a8_cpu.cpp`](../vllm/patches/dp4a_w4a8_cpu.cpp)) is compiled with
`-march=native`, so it uses `vpdpbusd` (AVX-VNNI), 8 weight blocks per iteration with vector scale conversion, and its
threads take work items of 32 rows from a shared counter, so slower cores take fewer items.

A decode call of one layer with Qwen4's shapes (256 experts, top 8, hidden 2048, expert size 512: 14 MB of weights per
call), offline over 8 layers of synthetic experts (3.6 GB, far more than the 18 MB L3), the kernel's own timer:

| | Gate/up + down | Per call |
|---|---|---|
| 8 threads (the configuration), weights from RAM | 0.38 + 0.22 ms | **0.58-0.61 ms** (~24 GB/s of weights) |
| 8 threads, one layer and one routing (weights mostly in the caches) | 0.12 + 0.07 ms | 0.19 ms |
| 1 thread, from RAM / from the caches | | 1.02 / 0.83 ms |
| 4 / 6 / 12 threads, from RAM | | 1.35 / 0.77 / 0.69 ms |
| 8 threads pinned to `0,2,...,14` / `0-7` (`VLLM_DP4A_CPU_MOE_CPUS`) | | 0.66-0.74 / 0.66 ms |
| 8 threads with software prefetch 2 / 4 / 8 rows ahead | | 0.70-0.79 / 0.70-0.71 / 0.75-0.78 ms |

With 8 threads the kernel waits for the RAM: from the caches, the same work takes a third of the time, while a single
thread is bound by its arithmetic (0.83 vs. 1.02 ms). It reads ~24 GB/s of the ~40 GB/s that dual-channel DDR4-3200
gives in practice. Neither software prefetching (the hardware prefetchers keep up; the extra instructions cost more)
nor pinning helps: pinned threads still run on whichever host cores Windows gives their vCPUs, and it places unpinned
ones better. The inner loop is not the limit, so a rewrite with row-interleaved weights (as llama.cpp's repacked AVX2
formats) would gain little, and it would need a second copy of the experts, as the GPU's prefill reads the same
pinned weights.

What could still pay off is to keep the RAM busy while the GPU computes: the GPU's part between two MoE layers
(~0.4 ms) is about as long as reading a layer's 8 experts (14 MB) into the L3. If the next layer's experts were
predicted from the current hidden state with the next layer's router (pre-gating), a thread could prefetch them
meanwhile, and the computation would run at the cached speed (0.19 instead of 0.58 ms): up to ~15 ms of a ~60 ms step.
Wrong predictions only cost the bandwidth. Tried the next day: slower ([above](#pre-gating-and-the-profilers-2026-12-13)).

## vLLM v0.35.0 (2026-12-12)

The image went from vLLM v0.34.0 (tag `v0.34`) to v0.35.0 (tag `v0.35`: PyTorch 2.14.0, CUDA 13.2, Python 3.14) with
[`../vllm/v0.35.patch`](../vllm/v0.35.patch) and, on top of it, [`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch),
ported for the T480 on 2026-12-11 ([`../vllm-t480`](../vllm-t480/changelog.md#vllm-v0350-2026-12-11-to-2026-12-14)). Both are in the generic
image, as their parts for small GPUs are active only with the variables of [docker-compose.yml](docker-compose.yml). The
sections below name `v0.34.patch`, where these parts were developed. New in the configurations: `renderer-num-workers: 1`
(v0.35.0 takes 4 by default, each with a copy of the tokenizer).

Both images back to back with the same short tests (`bench_http.py --tests chat depth [image edit] --depth 32000
--chat-n-predict 256 --long-requests 1`, `quality_http.py --tests retrieval --depth 8000`), v0.34.0 / v0.35.0, two or three
alternating pairs. These numbers are not comparable to those of the summary table, whose tests are longer:

| | v0.34.0 | v0.35.0 |
|---|---|---|
| **Gemma 4 E4B:** chat | 55.4 / 53.5 t/s | 52.0 / 53.9 t/s |
| 32k-token prompt | 568 / 563 t/s | 559 / 568 t/s |
| after 32k tokens | 40.4 / 40.1 t/s (draft acceptance 42.6 %) | 34.9 / 36.2 t/s (34.9 %) |
| the same, 59 seeds | 37.6 t/s (acceptance 38.8 %) | 36.8 t/s (39.6 %) |
| edits | 82.5 / 83.2 t/s | 82.3 / 82.9 t/s |
| image (1280x960), mean of 5 | 1348 ms | 1376 ms |
| retrieval at 9.4k tokens | 43/44 | 43/44 (mean KLD 0.00037) |
| peak VRAM, least available RAM | 3817-3829 MiB, 14.6 GiB | 3801-3815 MiB, 13.9 / 14.4 GiB |
| **Gemma 4 E2B:** chat | 81.7 / 74.7 t/s | 76.4 / 73.0 t/s |
| 32k-token prompt | 1667 / 1449 t/s | 1605 / 1514 t/s |
| after 32k tokens | 57.3 / 56.4 t/s | 49.3 / 55.1 t/s (the same acceptance) |
| edits | 102.3 / 102.9 t/s | 90.6 / 104.4 t/s |
| image (1280x960) | 1371 / 1230 ms | 1044 / 1131 ms |
| retrieval at 9.4k tokens | 38/44 | 38/44, all log-probabilities identical |
| peak VRAM, least available RAM | 3483 MiB, 15.5 / 15.3 GiB | 3483-3485 MiB, 15.7 / 15.2 GiB |
| **Gemma 4 26B-A4B:** chat | 13.1 / 14.1 / 11.6 t/s | 12.2 / 14.2 / 14.3 t/s |
| 32k-token prompt | 286 / 283 / 284 t/s | 280 / 263 / 281 t/s |
| after 32k tokens | 12.8 / 13.9 / 13.5 t/s | 12.0 / 14.0 / 13.4 t/s |
| image (1280x960) | 6.1 / 5.6 / 5.3 s | 10.4 (compiling) / 6.0 / 5.2 s |
| retrieval at 9.4k tokens | 35/44 | 35/44 (mean KLD 0.0015) |
| peak VRAM, least available RAM | 3351-3363 MiB, 5.3 / 5.2 / 5.3 GiB | 3353 MiB, 5.0 / 5.1 / 5.2 GiB |
| **Qwen4-35B-A3B:** chat | 13.1 / 14.6 t/s | 7.5 (compiling) / 15.0 t/s |
| 32k-token prompt | 138 / 149 t/s | 129 (compiling) / 148 t/s |
| after 32k tokens | 12.3 / 12.5 t/s | 11.0 / 11.4 t/s |
| the same, 20 seeds | 15.8 t/s | 15.7 t/s |
| retrieval at 9.4k tokens | 39/44 | 41/44 (mean KLD 0.027, noise floor 0.035-0.042) |
| peak VRAM, least available RAM | 3683-3687 MiB, 3.5 / 2.4 GiB | 3687-3689 MiB, 3.2 / 2.5 GiB |

**No regressions.** The differences above 5 % did not hold up:

- **The first runs in an empty compile cache.** Triton compiled kernels during the first requests of v0.35.0 (the log's
  `JIT compilation during inference`), which made Qwen4's chat 7.5 instead of 15.0 t/s and a 26B-A4B image 10.4 s.
- **Another generated text.** E4B's answer after 32k tokens drafted worse with v0.35.0 (34.9 instead of 42.6 % accepted,
  the same in both pairs, as the benchmark's seed is fixed): 2.05 instead of 2.28 tokens per step, equally fast steps.
  With 59 seeds, v0.35.0 was 2 % slower with a slightly higher acceptance. Likewise, Qwen4's generation after 32k tokens
  was 9 % slower with the benchmark's seed in both pairs, but 1 % with 20 seeds, and a torch profile of 33 decode steps
  after 53k tokens shows the same kernels in the same times (7.06 vs. 7.09 s of GPU time): upstream's rewritten QSA
  attention of Qwen4Exp is as fast here.
- **The variation of this laptop.** E2B's chat and long-context generation were 6 and 14 % slower in the first pair, 2
  and 2 % in the second; 26B-A4B's prompts 2, 7 and 1 % in three pairs.

Both images keep a CPU core busy while generating (the engine's main thread at ~100 % with E2B), so the sleeping wait
of `v0.35.patch` changes nothing measurable here (with the experts on the CPU, its 8 threads poll anyway). Qwen4's KV
cache holds 108414 tokens with both. Prompts of every length from 1 to 200 tokens gave sensible continuations with
both (12 of the 200 greedy 8-token answers differ). The memory is the same: the VRAM within 15 MiB, the least available
RAM on average 0.1-0.2 GiB lower with v0.35.0.

### The image of bb3b4ba (2026-12-12): the T480's decode kernels

The v0.35 image built from `bb3b4ba` has the T480's Qwen4 changes of the same day
([`../vllm-t480`](../vllm-t480/changelog.md#decode-kernels-2026-12-12)): the int4 GEMV for rows of K <= 512, the
hyper-connection mix in one kernel (`VLLM_HC_UP_MIX`), and the MoE's `silu(gate) * up` in the epilogue of its GEMM
(`VLLM_DP4A_MOE_SILU_MUL`), all on by default. The T550 needs no configuration change: its RoPE table stays on the GPU
and its KV cache is not in RAM.

**A fix for the experts in pageable RAM.** That image failed at Qwen4's first prefill chunk here
(`AssertionError: (17408, 1024) (17825792) <= torch.Size([2176, 4096])`): `workspace_shapes` sizes the MoE workspace for
the fused activation, but the prefill of the 9 layers whose experts are in pageable RAM (`_apply_pageable_gpu`, which
the T480 does not use) still wrote the gate and up outputs to it. [`dp4a_moe.py`](../agx_ai/vllm/patches/dp4a_moe.py) now
fuses the activation there too, under the same condition. `check_dp4a_kernels.py silu_mul` checks the fused GEMM also
for one group of experts with `e_hi`: on Turing, 0-45 of 2.5-13.4 million values differ from the separate activation,
by 1 ULP (0.000244), and a group of 64 experts at 3264 tokens takes 8.0 instead of 9.0 ms.

The same short tests as above, with the fixed image (two runs each):

| | v0.35.0 (fe11358), above | bb3b4ba with the fix |
|---|---|---|
| **Gemma 4 E4B:** chat | 52.0 / 53.9 t/s | 54.6 / 55.5 t/s |
| 32k-token prompt; after it | 559 / 568; 34.9 / 36.2 t/s | 550 / 540; 36.4 / 37.0 t/s |
| edits; image | 82.3 / 82.9 t/s; 1419 / 1672 ms | 77.5 / 79.2 t/s; 1438 / 1432 ms |
| retrieval at 9.4k tokens | 43/44 | 43/44 (mean KLD 0.00036 against v0.35.0) |
| **Gemma 4 E2B:** chat | 76.4 / 73.0 t/s | 72.3 / 72.3 t/s |
| 32k-token prompt; after it | 1605 / 1514; 49.3 / 55.1 t/s | 1574 / 1456; 58.3 / 56.3 t/s |
| edits; image | 90.6 / 104.4 t/s; 1044 / 1131 ms | 105.1 / 108.4 t/s; 989 / 1190 ms |
| retrieval at 9.4k tokens | 38/44 | 38/44, all log-probabilities identical |
| **Gemma 4 26B-A4B:** chat | 12.2 / 14.2 / 14.3 t/s | 15.3 / 15.9 t/s |
| 32k-token prompt; after it | 280 / 263 / 281; 12.0 / 14.0 / 13.4 t/s | 259 / 256; 14.2 / 14.9 t/s |
| image | 10.4 (compiling) / 6.0 / 5.2 s | 7.0 / 5.0 s |
| retrieval at 9.4k tokens | 35/44 | 36/44 (mean KLD 0.0049 against v0.35.0, 4 top-token flips) |
| **Qwen4-35B-A3B:** KV cache, peak VRAM | 108414 tokens, 3687-3689 MiB | 108414 tokens, 3775 MiB while loading, 3827 MiB |
| retrieval at 9.4k tokens | 41/44 | 40/44 (mean KLD 0.021 against v0.35.0, noise floor 0.035-0.042) |

The Gemma models run as before. The 26B-A4B's prefill takes the fused activation (its experts' GEMMs are the same
dp4a MoE), which changes some roundings: a mean KLD of 0.0049 instead of 0.0015 between v0.34.0 and v0.35.0, at a
better retrieval score.

**Qwen4 in one session, alternating** (`bench_http.py --tests chat depth`, after a warm-up run of each image, each on
a compile cache of its own; fe11358 / fixed bb3b4ba):

| | fe11358 | bb3b4ba with the fix |
|---|---|---|
| chat | 15.9 / 16.8 t/s | 16.4 / 16.6 t/s (15.5 in the run with the quality test, 82-86 °C) |
| 32k-token prompt (code) | 157 / 152 t/s | 267 / 262 t/s |
| after it | 12.9 / 12.9 t/s | 15.8 / 16.6 t/s |
| `VLLM_DP4A_MOE_SILU_MUL=0` / `VLLM_HC_UP_MIX=0` | | chat 16.6 / 15.6, prompt 258 / 262, after it 15.3 / 16.3 t/s |

The fused hyper-connection mix makes the chat ~6 % faster and the fused activation the prompts ~3 %, as on the T480.
The gap at 32k tokens is not in the kernels: on a fresh server, both images prefill the benchmark's 32k-token request
in 113 s (283 t/s) and generate its 256 tokens in ~16 s, and so do random words of 32k tokens (113.3 vs. 111.2 s) and
9-10k-token prompts of code or words (35 s, the same kernels in the same times in a torch profile). Only after the
benchmark's six chat requests did the old image take 1.8 times as long for it, in all three runs of the evening, as the
morning's v0.34.0 and v0.35.0 also did (138-149 t/s above); not swap (127 MiB, constant) nor the prefix cache (0 %). The
cause was not found; the record of 2026-12-09 (282-286 t/s at 16k-32k) had no such slowdown, and neither has bb3b4ba.

**One crash in seven runs.** The first run of the fixed image (an empty compile cache for the new kernels) failed at
the 107th of the 200 sweep prompts: `CUDA error: unknown error` at the copy of `w4a8_moe_cpu_split_wait`, in the
CPU/GPU split of a 107-token prefill, which killed the engine (no driver reset in the Windows event log). It did not
recur in six more sweeps of 1-200 tokens with that image (one with `CUDA_LAUNCH_BLOCKING=1`, one on a fresh compile
cache), nor in two with the image of fe11358 ([TODO.md](TODO.md)).

## Qwen4-35B-A3B (2026-12-06)

[`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml): Qwen4-35B-A3B with its int4 experts in RAM, its n-gram
(PLE) table on the SSD and **106496 tokens of context** in 1.345 GB of FP8 KV cache on the GPU. It needs the WSL 2
VM's 24 GB of [`.wslconfig`](.wslconfig) (~20.4 GiB used; Windows keeps ~8 GB), and `v0.34.patch` of 2026-12-08. The
decode computes the selected experts on the CPU and the prefill copies them over PCIe, as for
[26B-A4B](#gemma-4-26b-a4b-qat-2026-11-28).

| Qwen4-35B-A3B | Context (KV cache) | Peak VRAM | Chat | tg at 16k / 32k / 64k / 94k | pp 4096 / at 16k / 32k / 64k / 94k |
|---|---|---|---|---|---|
| First run: the QSA prefill with 1 warp, BF16 hyper-connections | 32768 (0.5 GB) | 3575 MiB | 13.6 t/s | 13.4 / - / - / - t/s | 80 / 60 t/s |
| The QSA prefill with 8 warps | 32768 (0.5 GB) | 3575 MiB | 11.2 t/s | 11.1 / - / - / - t/s | 109 / 83 t/s |
| int4 hyper-connections | 32768 (0.5 GB) | 3005 MiB | 14.5 t/s | 13.3 / - / - / - t/s | 136 / 112 t/s |
| The same, more KV cache | 65536 (1.0 GB: 78643 tokens) | 3401 MiB | 13.9 t/s | 14.1 / 13.1 / 8.7 (60k) / - t/s | 147 / 113 / 125 / 111 (60k) t/s |
| The configuration of 2026-12-06 (measured with 98304) | 106496 (1.3 GB: 107151 tokens) | 3699 MiB | 14.5 t/s | 13.8 / 13.9 / 11.6 / 11.1 t/s | 146 / 105 / 123 / 115 / 113 t/s |
| Prefill chunks of 2176 tokens (2026-12-07, two runs) | 106496 (1.3 GB: 107151 tokens) | 3695-3759 MiB | 13.9-17.1 t/s | 13.3-16.3 / 14.5-15.6 / 14.1-15.0 / 12.3-14.1 t/s | 168-176 / 140-167 / 150-160 / 151-163 / 145-161 t/s |
| Also the internal prefill checkpoints and the overlapped pageable copies (2026-12-08) | 106496 (1.345 GB: 108414 tokens) | 3591 MiB | 14.2 t/s | 14.4 / 11.4 / 12.5 / 11.1 t/s | 206 / 137 / 147 / 142 / 140 t/s |
| Also the CUDA-core QSA attention and FP16 linear layers (2026-12-08, two runs) | 106496 (1.345 GB: 108414 tokens) | 3781 MiB | 14.1-15.8 t/s | 13.9-15.9 / 13.8-16.4 / - / - t/s | 305-343 / 175-238 / 226-292 / - / - t/s |
| Also the n-gram rows with direct I/O, 2 copies of the tokenizer and `malloc_trim` (2026-12-09, two runs) | 106496 (1.345 GB: 108414 tokens) | 3781 MiB | 15.2-15.9 t/s | 16.0 / 14.1 / - / - t/s | 338-346 / 282 / 286 / - / - t/s |
| The same, on a slower evening (2026-12-10, control) | 106496 (1.345 GB: 108414 tokens) | 3781 MiB | 12.5-13.1 t/s | - | 246-318 / - t/s |
| **The configuration**: also the n-gram rows on a thread and `cc_gemv` (2026-12-10, that evening; decode +5 % in an A/B in one server) | **106496** (1.345 GB: 108414 tokens) | **3683 MiB** | **11.6-12.9 t/s** | 12.4 / 10.5 / - / - t/s | **207-208** / 175 / 208 / - / - t/s |

The chat of the second row was lower than in the runs before and after it, which the change could not cause (it is in
the prefill of more than 2048 tokens only): run-to-run variation. The prompts of up to 94k tokens are about as fast as
4096 tokens, as QSA attends to at most 2048 selected keys per query and the Gated DeltaNet layers do not grow with the
context; at 94k tokens, the first token takes 11 minutes (14 minutes on 2026-12-06). The last two rows varied more
between runs and sessions (10-20 %; at 32k: 7.9-13.7 t/s within the last run) than the changes, which were in the
prefill only, could explain: the CPU computes the experts under the laptop's power limit, and the prompts of 16k
tokens and more take as many chunks with the internal checkpoints as without.

llama.cpp has not been tried with Qwen4 on this laptop. On the T480 (Pascal, 2 GB,
[`../vllm-t480`](../vllm-t480/README.md)), vLLM generates the same model at 8.6-9.1 t/s and processes prompts at
44-45 t/s, with its KV cache in RAM.

### Prefill chunks of 2176 tokens (2026-12-07)

Each prefill chunk copies all experts to the GPU over PCIe (6.8 s of pinned and 2.0 s of pageable copies in a
4352-token prefill of 23.3 s), so fewer chunks make prompts faster. With prefix caching, vLLM ends the chunks of a
hybrid model at the blocks of its KV cache (`mamba_cache_mode` 'align'; 1088 tokens here), so
`max-num-batched-tokens: 2048` gave chunks of 1088 tokens. Multiples of the block size (A/B in one session; the second
turn of a 9.2k-token chat continues from the cached first turn):

| max-num-batched-tokens | pp 4096 | Chat | at 16k: pp / tg | Two-turn chat: turn 1 / turn 2 | Peak VRAM (16k) |
|---|---|---|---|---|---|
| 2048 (chunks of 1088) | 155 t/s | 14.6 t/s | 119 / 14.7 t/s | 80.5 / 6.0 s | 3701 MiB |
| **2176** (2 blocks) | **179 t/s** | 16.5 t/s | **153** / 16.6 t/s | **63.3** / 5.7 s | 3695-3701 MiB |
| 3264 (3 blocks) | 195 t/s | 15.0 t/s | 143 / 14.6 t/s | 65.7 / 7.7 s | 3779 MiB |

3264 made the 4096-token prompt faster (2 instead of 3 chunks) but not the longer ones, and peaked 80 MiB higher, so
the configuration uses 2176. (With chunks of 1024 on 2026-12-06, vLLM re-aligned to the blocks with chunks of 1024
and 64 tokens.)

### Internal prefill checkpoints (2026-12-08)

The scheduler also ends a chunk at the last block boundary before the end of a prompt, to cache the Gated DeltaNet
states there, unless every Gated DeltaNet layer can emit those states from within a chunk, which in vLLM v0.34 only
FlashInfer's prefill does (Hopper and newer). The recurrent prefill kernel of `v0.34.patch` (`gdn_rec.cu`) steps
through the tokens anyway, and since 2026-12-08 it also writes the state at that offset
(`VLLM_GDN_RECURRENT_PREFILL_CHECKPOINTS`, default 1; [`../vllm/README.md`](../vllm/README.md)). A 4096-token
prompt then takes 2 instead of 3 chunks of up to 2176 tokens. A/B with the same image:

| Internal checkpoints | pp 4096 | at 16k: pp / tg | Cold prompts of 4096 / 3500 tokens |
|---|---|---|---|
| Off (the scheduler splits off the last block) | 179 t/s | 139 / 11.3 t/s | 27.3 / 22.4 s |
| **On** | **207 t/s** | 135 / 10.9 t/s | **21.5 / 18.1 s** |

The 16k prompt (16038 tokens) was within the variation. The checkpoint states are bit-identical to the final states
of the prefixes. A prompt continued from a cached checkpoint matched its cold computation as closely as with the
split: the first token's top-5 logprobs were 0.10-0.31 apart (0.15-0.65 with the split), and the greedy tokens of
natural text diverged only where the top two were close. Each request takes a mamba block more of the KV cache
(~31 MiB), so the configuration has 1.345 instead of 1.3 GB for its 106496 tokens. The first build reserved the
checkpoint buffer from vLLM's workspace during the warmup, which kept ~490 MiB more VRAM after it (peak 3843 MiB at
16k); the buffer is now a plain PyTorch allocation (2 MiB).

### CUDA-core QSA attention and linear layers (2026-12-08)

In the prefill profile ([below](#where-the-time-goes-2026-12-08)), the QSA sparse attention took 29 % of the time and
cuBLAS's FP16 GEMMs another 7 %, both slow without tensor cores. Changed in `v0.34.patch` ([`../vllm/README.md`](../vllm/README.md)):

- **The QSA prefill attention on the CUDA cores** (`qsa_cc.cu`, until now only below sm_70): Triton's kernel runs
  `tl.dot` as FMA loops on Turing's CUDA cores. Now also used on the Turing GPUs without tensor cores (by name), in a
  variant with two warps per query row and KV head (4 query heads each: half the registers, twice the warps per SM)
  and half2 products for Q K^T and P V (FP32 scores, softmax and accumulators). Per layer and 2176-token chunk over
  2048 selected keys (at 8192 tokens of context): Triton 410 ms, the Pascal variant 62 ms, the new one 55.5 ms;
  outputs within 1e-4. Prefetching the next tile of keys spilled registers (59-96 ms).
- **The remaining unquantized FP16 linear layers on the CUDA cores** (`VLLM_CUDA_CORE_LINEAR: "qwen4_exp_text"` in
  [`docker-compose.yml`](docker-compose.yml)): the router (256 x 2048), the indexer projection (640 x 2048) and the
  Gated DeltaNet a/b projections (64 x 2048), 81 layers, on the `cc_gemm` of the vision towers for prefill batches
  where it is faster: 2.3 instead of 16.2 ms (640 columns), 3.3 instead of 7.3 ms (256) and 0.7 instead of 1.9 ms (64)
  for 2176 rows. Decode keeps cuBLAS, which is faster for single rows.
- **The activation quantization of the dp4a GEMMs** with 8 values per thread: 0.16 instead of 0.28 ms for 2176 x 2048
  (~86 GB/s), bit-identical.

A/B with the image before the change (`ck`) and after (`k1`), and another session at the same and larger chunks:

| Image | max-num-batched-tokens | pp 4096 | Chat | at 16k: pp / tg | at 32k: pp / tg | Peak VRAM |
|---|---|---|---|---|---|---|
| Before | 2176 | 216 t/s | 16.4 t/s | 164 / 14.8 t/s | 168 / 15.1 t/s | 3591 MiB |
| **After** | **2176** | **305** t/s | 14.1 t/s | **175** / 13.9 t/s | **226** / 13.8 t/s | 3781 MiB |
| After, second session | 2176 | 343 t/s | 15.8 t/s | 238 / 15.9 t/s | 292 / 16.4 t/s | 3781 MiB |
| After, second session | 3264 | 310 t/s | 13.0 t/s | 211 / 14.6 t/s | 270 / 13.9 t/s | 3809 MiB |

The decode is unchanged in the code (its chat speeds are the run-to-run variation, 13.4-17.1 t/s since 2026-12-06).
Chunks of 3264 tokens remain slower than 2176 and peak higher. The VRAM before the first request varied between 2791
and 3325 MiB with the same image in different sessions; with the new image it was 3057 MiB in both sessions, leaving
~90 MiB below the ~3870 MiB where the Windows driver fails. Quality against the image before (6k and 24k tokens,
[`../benchmark/results/t550-quality.jsonl`](../benchmark/results/t550-quality.jsonl)): retrieval 77/88 vs. 75/88,
mean KLD 0.044 over 567 answer tokens with 8 top-token flips, as for other kernel changes in FP16.

Measured for the decode and not changed:

- **Splitting each layer's experts between the CPU and the GPU**, the GPU reading its share from pinned RAM: the CPU
  computes 8 experts in 0.63 ms and 6 in 0.58 ms (~0.1 ms fixed), while the GPU's zero-copy GEMV took 0.86 ms for 1
  expert and 1.14 ms for 2 (~5 GB/s over PCIe), so any GPU share would be slower than the CPU alone.
- **The dense GEMVs** run at 86-91 GB/s of the VRAM's bandwidth with every tiling tried; the shared expert already
  runs on a side stream during the router, and overlapping more saves at most 0.03 ms per layer.
- **A VRAM cache of the most used experts**: over 12299 decode tokens, the 8 most used experts of each layer took
  16.1 % of the selections (uniform: 3.1 %), but the 64 most used overall only 4.6 % (108 MiB of VRAM), 128 8.1 %
  (216 MiB). The decode would gain ~2 % for VRAM that holds ~9k tokens of context, and there is none to spare.
- **Lower GPU clocks during the decode**, so that the CPU, which shares the cooling, keeps higher clocks:
  `nvidia-smi -lgc` / `-pl` need administrator rights on Windows; not tested.
- **n-gram drafting**: each drafted token adds its own experts to the CPU's work, and vLLM 0.34 verifies all drafts even without a match: with 26B-A4B, chat was 60 % slower and only verbatim copies 20 % faster ([below](#speculative-decoding-not-used)). Not tried with Qwen4.

### The n-gram rows (2026-12-09)

Each step reads 16 rows of 128 bytes per token (FP8) of the n-gram (PLE) table from the checkpoint on the SSD.
vLLM's disk offload reads them with one buffered `preadv` per row from Python, after `torch.unique`, while the GPU
waits for them. Timed in the server (the same benchmark):

| | Per decode step | Per prefill chunk (1278 tokens on average) | Page cache |
|---|---|---|---|
| vLLM's reads | 4.54 ms | 1041 ms (0.81 ms per token, ~28 % of a prompt) | grew by gigabytes (128 KiB of read-ahead per row) |
| **Direct I/O into a 64 MiB row cache** (`VLLM_PLE_DIRECT_IO=1`) | **4.03 ms** | **232 ms** | does not grow |

[`../agx_ai/vllm/patches/ple_rows.py`](../agx_ai/vllm/patches/ple_rows.py) and
[`../vllm/patches/ple_rows.cpp`](../vllm/patches/ple_rows.cpp): one C++ call per plane looks the rows up in a
direct-mapped cache, reads each distinct missing row once with `O_DIRECT` (its one or two 512-byte sectors) from up to
32 threads with at least 4 rows each, and writes them into the step's host buffer. The decode missed 59 % of its rows
(9.4 of 16: new n-grams), a prefill 33-67 %. Each read took 0.15-0.18 ms in an idle container but 0.35-0.48 ms per
missing row (0.9 ms serially) in the running server, so the decode's reads stay at ~3 ms:

| Decode, the same server | Reads per step | Chat |
|---|---|---|
| 1 row per thread | 3.58 ms (7.5 misses) | 16.1 t/s |
| 2 rows per thread | 2.62 ms (6.4 misses) | 16.0 t/s |
| **4 rows per thread** (the default) | 3.28 ms (9.3 misses) | 15.9 t/s |
| serial | 5.50 ms (6.0 misses) | 13.3 t/s |

The first version released the GIL in every call and let `torch.unique` and `index_select` run in Python: 4.6 ms per
decode step, 1.3 ms even when all rows were in the cache. Offline, a prefill chunk's 20000 rows took 541 ms with 8
threads, 301 with 16, 260 with 32 and 242 with 64.

### RAM of Qwen4-35B-A3B (2026-12-09)

The WSL 2 VM has 23.5 GiB ([`.wslconfig`](.wslconfig)); with the server running, 2.2-2.9 GiB of it was available,
and during benchmarks the VM swapped 0.2-1.0 GiB of the processes (in one run 0.6 GiB of the engine core, whose
pageable experts are ordinary anonymous memory; a 32k-token prompt alone, timed every second, did not swap). From
`/proc/PID/smaps_rollup`, glibc's `mallinfo2`, and a census of the Python objects by a thread in each process (after
`gc.unfreeze()`, as vLLM freezes them):

| | Anonymous memory | Of which |
|---|---|---|
| Engine core | 18.6-19.0 GiB (varied by ~0.45 GiB between starts) | The weights 17.14 GiB (13.35 GiB pinned, 3.80 GiB pageable: the experts 16.9 GiB, the int4 embedding 0.27 GiB); its heap 1.1 GiB, nearly all of it live (1134 of 1190 MiB); the imports, the CUDA context and cuBLAS ~0.7 GiB (measured in an empty container) |
| API server | 1.2 GiB | The imports ~0.57 GiB (`torch` 278 MiB, `transformers` 22, `vllm.config` 144, the API server's modules 125); its heap ~0.5 GiB, with 4 copies of the tokenizer (57 MiB each for Qwen4's 248k tokens) |
| Page cache | 2-3.6 GiB under load | The n-gram rows read from the SSD (128 KiB of read-ahead per row) and the checkpoint |

The API server's memory (resident and swapped), after startup / after the benchmark:

| | API server | Speed (pp 4096 / chat) |
|---|---|---|
| Before | 1229 / 1243 MiB | 338 t/s / 15.0 t/s |
| `malloc_trim` every 30 s (`VLLM_MALLOC_TRIM_INTERVAL=30`) | 1147 / 1160 MiB | 343 t/s / 15.5 t/s |
| + 2 instead of 4 copies of the tokenizer (`VLLM_RENDERER_TOKENIZER_COPIES=1` and the processor uncached) | 1037 / 1048 MiB | 338 t/s / 16.1 t/s |
| **+ the n-gram rows with direct I/O** (the configuration) | **1019 / 1032-1086 MiB** | 338-346 t/s / 15.2-15.9 t/s |

- The tokenizer copies ([`../vllm/v0.34.patch`](../vllm/v0.34.patch), `renderers/hf.py`): the renderer cached the HF
  processor, of which it uses only the chat template, with its own tokenizer, and its pool of tokenizers for its
  worker thread holds `renderer_num_workers + 1` deep copies (2); now the processor is loaded uncached and the pool
  holds one copy (a call while it is in use makes a temporary one).
- `malloc_trim` ([`../agx_ai/vllm/patches/malloc_trim.py`](../agx_ai/vllm/patches/malloc_trim.py), imported by a
  `.pth` file in every Python process of the image): glibc returns free memory only from the top of a heap. The
  engine core's heap is live memory, so it gained little there (~-50 MiB).
- The row cache of the n-gram rows takes 64 MiB in the engine core, but the page cache no longer grows by gigabytes
  with them, which pushed the API server into swap ([above](#the-n-gram-rows-2026-12-09)).

Not done:

- Hiding `torchvision`, which `transformers` imports at startup in both processes although a text-only model does not
  use it: 9 MiB less, as its dependencies are imported anyway.
- `malloc_trim` once with `gdb`: -380 MiB in the API server right after startup, but `gdb` crashed the engine core
  (the CUDA driver under WSL 2 does not survive the ptrace stop), and the periodic trim shows that the heap grows back.
- Mapping the 3.8 GiB of pageable experts from the checkpoint file instead of copying them into anonymous memory:
  they are repacked into the q4_0 layout when loaded, so this needs a repacked checkpoint and its own loader, and the
  decode reads them all the same (the kernel could only evict them under memory pressure, which would slow the decode
  instead of swapping).

### Decode steps without host syncs (2026-12-10)

A decode step took 39-66 ms on the GPU in the profile of 2026-12-08 (natural text): the wait for the CPU's experts
21-36 ms (40 layers of 0.53-0.9 ms), the int4 GEMVs 11.9 ms (316 launches; the large ones at ~90 GB/s, the VRAM's
bandwidth), cuBLAS's FP16 GEMVs 2.2 ms, the Gated DeltaNet recurrence 0.7 ms, the rest ~1 ms. Between the steps the
GPU idled 2-5 ms: before each step, vLLM's disk offload synchronized the stream to read the step's n-gram rows on the
host, so the host read the rows and prepared the step while the GPU waited.

**The n-gram rows on a thread** (`VLLM_PLE_ASYNC_TOKENS`, by default all steps): the rows are needed only at the
PLE layer, layer 2 of Qwen4-35B-A3B, so the step posts its n-gram ids (computed on the GPU) to a thread of the row
reader with a small kernel, the thread reads the rows into mapped pinned memory while the GPU computes layers 0 and
1, and a kernel before the PLE layer waits for them ([`../vllm/patches/ple_rows_gpu.cu`](../vllm/patches/ple_rows_gpu.cu),
[`../vllm/patches/ple_rows.cpp`](../vllm/patches/ple_rows.cpp)). A decode step thus needs no host sync and stays one
CUDA graph. A/B tests in one server, toggled by a file between the decode steps (4 prompts of 192 tokens per arm and
round, the arms interleaved):

| Decode, natural text (median of 16 requests) | The step as before | Changed |
|---|---|---|
| Upper bound: no n-gram rows read at all (wrong outputs) | 16.1 t/s | 17.1 t/s (+6 %) |
| **The rows on the thread** vs. with the old host sync and read added back | 13.8 t/s | **14.4 t/s (+5 %)** |

The thread polls the mailbox every 100 us (under 1 % of a core). The prefills' rows go through the thread too, which
neither helped nor hurt measurably: in an A/B in one server (pp 4096, 9 runs per arm, interleaved), 101-272 t/s
(median 204) with the thread and 176-246 t/s (median 196) with the old host sync and read; against the committed
configuration of the same evening, pp 4096 315 vs. 318 t/s and chat 13.9 vs. 13.1 t/s. Only block 0 of the wait
kernel polls the mailbox over PCIe, which the expert copies of a prefill need (the one run with all 64 blocks polling
processed prompts at 215 t/s).

| The configuration of 2026-12-10, same evening | pp 4096 | Chat | at 16k: pp / tg | at 32k: pp / tg |
|---|---|---|---|---|
| The configuration of 2026-12-09 (control) | 246-318 t/s | 12.5-13.1 t/s | - | - |
| **The rows on a thread and `cc_gemv`** (two runs) | 207-208 t/s | 11.6-12.9 t/s | 175 / 12.4 t/s | 208 / 10.5 t/s |

These runs came late in a long evening of runs, when the VM had started to swap (below) and the control too dropped
from 318 to 246 t/s within three hours; they are within that variation, and the A/B tests above are the measure.

**The FP16 GEMVs** (`cc_gemv` of [`../vllm/patches/cc_gemm.cu`](../vllm/patches/cc_gemm.cu), with
`VLLM_CUDA_CORE_LINEAR`): the router (256 x 2048), the Gated DeltaNet's a/b projections, the QSA indexer's projection
and the PLE projection ran on cuBLAS's GEMV, which reaches only 61 GB/s for the router and 25 GB/s for 64 columns.
A warp per output column with 16-byte loads, in CUDA graphs of 100 calls (other weights in between, as in the model):

| Columns x 2048 | cuBLAS, 1 row | cc_gemv, 1 row | cuBLAS, 2 / 4 rows | cc_gemv, 2 / 4 rows |
|---|---|---|---|---|
| 32 | 8.7 us | 4.2 us | 47.5 / 47.6 us | 4.1 / 5.3 us |
| 64 | 10.4 us | 4.7 us | 48.4 / 48.4 us | 5.5 / 5.9 us |
| 256 (the router) | 17.1 us | 13.1 us | 206 / 195 us | 13.1 / 14.3 us |
| 640 | 32.4 us | 30.1 us | 498 / 500 us | 30.3 / 31.9 us |
| 4096 | 189 us | 182 us | 2683 / 2699 us | 183 / 187 us |

The same error against FP64 as cuBLAS (2e-4). For a decode step of Qwen4-35B-A3B ~0.3-0.6 ms (~1 %), within the
variation of the server benchmarks; steps of 2-4 tokens (e.g. MTP) would gain far more.

**Not used: one expert per layer on the GPU** (`VLLM_DP4A_CPU_MOE_GPU_SLOTS=1`, off by default): the GPU computes
the first selected expert of each token from the pinned RAM over PCIe (zero-copy) while the CPU computes the other 7.
Measured offline with Qwen4's shapes: the dp4a GEMVs read the pinned RAM at 5.4 GB/s, 0.33 ms per expert. In a CUDA
graph of 31 layers with random experts:

| Per layer (three rounds) | All 8 experts on the CPU | 1 on the GPU, 7 on the CPU | 2 on the GPU |
|---|---|---|---|
| Round 1 / 2 / 3 | 0.430 / 0.630 / 0.772 ms | **0.382 / 0.619 / 0.664 ms** | 0.763 / 0.809 / 0.804 ms |

The CPU slowed down within a minute under the laptop's power limit (all 8 experts: 0.43 -> 0.77 ms), and the error
against the GPU kernels stayed at 0.3-0.6 %. In the server, though, decode with it stayed within the run-to-run
variation, and all three runs with it processed prompts at 228-255 t/s, while those without it reached 313-318 t/s
the same evening; but prompts varied 101-272 t/s within one server later, so that may be the variation too. Not
shown to help in the server, it stays off.

**The measurements varied more than the changes** this evening: the committed configuration chatted at 13.1 t/s
(15.2-15.9 the day before), the two identical arms of one server differed by 8 %, and in the later runs the VM
swapped 1.5 GiB, 0.37 GiB of it from the engine core's pageable experts, which a decode step then reads back from the
disk. Hence the A/B tests in one server above.

### Where the time goes (2026-12-08)

From the torch profiler:

- Prefill (4352 tokens in chunks of 2176, 1088 and 1088, before the internal checkpoints): 23.3 s, the GPU busy
  96 % of it: pinned copies of the experts 6.8 s, the QSA sparse attention 6.7 s, the MoE GEMMs 4.1 s, the dense
  int4 GEMMs 2.6 s, pageable copies 2.0 s (half of them under the GEMMs since the overlap,
  [below](#pinned-ram-under-windows)), cuBLAS FP16 GEMMs 1.7 s and the Gated DeltaNet recurrence 0.5 s. Since then,
  the QSA attention and most of the FP16 GEMMs run on the CUDA cores, ~7 times and 2-7 times as fast
  ([above](#cuda-core-qsa-attention-and-linear-layers-2026-12-08)).
- Decode (natural text): 45-80 ms per step, of which the GPU waits 21-36 ms for the experts on the CPU and computes
  ~12 ms of dense GEMVs. Random-token prompts that repeat themselves decoded at 21-24 instead of 15-16 t/s, as they
  route to the same experts again, so decode profiles need natural text. The PLE rows read from the SSD took 4.5
  ms per step (since 2026-12-09 4.0 ms, [above](#the-n-gram-rows-2026-12-09); since 2026-12-10 read by a thread while
  the GPU computes the first layers, [above](#decode-steps-without-host-syncs-2026-12-10)).

Tried without a gain:

- **CPU threads** (`VLLM_DP4A_CPU_MOE_THREADS`): chat 13.7-14.7 t/s with 6 threads and 13.4-14.3 t/s with 10 (two
  runs each), against 13.9-17.1 t/s with 8 in the other runs: within the variation, as the kernel is bound by its arithmetic under the
  power limit.
- **Short prefills after a cached prefix** (an 8704-token prefix plus 64-1000 new tokens): splitting the experts
  between the GPU and the CPU, and computing the pageable layers on the CPU, up to 1088 instead of 512 and 256 tokens
  made 600-1000 new tokens 3-28 % slower (e.g. 1000: 13.6 vs. 13.0 s), and the shorter ones varied as much between
  runs with the same settings (256 tokens: 4.7-11.7 s). The defaults stay.
- **Async scheduling** is already on by default for this configuration.
- **MTP**: vLLM's Qwen4 MTP layer creates its hyper-connections, embedding and lm_head unquantized, so it fails to
  load the int4 checkpoint, and its 256 experts would take 0.42 GiB of VRAM. As with 26B-A4B
  ([below](#speculative-decoding-not-used)), each verified token would add its own experts to the CPU's work. Not
  pursued.
- **int8 hyper-connections** (against the quality cost of the int4 ones,
  [below](#quality-of-the-int4-hyper-connections)): the dp4a GEMM takes only int4, so int8 would go to exllama,
  which uses cuBLAS FP16 above 50 rows, and leave ~0.16 GiB less for the KV cache. Not built.

### Pinned RAM under Windows

The experts in int4 take 16.9 GiB (0.42 GiB per layer), but Windows lets the WSL 2 VM pin only ~15 GiB in all:
15 GiB of pinned memory worked and 16 GiB failed, even with the VM's 24 GB. `v0.34.patch` adds `VLLM_UVA_PIN_MAX_GB`
(13.5 in [`docker-compose.yml`](docker-compose.yml)): the UVA offloader pins the modules up to that budget, and keeps
the rest, here the experts of the last 9 of the 40 layers, as CPU tensors in pageable RAM. The dp4a MoE handles both:

- Decode (and prefills of up to `VLLM_DP4A_PAGEABLE_GPU_MIN_TOKENS` tokens, default 256) computes the selected
  experts on the CPU, which reads pageable RAM as fast as pinned.
- Larger prefills copy a pageable layer's experts to the GPU in groups of 32 experts into two shared buffers and add
  up the groups' results in FP32. A copy from pageable RAM blocks the host thread, but since 2026-12-08 a side stream
  copies the next group while the GPU computes the current one: in a profile of a 4352-token prefill, 1.0 of the
  2.0 s of pageable copies ran under the GEMMs (~4 % of the prefill; the benchmarks of the overlap were within their
  variation: pp 4096 175 vs. 168-178 t/s, at 16k 153 vs. 140-153 t/s). Against the GEMM
  with all experts on the GPU: at most 0.0005 apart for values up to 2.2. The first runs computed the pageable layers'
  prefill on the CPU instead: pp 4096 72 instead of 80 t/s.

### Prefill on Turing

A profile of a 2k-token prefill (the torch profiler) had the QSA prefill kernel at 70 % of the time: its Triton
default of one warp per program (16 query rows x 256 dimensions) spilled registers on Turing. With 8 warps on sm_75
(`nvidia/ops/qsa.py` in `v0.34.patch`), a 2048-token chunk over 2048 selected keys took 0.42 instead of 2.38 s, with
identical outputs (`BLOCK_N` 16 with 4 warps: 0.40 s, but a relative error of 5e-4): prompts 37 % faster. The QSA and
indexer kernels' larger tiles also needed more shared memory (72-160 KiB) than Turing's 64 KiB per block, so
`v0.34.patch` gives the smaller tiles of Pascal to all GPUs older than sm_80.

The next largest part, ~12 % of the prefill, were cuBLAS's FP16 GEMMs of the hyper-connection projections, which the
first checkpoint kept in BF16 (0.65 GiB; ~0.4 TFLOPS without tensor cores). In int4 on the dp4a kernel (0.18 GiB):
prompts 1.25 times as fast, chat 14.5 t/s, and 570 MiB less VRAM, which went to the KV cache (the quality is
[below](#quality-of-the-int4-hyper-connections)).

The Gated DeltaNet prefill as a recurrence on the CUDA cores (`VLLM_GDN_RECURRENT_PREFILL=1`, as on the T480) against
FLA's chunked Triton kernels, A/B with the configuration: pp 4096 150 vs. 134 t/s, at 16k 109 vs. 105 t/s, peak 3635
vs. 3801 MiB, and ready after 416 vs. 683 s.

### Quality of the int4 hyper-connections

`quality_http.py --tests retrieval --depth 6000 24000 --logprobs 20` (7373 and 25371 tokens of context), against the
same checkpoint with the hyper-connection projections of the FP8 checkpoint restored in BF16 (a copy with the other
shards linked; 32768 tokens and 0.5 GB of KV cache, as more does not fit). The noise floor is a lossless change of the
configuration, prefill chunks of 1024 instead of 2048 tokens (the same change with the BF16 reference went past the
VRAM limit, 3891 MiB, in its first prefill):

| Variant | Retrieval | Answers identical | Mean KLD (6k / 24k) | 99 % KLD | Top-token flips | Peak VRAM |
|---|---|---|---|---|---|---|
| BF16 hyper-connections (reference) | 78/88 (63/64 single, 15/24 two-step) | | | | | 3509 MiB |
| **int4 hyper-connections (the configuration)** | 77/88 (63/64, 14/24) | 71/88 | 0.144 (0.050 / 0.248) | 4.71 | 17 of 499 | 3635 MiB |
| The configuration with chunks of 1024, against it (noise floor) | 80/88 (64/64, 16/24) | 78/88 | 0.038 (0.035 / 0.042) | 1.35 | 10 of 538 | 3839 MiB |

The int4 hyper-connections cost measurable quality at long contexts: the mean KLD is 1.4 times the noise floor at 6k
tokens but 6 times at 24k, with 7 more top tokens changed; the retrieval score is within the noise (77 vs. 78 and
80). They stay in the configuration, as the alternative costs more: in BF16 (0.65 GiB of VRAM), only 32768 tokens of
context fit, prompts are 1.25 times slower and chat 6-23 % slower ([above](#prefill-on-turing)). The T480 measured
1.4 times its noise floor for the same change at 7k tokens ([`../vllm-t480`](../vllm-t480/changelog.md#quality)).
Not tried: int8 hyper-connections (0.16 GiB more VRAM than int4). The pageable experts' prefill on the GPU is in all
three runs (it was 0.0005 apart from the full-tensor GEMM, above).

## Drafts for E4B and context for 26B-A4B (2026-12-06)

**E4B now drafts 3 tokens** instead of 2 (MTP, without adaptive verification). Each draft count with its own
`torch.compile` cache (the cache ignores the count, [below](#adaptive-verification-2026-12-06)), two A/B rounds back
to back (1 draft once, as its other run failed to start):

| E4B, 71680 tokens | Chat (acceptance) | pp 4096 / at 16k / at 64k | tg at 16k / at 64k |
|---|---|---|---|
| 1 draft | 41.3 t/s (64 %) | 775 / 642 / 468 t/s | 36.5 / 26.8 t/s |
| 2 drafts (before) | 48.0-48.3 t/s (52 %) | 691-693 / 586-598 / 427-434 t/s | 40.7-41.0 / 29.7-29.8 t/s |
| **3 drafts (the configuration)** | **50.9-52.5 t/s** (46 %) | 708-717 / 589-609 / 442 t/s | 41.0-41.1 / 29.3-30.1 t/s |

3 drafts: chat 6-9 % faster, the rest within the variation, the same VRAM peak (3761-3769 MiB). These runs were
warmer (GPU at 80-81 °C) than those of the summary table: 2 drafts earlier the same day, chat 48.9-49.5 t/s and pp
4096 753-757 t/s. After changing the draft count, clear `torch_compile_cache` in the volume `vllm-cache` (done here
for the new configuration).

**26B-A4B keeps prefill chunks of 2048 tokens.** Chunks of 1024 tokens need less VRAM for the activations and the
sliding-window layers' reserve, so the KV cache can grow:

| 26B-A4B | KV cache | Chat | pp 4096 / at 16k / at 64k | tg at 16k / at 64k | Image to the first token |
|---|---|---|---|---|---|
| **Chunks of 2048, 1.45 GB of KV (the configuration)** | 86974 tokens | 14.6 t/s | 378 / 318 / 219 t/s | 13.1 / 11.6 t/s | 6.8 s |
| Chunks of 1024, 1.55 GB | 109184 tokens | 11.8 t/s | 281 / 242 / 182 t/s | 11.3 / 10.2 t/s | 6.4 s |
| Chunks of 1024, 1.45 GB (during a download, so only its prompt speed is comparable) | 102149 tokens | (9.7 t/s) | 282 t/s | | |

Prompts are 25 % slower with chunks of 1024 in both runs, as each chunk copies all experts over PCIe. With 1.55 GB,
the WSL 2 VM's RAM was nearly full (16.05 of 17.56 GiB), which may have slowed the generation too. The configuration
has the lines for ~104k tokens with chunks of 1024 as a commented-out alternative.

## The half2 GEMM for all towers (2026-12-06)

- **The half2 GEMM is now the default for all three models** (`VLLM_CC_GEMM_HALF2=1` in
  [`docker-compose.yml`](docker-compose.yml); [below](#tower-attention-and-half2-gemm-2026-12-05)). An image of
  1280x960 to the first token: E4B 1.47 instead of 1.70 s, E2B 0.93 instead of 1.21 s, 26B-A4B 5.4 instead of 6.4 s
  ([below](#more-context-for-e4b-and-the-kernels-2026-12-06)). The greedy answers with log-probabilities to the 7
  questions about 4 images: with the FP32 GEMM, E2B and E4B answered identically in two runs (unlike 26B-A4B); the
  half2 GEMM changed a token's log-probability by up to 0.02-0.17, with equally correct answers (the same colours,
  flower, uniform and the text "COMO HOPPER" read from a photo; E2B called Grace Hopper an "elderly man" with both, and
  E4B's half2 answer dropped a left/right contradiction of its FP32 answer). VRAM peaks through the media tests: E4B
  3829-3831 MiB, E2B 3405-3407 MiB (the table's 3817 MiB for E4B was with FP32; the watchdog's limit is 3870 MiB).
- **Q K^T of the attention with two keys per thread** (`attn_i8.cu`, sm_70+; Pascal keeps one, for its register
  limit at two blocks per SM): each Q word read from shared memory serves both keys. On the kernel alone with E4B's
  shapes, the global layers' prefill chunks 1.02-1.06 times, the sliding-window layers' 1.10 times and the decoding
  steps 1.01-1.05 times as fast, with identical outputs. Unrolling further did not help, so the loads of Q K^T's
  operands were not its limit; it is now mostly the dp4a arithmetic
  ([below](#more-context-for-e4b-and-the-kernels-2026-12-06)).
- **26B-A4B's startup** (ready after 218 s): loading the weights 32 s, the rest of the model loading (the repack of the
  q4_0 experts into the dp4a layout and the pinned copies in RAM) 54 s, profiling, the KV cache and the CUDA graphs
  47 s, and the rest the processes' imports and the API server. The repack itself takes ~15 s, so caching repacked
  experts on disk would save less than a tenth of the start, and is not done.
- **MTP for 26B-A4B** stays off: its drafter made the chat slower (11.1 vs. 13.7 t/s with the same kernels,
  [below](#decode-the-experts-on-the-cpu)), as the experts of the verified tokens rarely overlap, so the CPU's work
  grows almost with the number of tokens ([below](#speculative-decoding-not-used)); nothing since changed that.

## Adaptive verification (2026-12-06)

vLLM v0.34's `speculative-config` has `enable_adaptive_verification`: an online estimate of each draft's acceptance
from the drafter's logits decides per step how many drafts to verify (varlen decode CUDA graphs). Its documentation
names only DSpark, but it runs with Gemma 4's MTP drafter. With 3 drafts (2 drafts without it, the configuration), two
A/B rounds back to back:

| | Chat | pp at 16k / 32k / 64k | tg at 16k / 32k / 64k | Draft acceptance |
|---|---|---|---|---|
| E4B, 2 drafts | 49.3-50.0 t/s | 637-659 / 560-581 / 455-469 t/s | 42.2-42.4 / 37.9-38.4 / 30.7-31.6 t/s | 46-52 % |
| E4B, adaptive, 3 drafts | 51.3-52.7 t/s | 582-598 / 511-522 / 415-424 t/s | 39.9-41.8 / 36.5-37.0 / 29.8-30.1 t/s | 37-46 % |
| E2B, 2 drafts | 76.7-77.3 t/s | 1824-2016 / - / 995-1078 t/s | 63.6-65.7 / - / 47.8-49.9 t/s | 44-49 % |
| E2B, adaptive, 3 drafts | 73.8-76.7 t/s | 1905-2075 / - / 1023-1108 t/s | 65.2-69.7 / - / 46.4-49.0 t/s | 33-38 % |

**Not used**: E4B's chat gained 4 %, but its prompts were 6-10 % and its generation at long contexts 2-5 % slower in
both rounds (the first run, on 2026-12-05, had looked better: 53.9 vs. 49.7 t/s in chat); E2B's results were within the
variation. The setting is among the factors that the `torch.compile` cache ignores, so toggling it loaded the other
setting's compiled graphs, which crashed ("incorrect fake (aka meta) kernel"): clear the volume `vllm-cache` (or use
another one) when trying it.

## More context for E4B and the kernels (2026-12-06)

- **E4B: 71680 tokens of context** with 0.64 instead of 0.63 GB of KV (72036 tokens in the cache) and chunks of 256
  tokens: peak 3817 MiB through the media tests (an image in 1.58 s to the first token) and a 64k-token prompt, below
  the watchdog's 3870 MiB, with the same speeds as 69632 tokens (three runs: chat 48.6-50.0 t/s, pp at 16k 621-659,
  tg at 64k 29.9-31.6 t/s). More KV is not safe (0.65 GB peaked at 3867 MiB with chunks of 512).
- **More key segments for single-token steps with full attention** (`attn_i8.cu`): a step of one token of E2B (one
  KV head) launched only 16 blocks of the decoding variant, which fits twice on each of the 16 SMs; now the segments
  are doubled until the blocks fill the GPU twice. E2B's global layers 1.33 times as fast at 2k tokens, 1.74 at 8k and
  32k, 1.89 at 64k; E4B (two KV heads) and the sliding-window layers unchanged. With MTP, most steps verify drafts, so
  generation stayed within the variation (E2B 47.8-49.9 t/s at 64k); it helps the steps without drafts.
- **What is left in the attention**: with the [two-block loads](#two-block-kv-loads-of-the-attention-2026-12-05),
  E4B's global layers took, by parts switched off, at 64k tokens for a 3-token step 2.29 ms (loads 0.59, Q K^T 0.70,
  P V 0.35, the rest 0.51), and for a prefill chunk of 256 tokens at 32k 44.5 ms (loads 3.4, Q K^T 15.8, P V 8.3, the
  rest 10.1): now mostly arithmetic. Skipping the rescale of the output when the maximum did not change was 0.97-1.01
  times as fast, so not used.
- **Split-K for the audio tower's GEMMs**: 0.9-1.0 times as fast for its 144 rows (only GEMMs of 36 rows gained),
  so `cc_gemm.cu` is unchanged ([below](#the-audio-tower-2026-12-05)).
- **The half2 GEMM for 26B-A4B's vision tower** (`VLLM_CC_GEMM_HALF2=1`,
  [below](#tower-attention-and-half2-gemm-2026-12-05)): an image of 1280x960 in 5.4 instead of 6.4 s to the first
  token (the same server, back to back). Greedy answers with log-probabilities to 7 questions about 4 images: the FP32
  GEMM differed from itself between two runs by up to 0.03-0.13 in a token's log-probability (the answers diverged
  after 15-160 tokens), the half2 GEMM from FP32 by up to 0.06-0.22, diverging after 7-159 tokens, with answers equally
  correct (the same colours, flower and objects; it even called the shorter of two squares "slightly smaller", which
  FP32 called "the same size"). Opt-in at first, as the setting applies to E2B's and E4B's towers too; since their
  answers were checked too, the default for all ([above](#the-half2-gemm-for-all-towers-2026-12-06)).
- **The MTP drafters in the volume** ([README](README.md#gemma-4-e2b-and-e4b)): ready to serve after 116-134 s instead of 150 s
  (cached `torch.compile`).

## Two-block KV loads of the attention (2026-12-05)

With the [16-row variant and the skipped empty rows](#decode-steps-with-drafted-tokens-2026-12-05), a timing of the
general attention kernel with its parts switched off (E4B's global layers, 3-token steps at 64k tokens of context:
2.75 ms in all) showed the loads of K and V taking 1.04 ms, Q K^T 0.75 ms, P V 0.37 ms and the rest 0.49 ms, with no
overlap between them. Of the loads, most was not the memory but the address of each load: a lookup in the block
table, an integer division and 64-bit multiplies per load. A tile of 32 keys spans at most two blocks of the KV cache
(of 16 or more tokens), so `attn_i8.cu` (../vllm/patches) now computes the two blocks' base addresses once per tile
and picks between them per key. On the kernel alone, with the same outputs: the prefill of the global layers 1.17-1.22
times as fast (E2B, E4B and 26B-A4B), the 3-token steps at 64k 1.17-1.19 times; the sliding-window layers unchanged.

| E4B, 67584 tokens, back to back | pp 4096 / at 16k / at 64k | tg at 16k / at 64k |
|---|---|---|
| The loads before | 728 / 628 / 441 t/s | 39.3 / 30.1 t/s |
| **Two-block loads** | **778 / 670 / 474 t/s** | **40.8 / 31.7 t/s** |

With the same draft acceptance (45.0 and 47.5 % in both), prompts 7 % and generation at long contexts 4-5 % faster.
E2B: 2760 / 2064 / 1116 vs. 2608 / 1920 / 981 t/s (pp 4096 / at 16k / at 64k, the run earlier that day), 26B-A4B 387 /
323 / 218 vs. 376 / 308 / 203 t/s.

Not faster, so not used: a table of the row offsets in shared memory (1.08-1.10 times, less than the two-block loads),
Q K^T split over the columns with float atomics in shared memory (0.84-0.89 times), two blocks per SM for the decode
steps (0.5-1.0 times), more key segments in the decoding variant (only E2B's 1-token steps gained, 1.33 instead of
1.99 ms at 64k, which are rare with MTP; E4B's did not; used for those since 2026-12-06,
[above](#more-context-for-e4b-and-the-kernels-2026-12-06)), and the same fast path for the loads of the decoding variant (0.8-1.2 times).

## Prefill chunks and startup (2026-12-05)

Each group of sliding-window layers reserves its window plus the tokens in flight (2 x `max-num-batched-tokens` with
async scheduling) in pages of the global layers' size, so smaller prefill chunks leave more of the KV cache for the
context ([`config-gemma-4-e4b-qat.yaml`](config-gemma-4-e4b-qat.yaml)):

| Same 0.63 / 0.52 GB of KV | KV tokens | Context | pp 4096 / at 16k / at 32k / at 64k | tg chat / at 16k / at 64k | Peak |
|---|---|---|---|---|---|
| E4B, chunks of 512 | 68213 | 67584 | 778 / 670 / 587 / 474 t/s | 49.3 / 40.8 / 31.7 t/s | 3825 MiB |
| **E4B, chunks of 256 (the configuration)** | 70759 | **69632** | 751 / 651 / 569 / 463 t/s | 49.7 / 42.4 / 31.5 t/s | **3811 MiB** |
| **E2B, chunks of 2048 (the configuration)** | 146979 | 131072 | **2760 / 2064 / - / 1116 t/s** | **76.8 / 64.6 / 49.9 t/s** | **3519 MiB** |
| E2B, chunks of 4096 | 136322 | 131072 | 2642 / 1117 / - / 440 t/s | 73.7 / 33.6 / 15.5 t/s | 3713 MiB |

- **E4B: chunks of 256 tokens**, for 2048 more tokens of context (69632, as llama.cpp) with prompts 2-3 % slower and a
  lower peak (the smaller chunk's activations), through the media tests and a 64k-token prompt. The media took the same
  time (an image of 1280x960 in 1.68 vs. 1.52 s to the first token).
- **E2B: chunks of 2048 tokens, as before**: E2B is already at its maximum context, and chunks of 4096 tokens peaked
  194 MiB higher and made the long contexts 2-3 times slower, prompts and generation alike. Probably WDDM paging part of
  the VRAM out at that peak, although it stayed under the watchdog's limit.

The startup of E4B took 294 s, of which loading the weights took 97 s, read from the bind mount of Windows
(9P, ~100 MB/s) as for [26B-A4B](README.md#gemma-4-26b-a4b). With the checkpoints of E2B and E4B copied into the Docker volume
`vllm-t550-models` too ([README](README.md#gemma-4-e2b-and-e4b)):

| Ready to serve after | Loading the weights | `torch.compile` | From `docker compose up` |
|---|---|---|---|
| E4B, bind mount (earlier on 2026-12-05) | 97 s | cached | 294 s |
| **E4B, volume** | **25-29 s** | 3.5 s cached, 50-63 s after a change | **150 s** cached, 199 s |
| E2B, bind mount | 58 s | cached | 158 s |
| **E2B, volume** | **17-20 s** | 58-69 s after a change | 193 s |
| 26B-A4B, volume (since 2026-11-28) | 28 s | 1.3 s | 268 s with the kernels compiled |

`torch.compile` reruns whenever the source of vLLM or the configuration changes (here the changed attention kernel
and the chunk sizes); then its cache in the volume `vllm-cache` serves the next starts. The first start after a change
of the CUDA kernels also compiles them (75-89 s more); then they are cached too. So a start is ~2.5 minutes for E4B and
E2B and ~3 minutes for 26B-A4B, whose extra time goes to repacking and pinning the 11.2 GiB of experts.

## The audio tower (2026-12-05)

Profiled before optimizing: E4B's audio tower takes 95 ms for 5.75 s of speech, of which 74 % are GEMMs at only
~0.15 TFLOPS (144 rows of audio frames give the CUDA-core GEMM just 16 tiles of 128 x 128, one per SM), and the
attention with its relative position bias ~2 %, so `cc_attn` (which has no bias) would not help. The tower is under
10 % of an audio request (0.9-1.9 s to the answer), so it stays as it is.

## VRAM after images (2026-12-05)

E4B lost 4096 tokens of context on 2026-12-04 ([below](#vision-for-gemma-4-26b-a4b-2026-12-04)): after the media
tests, a 64k-token prompt peaked at 3871-3889 MiB with 69632 tokens. With the allocator's segments logged around the
towers, the cause was the towers' outputs: an image's or a video's embeddings (1-3 MB) are kept in vLLM's encoder
cache until a prefill takes them, and PyTorch's caching allocator gives each allocation of 1-10 MB its own 20 MiB
segment, which `empty_cache()` (`VLLM_ENCODER_EMPTY_CACHE=1`) cannot return while a tensor lives in it. So now the
outputs go to pinned RAM right after the tower (`VLLM_ENCODER_OUTPUTS_CPU=1` in
[docker-compose.yml](docker-compose.yml), `encoder_runner.py` in ../vllm/v0.34.patch), the GPU copies are dropped
before `empty_cache()`, and the prefill copies each one back (non-blocking) when it needs it.

| E4B, after the media tests (image, audio, two videos, follow-up) | VRAM before / after the media | Peak with a 64k-token prompt |
|---|---|---|
| 69632 tokens, outputs in the VRAM (2026-12-04) | | 3871-3889 MiB (stopped by the watchdog) |
| 69632 tokens, outputs in RAM | 3757 / 3797-3827 MiB | 3867 MiB |
| **67584 tokens, outputs in RAM** | 3769 / 3801 MiB | **3821 MiB** |
| **69632 tokens, outputs in RAM, prefill chunks of 256 (the configuration)** | 3763 / 3765 MiB | **3811 MiB** |
| 65536 tokens, outputs in the VRAM (2026-12-04) | | 3813-3825 MiB |

The rest of what the media leave behind (40-70 MiB) is the allocator's cache of the prefill's own buffers, which
stayed at the same level over repeated requests (3658 MiB reserved between requests in the allocator's log), not a
leak. 69632 tokens fit now, but 3 MiB below the watchdog's limit is no margin, so the configuration had 67584 tokens
(0.63 GB of KV cache), and later on 2026-12-05 69632 tokens with prefill chunks of 256 tokens in the same bytes
([above](#prefill-chunks-and-startup-2026-12-05)). The speed is the same: an image in 1.59 s to the first token, prompts at 705 / 605 / 529 / 421
t/s at 4096 tokens / 16k / 32k / 64k (69632 tokens, outputs in RAM).

## Decode steps with drafted tokens (2026-12-05)

With MTP, each decode step of E2B and E4B verifies 3 tokens. As 4 query heads share a KV head (G = 4), that is 12
query rows per KV head, more than the 8 of the [decoding variant](#cuda-core-kernels-2026-11-27) of the attention
kernel, so these steps ran on the general kernel, whose tiles have 32 rows (head size 512) or 64 rows (256): at most
19 % of its rows held queries. Two changes in `attn_i8.cu` (../vllm/patches), measured on the kernel alone with the
layers' shapes:

- **A 16-row variant for head size 256** (the sliding-window layers; up to 16 rows, i.e. steps of up to 4 tokens, with
  16 key segments): 1.6-1.9 times as fast for the 3-token steps. For head size 512 it was not faster, so it is used
  only for 256.
- **Q K^T skipped for the empty rows** of the general kernel: 1.09-1.13 times as fast for the 3-token steps of the
  global layers (head size 512), which take ~22 ms of a step at 64k tokens of context in E4B. A first version, with a
  row check in the inner loop, made the prefill 4-6 % slower; with a branch per tile between a full and a partial
  version, the prefill is within 1-2 %.

End to end (E4B, 67584 tokens): generation at 32k / 64k tokens of context 37.3 / 28.9 vs. 34.3-34.5 / 27.2-27.5 t/s
before, chat 48.2 vs. 47.5-48.8 t/s, at 16k 38.9 vs. 39.1-40.0 t/s. The draft acceptance varied between the runs
(45-52 %), as much as these differences, so the kernels' own speed-ups are the reliable numbers. E2B: 77.2 / 65.6 /
47.8 vs. 76.0 / 64.6 / 46.7 t/s (chat / at 16k / at 64k).

Not faster, so not used:

- **The softmax within a warp** in the prefill (each warp holding whole rows of P instead of the block reducing over
  shared memory): prefill 7-18 % slower.
- **Register blocking of Q K^T** in the prefill (more rows or keys per thread): analysed, not built, as at the
  kernel's tile size no other split of the rows and keys between the threads lowers the shared-memory traffic.

## Prompts with the towers (2026-12-05)

On 2026-12-02, E2B's prompts were ~7 % slower with the towers loaded than text only (`language-model-only`).
Profiles of 2026-12-03 found only 1.5 % more GPU time (3461 vs. 3408 ms for the same prompt). Back to back now, with
the same image and settings:

| E2B, 131072 tokens | pp 4096 | pp at 16k | tg at 16k |
|---|---|---|---|
| Text only (`language-model-only`) | 2638 t/s | 1920 t/s | 68.7 t/s |
| Vision and audio towers, run right after | 2477 t/s | 1789 t/s | 63.5 t/s |
| Vision and audio towers, the full benchmark 10 minutes before | 2608 t/s | 1920 t/s | 65.6 t/s |

The same multimodal configuration ran as fast as text only in one run and 6-7 % slower in the other, so the
difference is the laptop's run-to-run variation (its temperature), not the towers. Nothing to fix.

## Tower attention and half2 GEMM (2026-12-05)

After the [CUDA-core GEMM](#vision-for-gemma-4-26b-a4b-2026-12-04), a profile of 26B-A4B's vision tower showed the
attention (PyTorch's SDPA in FP32) taking as long as all GEMMs (971 vs. 939 ms with the half2 GEMM below). So:

- **`cc_attn`** in `cc_gemm.cu` (../vllm/patches), for the towers' non-causal attention with FP16 inputs and head size
  64 or 72 (no mask or a boolean one): tiles of 64 query rows x 32 keys, Q in FP32 in shared memory with the scale
  folded in, K, V and the probabilities in FP16, sums and the online softmax in FP32, the next K/V tile loaded into
  registers during the current one. 1.39-1.64 times PyTorch's FP32 SDPA for head size 72 (26B-A4B), 1.11 times for
  64 (E2B and E4B). Anything else still goes to the FP32 SDPA. **The default** with `VLLM_CUDA_CORE_TOWER=1`.
- **A half2 GEMM** (`VLLM_CC_GEMM_HALF2=1`): half2 FMAs, which this GPU runs at twice the FP32 rate, with FP16 partial
  sums flushed into FP32 every 32 values of K: 2.4-2.9 instead of 1.6-2.0 TFLOPS. **Not the default**: the error
  against the FP32 reference rose by 10-50 %, and flushing every 16 values or keeping the MLP's down projection in
  FP32 did not bring it back.

26B-A4B's vision tower for a 1280x960 image (2520 patches), 3 photos, against the FP32 reference:

| Tower | Time | Relative error |
|---|---|---|
| CUDA-core GEMM, FP32 SDPA (2026-12-04) | 2.94-3.02 s | 0.045-0.063 |
| **CUDA-core GEMM, `cc_attn` (the configuration)** | **2.67-2.72 s** | 0.045-0.063 |
| half2 GEMM, `cc_attn` | 2.27 s | 0.066-0.068 |

In the server, an image of 1280x960 takes 5.8 s to the first token with 26B-A4B (6.3-6.5 s before), 1.6 s with E4B
and 1.2 s with E2B (whose towers are mostly GEMMs and attention of head size 64, so they gained less).

## Video for Gemma 4 26B-A4B (2026-12-05)

26B-A4B took images only, as a video's tokens must fit in one prefill chunk (2048 tokens), and vLLM's default of 32
frames takes up to 2496 (70 per frame plus timestamps). Now at most 24 frames (up to 1872 tokens), sampled evenly
over the video: `limit-mm-per-prompt: {"image": 4, "video": {"count": 1, "num_frames": 24}}`, which vLLM also uses
for the profiling of the encoder's budget, and `media-io-kwargs: {"video": {"num_frames": 24}}` for the sampling.

| 26B-A4B, the tests of [below](#images-video-and-audio-2026-12-02) | Prompt tokens | Time | Answer |
|---|---|---|---|
| Video, 4 s, colours | 1180 | 20.5 s | correct (red, then blue) |
| Video, 4 s, the moving square | 1174 | 17.5 s | correct (top left to bottom right; E4B calls it stationary) |
| Image 640x480 | 293 | 6.7-9.3 s | correct |
| Follow-up of 7006 tokens after the image | 7006 | 26.7 s | 3358, as E4B answered |

The peak VRAM was 3369 MiB through these and a 64k-token prompt, as for text only: the context stays at 86016
tokens.

## Vision for Gemma 4 26B-A4B (2026-12-04)

Gemma 4 26B-A4B's vision tower (27 layers of width 1152, MLP 4304; 545 M parameters, 1.0 GiB in FP16) does not fit
in the VRAM, and with the experts (11.2 GiB) in pinned RAM it did not fit in the WSL 2 VM's 15.5 GiB either. Now:

- **The VM gets 18 GB** ([`.wslconfig`](.wslconfig), installed to `%UserProfile%\.wslconfig` by
  [`install-wslconfig.ps1`](install-wslconfig.ps1), which backs up an existing file and with `-Shutdown` runs
  `wsl --shutdown`; then start Docker Desktop again). The VM reported 17.6 GiB, and the server took 16.2 GiB of it
  with 12.6 GiB pinned. Windows has 13.7 GiB left while it runs: close large applications first
  ([`../llama-cpp-t550/free-ram.ps1`](../llama-cpp-t550/free-ram.ps1)).
- **The tower's weights in pinned RAM** (`cpu-offload-params: [experts, embed_tokens, vision_tower]`), as for E4B,
  but **copied to the GPU per module** for its forward (`cc_tower.stage_offloaded_weights` in ../vllm/v0.34.patch,
  at most 10 MB at a time), as a GEMM reading them over PCIe fetches them once per tile of output rows.
- **The towers on the CUDA cores** (`VLLM_CUDA_CORE_TOWER=1` in [docker-compose.yml](docker-compose.yml)), for all
  three models, below.
- Images only (`limit-mm-per-prompt: {"image": 4, "video": 0}`): a video's frames (up to 2496 tokens) must fit in one
  prefill chunk, which is 2048 tokens for 26B-A4B (larger chunks were slower and need more VRAM). Videos since
  2026-12-05 with at most 24 frames ([above](#video-for-gemma-4-26b-a4b-2026-12-05)).

**The first attempt took 12.4-12.5 s to the first token for a 1280x960 image** (285 prompt tokens), against ~3 s for
a text prompt of that length. Copying the weights per module changed nothing, so PCIe was not the bottleneck: the
tower itself took 9.6 s. cuBLAS ran its GEMMs at a fraction of what this GPU's CUDA cores do (a 2-second loop of each, in the
vLLM image):

| Operation (shape of the tower's MLP: 2520 x 1152 x 4304) | TFLOPS |
|---|---|
| FMA loop, FP32 / half2 (the peak) | 3.19 / 6.66 |
| cuBLAS FP16 / FP32 (also cuBLASLt) | 0.37 / 0.48 |
| CUDA-core GEMM (`cc_gemm.cu`: FP16 inputs, FP32 sums, 128 x 128 tiles, 8 x 8 outputs per thread) | 1.6-1.8 |
| SDPA attention, 16 heads x 72, 2520 tokens: FP16 / FP32 | 0.42 / 1.01 |

The tower for one 1280x960 image (2520 patches), against an FP32 reference of the same tower (3 photos):

| Tower | Time | Cosine similarity, mean / min | Relative error |
|---|---|---|---|
| FP16, cuBLAS, SDPA in FP16 (before) | 9.63 s | 0.9974 / 0.937 | 0.064 |
| FP16, CUDA-core GEMM, SDPA in FP16 | 4.08-4.18 s | 0.9973 / 0.932 | 0.064 |
| **FP16, CUDA-core GEMM, SDPA in FP32** (`VLLM_CUDA_CORE_TOWER=1`) | **2.93-2.94 s** | 0.9974 / 0.939 | 0.063 |
| q4_0 weights, int8 activations (the dp4a kernels' scheme; fake-quantized) | | 0.908-0.928 / 0.19-0.53 | 0.35-0.38 |
| int8 weights, int8 activations (fake-quantized) | | 0.963-0.987 / 0.32-0.57 | 0.13-0.20 |

So no quantization: the activations have outliers that an int8 scale per 32 values cannot hold. The attention in
FP32 needs transformers' SDPA masks registered under its name too; with the eager masks it gave 0.27 relative error.

**Results** (same session, 26B-A4B; the images with the `image` test of `bench_http.py`):

| | Context | VRAM (peak) | Chat t/s | tg at 16k / 64k t/s | pp 4096 / 16k / 64k t/s | Image 1280x960, to the first token |
|---|---|---|---|---|---|---|
| **Vision, 1.45 GB KV (the configuration)** | 86016 | 3373-3409 MiB | 14.4-14.6 | 13.0 / 12.9 | 373-392 / 312 / 201 | 6.3-6.4 s (8.0 s per request) |
| Vision, 1.35 GB KV | 73728 | 3295 MiB | 14.1 | 14.4 / 13.0 | 383 / 309 / 203 | 6.5 s |
| Text only (`language-model-only`) | 86016 | 3369 MiB | 14.2 | 13.8 / - | 370 / 295 / - | - |

The vision tower costs neither context nor speed; the same KV cache as for text fits. A conversation that goes on
after an image keeps the CUDA-core attention thanks to the image-range fix of ../vllm/v0.34.patch
(`triton_attn.py`, 2026-12-03): a 7006-token follow-up ran at 248-269 t/s, as text does; without the fix, every later
prompt of such a conversation would have left the sliding-window layers to Triton's attention kernel. The answers
were correct (the colours and positions of the test image; the follow-up's retrieval). Generation in these runs was
lower than on 2026-11-30 also for text only, with the CPU at 82-84 °C.

**E2B and E4B with the towers on the CUDA cores** (`mmtest`: the tests of [below](#images-video-and-audio-2026-12-02)):

| Input | E2B (towers on the GPU) | E4B (towers in RAM) | E4B, towers through cuBLAS, staged | E4B, CUDA cores, not staged |
|---|---|---|---|---|
| Image 1280x960, to the first token (`bench_http.py`) | **1.2 s** (3.0-3.2 s before) | **1.6-1.7 s** (3.4-3.6 s before) | | |
| Image 640x480, 200 tokens | 3.5 s | 2.8-3.7 s | 5.2 s | 6.3 s |
| Audio, 6 s | 1.1 s | 1.2-1.9 s | 2.2 s | 2.2 s |
| Video, 4 s (16 frames) | 3.7-5.3 s | 5.6-7.1 s (12-14 s before) | 12.8-13.3 s | 17.6-17.7 s |

All answers as before (E4B still calls the moving square stationary). The staging matters once the GEMM is fast: read
in place over PCIe, the CUDA-core GEMM's video took 17.7 s. **E4B lost 4096 tokens of context**: after the media
tests, a 64k-token prompt peaked at 3871-3889 MiB with the full KV cache (69632 tokens; with and without the CUDA-core
towers, with and without the staging), where it peaked at 3849-3853 MiB on 2026-12-02, so with the image and kernels
of 2026-12-04; a watchdog stopped the server above 3870 MiB, as WDDM pages to system RAM there and Windows froze
once. With 0.04 GB less KV cache (65536 tokens), the peak was 3813 MiB through the media tests and a 60k-token prompt.

## int4 lm_head for E2B (2026-12-02)

E2B had an int8 lm_head (0.38 GiB, on the exllama kernel, as the dp4a kernel takes only int4), as it had VRAM to
spare. The lm_head is read for every token, though: with 0.97 GiB of int4 linear layers, it was 28 % of the weights
read per step. An int4 one (group size 32, round-to-nearest like the int8 one, `--lm-head-bits 4`) runs on the dp4a
kernel like E4B's and 26B-A4B's.

**Quality** with [`quality_http.py`](../agx_ai/benchmark/README.md) (greedy retrieval, MTP off), int8 lm_head as the
reference:

| lm_head | 9k tokens: single / two-step | 33k tokens | 61k tokens | 121k tokens | All | Same answer as int8 | Mean KLD | 99 % KLD | Top token changed |
|---|---|---|---|---|---|---|---|---|---|
| int8 | 32/32, 6/12 | 32/32, 4/12 | 31/32, 6/12 | 31/32, 3/12 | 145/176 | | | | |
| int4 | 32/32, 7/12 | 32/32, 4/12 | 31/32, 6/12 | 30/32, 3/12 | 145/176 | 174/176 | 0.00023 | 0.0049 | 2/1183 |

The mean KLD is as small as that of the CUDA-core kernels against vLLM's own ([Quality](#quality-of-the-cuda-core-kernels-2026-11-27), 0.00026) and below
llama.cpp's noise floor for another ubatch size on E4B (0.00056), so the int4 lm_head is the default.

**Speed** with [`bench_http.py`](../agx_ai/benchmark/README.md), MTP 2, 30 W, both in the same session:

| lm_head | Chat | at 16k / 32k / 64k | pp 4096 / at 16k / 32k / 64k | Peak VRAM |
|---|---|---|---|---|
| int8 (exllama) | 74.2 t/s | 58.9 / 49.9 / 39.0 t/s | 846 / 590 / 443 / 291 t/s | 2811 MiB |
| **int4 (dp4a)** | **77.8 t/s** | **62.1** / 49.6 / 38.2 t/s | 781 / 549 / 411 / 275 t/s | **2605 MiB** |

Generation is ~5 % faster where the weights dominate the step; at 32k tokens and more, the attention does, and the
two are equal. The lower prompt speed of the int4 run is noise: the lm_head computes only the sampled rows during a
prefill, and four alternating runs of 5 x 4096 tokens gave 799-857 and 812-831 t/s with int4 and 755-781 and 845-870
t/s with int8.

**Context:** the int8 KV cache of 0.52 GB already held 147k tokens, more than the model's maximum context of 131072
(`max_position_embeddings`), so the context stays at 131072. The freed 0.2 GiB remains free: going beyond the trained
maximum (`VLLM_ALLOW_LONG_MAX_MODEL_LEN`) would degrade the model.

## Fast prefill of the KV-shared layers (2026-12-02)

Of Gemma 4 E2B's 35 layers, the last 20 (E4B: 18 of 42) read the KV cache of earlier layers and write none, so a
prefill needs them only for the sampled token. llama.cpp skips their other rows (`prune_shared`); vLLM's
`kv-sharing-fast-prefill` does the same, but is off by default and refused with MTP, which
[`../vllm/v0.34.patch`](../vllm/README.md) allows for Gemma 4's Q-only drafter (first measured on the MX150 of
[`../vllm-t480`](../vllm-t480/changelog.md#fast-prefill-of-the-kv-shared-layers-2026-12-02)). Both E2B and E4B have it on.

**Speed** with [`bench_http.py`](../agx_ai/benchmark/README.md), MTP 2, 30 W, all in one session (t/s):

| Model | Prefill | Chat | tg at 16k | pp 4096 | pp at 16k | pp at 32k / 64k | Peak VRAM |
|---|---|---|---|---|---|---|---|
| E2B | regular | 73.5 | 63.9 | 834 | 581 | (411 / 275 before) | 2605 MiB |
| E2B | **fast** (two runs) | 80.6-83.0 | 59.2-62.1 | **2189-2377** | **1378-1504** | **1064 / 671** | 2567-2571 MiB |
| E4B | regular | 47.5 | 38.6 | 426 | 339 | (288 / 217 before) | 3791 MiB |
| E4B | **fast** | 48.6 | 37.8 | **706** | **557** | **463 / 349** | 3805 MiB |

E2B processes prompts 2.6-2.9 times as fast at 4096 tokens and 2.4-2.6 times as fast at 16k-64k tokens; E4B 1.6-1.7
times, as its KV-shared layers are a smaller part of the model. Generation and draft acceptance are within the noise of
this laptop (±7-10 %): during decode with MTP, every verified position is sampled, so the KV-shared layers compute
the same rows as before. The KV cache (146,979 and 70,607 tokens) and the peak VRAM are unchanged.

**Quality** with [`quality_http.py`](../agx_ai/benchmark/README.md) (greedy retrieval, MTP off), E2B with the int4
lm_head, regular prefill as the reference: the same 145/176 retrieval score, 176/176 identical answers, mean KLD
6.4e-5 (99 %: 0.0016, max 0.0092) over 1194 answer tokens and no top-token flips, a quarter of the int4 lm_head's
difference from int8 (0.00023, [above](#int4-lm_head-for-e2b-2026-12-02)). As with the int4 lm_head, the long
free-running greedy outputs of the agreement test diverge somewhere (0/12 identical, common prefix 31 % of their
length on average).

## Images, video and audio (2026-12-02)

Since 2026-12-04, the towers run on the CUDA cores, 2-3 times as fast ([above](#vision-for-gemma-4-26b-a4b-2026-12-04)), and since
2026-12-05 E4B has 69632 tokens of context again ([above](#vram-after-images-2026-12-05),
[above](#prefill-chunks-and-startup-2026-12-05)).

Gemma 4 E2B and E4B have a vision tower (0.31 GiB; video goes through it as up to 32 frames of 70 tokens, with
timestamps) and an audio tower (0.57 GiB, up to 30 s). Both are on now (`language-model-only` removed, at most 4
images, 1 video and 1 audio clip per request, `mm-processor-cache-gb: 0`):

- **E2B: the towers on the GPU.** They add 0.9 GiB, which E2B has to spare: the peak rose from 2571 to 3537-3625 MiB
  with the same context (131072 tokens).
- **E4B: the towers' weights in pinned RAM** (`cpu-offload-params: [..., vision_tower, audio_tower]`, UVA), read by
  the GPU over PCIe while it computes them, which needs ../vllm/v0.34.patch, as vLLM offloads only the decoder layers.
  An image of 1280x960 takes 3.4-3.6 s (E2B with the towers on the GPU: 3.0-3.2 s). E4B was already
  at the limit of the VRAM, though. **Before `VLLM_ENCODER_EMPTY_CACHE`, Windows froze** (screens stuck, a hard
  reboot) during the 32k-token prompt of the benchmark, after the media tests: PyTorch kept the towers' activations
  reserved (3713 -> 3811 MiB), and the long prompt's own peak came on top of them, while WDDM pages to system RAM
  from ~3.7-3.8 GiB on ([GPU memory under Windows](README.md#gpu-memory-under-windows)). With the cache released before and
  after the encoder, the media tests still leave the VRAM at 3837 MiB (3757 before them; the kernels and workspaces
  that the towers load stay), but the 16k-64k-token prompts that follow add nothing: the peak was 3849-3853 MiB in
  three runs with the full KV cache (69632 tokens), the same as the text-only peak of 3805-3855 MiB, monitored by a
  script that would have stopped the server above 3870 MiB. Chat was 43.4-45.1 t/s in three runs, against 47.4-48.3
  with 0.1 GB less KV cache (57344 tokens, peak 3717-3741 MiB): partly the lower draft acceptance of these runs (51.5
  vs. 55.6 %, ~4 %), maybe partly WDDM paging. The smaller KV cache is the choice if Windows becomes unstable.

**Two changes in ../vllm/v0.34.patch:**

- **The towers in FP16** (`model_executor/models/gemma4_mm.py`): transformers creates them in the checkpoint's BF16, and
  vLLM replaces only their linear layers with its own in the model's dtype, so with `dtype: float16` (Turing has no
  BF16) every audio request crashed the engine: the BF16 output of the audio tower's subsampling convolution went
  into an FP16 linear layer (`expected mat1 and mat2 to have the same dtype`). Their other parameters and BF16 buffers
  are now cast to the model's dtype too. The same function offloads a tower whose name is in `cpu-offload-params`.
- **`VLLM_ENCODER_EMPTY_CACHE=1`** (`v1/worker/gpu/mm/encoder_runner.py`, set in
  [docker-compose.yml](docker-compose.yml)): the memory that PyTorch's allocator caches is returned to the driver
  before and after each encoder run, so that the towers' activations do not stay reserved on top of a later prompt.

**Tests** with an image of 640x480 (a red square on the left, a blue one on the right), 6 s of synthesized speech, and
4-second videos at 4 frames per second (red, then blue; a red square moving from left to right), temperature 0, up to
200 generated tokens:

| Input | E2B (towers on the GPU) | E4B (towers in RAM) |
|---|---|---|
| Image | 5.4-5.5 s (289 prompt tokens), correct colours and positions | 4.6-4.7 s, correct |
| The same image again (prefix cache) | 2.4 s | 1.3-1.4 s |
| Audio | 2.1-2.3 s, transcribed exactly | 1.8-2.5 s, transcribed exactly |
| Video, red then blue | 10.7-11.0 s (1176 prompt tokens), correct | 12.1-13.7 s, correct |
| Video, moving square | 12.5-12.6 s, "moving", first on the left (correct) | 12.1-13.7 s, "stationary" (wrong, as on the Frame's CPU) |
| Image 1280x960 (`bench_http.py --tests image`) | 3.0-3.2 s prompt, 3.5-3.7 s request | 3.4-3.6 s prompt, 4.2-4.5 s request |

E2B answers at length (200 tokens), E4B briefly, hence E2B's longer times for the small image. llama.cpp needs 6.0 s
for the 1280x960 image with E2B's encoder on the GPU ([`../llama-cpp-t550`](../llama-cpp-t550/README.md#gemma-4-e2b-qat-2026-12-02)).

**Text speed** with the towers, A/B in one session (prompt and chat tests of `bench_http.py`, t/s):

| Model | Text only | Towers on | With the towers' weights in RAM |
|---|---|---|---|
| E2B, chat / pp 4096 | 84.1 / 2483 | 81.1 / 2296 (on the GPU) | 80.7 / 2326 |
| E4B, chat / pp 4096 | 48.8-48.9 / 706-712 | | 48.1-48.3 / 630-659 (before and after the media tests; 57344 tokens) |

Generation is unchanged within the noise; prompts are ~7 % slower with the towers on, for both models, whether the
towers are on the GPU or not (the multimodal input path of vLLM's model runner). The first E4B benchmark after the
reboot ran at 36 t/s in chat and was not reproduced (47.4-48.3 in three later runs).

## Huge pages, the GEMV and the iGPU (2026-12-01)

Three attempts at the remaining time of Gemma 4 26B-A4B's decode step (~58 ms in chat: ~25 ms on the GPU, the rest
waiting for the CPU experts at ~1.0 ms per layer). None changed the speed measurably; the first two are kept, as they
cost nothing.

| Configuration (chat + prompt processing, `bench_http.py` in the container) | Chat | pp4096 |
|---|---|---|
| Before | 17.4 t/s (17.2-17.6) | 373.1 t/s |
| Huge pages (two runs) | 17.0-17.4 t/s (15.4-18.2) | 363.3-375.6 t/s |
| Huge pages + the faster GEMV | 17.0 t/s (16.2-17.4) | 381.2 t/s |
| The same, then the image with Intel's OpenCL runtime (the iGPU failed to start, so the CPU ran) | 17.4-17.5 t/s | 380.7-384.4 t/s |
| 5 of the 30 MoE layers on the iGPU | 11.5-13.1 t/s | 365.7-384.2 t/s |

### Huge pages

The experts (11.2 GiB) are read by the CPU from 4 KiB pages: vLLM's `empty_pinned` (`v0.34.patch`) mapped them as a
shared anonymous mapping, i.e. shmem, which gets no transparent huge pages (`shmem_enabled` is `never` in WSL 2's
kernel, `enabled` is `madvise`). It now maps them privately and asks for huge pages (`madvise(MADV_HUGEPAGE)`, before
`cudaHostRegister` faults them in): 8.9-9.5 GiB of the experts are then on 2 MiB pages (`AnonHugePages`). Offline
(`bench_dp4a_cpu_moe.py`, which now allocates the same way, `--no-huge-pages` for 4 KiB pages) and in the server, the
times stayed within the noise: the CPU kernel is bound by its arithmetic under the power limit, not by address
translation.

### The GEMV

In a profile of a decode step, the GPU's work between two MoE layers was ~315 us per layer, of which ~230 us the
q4_0 GEMVs of the attention (qkv 154 us, o 75 us at ~85 GB/s, under the ~105 GB/s of the larger ones) and ~50 us 14
small kernels with their gaps (norms, quantization of the activations, RoPE and the cache, routing). Of the GEMV
variants (`gemv_kernel` of `dp4a_w4a8.cu`, rows per warp R, blocks of K per lane and iteration U, warps per block),
R = 2, U = 2 (the weights of 2 blocks loaded before either is used) was the fastest for one row: qkv 155 -> 150 us,
the dense down projection 49.5 -> 43.7 us, the lm_head 4.87 -> 4.66 ms, the others equal; the same sums in the same
order, bit-identical outputs. ~0.35 ms per step (0.6 %), too little for the benchmarks to resolve. Fusing the
activations' quantization into the GEMV (each block quantizing them into shared memory) was 20-40 % slower than the
separate kernel, so the small kernels stay as they are: all of them together are ~5 % of the step.

### The Intel iGPU (not used)

The i7-1260P's Iris Xe (96 EUs) can be used from Docker Desktop's containers through `/dev/dxg` with `/usr/lib/wsl`
mounted and Intel's OpenCL runtime (`intel-opencl-icd` 23.43 of Ubuntu 24.04, 0.3 GB more in the image). An OpenCL
version of a decode step's MoE layer (DP4A, the experts read zero-copy from vLLM's pinned memory; [`igpu/`](igpu/))
gave the same results as the CPU kernel within 8.6e-4 (the GPU path: 3.7e-3), and was promising offline:

| One MoE layer, 1 token (8 experts, 26.8 MB) | Time |
|---|---|
| iGPU, kernels | 0.63-0.72 ms (41-43 GB/s, of the 51.2 GB/s of the DDR4-3200) |
| iGPU, the call (submission and `clFinish`, 1 ms apart) | median 0.83-0.92 ms |
| CPU (8 threads), sustained offline | 1.5 ms |
| Both at once (the iGPU and the CPU share the package's power and the RAM) | iGPU 1.1-1.6 ms, CPU 2.1 ms |

But in the server, it did not pay off:

- **The pinned memory:** Windows (WDDM) caps the pinned memory of all devices together at about half the RAM (16 of
  32 GB). The experts are pinned for CUDA already (12.5 GB with the embedding), and wrapping them for the iGPU counts
  again: with 11.7 GB registered with CUDA, the iGPU's kernels failed beyond 4.6 GB, after which its context was lost.
  In the server, 3.5 GB was already too much; 5 of the 30 layers (2.1 GB) fit.
- **Waking up:** the iGPU computed 5 layers per step and idled for the rest (~75 ms), and its first call after such a
  pause took ~60-70 ms (the mean of the calls rose from 0.9 to 13-15 ms). In the server, a call took 4-8 ms: chat
  fell from 17.5 to 11.5-13.1 t/s. An empty kernel every 2 ms during the pause kept it at ~1.0 ms.
- **The CPU is faster than it looked:** in the server, the CPU computes a layer in ~1.0 ms (gate_up+act 0.6, down
  0.4 ms; it idles while the GPU computes the rest of each layer), not the 1.5 ms of the sustained offline test. The
  awake iGPU took 0.9-1.2 ms per call in the same pattern, and reading 26.8 MB at its 41-43 GB/s alone takes ~0.6 ms.

So even for the 5 layers that fit, the gain would be at most ~2 ms per step (~3 %), and the integration (an OpenCL
path in the CPU MoE extension, `VLLM_DP4A_CPU_MOE_IGPU=1`) was not kept.

## vLLM v0.34.0 and the prefill optimizations (2026-11-30)

The image moved from vLLM v0.33.0 to v0.34.0 ([`../vllm/README.md`](../vllm/README.md)), together with four changes
of [`../vllm/v0.34.patch`](../vllm/v0.34.patch) and its kernels for 26B-A4B. All three configurations got faster;
26B-A4B with [`config-gemma-4-26b-a4b-qat.yaml`](config-gemma-4-26b-a4b-qat.yaml) (`bench_http.py --tests prompt chat
depth --depth 16000 32000 64000`, 30 W):

| Test | v0.34.0, all changes, 1.45 GB KV cache (106496 tokens) | v0.34.0, all changes, 1.4 GB (98304) | v0.33.0, 1.4 GB (2026-11-29) |
|---|---|---|---|
| Prompt processing, 4096 tokens | 360.5 t/s (385.7 in another run) | 368.4 t/s | 360.6 t/s |
| Chat, 18 requests, up to 512 tokens | **15.1 t/s** (14.0-15.4) | 14.6 t/s (11.5-15.6) | 13.7 t/s (12.2-14.2) |
| 16k / 32k / 64k tokens of context: prompt processing | **277.1 / 228.9 / 168.4 t/s** (298.8 / - / 182.1 in another run) | 285.4 / - / 175.8 t/s | 266.2 / 209.5 / 145.4 t/s |
| 16k / 32k / 64k tokens of context: generation | **14.5 / 14.0 / 13.1 t/s** | 14.2 / - / 13.1 t/s | 13.0 / 12.9 / 12.2 t/s |

The 1.4 GB column was measured before the RMSNorm fix of the shared MLP (below). Prompt processing varies by up to
~7 % between runs of the same configuration (the GPU's clocks follow its temperature).

- **Prefill attention 1.4 times as fast** ([CUDA-core kernels](#cuda-core-kernels-2026-11-27), `attn_i8.cu`): a
  2048-token chunk at 16k tokens of context took ~0.82 s in each of the 5 full-attention layers, more than copying
  all experts (~1.9 s per chunk in total). Disabling parts of the kernel showed P V as the largest part (FP32 FMAs
  and an int8-to-float conversion per V value and row group); it now uses half2 FMAs (twice the FP32 rate on Turing)
  on V as exact FP16 integers, summed in FP16 within a tile of 32 keys and in FP32 across tiles, with the K words in
  registers for all query rows of a thread and 8-byte loads. The same error against an FP32 reference (~1 %, from the
  int8 Q). Prompt processing at 64k tokens: 168-182 instead of 145 t/s; E4B: 217 instead of 162 t/s at 64k.
- **The dense MLP on the GPU while the CPU computes the experts** ([below](#shared-mlp-overlap)).
- **Less VRAM during prefill**, so that 1.45 GB of KV cache fit ([below](#prefill-memory)).
- **v0.34.0** itself: the torch update invalidated the cached kernels, and recompiling them after the experts filled
  the RAM ran out of memory (nvcc killed after 5 hours of swapping). The kernels are now compiled when the model is
  created, before its weights are loaded (~1 min on the first start). `decode_cudagraph_capture_request_sizes`
  replaces the deprecated `cudagraph_capture_sizes`.

### Shared-MLP overlap

Each MoE layer of Gemma 4 also has a dense MLP on the same input. `v0.34.patch` passes it to vLLM's MoE layer as its
shared experts (`VLLM_GEMMA4_SHARED_MLP`, on by default with `VLLM_DP4A_CPU_MOE=1`), and the MoE runner computes it
on a second CUDA stream while the routed experts run (up to 256 tokens, so for decode; also in the CUDA graphs).
During decode, that is while the GPU waits for the CPU. With 1.4 GB of KV cache, back to back:

| Test | Overlap on | Overlap off |
|---|---|---|
| Chat | **14.9 t/s** (13.8-15.4) | 14.2 t/s (12.4-14.8) |
| At 16k: prompt processing / generation | 285.6 / **14.5** t/s | 291.5 / 14.1 t/s |
| Prompt processing, 4096 tokens | 365.7 t/s | 379.2 t/s |
| PyTorch: reserved after a 59k-token prompt | 3514 MiB | |

The dense MLP's norms then run inside the MoE layer's custom op, which `torch.compile` does not see: vLLM's native
RMSNorm, which it selects for compiled models, allocated FP32 temporaries there (110 MB per 2048-token chunk) and was
slower. With vLLM's CUDA RMSNorm kernel for these norms, 54 MiB less was reserved and chat ran at 15.2 t/s.

### Prefill memory

Near the VRAM budget of the Windows driver, a larger KV cache makes prompt processing collapse
([below](#context-and-ram)), and `nvidia-smi` does not show why. PyTorch's allocator statistics during a long
prefill did (`torch.cuda.memory_stats()` and a snapshot of its allocations): the weights (1.68 GiB) and the KV cache
(1.3 GiB) take 3055 MiB, the prefill's tensors at most 255 MiB more, and ~200 MiB were cached free blocks; CUDA
reported 0 MiB free. The largest avoidable allocations, found in the snapshot:

- the MoE workspaces, `M x top_k x max(N, K)` each (92 MB for 2048 tokens) of which 23 and 46 MB were used: the
  second GEMM now adds the 8 expert results of each token atomically in FP32 (an `[M, K]` buffer instead of
  `[M x 8, K]` for `moe_sum`), and `Dp4aWNA16Experts.workspace_shapes` reserves only that: 69 instead of 184 MB;
- the FP32 temporaries of the native RMSNorm in the MoE layer's custom op (above).

| KV cache | Context | pp4096 | At 16k: pp / tg | Chat |
|---|---|---|---|---|
| 1.4 GB | 98304 | 361-368 t/s | 285 / 14.2 t/s | 14.6-15.2 t/s |
| **1.45 GB** | **106496** | 361-386 t/s | 277-299 / 13.9-14.5 t/s | 14.9-15.1 t/s |
| 1.5 GB | 110592 | 141 t/s | 126 / 14.7 t/s | 15.1 t/s |

1.5 GB still pages. `expandable_segments`, which would avoid the cached free blocks, fails under WSL 2
([README](README.md#gpu-memory-under-windows)).

### Async scheduling

The torch profiler (`profiler-config`) of a decode step at a short context: 47.6 ms per step, of which the GPU
computed ~19 ms (16 ms the dense GEMVs at ~105 of the 112 GB/s, 1.7 GB of weights including the 0.4 GB int4 lm_head;
~3 ms ~600 small kernels: norms, quantization, routing, attention) and waited ~20 ms for the CPU experts; for the
remaining ~4.8 ms between two steps the host sampled and scheduled the next one. The GPU's own part is bound by the
memory bandwidth, so fusing the small kernels could gain at most a few %, and computing some experts on the GPU would
read them over PCIe (<= 6 GB/s, the CPU reads them at ~33 GB/s). Async scheduling hides the host's part, but each
sliding-window layer then reserves two prefill chunks instead of one:

| Configuration | Context | Chat | At 16k: pp / tg | pp4096 |
|---|---|---|---|---|
| `no-async-scheduling: true` | 106496 | 15.1 t/s (14.0-15.4) | 277-299 / 14.5 t/s | 361-386 t/s |
| `async-scheduling: true` (the configuration) | 86016 | **16.3-17.0 t/s** (14.0-18.0) | 289-297 / **15.9-16.0** t/s | 374-385 t/s |

The configuration uses async scheduling since 2026-11-30, with the 106496 tokens as commented-out lines. With it, at
32k / 64k tokens of context: prompt processing 235 / 172 t/s, generation 15.5 / 13.7 t/s (without: 229 / 168-182 and
14.0 / 13.1 t/s). That run had `bench_http.py` inside the server's container, as Docker Desktop had stopped forwarding
the port to Windows; a first run at 32k generated 12.1 t/s (9.0-15.3), a rerun 15.5 t/s (15.2-15.9). Generation over
longer outputs (the chat test) is slower than in a short profile (21 t/s): the CPU's turbo budget runs out
([below](#decode-the-experts-on-the-cpu)).

### Prefix caching and rounding

With 26B-A4B, a greedy request answered "the first module provided in the text is", and the same request again,
with its prefix from the cache, "... in your text is" (`test_vllm_prefix_cache` of `../tests/benchmark/test_backends.py`
expected the same text). The prefix cache hits whole blocks of 128 tokens here (`effective_attention_block_size`), so
the warm request recomputes the last 123 of its 1019 tokens, with kernels for fewer tokens: the MoE GEMM with 64
instead of 128 rows, and the dense MLP overlapped with the experts (`VLLM_GEMMA4_SHARED_MLP`, up to 256 tokens). The
answers differ by rounding, not by a bug:

- Given the same inputs, the kernels compute the same values for a whole prompt and for its last tokens alone: the
  dp4a linear layers and the attention bit-exactly, the MoE with FP32 accumulation within 1e-7 (the order of its
  atomic adds), all within 5e-4-7e-4 of an FP32 reference (their FP16 outputs). cuBLAS's FP16 GEMM of the router
  differs by one FP16 ulp between 1019 and 11 rows.
- Greedy answers to 5 questions about ~1k tokens of code: the 8 generated tokens were the same cold and warm, and the
  top-5 log-probabilities of the first token differed by up to 0.26 on average (0.17 without the shared-MLP
  overlap). The difference is deterministic: the same request gave the same answers every time.
- A change that is no less exact, the router GEMM in FP32 instead of FP16 inputs, moved these log-probabilities by
  0.40 on average, more than the prefix cache: the MoE routing amplifies rounding differences (a near-tie of two
  experts goes either way), and the text of the test had near-ties at its 5th and 6th tokens (log-probabilities
  0.69 / 0.69 and 0.63 / 0.77).

The test now checks the prefix cache hits in `/metrics` and the first word of the answers.

### Prefills split between the GPU and the CPU

Every prefill of more than 16 tokens copied all experts over PCIe (11.2 GiB, ~1.9 s), however short: a chat's next
turn, or the uncached tail of a cached prompt, waited ~2.2 s for its first token, and prefills of 5-16 tokens read the
selected experts over PCIe in place (zero-copy GEMV, ~0.9 s). Now each layer's experts are split: the GPU copies and
computes experts `[0, n_g)` (the staged GEMM, which can stop at an expert), while the CPU computes the others at the
same time with a batched variant of the decode kernel (`compute_batched` of `dp4a_w4a8_cpu.cpp`: each used expert's
weights read from RAM once per layer and unpacked once for 4 tokens at a time, the down projection summed in FP32 per
token). The two results are added on the GPU. The CPU's result matches the decode kernel within 1e-5 (relative), and
the split's error against it (2.6e-3) lies between the CPU's and the GPU's (3.7e-3, which quantizes the activations
differently).

The extension chooses `n_g` per layer so that both shares finish together, from models of their times, scaled by the
measured times of the recent calls:

- **The CPU's time follows its slots (tokens x experts):** ~0.065 ms per slot under the sustained power limit, half
  that when the CPU is cool. The wait kernel reports when the GPU's share was done and how long it waited for the CPU.
- **The GPU's time follows its experts:** ~0.57-0.69 ms each, mostly the copy.
- **Routing is uneven:** with the CPU's share a fixed range of expert ids, its time varied from 15 to 60 ms between the
  layers of one 155-token prompt, while the GPU's stayed at 37 ms. So the extension learns the load of each layer's
  experts from the routing it receives, and picks `n_g` per layer. After that, both shares of a ~1000-token layer took
  ~70 ms (the GPU alone ~77 ms).

The split is used for batches of up to `VLLM_DP4A_CPU_MOE_MAX_TOKENS` (default 512), and only where it is predicted to
beat the GPU alone by 5 %. For longer batches, the MoE layers were still faster split, but the steps were 3-5 % slower
(the busy CPU slowed the rest of the step), so they stay on the GPU. `VLLM_DP4A_CPU_MOE_SPLIT=0` restores the previous
behavior: prefills of up to 96 tokens wholly on the CPU, longer ones on the GPU.

Time to the first token of uncached prompts (`max_tokens` 1, median of 3; the two split runs show how much the CPU's
temperature matters):

| Prompt | GPU path (before) | CPU up to 96 tokens, then GPU | Split up to 512 tokens (the default, two runs) |
|---|---|---|---|
| 15 tokens | 938 ms | 496 ms | 217-221 ms |
| 29 tokens | 2167 ms | 650 ms | 291-422 ms |
| 60 tokens | 2172 ms | 1249 ms | 451-938 ms |
| 121-126 tokens | 2212 ms | 2216 ms | 810-1329 ms |
| 185 tokens | 2258 ms | 2253 ms | 1055-1576 ms |
| 245-252 tokens | 2298 ms | 2304 ms | 1780-1835 ms |
| 357-372 tokens | 2454 ms | 2459 ms | 2159-2169 ms |
| 464-493 tokens | | 2578 ms | 2421-2449 ms |
| 966-992 tokens | | 3328 ms | 3420 ms (GPU path) |
| cached ~950 + new tail of ~95 (recomputed ~155) | | 2276 ms | 1622-1663 ms |

Chat was 17.6 t/s (median 17.6, 15.8-18.1, a record, but within the spread of earlier runs) and prompt processing of
4096 tokens 348.6 t/s (355.3 t/s for the previous behavior in a run just before; 2048-token chunks, on the GPU).

Offline, per layer (`bench_dp4a_cpu_moe.py`, Gemma 4 26B-A4B's shapes, random routing, split chosen by the extension;
two runs, the CPU cool in the first):

| Tokens | CPU only | GPU only | Split (the GPU's experts) |
|---|---|---|---|
| 16 | 8.6-9.6 ms | 51 ms (zero-copy GEMV) | 9.3-9.9 ms (14-15) |
| 64 | 17.0-41.4 ms | 71-72 ms | 15.3-30.4 ms (23-46) |
| 128 | 32.1-67.7 ms | 72 ms | 22.5-35.1 ms (38-63) |
| 256 | 122-125 ms | 72 ms | 42.7-44.8 ms (77-80) |
| 512 | 193-248 ms | 73-77 ms | 56.7-66.0 ms (98-106) |
| 1024 | 487-506 ms | 77 ms | 68.7-70.0 ms (111-113) |
| 2048 | 644-988 ms | 86-89 ms | 83.1-84.9 ms (115-120) |

The CPU kernel issues ~3 instructions per `vpdpbusd` (the q4_0 x q8_0 products), fewer than llama.cpp's AVX2 kernel,
and reaches 100-200 GMAC/s on the 8 threads: under the power limit, the CPU's arithmetic, not RAM, limits it.

## Gemma 4 26B-A4B QAT (2026-11-28)

[`config-gemma-4-26b-a4b-qat.yaml`](config-gemma-4-26b-a4b-qat.yaml), GPU power limit 30 W, measured with
`bench_http.py` (`--tests prompt chat depth --depth 16000 32000 64000`, no MTP):

| Test | + decoding attention, 4 requests (2026-11-29) | CPU experts for decode | Experts copied over PCIe for decode (before) |
|---|---|---|---|
| Prompt processing, 4096 tokens | 360.6 t/s | 368.8 t/s | 358.9 t/s |
| Chat, 18 requests, up to 512 tokens | **13.7 t/s** (12.2-14.2) | **13.7 t/s** (13.2-14.1) | 5.2 t/s (4.9-5.4) |
| 16k / 32k / 64k tokens of context: prompt processing | 266.2 / 209.5 / 145.4 t/s | 272.4 / 215.1 / 149.3 t/s | 269.5 / 210.0 / 145.5 t/s |
| 16k / 32k / 64k tokens of context: generation | **13.0 / 12.9 / 12.2 t/s** | 12.9 / 12.3 / 11.0 t/s | 5.2 / 5.2 / 4.9 t/s |
| Peak GPU memory | 3651 MiB | 3621 MiB | 3691 MiB |

The [decoding variant of the attention kernel](#cuda-core-kernels-2026-11-27) made generation at long contexts
faster (+11 % at 64k tokens); the prompt processing differs within the variation between runs (348-361 t/s for the
same configuration on the same day).

Startup ~3 min from `docker run`: the weights 22-30 s from a Docker volume (154 s from the bind mount of Windows,
[README](README.md#gemma-4-26b-a4b)), their repack into the dp4a layout ~11 s, profiling, `torch.compile` and the CUDA graphs ~15 s;
plus ~1.5 min for compiling the kernels and ~30 s for `torch.compile` on the first start.

llama.cpp on the same laptop ([`../llama-cpp-t550`](../llama-cpp-t550/README.md#gemma-4-26b-a4b-qat), natively, 20 W,
UD-Q4_K_XL, MTP 2, 73728 tokens): chat 6.2-7.9 t/s, prompt processing 87-92 t/s (82 at 16k). Both compute the experts
of decode steps on the CPU from RAM; vLLM's kernel and CUDA graphs make it ~2 times as fast, and its prefill on the GPU
4 times as fast.

### Prefill: the experts over PCIe

The dp4a MoE kernels of [`../vllm/v0.34.patch`](../vllm/v0.34.patch) (`Dp4aWNA16Experts`, with `VLLM_DP4A_W4A8=1`;
vLLM's own int4 MoE kernels, Marlin and Triton, use tensor cores) read the int4 experts in q4_0 blocks with int8
activations, like the dense kernel:

- **Zero-copy reads slow down when much memory is pinned.** A kernel reading pinned RAM directly over PCIe 4.0 x4 gets
  5.9-6.0 GB/s (the link rate) while up to ~8 GiB are pinned, but only ~3.5-4 GB/s with the 11.6 GiB of this model
  (measured with a synthetic kernel and varied amounts of pinned memory; probably the GPU's address translation of
  the many pages). Copies by the copy engines (DMA, `cudaMemcpyAsync`) are not affected (6.2 GB/s).
- **Prefill copies all experts of a layer**, in groups of 8 into two VRAM buffers, so that the copy of the next group
  overlaps the GEMMs of the current one: the MoE of a 2048-token chunk runs at 814 t/s instead of 91 t/s with
  zero-copy reads, and a chunk costs at least the copy of all 11.2 GiB (~1.9 s). Hence prefill chunks of 2048 tokens
  (512: 235 t/s for the MoE).

### Decode: the experts on the CPU

For decode steps (up to 4 tokens), the 8 selected experts of each layer (26.8 MB) are computed on the CPU, straight
from the pinned RAM (UVA tensors are ordinary memory to the CPU: no second copy), like llama.cpp does. The CPU reads
RAM at 35-40 GB/s (AVX2 streaming in the WSL 2 VM), 6 times as fast as PCIe 4.0 x4 carries it. `dp4a_w4a8_cpu.cpp`
of [`../vllm/v0.34.patch`](../vllm/v0.34.patch) (`VLLM_DP4A_CPU_MOE=1`, `VLLM_DP4A_CPU_MOE_THREADS=8` in
[`docker-compose.yml`](docker-compose.yml)), compiled with `-march=native` on the first start:

- **Kernel:** q4_0 weights x q8_0 activations with AVX-VNNI (`vpdpbusd`; AVX2 `vpmaddubsw` otherwise), llama.cpp's
  scheme on the GPU kernels' weight layout. One 32-byte load takes two weight blocks; the activations are stored so
  that the low and high nibbles of both blocks meet their values without shuffles, and the 8 block sums of 8 blocks
  come out of three `hadd`s. The gate/up rows are computed 32 at a time with their activation and quantized right away
  as one block of the down projection's input, so a layer has two parallel phases. The relative error against the GPU
  kernels is 0.3 %.
- **Hand-off without host syncs:** a kernel writes the hidden state and the router's choice into a mailbox in mapped
  pinned memory and raises a flag; a CPU thread waiting on the flag computes the experts with a thread pool and raises
  another; a second kernel waits for that and reads the result. Both are plain kernels, so a decode step is captured
  in **one CUDA graph** (`cudagraph_mode: FULL_DECODE_ONLY`), and the host does not launch the 30 layers one by one.
- **Waiting with `umwait`:** the pool's threads wait for work in the C0.2 power state (`umonitor`/`umwait` on the
  flag), not spinning: the CPU of a laptop has a power budget that the computing threads need.

Step by step (chat test of `bench_http.py`, 30 W; time per layer from the op's profile, `VLLM_DP4A_CPU_MOE_PROFILE`):

| Configuration | Chat | Per layer: CPU / total |
|---|---|---|
| Experts copied over PCIe (DMA), no CUDA graphs | 5.2 t/s | 4.8 ms copy / ~5.8 ms |
| CPU experts, a host sync per layer, no CUDA graphs | 5.3 t/s | 1.7 ms / 5.2 ms: launching a layer's kernels took 3.5 ms on the host |
| + piecewise CUDA graphs around the MoE op | (wrong outputs) | the graph pieces expect fixed addresses for the MoE output |
| + the experts in a CUDA host function (`cudaLaunchHostFunc`), one graph per step | ~8.5 t/s (one request) | 1.5 ms / 4.3 ms; a host function costs ~0.5 ms under WSL 2 |
| + mailbox hand-off instead (4 threads) | 7.8 t/s | 2.0 ms at first, 3.3-4.9 ms after a minute |
| + `umwait` instead of spinning | 8.0 t/s | 3.2 ms (the CPU's turbo budget runs out after ~1 min) |
| + leaner kernel and fused activation, **8 threads** | **13.7 t/s** | 1.3 ms / 2.4 ms |
| + MTP 2 (32768 tokens of context) | 11.1 t/s | 4.0 ms / 7.4 ms per step of 2.1 tokens |

With the CPU computation skipped (`VLLM_DP4A_CPU_MOE_FAKE=1`, wrong outputs), a layer took 0.82 ms: the GPU part. The
thread count matters most under the CPU's sustained power limit (offline, 60 s of decode-like calls): 2.1 / 1.6 /
1.35 / 1.27 ms per layer with 4 / 6 / 8 / 10 threads, 3-4 ms with 16 (the vCPUs are shared with the host and vLLM's
own threads). 8 leaves room for vLLM's threads; with async scheduling (2026-11-30), 6 threads gave chat 14.6 instead
of 16.3-17.0 t/s. **MTP is slower**: verifying 3 tokens needs the union of their
experts (~21 per layer) on the CPU, and the drafter takes VRAM from the context
([below](#speculative-decoding-not-used)).

### Speculative decoding (not used)

Verifying drafted tokens is cheap on a GPU that reads the same weights for all of them, but here the experts of
different tokens rarely overlap, so the CPU's work grows almost with the number of tokens: offline, the decode kernel
took 1.0 / 1.8 / 2.3 / 2.9 ms per layer for 1 / 2 / 3 / 4 tokens (random routing). MTP 2 was therefore slower
(above). Prompt lookup (`ngram`, `ngram_gpu`; no drafter, no VRAM) was tested with `bench_http.py`'s chat and edit
tests (the edit test copies a 2.3k-token file with one change, the best case for prompt lookup), 3 draft tokens:

| Configuration | Chat | Edit: generation (draft acceptance) |
|---|---|---|
| No speculation (async scheduling, the configuration) | **17.3 t/s** | 16.8 t/s |
| `ngram`, matches of 2-4 tokens | 7.2 t/s (5 %) | 19.7 t/s (77 %) |
| `ngram_gpu`, matches of 2-4 tokens | 7.0 t/s (4 %) | 19.8 t/s (76 %) |
| `ngram`, matches of 6-10 tokens | 6.5 t/s (1 %) | **20.1 t/s** (79 %) |
| `ngram`, matches of 6-10 tokens, no async scheduling, FULL graphs also for 1-token steps | 6.3 t/s (1 %) | 19.8 t/s (82 %) |
| No speculation, no async scheduling | 15.8 t/s | 15.2 t/s |

Even with 3.9 tokens accepted per step, the edit gained only 20 %: a step of 4 tokens took ~195 ms instead of ~58 ms.
Chat lost 60 % even where nothing matched, because vLLM 0.34's GPU model runner implements both methods with one
Triton kernel that always proposes all 3 drafts (slots without a match repeat the last token) and keeps them on the
GPU. Each step therefore verifies 4 tokens, and the scheduler, which reserves the drafts' slots in advance, never
learns that there was no match. Proposing only the matched drafts would need the draft counts on the host before the
next step (a sync, which async scheduling avoids) and variable widths in the scheduler. At best that would keep chat
at the speed without async scheduling (15.8 t/s, against 17.3) and gain ~20 % only for verbatim copies, so it was not
built. Suffix decoding needs Arctic Inference (only a source package for vLLM 0.26 on PyPI), and a draft model or
EAGLE head would take VRAM from the context and have the same verification cost.

### Parallel requests

Up to 4 requests at once (`max-num-seqs: 4`), their decode steps captured in CUDA graphs for 1, 2 and 4 sequences
(`cudagraph_capture_sizes: [1, 2, 4]`; with only `[1]`, larger batches would run without graphs, ~3.5 ms per layer
of launches). The CPU computes the union of the batch's experts, so the total grows less than the batch
(`bench_http.py --tests concurrency --concurrency 1 2 4`, 1024-token prompts, 256 generated tokens each, including
the prefill):

| Requests at once | Generated in total | Per request |
|---|---|---|
| 1 | 11.1 t/s | 13.1 t/s |
| 2 | 12.7 t/s | 6.9-7.6 t/s |
| 4 | 15.6 t/s | 4.1-4.8 t/s |

Chat (one request) stayed at 13.6 t/s, peak VRAM 3663 MiB, the same 102419 tokens of KV cache shared by the
requests. With `max-num-seqs: 1` before, a second request waited until the first one had finished.

### GPU power during decode

While the CPU computes the experts, the GPU waits in a kernel, at full clocks: 24 W on average at 1815 MHz during the
chat test, in the cooling that the CPU shares, whose sustained power limit sets the decode speed. Sleeping 20 µs
instead of 0.5 µs between the wait kernel's polls changed nothing (26 W, 13.5 t/s): the power comes from the clocks
while a kernel is resident, not from the polling. A lower power limit or locked clocks (`nvidia-smi -pl` / `-lgc`)
need administrator rights on Windows (also from the container: "Insufficient Permissions"); not tested yet.

Not done or not helpful:

- A VRAM cache of the most used experts, computed on the GPU instead of the CPU. The routing is skewed, but not
  enough: over 3408 decode tokens of the chat test (`VLLM_DP4A_CPU_MOE_STATS=FILE` of `dp4a_w4a8_cpu.cpp` counts the
  selections per layer and expert), the 8 most frequent experts of each layer took 22.4 % of the selections (uniform:
  6.3 %), the 64 most frequent overall 8.3 %. The most frequent expert of a layer served 20-48 % of the tokens. With
  ~0.2 GiB of VRAM (64 experts), decode would gain ~4 %; the same VRAM holds ~20k tokens of context, and there is
  none to spare (above).
- Huge pages for the experts (`mmap` + `MADV_HUGEPAGE` + `cudaHostRegister`): no difference offline; the VM did not
  back the registered memory with huge pages anyway.
- The dense MLP on the GPU while the CPU computes the experts (it does not depend on them): ~0.15 ms per layer (~6 %),
  but it would need the fused MoE op of vLLM split into two.
- Splitting each layer's experts between the CPU and the GPU (copied over PCIe): at most ~0.15 ms per layer, as
  copying one expert (~0.6 ms) takes as long as the CPU needs for 3-4.
- llama.cpp's CPU path is slower here than this kernel: ~170 ms per token without MTP (5.9 t/s,
  [`../llama-cpp-t550`](../llama-cpp-t550/README.md#settings)), with its experts memory-mapped from the page cache in
  4 KiB pages and the mixed UD-Q4_K_XL types. Its MTP 2 gained 30 % there (7.7 t/s).

### Context and RAM

The 5 full-attention layers (2 KV heads x 512, K = V) take 10.4 KB per token in int8; the 25 sliding-window layers
(window 1024) take their window plus one prefill chunk. vLLM stores all layers in pages of the sliding-window layers'
size, which is 2.016 times that of the full-attention pages: unpatched, it padded each full-attention page to twice
its size (20.8 KB per token). `v0.34.patch` doubles their block size to 32 tokens instead and pads only the remainder
(`v1/core/kv_cache_planning.py`). Without async scheduling, the sliding-window layers reserve one prefill chunk
instead of two (`no-async-scheduling: true`, +20k tokens; with async scheduling, generation is 10 % faster:
[above](#async-scheduling)). 1.4 GB of KV cache held 102419 tokens, so 98304 tokens of context, more than llama.cpp's
73728 with a q8_0 KV cache; since 2026-11-30, 1.45 GB hold 107682 tokens, so 106496 tokens of context without async
scheduling or 86016 with it (the configuration; [above](#prefill-memory)).

There is no VRAM left for more. A larger KV cache started and ran, with the same peak in `nvidia-smi`, but prompt
processing fell steeply, because the prefill buffers (activations of 2048 tokens and the staging buffers of the
experts) then go past the VRAM budget of the Windows driver, which pages them to system RAM
([README](README.md#gpu-memory-under-windows)). With vLLM v0.33.0, before the prefill memory was reduced:

| KV cache | Context | pp4096 | Chat | Notes |
|---|---|---|---|---|
| 1.4 GB (the configuration until 2026-11-30) | 98304 | 348-361 t/s | 13.7-14.1 t/s | |
| 1.5 GB | 110592 | 211 t/s | 14.2 t/s | |
| 1.6 GB | 122880 | 176 t/s | 13.5 t/s | pp at 16k / 64k / 110k: 133 / 94 / 69 t/s, tg 12.0 / 10.9 / 9.3 t/s |
| 1.4 GB, prefill chunks of 4096 | 81920 | 238 t/s | 12.9 t/s | |
| 1.1 GB, prefill chunks of 4096 | 49152 | 250 t/s | 13.8 t/s | at 16k: pp 205 t/s, tg 13.7 t/s |

Chunks of 4096 tokens would halve the expert copies per prompt token, but their activations take more VRAM and the
sliding-window layers reserve the larger chunk: slower even with 0.3 GB less KV cache. They are in the configuration
as commented-out lines. With v0.34.0, its smaller prefill buffers and async scheduling (2026-11-30), chunks of 3072
tokens with 1.3 GB of KV cache gave pp4096 366 t/s, at 16k / 32k 301 / 248 t/s (chunks of 2048: 374-385, 289-297 /
235 t/s), but the two reserved chunks per sliding-window layer leave only 49152 tokens of context instead of 86016.

The experts and the embedding take 11.6 GiB of the VM's 15.5 GiB as pinned memory, which cannot be swapped: with the
server running, 0.7 GiB were available and 2.5 GiB of the 4 GiB swap were used. Running another container alongside
(e.g. a compile with `nvcc`) made the VM run out of memory (Docker Desktop had to be restarted). Before starting it,
close other WSL distributions and containers, and the Windows background apps (see
[`../llama-cpp-t550/free-ram.ps1`](../llama-cpp-t550/free-ram.ps1)) if Windows runs short.

### Quality

[`quality_http.py`](../agx_ai/benchmark/README.md) (long-context retrieval, greedy, no MTP; single lookups +
two-step lookups of 32 + 12):

| Configuration | 9k tokens | 41k tokens | 91k tokens |
|---|---|---|---|
| vLLM v0.34.0 with the changes of 2026-11-30 ([above](#vllm-v0340-and-the-prefill-optimizations-2026-11-30)) | 32 + 5 | 31 + 1 | |
| vLLM, int8 KV cache, CPU experts for decode | 32 + 3 | 32 + 2 | 31 + 3 |
| vLLM, int8 KV cache, experts on the GPU | 32 + 3 | 32 + 2 | 31 + 3 |
| llama.cpp, f16 KV cache ([`../llama-cpp-t550`](../llama-cpp-t550/README.md#gemma-4-26b-a4b-qat)) | 32 + 3 | 32 + 0 | |
| llama.cpp, f16 KV cache, `ubatch-size` 512 (noise) | 32 + 5 | 31 + 1 | |
| llama.cpp, q8_0 KV cache | 32 + 4 | 32 + 4 | (70k, MTP: 32 + 7) |

The same within the noise of the two-step lookups, which this model mostly fails at any context (llama.cpp
changes by up to 4 of 12 with a lossless setting, and a single lookup by 1). The retrieval at 41k tokens took 603 s
instead of 851 s; with v0.34.0 and the faster prefill attention, 544 s.

## CUDA-core kernels (2026-11-27)

The TU117 has no usable tensor cores: its FP16 tensor-core instructions (`mma.sync`, used by cuBLAS, Marlin and
Triton's `tl.dot`) run at only ~0.4 TFLOPS, while its CUDA cores do ~5 TFLOPS in FP16 and ~11 TOPS in int8 with
`dp4a` (four int8 multiply-adds per instruction). llama.cpp is fast here because its kernels use exactly these. Two
kernels of [`../vllm/v0.34.patch`](../vllm/v0.34.patch) do the same in vLLM, compiled with `nvcc` on the first start
(~1.5 min, kept in the cache volume) and opt-in with environment variables (set in
[`docker-compose.yml`](docker-compose.yml)):

- **`VLLM_DP4A_W4A8=1`: int4 x int8 linear layers** (`Dp4aW4A8LinearKernel`, `dp4a_w4a8.cu`). Symmetric int4 weights
  with a group size of 32 (Google's QAT grid) are repacked at load time into llama.cpp's q4_0 block layout, and the
  activations are quantized to int8 per row and 32 values (like llama.cpp's q8_1). A tiled GEMM (64 x 64 outputs per
  block, 4 x 4 per thread) for prefill, and a GEMV for up to 8 rows (decoding and MTP verification). On E4B's shapes,
  against the exllama kernel used before:

  | | dp4a W4A8 | exllama |
  |---|---|---|
  | Prefill (2048 rows) | 3.1-3.9 TOPS | 1.4-1.6 TFLOPS |
  | Decoding, 1 row | 71-86 GB/s | 66-84 GB/s |
  | MTP verification, 3 rows | 65-85 GB/s | 52-77 GB/s |

  The relative error of the outputs is 0.54 % instead of 0.08 %, from the int8 activations (as in llama.cpp).
- **`VLLM_CUDA_CORE_ATTN=1`: attention over the int8 KV cache** (`attn_i8.cu`, called by the Triton backend's
  `unified_attention()` for the cases it supports). Flash attention with an online softmax: Q is quantized to int8 per
  32 values, so that Q K^T are `dp4a` dot products with the int8 K cache, and P V is accumulated in FP32 from the
  dequantized V cache. For decoding, the keys are split into 16 segments that a second kernel combines (flash
  decoding), so that a single sequence fills the 16 SMs; the segment count is fixed, so it works with CUDA graphs.
  vLLM keeps each head's scale right after its values (rows of 260/516 bytes, K and V interleaved), so the tiles are
  loaded with 4-byte loads. Against vLLM's Triton kernel (16k tokens of context unless noted):

  | | CUDA cores | Triton |
  |---|---|---|
  | Decoding, global layer (head size 512), 3 query tokens | 0.95 ms | 19.3 ms |
  | Decoding, sliding-window layer (head size 256) | 0.07 ms | 0.31 ms |
  | Prefill chunk of 2048 tokens, global layer | 387 ms | 3693 ms |
  | Prefill chunk of 2048 tokens, sliding-window layer | 6.2 ms | 55.9 ms |

Step by step with E4B at 30 W (chat / pp4096 / at 16k: pp, tg; t/s):

| Configuration | Context | Chat | pp4096 | 16k: pp / tg |
|---|---|---|---|---|
| exllama, Triton attention | 30720 | 25.8 | 115 | 68 / 11.5 |
| + dp4a W4A8 | 30720 | 46.9 (cold GPU) | 202 | 91 / 14.9 |
| + CUDA-core attention | 30720 | 38.5 | 371 | 272 / 28.8 |
| + prefill chunks of 1024, 0.55 GB of KV cache | 53248 | 47.6 | 380 | 264 / 33.4 |
| + prefill chunks of 512, 0.65 GB of KV cache (the configuration until 2026-12-04, now 0.63 GB and chunks of 256) | 69632 | 48.1 | 403 | 296 / 38.4 |

The chat speed varies by ~20 % with the temperature of the laptop (the same server gave 35.0 and 46.9 t/s at
different times); the attention kernel was +8 % in chat measured back to back.

**Decoding variant (2026-11-29).** The general kernel runs one 256-thread block per SM (222 registers, 55 KB of
shared memory) and is latency-bound in decoding. For key segments with at most 8 query rows per block (one decode
token per sequence: `max_q x heads per KV head <= 8`), a second instantiation uses tiles of 8 query rows x 16 keys,
splits P V over the keys instead of the head dimension (each V value is dequantized once, not once per query row),
reads K and V with `__ldcg` (L2 only) and is limited to 128 registers, so two blocks fit an SM. The outputs are
identical to the general kernel's. On 26B-A4B's shapes (one decode token, 16 key segments):

| | Decoding variant | General kernel |
|---|---|---|
| Global layer (head size 512, 8 query heads per KV head), 2k / 16k / 64k tokens | 0.095 / 0.606 / 2.463 ms | 0.167 / 0.889 / 3.254 ms |
| Sliding-window layer (head size 256, window 1024) | 0.09 ms | 0.23 ms |

Prefill and multi-token steps with more than 8 query rows per KV head (e.g. MTP verification of 3 tokens in a
global layer with 4 query heads per KV head) keep the general kernel, which was faster for them; MTP steps in a
sliding-window layer with 2 query heads per KV head (6 rows) got 2.2 times as fast. Tried and dropped: Q K^T per warp with Q in registers (register spills, slower), and the block-table
lookups hoisted out of the key loop (~10 % slower). At 64k tokens the loads alone take 1.55 ms and the arithmetic
alone 1.24 ms; they only partly overlap. Register blocking of Q K^T for prefill could make long prompts faster still:
a 2048-token chunk at 16k tokens takes 0.82 s per global layer.

## Context of E4B (2026-11-27)

Of E4B's 42 layers, the last 18 reuse the KV cache of earlier layers, so only 4 global layers (head size 512) and 20
sliding-window layers (window 512) have their own. Only the global ones grow with the context: 8.3 KB per token in
int8. vLLM groups the layers into 6 groups of 4 with pages of the global layers' size, and each of the 5
sliding-window groups reserves `window - 1 + 2 x max-num-batched-tokens` tokens (the tokens in flight with async
scheduling) per request: with prefill chunks of 2048 tokens, 289 of 3406 blocks each, 42 % of the KV cache. With
chunks of 512, the reservation is 97 blocks per group, and 0.65 GB of KV cache hold 70826 tokens, as much context as
llama.cpp's f16 KV cache. Prompt processing was not slower with the smaller chunks (403 vs. 380 t/s at 4096 tokens
in back-to-back runs).
The dp4a kernel needs no dequantization scratch, which left ~100 MB more for the KV cache than exllama.

## Quality of the CUDA-core kernels (2026-11-27)

[`quality_http.py`](../agx_ai/benchmark/README.md) (long-context retrieval, greedy, no MTP), E4B, int8 KV cache:

| Configuration | 9k tokens | 32k tokens | 62k tokens |
|---|---|---|---|
| vLLM, exllama + Triton attention (reference) | 43/44 | 39/44 | (does not fit) |
| vLLM, dp4a W4A8 + CUDA-core attention | 43/44 | 39/44 | 39/44 |
| llama.cpp, f16 KV cache ([`../llama-cpp-t550`](../llama-cpp-t550/README.md), 31k / 61k tokens) | | 41/44 | 41/44 |

All 88 answers of the CUDA-core kernels are identical to the reference's, with a mean KL divergence of 0.00026
(median 1e-6, max 0.018) over the 621 answer tokens and no top-token flips. The retrieval at 32k tokens took 294 s
instead of 1472 s.

## GPU memory under Windows (2026-11-26)

CUDA reports only ~3.2 GiB of the 4 GiB as free (3300 MiB for a bare CUDA context, both natively on Windows and in
WSL 2, at 20 W and 30 W), although only ~18 MiB are used by other processes and 151 MiB are reserved by the driver.
This is the budget of the Windows driver (WDDM), not a limit. Measured in WSL 2 (allocate, touch, then read all of
it):

| Allocated by one process | Read bandwidth |
|---|---|
| up to 3712 MiB | 87 GiB/s (in VRAM) |
| 3840 MiB | 70 GiB/s (WDDM starts to page to system RAM) |
| 4352 MiB | 30 GiB/s |
| same, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | fails at 3456 MiB: "CUDA driver error: device not ready" |

llama.cpp allocates with `cudaMalloc` and never asks for the free memory, so it uses up to ~3.9 GiB (also in Docker,
re-checked after the Docker Desktop update). vLLM sizes itself from the free memory: `gpu-memory-utilization: 0.9`
refuses to start, so the configurations set `kv-cache-memory-bytes` and `gpu-memory-utilization: 0.78`. And
PyTorch's `expandable_segments`, used by the other vLLM configurations of this repository, must stay off: with it,
E4B failed to load with the error above at ~3480 MiB, with both an int8 and an int4 lm_head; without it, E4B loads
and peaks at 3859 MiB, and E2B peaks at 3129 instead of 3279 MiB. Pinned host memory (the UVA offload) did not change
any of these limits. The Docker Desktop update of 2026-11-26 changed nothing here: the llama.cpp container still
loads E4B with 3899 MiB.

## Earlier optimizations (2026-11-26)

Before the CUDA-core kernels, measured with E2B at 20 W (bench_http, single requests):

| Change | Generation | Prompt processing (4096) | Chat |
|---|---|---|---|
| Marlin int4 kernel (vLLM's default) | 15.5 t/s | 92 t/s | 14.7 t/s |
| Exllama kernel (`VLLM_DISABLED_KERNELS=MarlinLinearKernel`) | 43.7 t/s | 65 t/s | |
| + exllama row chunks of 48 / 32 / **50** (`VLLM_EXLLAMA_ROW_CHUNK`) | | 114 / 107 / **119** t/s | |
| + MTP 1 / **2** / 3 draft tokens (no MTP: 40.9; 12 chat requests) | | | 49.4 / **55.6** / 56.5 t/s |

- **Marlin** relies on tensor cores (the TU117 has none usable). The exllama (GPTQ) kernel is 2.8 times as fast for
  generation; it dequantizes into a K x N FP16 scratch per layer, which `v0.34.patch` limits by splitting wide layers
  into column chunks (`VLLM_EXLLAMA_MAX_SCRATCH_MB=128`; Gemma 4's lm_head would need 1.3 GiB).
- **Prefill:** above 50 rows, exllama dequantizes and calls cuBLAS, whose FP16 GEMM runs at ~0.4 TFLOPS here
  (`volta_h884gemm`, in the PyTorch profiler). Row chunks of 50 keep exllama's own kernel.
- **MTP 2**: 3 draft tokens are within the noise of 2 (acceptance 40 vs. 50 %), with more variance.
- **Attention** was ~30 % of prefill and dominated decode at long contexts (Triton, with the Turing tiles of
  `v0.34.patch`; FlashAttention 2 needs sm_80), until the [CUDA-core kernel](#cuda-core-kernels-2026-11-27).
- **KV cache:** int8 (`int8_per_token_head`). E2B's sliding-window layers need only their window, so 0.52 GB hold
  147k tokens, more than the model's 131072; for E4B see [Context](#context-of-e4b-2026-11-27).
- The 256-token generation test of `bench_http` reports nonsense with MTP on this server (e.g. 1600 t/s with 1.2 %
  draft acceptance), probably as the prompt ends the answer early: use the chat test.
