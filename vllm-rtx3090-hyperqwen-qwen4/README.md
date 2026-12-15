# HyperQwen: Qwen4-35B-A3B on the RTX 3090 of agx-z2e

The Qwen4 track of [HyperQwen](https://github.com/syv-ai/HyperQwen) (a patch series for vLLM 0.35, a re-quantized
checkpoint with an int8 n-gram table and int4 GDN projections, and its own launcher) for Qwen4-35B-A3B on the RTX 3090,
for one user or agent at a time. Its image is used as it is, with the settings in the `environment` of
[`docker-compose.yml`](docker-compose.yml) and the routed experts of the checkpoint replaced with int4 ones, so that it
fits next to the desktop. It has the same port (9931), model name (`Qwen/Qwen4-35B-A3B`) and API key as
[`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md), which stays the default of agx-z2e: that one has twice the
context, images and videos, and two requests at a time, and this one is faster for one request.

| Model | Context | VRAM (peak) | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B, HyperQwen's checkpoint (`syvai/Qwen4-35B-A3B-HyperQwen`) with the int4 routed experts of [`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md#checkpoint), FP8 KV cache with the attention K/V in 6 GiB of RAM (`HOST_KV`), MTP head with up to 6 drafted tokens per step | 524288 | 21276 MiB with a 522788-token prompt (23595 MiB with the desktop) | ~42 GiB (the container: 33.2 GiB of shared memory, the n-gram table and the K/V pool, and 9.1 GiB of process memory; `docker stats` also counts ~74 GiB of the page cache) | chat 297 t/s; 305 / 322 / 279 t/s at 6.4k / 32k / 100k tokens of context; **edits 583 t/s** | 6250-6580 t/s at 6.4-100k, 4810 t/s over a 522788-token prompt | one request at a time; a returning 50k-token conversation in 0.29 s; text only. Same day as ../vllm-rtx3090-qwen4's default (1M, Radeon VII): chat +33 %, generation at 6.4-100k +19-23 %, edits +68 %, prompts 0 to -22 %; as fast at depth as its 129k configuration, edits +42 % ([Comparison](#comparison-with-vllm-rtx3090-qwen4-2026-12-15)). llama.cpp is much slower ([`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md#qwen4-35b-a3b): chat 103 t/s) |

## Comparison with `../vllm-rtx3090-qwen4` (2026-12-15)

Same day, the same tests one after the other (`bench_http.py --tests chat depth edit prompt --depth 6400 32000 100000
--long-requests 1 --repeat 1 --chat-n-predict 256 --prompt-tokens 120000`, `quality_http.py --tests retrieval
--depth 8000 32000 --logprobs 20`), each server alone on the GPUs:

| Configuration | Context | Chat | Generation at 6.4k / 32k / 100k | Edits | Prompt 6.4k / 32k / 100k / 120k | Peak VRAM | Retrieval |
|---|---|---|---|---|---|---|---|
| **This one** (prompts in chunks of 2048 tokens; chat with `--repeat 2`, a later run with a 522788-token prompt instead of 120k) | 524288 | **305.2** | **284.8 / 309.2 / 285.4** | **575.8** | 6952 / 6772 / 6117 / - | 21276 MiB (522788 tokens) | **85/88** |
| This one with the launcher's chunks of 4096 tokens | 524288 | 312.3 | 305.4 / 325.9 / 290.3 | 579.3 | 5064 / 7614 / 7009 / 7137 | 21702 MiB | 84/88 |
| [`vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md), the default (1M tokens, experts of 29 layers on the Radeon VII) | 1048576 | 228.7 | 231.9 / 259.2 / 240.0 | 343.1 | 6949 / 7790 / 7817 / 7976 | 21204 MiB | 80/88 |
| [`vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md), 129024 tokens, the RTX 3090 alone | 129024 | 277.4 | 290.0 / 301.9 / 284.4 | 405.4 | 7861 / 7800 / 7617 / 8130 | 21272 MiB | 81/88 |

- **Generation** (the final setting): against the default, +33 % in chat, +19-23 % deep in the context and +68 % in
  edits; against the 129k configuration, +10 % in chat, the same at depth (-2 to +2 %, within the noise: the two runs of
  this one differ by 7 % at 6.4k) and +42 % in edits. The MTP head drafts up to 6 tokens a step with `HOST_KV`
  (3 in `../vllm-rtx3090-qwen4`), adapted to how the drafts fare, with HyperQwen's own kernels (int8 dense layers, int4
  GDN projections, the sparse attention's decode kernels).
- **Prompts** are 0-22 % slower than the default's and 12-20 % slower than the 129k configuration's; 7-9 % of it is the
  chunk of 2048 tokens (below).
- With the benchmark's default of 3 long requests per depth and `--repeat 2` (the final setting, a separate run): chat
  297.4, generation 304.6 / 322.4 / 278.9 t/s, edits 582.6 t/s, prompts 6251 / 6579 / 6324 t/s, peak 21108 MiB. The
  production configurations were measured with 1 long request, so this row is not in the table.
- **Quality:** the checkpoints differ (NVFP4-derived dense and int8 parts against GPTQ int4), so the log-probabilities
  cannot be compared; retrieval found 84-85 of 88 answers here against 80-81 there (the 12 two-step lookups at 8k
  differ: 8-9 against 6-7). HyperQwen measured QA 64/65 with int4 experts (NVFP4: 65/65).
- **Not here:** images and videos (HyperQwen's vision tower runs on the RTX 3090, ~0.9 GiB, which is not free next to
  the desktop; `../vllm-rtx3090-qwen4` runs it on the Radeon VII), more than 524288 tokens (`MODE=mtp` with `HOST_KV`
  stops there; `MODE=conc` reaches 1M without MTP, ~130-150 t/s by HyperQwen's numbers), two requests at a time, and
  HyperQwen's drafting from the request's own text (`spec-lookup`, edits at 1180-2020 t/s in its own measurements),
  which the launcher turns off with `HOST_KV`.

## Hardware

| | |
|---|---|
| Computer | agx-z2e |
| OS | Ubuntu 26.04.1 LTS (kernel 7.0.0-48-generic), KDE Plasma desktop (Wayland) on the RTX 3090 |
| CPU | AMD Ryzen Threadripper 3970X (Zen 2, 32 cores, 64 threads) |
| RAM | 128 GB DDR4-3466 in 4 channels (8 x 16 GB unbuffered ECC DIMMs), 125.6 GiB visible to the OS |
| NPU | none |
| GPU | NVIDIA GeForce RTX 3090, which also drives the desktop (1.9-2.3 GiB of VRAM); driver 610.43.02, power limit 350 W, PCIe 4.0 x16 |
| GPU architecture | Ampere (GA102, sm_86) |
| VRAM | 24 GB GDDR6X (24576 MiB) |

The Radeon VII of the computer is not used. See [`../vllm-rtx3090/README.md`](../vllm-rtx3090/README.md#hardware) for
the details.

## Setup

```sh
docker compose -f ../vllm-rtx3090-qwen4/docker-compose.yml stop
docker compose run --rm prepare       # once: HyperQwen's checkpoint (43 GB) and the DFlash2 drafter (0.8 GB)
docker compose run --rm int4-experts  # once: the int4 experts (16 GB of new files, the rest hard links)
docker compose up -d
```

or `uv run agx-ai start vllm-rtx3090-hyperqwen-qwen4` from the root of the repository, which stops the other
configurations of the RTX 3090 and the Radeon VII (the expert worker of `../vllm-rtx3090-qwen4` pins RAM too).

- **The image** is HyperQwen's `ghcr.io/syv-ai/hyperqwen-qwen4` of its commit `5db33c8` (2026-12-14, vLLM
  0.35.0rc1.dev241 with HyperQwen's patches), pinned by digest. It needs no changes, so this directory has no
  Dockerfile or workflow. Its launcher (`qwen4/serve.sh`) is configured with environment variables, and the arguments
  after `serve` go to `vllm serve` after its own (the later one wins).
- **The checkpoint** is in `~/.cache/vllm-models/hyperqwen-qwen4` (owned by root, as the container writes it):
  `Qwen4-35B-A3B-HyperQwen` as fetched (41 GiB, of which the n-gram table `ple-ngram.safetensors` is 19 GiB; 32 GiB in RAM) and
  `Qwen4-35B-A3B-HyperQwen-int4` with the int4 experts. The fetch took ~40 min at ~20 MB/s without a Hugging Face
  token.
- **The first start** compiles kernels: 6.4 min here with an empty cache volume; with the cache a start took ~2 min.
  Requests without the API key get HTTP 401. The model name is `Qwen/Qwen4-35B-A3B` and
  also HyperQwen's `qwen4`. Tool calls use HyperQwen's `qwen4` parser with `--tool-strict-level parameter`: a forced
  call of a tool without parameters gave `{}` and one with a parameter the right argument (3 of 3 each); reasoning is
  on by default (`chat_template_kwargs: {"enable_thinking": false}` turns it off).

## Fitting next to the desktop (2026-12-15)

HyperQwen's modes are measured on a dedicated 24 GB card, where `MODE=agent` (98304 tokens, KV cache 2.2 GB) peaks at
24.1 GiB. Here the desktop takes 1.9-2.3 GiB, and vLLM sees 23.56 GiB in total:

| Checkpoint | Settings | Result |
|---|---|---|
| As fetched (NVFP4 experts) | `MODE=agent` (`KVM` 2.2 GB) | out of memory at the start, 21.43 GiB in use |
| As fetched | `MODE=agent MML=40960 KVM=600000000` | out of memory while loading the weights (20.7 GiB in use) |
| int4 experts | `MODE=agent` | weights 18.57 GiB (1.45 GiB less), KV cache of 126744 tokens, out of memory in the warm-up |
| int4 experts | `MODE=agent MML=81920 KVM=1600000000` | out of memory while capturing the CUDA graphs |
| int4 experts | `MODE=agent MML=32768 KVM=1000000000` | 35435 tokens of KV cache, graphs 0.51 GiB, peak 21454 MiB with a 31k-token prompt; chat 336 t/s (128 tokens) |
| int4 experts | the same with `KCOPY=8` | 59056 tokens in the same KV cache (blocks of 256 instead of 896 tokens), peak 21164 MiB; chat 330 t/s |
| int4 experts | `MODE=mtp HOST_KV=6` (card cache 1.2 GB, chunks of 4096 tokens) | one start: out of memory with the first long prompt; the next start with the same effective settings (`KCOPY=8`, which `HOST_KV` ignores): 524288 tokens, 100k-token prompt at 7180 t/s, chat 326 t/s, edits 592 t/s, peak 21700 MiB |

- **int4 experts.** HyperQwen's experts are NVFP4 (16.9 GiB); the checkpoint of `../vllm-rtx3090-qwen4`
  (`processreap/Qwen4-35B-A3B-W4A16`, GPTQ int4, symmetric, group size 128, no act-order reordering) has them in the
  layout of HyperQwen's `INT4_PB_WO` path (int32 words of 8 values, value k at bits 4k, stored as q+8; the scales per
  group), so [`qwen4_int4_experts.py`](../agx_ai/vllm/hyperqwen/qwen4_int4_experts.py) only copies them over. It is
  HyperQwen's `qwen4/scripts/int4_experts.py` for compressed-tensors instead of GPTQ tensors. HyperQwen measured the
  int4 experts as fast as NVFP4 on an RTX 3090 and QA 64/65 against 65/65.
- **`KCOPY`.** When a request repeats its own text (an edit), HyperQwen drafts up to 63 tokens a step from it
  (`spec-lookup`). Its ring of draft rows makes the KV cache blocks 896 tokens long and takes ~290 MiB more at the peak
  (the `MODE=agent` rows above). With `HOST_KV` the launcher turns this drafting off, whatever `KCOPY` is: the runs
  with `KCOPY` 8 and 24 had the same blocks (1472 tokens), 6 drafted tokens and edits at 587 and 571 t/s.
- **`HOST_KV`** keeps the attention K/V in pinned RAM (vLLM's HiSparse tier, 6 GiB for 524288 tokens with the MTP
  layer); the RTX 3090 keeps the index of the sparse attention (32 bytes per token and layer), the pages being written
  and the rows read last. On the card it needs about as much as a KV cache of ~1 GB, which alone would hold only ~59k
  tokens. Generation deep in the context stays at 285-309 t/s up to 100k.
- **The card's cache** (`KVM`): 1.0 GB instead of the launcher's 1.2 GB, no difference in speed or peak (the peak is the
  prefill's activations).

## Prefill chunk (2026-12-15)

The launcher reads prompts in chunks of 4096 tokens with `HOST_KV`. Back to back, `HOST_KV=6` (the two 4096 rows are
repeats of the same setting, as `KCOPY` makes no difference):

| `--max-num-batched-tokens` | Prompt of 120k | Prompt of 32k | Chat | Generation at 32k | Edits | Peak VRAM (with the desktop) |
|---|---|---|---|---|---|---|
| 4096 | 7162 | 7626 | 308.4 | 324.1 | 587.3 | 21482 MiB (23801 MiB) |
| 4096 (a repeat) | 7137 | 7591 | 304.3 | 321.2 | 570.6 | 21482 MiB (23797 MiB) |
| **2048** | 6626 (-7 %) | 6922 (-9 %) | 314.2 | 311.3 | 582.1 | **20976 MiB (22900 MiB)** |

With 4096, only 0.75 GiB of the card stayed free next to the desktop, which takes up to 2.3 GiB, and one start ran out
of memory with its first long prompt; 2048 leaves 1.6 GiB (1.0 GiB with the 522788-token prompt), as for
`../vllm-rtx3090-qwen4`.

## Returning conversations

`HOST_CHATS=2` turns on prefix caching and keeps the states of 2 conversations that left the card in RAM. With
`vllm/prefix_return.py --tokens 50000 --evict 1 --evict-tokens 100000`: a 50042-token conversation took 7.51 s to the
first token cold, 0.26 s from the GPU's prefix cache and 0.29 s after a 100000-token prompt in between, with the same
answer each time.

## Not tried

- The DFlash2 drafter (`MODE=dflash`, downloaded with `prepare`): faster than MTP in code and edits by HyperQwen's
  numbers, but it takes 0.8 GB more VRAM and does not take `HOST_KV`.
- `KV=nvfp4` (1.6 times the tokens per byte of the KV cache): not with `HOST_KV`.
- Images and videos with the vision tower on the Radeon VII, as in `../vllm-rtx3090-qwen4`
  (`agx_ai/vllm/hyperqwen/rvii_vision` serves Qwen3.8's tower; Qwen4's would need a port to HyperQwen's vLLM).
- `MODE=conc HOST_KV=11` for the model's whole 1M tokens without MTP.

## Commands

```sh
uv run -m agx_ai.benchmark.bench_http --url http://127.0.0.1:9931 --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests chat depth edit prompt --depth 6400 32000 100000 --repeat 2 --chat-n-predict 256 \
  --prompt-tokens 522788 --timeout 3000 --label "..."
uv run -m agx_ai.benchmark.quality_http --url http://127.0.0.1:9931 --env-file llama-cpp/llama-cpp.env \
  --tests retrieval --depth 8000 32000 --logprobs 20 --label "..."
uv run -m agx_ai.benchmark.vllm.prefix_return --url http://127.0.0.1:9931 --env-file llama-cpp/llama-cpp.env \
  --tokens 50000 --evict 1 --evict-tokens 100000
```

The results are in [`../benchmark/results/agx-z2e-kubuntu.jsonl`](../benchmark/results/agx-z2e-kubuntu.jsonl) with the
labels `z2e vLLM HyperQwen Qwen4-35B-A3B ...` (`..., compare` for the comparison, `..., final` for the final run).
