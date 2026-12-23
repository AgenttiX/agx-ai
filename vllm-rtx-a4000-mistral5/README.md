# Mistral 5 Nano (NemoChonk 95B-A7B) on the two RTX A4000 of the big machine

[Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95.2B parameters, 6.7B
active, MXFP4 routed experts) on both RTX A4000 with tensor parallelism (TP 2), next to Qwen3-VL-Embedding-2B and
Qwen3-VL-Reranker-2B as in the default Qwen4 configuration ([`../vllm-rtx-a4000-hyperqwen-qwen4`](../vllm-rtx-a4000-hyperqwen-qwen4/README.md)).
The image, with the Ampere port of Mistral's vLLM fork and the experts outside the VRAM, is that of [`../vllm-mistral5`](../vllm-mistral5/README.md),
shared with [`../vllm-rtx3090-mistral5`](../vllm-rtx3090-mistral5/README.md); this configuration adds tensor parallelism to them.
The same ports and API key as `../vllm-rtx-a4000-hyperqwen-qwen4` (the LLM on 9931, the embedding model on 9933, the reranker on
9934); the model name is `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

| Configuration | Context | VRAM | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| **Default** ([`docker-compose.yml`](docker-compose.yml)), TP 2, text and images, with both VL servers running | 1048576 (KV cache 1084164 tokens); the VL models 4096 | 14481 / 14416 MiB idle; peak 15275 / 15210 MiB with text up to 300k; 15623 / 15530 MiB with four requests of 60k tokens and images on all three servers, 15739 / 15702 MiB with a prompt of 1M tokens after that | Mistral 70-75 GiB (2 x 23.1 GiB of pinned experts, 2 x ~5 GB of K/V, the vision tower; up to 85 GiB at the start) + 8-11 GiB for each VL server: ~90 GiB in all | chat 155 t/s, long answers 158 t/s; 149 / 154 / 160 / 132 t/s at 6.4k / 32k / 100k / 300k; edits 253 t/s; 102 t/s at 1M; four requests at once 201 t/s in total (with 16k tokens each) | 2894 / 3799 / 3710 / 3329 t/s at 6.4k / 32k / 100k / 300k; 1M tokens in 7.5 min (2304 t/s on average) | up to 4 requests at once, which share the context; retrieval 132/132 at 9k, 33k and 101k tokens; at 300k 31/32 lookups and 6/12 two-step ones (over three haystacks 87/96 and 13/36), at 1M 7/8 and 9/12 ([below](#quality)); the first request after a start compiles kernels for ~1 min |

The numbers are from 2026-12-23, with the VL servers running and idle, from one start (the tokens per second vary with the drafts; the
time per decode step is compared over several starts in [`changelog.md`](changelog.md)). The experiments behind each setting are
there too, the newest first.

With both VL servers busy, chat drops to 46 t/s and prompts to ~1500 t/s. Two prompts of 60k tokens next to two answers slow these from
~200 to ~53 t/s in all until the first tokens after 25 and 44 s; `prefill-schedule-interval` in [`config.yaml`](config.yaml) shifts the
balance ([measurements of 2026-12-22](changelog.md#2026-12-22-5-measurements), not repeated since).

## Optimizations in use

- **The experts in the VRAM:** each GPU owns every second expert of each block's ranking. 65 per block on average are in its VRAM
  (128 in the first three blocks, 96 in the next three and the drafter's, whose routers spread the tokens over more experts; 32-64 in
  the others), and they follow the conversation (`NEMOCHONK_HOT_BLOCKS`, `NEMOCHONK_ADAPT`).
- **The cold experts:** all experts are in pinned RAM too, the most used ones in its fastest places (`NEMOCHONK_PLACE`). In decode
  steps the CPU computes the cold ones during the block's mixer, with 8 threads per GPU on one CCX of two CCDs each
  (`NEMOCHONK_CPUS`), and reads the next block's into the L3 caches in advance (`NEMOCHONK_PREDICT`). In prompts they are streamed to
  the GPUs, and the CPU computes the least used ones.
- **The GPUs' work:** the hot experts start before the mixer, on another stream in decode steps (`NEMOCHONK_HOT_EARLY`), which also adds the
  CPU's experts and projects the sum (`NEMOCHONK_HOT_FINISH`); the indexer's top-k in one launch (`NEMOCHONK_STEP_KERNELS`); the dense
  layers in int8, also the GDP's output projection and the experts' latent projections (`NEMOCHONK_INT8_LATENT`); the next block's
  router and latent down-projection in one launch (`NEMOCHONK_FUSE`).
- **Between the GPUs:** the all-reduces and all-gathers of decode steps written into the other GPU's memory (`NEMOCHONK_PUSH`), which
  also makes expandable segments possible (1.3-1.6 GiB less VRAM at the peak of a prompt); those of prompt chunks by the copy engines,
  next to the experts' work.
- **The context:** int8 KV cache with the sparse attention's K/V in RAM, those of the latest 97k tokens in the VRAM too
  (`NEMOCHONK_KV_VRAM`); the indexer's scores on the tensor cores.
- **The peak of the VRAM in prompts:** the Gated DeltaProduct over 4096 tokens at a time (`NEMOCHONK_GDP_PART`), and buffers released as soon as
  nothing reads them (`agx_gdp.py`): 550 MiB for the hot experts and the K/V above.
- **MTP** with 2 drafted tokens, or 3 while nearly all are accepted (`NEMOCHONK_DRAFTS`), from the 32768 most frequent tokens (their
  int8 rows split evenly between the GPUs).
- **The other models' weights in RAM:** the vision tower, Qwen3-VL-Embedding-2B (GPU 1) and Qwen3-VL-Reranker-2B (GPU 0).

## Hardware

Ubuntu 24.04.5 LTS (kernel 7.0.0-44-generic), AMD Ryzen Threadripper PRO 3975WX (Zen 2, 32 cores, 64 threads), 192 GB
of DDR4-3200 ECC in 8 channels (4 x 32 GB and 4 x 16 GB, 188.5 GiB visible to the OS, shared with other users), 2x
NVIDIA RTX A4000 (Ampere GA104, sm_86, 16 GB GDDR6 each, 448 GB/s, PCIe 4.0 x16, no NVLink, peer-to-peer copies between
them), no NPU. See [`../vllm-rtx-a4000/README.md`](../vllm-rtx-a4000/README.md#hardware) for the details.

## Tensor parallelism (2026-12-18)

The port of [`../vllm-rtx3090-mistral5`](../vllm-rtx3090-mistral5/README.md) ran on one CUDA GPU. With
`tensor-parallel-size: 2`, vLLM splits the attention heads, the Gated DeltaProduct heads, the shared experts and the
lm_head between the GPUs, keeps the routers, the latent projections of the MoE blocks and the indexer on both, and expects
each MoE block's routed output to be summed over the GPUs (the fork's `FusedMoE` does an all-reduce). The changes, in the
shared code (the RTX 3090's single GPU behaves as before):

- **The experts** ([`agx_offload.py`](../agx_ai/vllm/nemochonk/agx_offload.py)): GPU r owns the experts at positions r,
  r + 2, ... of each block's ranking, so that both get equally used ones. Its first `NEMOCHONK_HOT` are in its VRAM, the
  rest in its own pinned RAM with its own CPU server (`NEMOCHONK_CPUS=4-7,12-15;20-23,28-31`: one list per GPU). In decode steps, the
  experts of the other GPU are neither computed nor sent to the CPU (the slot -2 of
  [`bridge.cu`](../vllm-mistral5/experts/bridge.cu)); in prompt chunks, each GPU streams only its own cold
  experts, so the PCIe copies are split between the two links. Each GPU adds its own experts' outputs (prompt chunks in
  FP32), and an all-reduce sums them. Nothing is computed twice, and the RAM holds each cold expert once.
- **The token embedding in RAM** ([`agx_ampere.py`](../agx_ai/vllm/nemochonk/agx_ampere.py)): each GPU keeps the rows of
  its half of the vocabulary (0.75 GiB), and an all-reduce sums the halves, as in vLLM's `VocabParallelEmbedding`.
- **The drafts from the most frequent tokens** ([`agx_draft.py`](../agx_ai/vllm/nemochonk/agx_draft.py)): the lm_head is
  split by vocabulary, so each GPU computes the logits of the drafted tokens in its half (padded to the same number), and
  an all-gather joins them.
- **`expandable_segments` only with `NEMOCHONK_PUSH=1`** ([`agx_push.py`](../agx_ai/vllm/nemochonk/agx_push.py)): vLLM's custom
  all-reduce cannot share such buffers (`'invalid argument'` at the capture of the CUDA graphs), as in
  [`../vllm-rtx-a4000`](../vllm-rtx-a4000/README.md).

The int8 conversion converts the same 113 layers as on one GPU (1.74 GiB less VRAM per GPU).

### Quality

2026-12-23, the retrieval test's answers and their top 20 log-probabilities against the image published on 2026-12-22; the noise floor is that image
against itself, on the same day:

| | Noise floor | **2026-12-23** |
|---|---|---|
| Mean KLD as served, 9k and 33k tokens (two comparisons each) | 0.0009-0.0010 | 0.0010 |
| Top tokens changed | 1.6 % | 1.5-1.6 % |
| Lookups / two-step questions right at 300k tokens, three haystacks | 86/96, 17/36 | 87/96, 13/36 |

At 300k tokens the results vary with the haystack and between runs (two-step questions of the first haystack: 5-9 of 12 with earlier versions).
A fault in the communication of 2026-12-22, which was never published, showed clearly only there ([changelog](changelog.md#a-fault-of-the-large-all-reduces-and-how-it-was-found)).

2026-12-19, as served (with drafts): the top 20 log-probabilities of the answers of the retrieval test at 9k and 33k
tokens (88/88 right and identical in all runs), against the image of 2026-12-18:

| Variant | Positions | Mean KLD | Median | Top token changed |
|---|---|---|---|---|
| The image of 2026-12-18 again (the noise floor) | 3859 | 0.0010 | 1.0e-5 | 33 (0.9 %) |
| **2026-12-19** | 3404 | 0.0011 | 1.7e-5 | 47 (1.4 %) |

The GPUs' direct experts are computed in FP32 without the CPU's 8-bit activations, so a small difference is expected.

2026-12-18:

Prompt log-probabilities (the top 20 of each of 1641 tokens of Python code, Markdown, Finnish and LaTeX, 256-token prompt
chunks so that the whole vocabulary's logits fit) against the exact reference with TP 2 (`NEMOCHONK_REFERENCE=1`: BF16
dense layers, the token embedding on the GPU, the experts dequantized on the GPU in FP32, eager mode):

| Variant | Code | Markdown | Finnish | LaTeX |
|---|---|---|---|---|
| **Default** (80 per block, int8) | KLD 0.0047, top token 3.0 % changed | 0.0045, 3.5 % | 0.0007, 0.0 % | 0.0005, 0.0 % |
| BF16 dense layers (`NEMOCHONK_INT8=0`, 48 per block) | 0.0042, 1.8 % | 0.0050, 2.7 % | 0.0010, 0.9 % | 0.0006, 1.1 % |
| Prompts without the CPU's share (`NEMOCHONK_CPU_PREFILL=0`, 80 per block) | 0.0048, 3.2 % | 0.0047, 3.6 % | 0.0006, 1.4 % | 0.0008, 0.5 % |
| The default against the one above (the noise floor) | 0.0034, 3.3 % | 0.0039, 2.9 % | 0.0015, 1.4 % | 0.0006, 0.5 % |

All variants are as far from the reference as two variants that differ only in rounding are from each other, so this is
the noise of BF16 at the uncertain positions of these texts, not an error of the split (an expert missing or counted
twice would change every position). The median position has a KLD of 0.0006; the 10 largest positions make up 22-35 %
of the mean. The RTX 3090's measurement (other texts, the whole vocabulary) was 0.0006-0.0017 with 1.1-3.0 % of the top
tokens changed.

## Memory

The memory of the containers (cgroup), 2026-12-22, during a prompt of 1M tokens:

| | anon | shmem | Notes |
|---|---|---|---|
| Mistral 5 Nano | 19.9 GiB | 50.4 GiB | shmem: all experts in pinned shared memory (`memfd`, 2 x 23.1 GiB); anon: the K/V of each GPU's process (~5 GB each at 1M tokens), the token embedding (2 x 0.75 GiB), the vision tower and the serving processes |
| Qwen3-VL-Embedding-2B | 1.0 GiB | 7.4 GiB | as in `../vllm-rtx-a4000-hyperqwen-qwen4` |
| Qwen3-VL-Reranker-2B | 3.8 GiB | 7.4 GiB | |

~90 GiB in all. The number of hot experts does not change it, as `NEMOCHONK_ADAPT=1` keeps all experts in RAM. The limit of the
container is 92 GiB (`mem_limit`); it is reached with the page cache of the checkpoint while loading, which is reclaimed.

## Commands

```sh
uv run agx-ai start vllm-rtx-a4000-mistral5
docker build -f vllm-mistral5/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-mistral5 .
```

The weights (59 GiB) are downloaded once into the Hugging Face cache:
`hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6`.
The loading reads them from the ZFS dataset of the home directory (~30 s for the experts with a warm ARC, 80-95 s cold).

Requests take `reasoning_effort` (`low`, the default, `high` or `max`); the model card recommends `temperature=1.0`,
`top_p=1.0` and `min_p=0.005`. `.env` selects the VL servers (`COMPOSE_PROFILES=embedding`); `NEMOCHONK_HOT` (experts
per block per GPU) and `NEMOCHONK_ARGS` (extra arguments of `vllm serve`) can be set in the environment of
`docker compose`. The other environment variables are those of
[`../vllm-rtx3090-mistral5`](../vllm-rtx3090-mistral5/README.md#commands).
