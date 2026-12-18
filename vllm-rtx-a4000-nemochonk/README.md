# Mistral 5 Nano (NemoChonk 95B-A7B) on the two RTX A4000 of the big machine

[Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95.2B parameters, 6.7B
active, MXFP4 routed experts) on both RTX A4000 with tensor parallelism (TP 2), next to Qwen3-VL-Embedding-2B and
Qwen3-VL-Reranker-2B as in the default Qwen4 configuration ([`../vllm-rtx-a4000-qwen4`](../vllm-rtx-a4000-qwen4/README.md)).
The image, the Ampere port of Mistral's vLLM fork and the experts outside the VRAM are those of
[`../vllm-rtx3090-nemochonk`](../vllm-rtx3090-nemochonk/README.md); this configuration adds tensor parallelism to them.
The same ports and API key as `../vllm-rtx-a4000-qwen4` (the LLM on 9932, the embedding model on 9934, the reranker on
9935); the model name is `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

| Configuration | Context | VRAM (peak) | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| **Default** ([`docker-compose.yml`](docker-compose.yml)): TP 2; each GPU owns every second expert of each block's ranking, its 80 most used in its VRAM and the rest in its pinned RAM (CPU in decode, 8 threads per GPU; streamed to the GPU in prompts); the dense layers in int8 (split between the GPUs), the rest in BF16; int8 KV cache with the sparse attention's K/V in RAM; MTP with 2 drafted tokens from the 32768 most frequent tokens; text only; Qwen3-VL-Embedding-2B (GPU 1) and Qwen3-VL-Reranker-2B (GPU 0) with their weights in RAM | 327680 (KV cache 352504 tokens); the VL models 4096 | 13669 / 13564 MiB idle with the VL servers; 14897 / 14632 MiB with a 300k-token prompt while both VL servers were busy with texts | Mistral ~45 GiB (2 x 15.9 GiB of pinned experts, 2 x ~1.7 GB of K/V) + ~8 GiB for each VL server: ~61 GiB in all | chat 70.2 t/s; 65.1 / 70.4 t/s at 6.4k / 32k; 45 t/s at 300k (48 per block) | 1766 / 2007 t/s at 6.4k / 32k; 1040 t/s over 300032 tokens (48 per block) | one request at a time; retrieval 88/88 at 10k and 34k tokens; KLD against the exact reference at the noise floor ([below](#quality)); the first request after a start compiles kernels for ~1 min |

Measured on 2026-12-18 with `bench_http.py --tests chat depth --depth 6400 32000 --repeat 2 --long-requests 1
--chat-n-predict 256`, both VL servers running and idle.

## Hardware

Ubuntu 24.04.5 LTS (kernel 7.0.0-44-generic), AMD Ryzen Threadripper PRO 3975WX (Zen 2, 32 cores, 64 threads), 192 GB
of DDR4-3200 ECC in 8 channels (4 x 32 GB and 4 x 16 GB, 188.5 GiB visible to the OS, shared with other users), 2x
NVIDIA RTX A4000 (Ampere GA104, sm_86, 16 GB GDDR6 each, 448 GB/s, PCIe 4.0 x16, no NVLink, peer-to-peer copies between
them), no NPU. See [`../vllm-rtx-a4000/README.md`](../vllm-rtx-a4000/README.md#hardware) for the details.

## Tensor parallelism (2026-12-18)

The port of [`../vllm-rtx3090-nemochonk`](../vllm-rtx3090-nemochonk/README.md) ran on one CUDA GPU. With
`tensor-parallel-size: 2`, vLLM splits the attention heads, the Gated DeltaProduct heads, the shared experts and the
lm_head between the GPUs, keeps the routers, the latent projections of the MoE blocks and the indexer on both, and expects
each MoE block's routed output to be summed over the GPUs (the fork's `FusedMoE` does an all-reduce). The changes, in the
shared code (the RTX 3090's single GPU behaves as before):

- **The experts** ([`agx_offload.py`](../agx_ai/vllm/nemochonk/agx_offload.py)): GPU r owns the experts at positions r,
  r + 2, ... of each block's ranking, so that both get equally used ones. Its first `NEMOCHONK_HOT` are in its VRAM, the
  rest in its own pinned RAM with its own CPU server (`NEMOCHONK_CPUS=1-8;9-16`: one list per GPU). In decode steps, the
  experts of the other GPU are neither computed nor sent to the CPU (the slot -2 of
  [`bridge.cu`](../vllm-rtx3090-nemochonk/experts/bridge.cu)); in prompt chunks, each GPU streams only its own cold
  experts, so the PCIe copies are split between the two links. Each GPU adds its own experts' outputs (prompt chunks in
  FP32), and an all-reduce sums them. Nothing is computed twice, and the RAM holds each cold expert once.
- **The token embedding in RAM** ([`agx_ampere.py`](../agx_ai/vllm/nemochonk/agx_ampere.py)): each GPU keeps the rows of
  its half of the vocabulary (0.75 GiB), and an all-reduce sums the halves, as in vLLM's `VocabParallelEmbedding`.
- **The drafts from the most frequent tokens** ([`agx_draft.py`](../agx_ai/vllm/nemochonk/agx_draft.py)): the lm_head is
  split by vocabulary, so each GPU computes the logits of the drafted tokens in its half (padded to the same number), and
  an all-gather joins them.
- **No `expandable_segments`**: vLLM's custom all-reduce cannot share such buffers (`'invalid argument'` at the capture of
  the CUDA graphs), as in [`../vllm-rtx-a4000`](../vllm-rtx-a4000/README.md).

The int8 conversion converts the same 113 layers as on one GPU (1.74 GiB less VRAM per GPU).

### Experts per block in the VRAM

Each extra expert per block takes 89 MiB of a GPU's VRAM (28 blocks of 3.19 MiB) and frees as much RAM. A 300032-token
code prompt (`bench_http.py --tests depth --depth 300000`):

| Experts per block per GPU (in all) | Idle VRAM (incl. the VL servers) | Peak VRAM | Experts in RAM | Prompt / generation at 300k |
|---|---|---|---|---|
| 48 (96) | 10675 / 10612 MiB | 11259 / 11102 MiB, the VL servers idle | 2 x 18.8 GiB | 1040 / 45.0 t/s |
| 88 (176) | | 15841 / 15586 MiB, while both VL servers were busy with texts (the peak at the first request's kernel compilation) | 2 x 15.2 GiB | (disturbed: 499 / 16.3 t/s, the VL servers' streamed layers share the PCIe links) |
| **80 (160)** (default) | 13669 / 13564 MiB | 14873 / 14500 MiB in the benchmark (6.4k and 32k tokens); 14897 / 14632 MiB with a 300k-token prompt while both VL servers were busy with texts | 2 x 15.9 GiB | |

88 left ~0.5 GiB for the images of the VL servers, so the default is 80.

### Quality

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

The memory of the containers (cgroup) at rest after a start, the default:

| | anon | shmem | Notes |
|---|---|---|---|
| Mistral 5 Nano | 42.9 GiB | 2.0 GiB | the cold experts 2 x 15.9 GiB pinned, the K/V of each GPU's process (~1.7 GB each for the 352504 tokens of KV cache), the token embedding (2 x 0.75 GiB), four serving processes; the checkpoint's shards are memory-mapped only while loading (page cache) |
| Qwen3-VL-Embedding-2B | 8.0 GiB (anon + shmem) | | as in `../vllm-rtx-a4000-qwen4` |
| Qwen3-VL-Reranker-2B | 8.0 GiB (anon + shmem) | | |

~61 GiB in all, against ~34 GiB of the default Qwen4 configuration with its n-gram table on the SSD. Each expert per
block more on each GPU would save 2 x 89 MiB of RAM; the VRAM limits that (above). The limit of the container is
72 GiB (`mem_limit`).

## Commands

```sh
uv run agx-ai start vllm-rtx-a4000-nemochonk
docker build -f vllm-rtx3090-nemochonk/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-nemochonk .
```

The weights (59 GiB) are downloaded once into the Hugging Face cache:
`hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6`.
The loading reads them from the ZFS dataset of the home directory (~30 s for the experts with a warm ARC, 80-95 s cold).

Requests take `reasoning_effort` (`low`, the default, `high` or `max`); the model card recommends `temperature=1.0`,
`top_p=1.0` and `min_p=0.005`. `.env` selects the VL servers (`COMPOSE_PROFILES=embedding`); `NEMOCHONK_HOT` (experts
per block per GPU) and `NEMOCHONK_ARGS` (extra arguments of `vllm serve`) can be set in the environment of
`docker compose`. The other environment variables are those of
[`../vllm-rtx3090-nemochonk`](../vllm-rtx3090-nemochonk/README.md#commands).
