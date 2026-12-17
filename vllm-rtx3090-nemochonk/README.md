# Mistral 5 Nano (NemoChonk 95B-A7B) on the RTX 3090 and the Radeon VII of agx-z2e

[Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95.2B parameters, 6.7B
active, MXFP4 routed experts, 1M tokens of context) with [Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview),
which supports only Hopper and Blackwell GPUs and keeps all routed experts (44.6 GiB) in the GPU's memory. This
configuration ports it to the RTX 3090 (Ampere) and splits the experts between the RTX 3090, the Radeon VII, the CPU and
the RAM. The same port (9931) and API key as the other configurations of the RTX 3090; the model name is
`mistralai/NemoChonk-Nano-95B-A7B-Preview`.

| Configuration | Context | VRAM (peak) | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| **Default** ([`docker-compose.yml`](docker-compose.yml)): the checkpoint's MXFP4 routed experts, 80 per block on the RTX 3090, 172 on the Radeon VII (the whole card), the rest in pinned RAM (CPU in decode, streamed to the RTX 3090 in prompts); the rest of the model in BF16; int8 KV cache; MTP with 3 drafted tokens; text only | 262144 | RTX 3090: 23161 MiB with a 125710-token prompt (with the desktop, ~0.6 GiB); Radeon VII: 15.5 GiB | ~45 GiB (39 GiB of pinned experts, 1.5 GiB of token embedding) | chat 53-58 t/s, 64 t/s at 126k tokens of context (one request, `reasoning_effort: low`) | ~1200 t/s at 5k, ~1700 t/s at 126k | one request at a time; the first request after a start compiles kernels for ~1 min; stops [`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md) (the Radeon VII is needed whole, [below](#the-radeon-vii-2026-12-18)); no llama.cpp support for the model |

Quick numbers of `speed.py`-like requests (streaming, temperature 0), 2026-12-18; the full benchmark is a next task
([`TODO.md`](TODO.md)).

## Hardware

| | |
|---|---|
| Computer | agx-z2e |
| OS | Ubuntu 26.04.1 LTS (kernel 7.0.0-48-generic), KDE Plasma desktop (Wayland) on the RTX 3090 |
| CPU | AMD Ryzen Threadripper 3970X (Zen 2, 32 cores, 64 threads) |
| RAM | 128 GB DDR4-3466 in 4 channels (8 x 16 GB unbuffered ECC DIMMs), 125.6 GiB visible to the OS |
| NPU | none |
| GPU | NVIDIA GeForce RTX 3090, which also drives the desktop; PCIe 4.0 x16, power limit 350 W |
| GPU architecture | Ampere (GA102, sm_86) |
| VRAM | 24 GB GDDR6X (24576 MiB) |
| Second GPU | AMD Radeon VII (Vega 20, gfx906), 16 GB HBM2, for the experts' worker |

See [`../vllm-rtx3090/README.md`](../vllm-rtx3090/README.md#hardware) for the details.

## The model

Hybrid: 32 Gated DeltaProduct layers (linear attention with 3 Householder products), 8 layers of sparse MQA (DSA: an
indexer selects 2048 earlier tokens per token, one KV head of 256), 28 latent MoE blocks (512 experts, 10 per token, a
shared expert; the experts work on a 768-dim latent, 4096 neurons, `relu(16 tanh(x / 16))^2`, not gated), 3 wide residual
streams, an MTP head with one MoE layer, a Pixtral vision tower. Routed experts in MXFP4 (E2M1 values with an E8M0 scale
per 32), 3.19 MiB each, 44.6 GiB for the 28 blocks and 1.6 GiB for the MTP head's.

Where the time goes per decode step (1 request, MTP 3, so 4 tokens), measured with the CPU server's statistics:
the RTX 3090's work between two MoE blocks 0.73-0.76 ms (29 blocks: ~22 ms), the CPU's share of the cold experts
0.38 ms per block with the Radeon VII (0.73 without it, 1.1 with the first ranking).

## Image

[`Dockerfile`](Dockerfile) (built by [`../.github/workflows/deploy-docker-vllm-rtx3090-nemochonk.yml`](../.github/workflows/deploy-docker-vllm-rtx3090-nemochonk.yml)):

- Base: vLLM's nightly image of the commit that the fork is based on (`5443de9`, 2026-12-15, pinned by digest). The fork
  (pinned commit `16916ca`, by NickLucche of Mistral; the model card on Hugging Face links to the repository) differs
  from it only in Python, `mistral_common` (2.0.0rc1) and the FlashMLA version (new kernels for Blackwell only), so its
  Python package replaces the image's and the compiled extensions stay.
- [`nemochonk.patch`](nemochonk.patch) (the fork's files):
  - the MoE blocks' routed experts by `agx_experts.py` instead of vLLM's fused MoE (no expert weights are loaded to the
    GPU), no side stream for them;
  - Ampere: sparse MQA on capability 8 (the Triton kernels), the MXFP4 config's minimum capability 80, int8 instead of
    FP8 in the KV cache writer and reader and in the indexer's key cache (Triton has no E4M3 on Ampere), the indexer of
    `agx_indexer.py` instead of DeepGEMM's, no DeepGEMM schedule on Ampere;
  - the token embedding registered for `agx_ampere.py`, which moves it to pinned RAM (1.5 GiB less VRAM).
- [`../agx_ai/vllm/nemochonk`](../agx_ai/vllm/nemochonk) (copied next to the fork's model):
  - `agx_experts.py`: the experts' module, the loading from the checkpoint's shards (memory-mapped), and a reference in
    PyTorch (`NEMOCHONK_REFERENCE=1`: slow, exact);
  - `agx_offload.py`: the fast path ([below](#the-experts));
  - `agx_indexer.py`, `agx_ampere.py`: the indexer and the int8 stand-in for FP8.
- [`experts/`](experts) (compiled into `/opt/nemochonk/libexperts.so` at the build): the CPU kernel
  ([`expert_kernel.h`](experts/expert_kernel.h)), the CPU server ([`server.cpp`](experts/server.cpp)), the CUDA bridge
  ([`bridge.cu`](experts/bridge.cu)), the indexer's kernels ([`indexer.cu`](experts/indexer.cu)), the expert ranking
  ([`rankings.json`](experts/rankings.json), from [`usage/`](usage)).

## The experts

- **RTX 3090**: the `NEMOCHONK_HOT` (80) most used experts of each block, converted to Humming's MXFP4 layout (Humming's
  indexed MoE GEMMs, which run on Ampere: 95 TFLOPS in large batches, exact up to BF16 rounding).
- **Radeon VII** ([`rvii_experts/`](rvii_experts/README.md)): the next ~172 per block in its VRAM, FP32 kernels.
- **RAM**: all other experts in pinned RAM in the CPU kernel's layout (w2 transposed, so that the rows of the neurons that
  the squared ReLU zeroes, 83 % of them, are not read).
- **Decode steps** (up to 16 tokens): a CUDA kernel writes the cold experts' requests to pinned memory; the CPU server's
  16 threads (AVX2, the MXFP4 values as integers and 8-bit activations per 32 values, ~6e-3 relative error, at ~70 GB/s
  of RAM bandwidth) and the Radeon VII compute them while the RTX 3090 computes the hot ones, and a CUDA kernel waits for
  and adds the result. All of it is GPU work for vLLM, so it is captured in the CUDA graphs. The server splits each
  step between the CPU and the Radeon VII by their measured costs.
- **Prompt chunks**: the cold experts that the chunk uses are copied to the RTX 3090 in groups of 48 (copies and
  conversions overlap with the computation), while the CPU computes the least used of them.
- **Quality**: against the exact PyTorch reference (BF16 activations), the log-probabilities of 7000 tokens of code, prose,
  Finnish and LaTeX: mean KLD 0.0004-0.001, top token changed for 0.7-2.5 % of the tokens.

### Expert ranking (2026-12-18)

The share of the experts' (token, expert) pairs of decode steps that the n most used experts of each block cover, over 40
conversations (code in six languages, mathematics, science, stories, Finnish, German, translation, summaries; the
counts in [`usage/corpus-2026-12-18.npz`](usage)):

| Experts per block | 32 | 64 | 96 | 128 | 160 | 200 | 256 |
|---|---|---|---|---|---|---|---|
| Ranked by these decode steps (in-sample) | 26 % | 40 % | 50 % | 59 % | 67 % | 74 % | 83 % |
| Ranked by the first 5 prompts (prefill) | 9 % | 17 % | 24 % | 31 % | 37 % | 45 % | 56 % |

Decode uses the experts much more evenly than prompt chunks do. With the first ranking the CPU computed 75 % of the
pairs (1.1 ms per block); with this one 57 % (0.73 ms): chat 27-38 -> 38-43 t/s (64 experts per block on the RTX 3090).

## The Radeon VII (2026-12-18)

The worker ([`rvii_experts/`](rvii_experts/README.md)) on the free part of the Radeon VII next to
[`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md) (4.6 GiB: 45 experts per block) and on the whole
card (172 per block), 64 experts per block on the RTX 3090, 32768 tokens of context, chat requests (300 tokens each):

| Radeon VII | Experts of a decode step on the Radeon VII | CPU per block | Chat (t/s) |
|---|---|---|---|
| none | 0 of 16-17 | 728-777 µs | 38.4 / 39.6 / 42.6 |
| shared with the embedding model and the reranker | 3.6-3.8 of 15-17 | 652-725 µs | 37.4 / 44.2 / 46.6 |
| **whole card** | 9.8-10.3 of 15-16 | 378-385 µs | **51.3 / 56.4 / 55.2** |

The whole card is 20-30 % faster than the shared part, so `uv run agx-ai start vllm-rtx3090-nemochonk` stops the
embedding model and the reranker ([`../agx_ai/setups.py`](../agx_ai/setups.py)).

## Indexer on Ampere

DeepGEMM's FP8 MQA-logits kernels need Hopper. [`agx_indexer.py`](../agx_ai/vllm/nemochonk/agx_indexer.py) scores
decode steps with a kernel that reads the int8 key pages in place (0.4 ms for 4 tokens over 262144 positions) and prompt
chunks with BF16 matrix products, and selects the exact top 2048 with a radix select over the float bits (3 passes of
11/11/10 bits, ties by position; 0.3 ms for 16 rows of 262144, 0.5 ms for 64 rows). All kernel sizes are independent of
the data, so the decode steps run in CUDA graphs.

## Commands

```sh
uv run agx-ai start vllm-rtx3090-nemochonk
docker build -f vllm-rtx3090-nemochonk/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-nemochonk .
docker build -f vllm-rtx3090-nemochonk/rvii_experts/Dockerfile -t ghcr.io/agenttix/agx-ai/nemochonk-rvii-experts .
```

The weights (63 GB) are downloaded once into the Hugging Face cache:
`hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6`.

Requests take `reasoning_effort` (`low`, the default, `high` or `max`); the model card recommends `temperature=1.0`,
`top_p=1.0` and `min_p=0.005`.

Environment of the vLLM container: `NEMOCHONK_HOT` (experts per block on the RTX 3090), `NEMOCHONK_CPUS` (the CPU
threads), `NEMOCHONK_STATS=n` (the CPU server's times every n requests), `NEMOCHONK_USAGE=file` (expert counts),
`NEMOCHONK_EMBED_RAM=0` (the embedding on the GPU), `NEMOCHONK_CPU_PREFILL=0` (prompts stream all cold experts),
`NEMOCHONK_REFERENCE=1` (the PyTorch reference).
