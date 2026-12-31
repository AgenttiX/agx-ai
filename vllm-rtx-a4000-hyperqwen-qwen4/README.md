# Qwen4-35B-A3B with vLLM on 2x RTX A4000

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on the Big Machine (2x RTX A4000, 16 GB each), as an
alternative LLM for PaperQA2 and other clients of [`../vllm-rtx-a4000`](../vllm-rtx-a4000/README.md), with the same
ports and API key (the LLM on 9931, the embedding model on 9933, the reranker on 9934). Two images were compared on both GPUs
([below](#hyperqwen-or-the-image-of-vllm-rtx3090-qwen4-2026-12-14)):
[HyperQwen's Qwen4 track](https://github.com/syv-ai/HyperQwen/tree/main/qwen4) and the image of
[`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md) (`ghcr.io/agenttix/agx-ai/vllm-qwen4`). HyperQwen with 8
requests at once serves 8 concurrent requests 1.6 times as fast as the other image with 4 (675 vs 429 t/s in total),
chats 20 % faster (5 % of it its custom all-reduce, which the other image cannot use with `expandable_segments`),
copies text from the prompt faster and keeps its KV cache in NVFP4 (1.6x the tokens of fp8, the format the model was
trained for; [below](#nvfp4-kv-cache-262144-tokens-next-to-the-embedding-model-2026-12-15)), so the two-GPU variants
use it; the other image processes prompts of code ~25 % faster (a synthetic 8k-token prompt equally fast). HyperQwen
did not fit on one 16 GB card, so the one-GPU variant uses the other image.

All variants take images and videos, with the vision tower on the GPUs and its weights in RAM, so that the contexts are the
same as without it: an image in 0.5-1.2 s ([below](#images-and-videos-2026-12-17)).

| Variant | Model | Context | VRAM | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|---|
| **`tp2`** | HyperQwen 5db33c8, [syvai/Qwen4-35B-A3B-HyperQwen](https://huggingface.co/syvai/Qwen4-35B-A3B-HyperQwen) (NVFP4 experts, int8 dense layers), the KV cache in NVFP4 (2.4 GB per GPU), MTP with 1-8 drafted tokens per step and up to 24 copied from the prompt (`KCOPY=24`), 8 requests at once, TP 2 | 524288 (KV cache 581074 tokens) | 15384 MiB peak on GPU 0, also with a 522788-token prompt and 8 concurrent 60k-token prompts | ~11 GiB (8.4 GiB of process and 2.3 GiB of shared memory; the n-gram table read from the SSD, [below](#the-n-gram-table-on-the-ssd-2026-12-18)); 41 GB with the table in memory | from the SSD with HyperQwen's reader (the threaded reader not measured with `tp2`): chat 191 t/s, 188-203 t/s at 6.4k-32k, edits 816 t/s; in memory: chat 230-235 t/s, 216-263 t/s at 6.4k-100k tokens of code context, edits 954-972 t/s | from the SSD: 2940-3020 t/s of code at 6.4k-32k; in memory: 4390-5310 t/s at 6.4k-100k, 3672 t/s over 522788 tokens | With fp8 KV: 262144 tokens, chat 239, 1 / 4 / 8 concurrent agents 157 / 492 / 675 t/s (agents not measured with NVFP4). Retrieval at 500k tokens 5/6 |
| **`tp2-embedding`** (the default, `uv run agx-ai start`) | The same with 1.6 GB of KV cache per GPU in NVFP4 (`KV=nvfp4`) and without `KCOPY`; Qwen3-VL-Embedding-2B on GPU 1 and Qwen3-VL-Reranker-2B on GPU 0, for text and images, with their layers, vision towers and token embeddings in RAM ([below](#qwen3-vl-embedding-2b-and-qwen3-vl-reranker-2b-2026-12-17)) | 327680 (KV cache 386838 tokens); the VL models 4096 | 15831 MiB peak on GPU 0, with a 313246-token prompt, images, videos and 5 concurrent 50k-token prompts while both VL servers were busy; the VL servers ~1.0 GiB per GPU at rest | ~10.5 GiB (11.0 at the peak; the n-gram table read from the SSD, [below](#the-n-gram-table-on-the-ssd-2026-12-18); ~39 GiB with it in memory) + ~12.7 GB for each of the two VL servers | chat 231 t/s, 208-225 t/s at 6.4k-100k, edits 490 t/s (2026-12-31; in memory: chat 235-239 t/s, 222-233 t/s, edits 490 t/s) | 4024-4283 t/s of code at 6.4k-100k, 3708 t/s over 325000 tokens of repeated text next to busy VL servers (in memory: 4490-5090 t/s); embeddings 14011-14513 t/s (16 x 1024 tokens); 20 chunks reranked in 1.2 s (19k tokens) to 3 s (with descriptions of figures) | NVFP4 is lossy: retrieval at 32k and 120k tokens 42/44 as fp8's noise floor, but twice its mean KLD at 32k (measured without drafts); fp8 is one `.env` line away. Until 2026-12-17 with Qwen3-Embedding-4B instead (now the profile `embedding-text`) and 262144 tokens |
| **`1gpu`** | The image of `../vllm-rtx3090-qwen4` (vLLM nightly b94097132 + `qwen4.patch`), processreap/Qwen4-35B-A3B-W4A16 with int4 MTP experts, Qwen's MTP head of 2026-12-07 and an int8 lm_head; the token embedding and the experts of ~12 layers in pinned RAM (5.6 GB), MTP 3, 4 requests at once, GPU 1 ([`config-qwen4-35b-a3b-1gpu.yaml`](config-qwen4-35b-a3b-1gpu.yaml)) | 65536 (KV cache 69532 tokens) | 15735 MiB peak with a 64036-token prompt and 4 concurrent 16k-token prompts | ~47 GB of process memory (the pinned n-gram table, 41.9 GB) | chat 84 t/s, 83-84 t/s at 6.4k-32k, edits 123 t/s; 4 concurrent requests 148 t/s in total | 2290-2760 t/s, 2860 t/s over 64036 tokens | The experts read over PCIe are the limit. llama.cpp not measured on this machine |
| `tp2-1m` | HyperQwen with `MODE=conc` (no drafts) and the attention K/V in 11 GiB of pinned host memory (`HOST_KV=11`, fp8), one request at a time | 1048576 (the model's whole context) | 13616 MiB peak with a 1040000-token prompt | ~50 GiB | 150-152 t/s in short chats | 2940 t/s over 1040000 tokens (354 s) | For single very long documents ([below](#524288-and-1048576-tokens-2026-12-15)) |

Since 2026-12-18 the HyperQwen variants read the PLE n-gram table from the SSD (`QWEN4_LOW_RAM=1`, the default) with
the threaded reader of `../vllm` (`ple_rows.py`): ~29 GiB less memory that cannot be reclaimed, at 0-7 % of the speed.
`QWEN4_LOW_RAM=0 QWEN4_MEM_LIMIT=64g` keeps it in memory ([below](#the-n-gram-table-on-the-ssd-2026-12-18)).

The embedding model and the reranker run on vLLM v0.36.0 (`../vllm`) since 2026-12-31, as fast as on v0.35.0
([`changelog.md`](changelog.md)).

Measured on 2026-12-14/15 with `bench_http.py` (`--repeat 2` for the final rows), `tp2-embedding` again on 2026-12-31. See
[`../vllm-rtx-a4000/README.md`](../vllm-rtx-a4000/README.md#hardware) for the hardware: Ubuntu 24.04.5, Threadripper
PRO 3975WX, 192 GB DDR4-3200 ECC (shared with other users), 2x RTX A4000 (Ampere GA104, sm_86, 16 GB GDDR6 each,
PCIe 4.0 x16, no NVLink, peer-to-peer copies between them), no NPU.

Files:
- [`docker-compose.yml`](docker-compose.yml): the services `qwen4-hyperqwen` (profile `hyperqwen`), `qwen4-1gpu`
  (profile `1gpu`), `embedding` and `reranker` (profile `embedding`, with
  [`config-qwen3-vl-embedding-2b.yaml`](config-qwen3-vl-embedding-2b.yaml) and
  [`config-qwen3-vl-reranker-2b.yaml`](config-qwen3-vl-reranker-2b.yaml)), and `embedding-text` (profile
  `embedding-text`, with
  [`../vllm-rtx-a4000/config-embedding-tp2-qwen-4b.yaml`](../vllm-rtx-a4000/config-embedding-tp2-qwen-4b.yaml)),
- [`../vllm-hyperqwen-qwen4`](../vllm-hyperqwen-qwen4/README.md): HyperQwen's image with the vision tower on the GPUs with its
  weights in RAM, or on the CPU, and the threaded reader of the n-gram table
  (`ghcr.io/agenttix/agx-ai/vllm-hyperqwen-qwen4:5db33c8`), shared with [`../vllm-rtx3090-hyperqwen-qwen4`](../vllm-rtx3090-hyperqwen-qwen4/README.md),
- [`.env`](.env): the variant that `docker compose up -d` and `uv run agx-ai start` start (`tp2-embedding` by default;
  comment it out and uncomment the block of `tp2`, `tp2-1m` or `1gpu`),
- [`config-qwen4-35b-a3b-1gpu.yaml`](config-qwen4-35b-a3b-1gpu.yaml): the `vllm serve --config` of the `1gpu`
  variant, every setting commented. HyperQwen has no YAML: its launcher (`qwen4/serve.sh` in its image) sets the
  arguments from `MODE`, `MML`, `SEQS`, `KVM`, `KCOPY`, `KV` and `HOST_KV` (`QWEN4_*` in [`.env`](.env), passed on by
  the compose file).

```sh
uv run agx-ai start  # the default configuration of this computer: stops ../vllm-rtx-a4000 and ../llama-cpp-rtx-a4000 first
# or by hand:
docker compose -f ../vllm-rtx-a4000/docker-compose.yml down
docker compose up -d
```

## Checkpoint

HyperQwen: its published checkpoint (43 GB; the revision 945a4c2 that the image pins has the same files as e47f8a1,
which only changed the model card) and the DFlash2 drafter (0.8 GB, unused with `MODE=mtp`), in directories of
`~/.cache/vllm-models` (owned by root; create them first with
`docker run --rm -v ~/.cache/vllm-models:/m ubuntu mkdir /m/Qwen4-35B-A3B-HyperQwen /m/Qwen4-35B-A3B-Dflash2` and
`chown` them to the user). With `MODEL` and `DRAFT` set, the image's entrypoint serves them without asking the Hub.

```sh
uvx --from huggingface_hub hf download syvai/Qwen4-35B-A3B-HyperQwen --local-dir ~/.cache/vllm-models/Qwen4-35B-A3B-HyperQwen
uvx --from huggingface_hub hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/.cache/vllm-models/Qwen4-35B-A3B-Dflash2
```

The published checkpoint has no vision weights. HyperQwen's script downloads them (0.9 GB) and writes the copy
`Qwen4-35B-A3B-HyperQwen-vision`, which the compose file serves; its other files are hard links. The container runs as
root, as the parent directory is root's:

```sh
docker run --rm -v ~/.cache/vllm-models:/models --entrypoint bash ghcr.io/agenttix/agx-ai/vllm-hyperqwen-qwen4:5db33c8 \
  -c "venv/bin/python qwen4/scripts/add_vision.py /models/Qwen4-35B-A3B-HyperQwen \
      && chown -R $(id -u):$(id -g) /models/Qwen4-35B-A3B-HyperQwen-vision"
```

`1gpu`: the checkpoint view of [`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md#checkpoint) (links to
the shards in the Hugging Face cache, mounted at the same path in the container):

```sh
uvx --from huggingface_hub hf download processreap/Qwen4-35B-A3B-W4A16
for f in model.safetensors.index.json model-00031-of-00033.safetensors model-00032-of-00033.safetensors \
    model-00033-of-00033.safetensors; do
  uvx --from huggingface_hub hf download Qwen/Qwen4-35B-A3B $f --revision e45bb9529f
done
cd .. && docker run --rm --user $(id -u):$(id -g) -v ~/.cache:$HOME/.cache -e HF_HUB_CACHE=$HOME/.cache/huggingface/hub \
  -e HF_HUB_OFFLINE=1 -v $PWD:/work -w /work --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-qwen4:latest \
  -m agx_ai.vllm.quantize.qwen4_mtp_experts --lm-head-int8 --mtp-from Qwen/Qwen4-35B-A3B \
  processreap/Qwen4-35B-A3B-W4A16 $HOME/.cache/vllm-models/Qwen4-35B-A3B-W4A16-mtp1207-int4-lmh8
```

## HyperQwen or the image of vllm-rtx3090-qwen4 (2026-12-14)

Both on both GPUs, 4 requests at once, MTP, quick runs (`--repeat 1`) back to back, the same tests:

| | HyperQwen 5db33c8 (`MODE=mtp`, `KVM=1600000000`) | `vllm-qwen4` (nightly b94097132 + `qwen4.patch`, `kv-cache-memory-bytes: 3000000000`, MTP 3) |
|---|---|---|
| Weights per GPU | 10.09 GiB | 9.57 GiB (the token embedding in RAM) |
| KV cache | 187914 tokens in 1.6 GB per GPU | 387558 tokens in 3.0 GB per GPU |
| Chat | **235 t/s** (acceptance 47 %) | 196 t/s (51 %) |
| Code context 6.4k / 32k / 100k | **226 / 225 / 223 t/s** | 197 / 196 / 207 t/s |
| Their prompts | 4950 / 4850 / 4620 t/s | **6130 / 5990 / 5740 t/s** |
| Edits (a 2235-token file sent back) | **1439 t/s** (drafts copied from the prompt) | 295 t/s |
| 1 / 4 concurrent requests (1024 + 256 tokens; text copied, see below) | 623 / 583 t/s in total | 227 / 318 t/s |
| 1 / 4 / 8 concurrent agents (`concurrent_agents.py`, 4000-token code contexts, 4 slots) | 271 / 397 / 462 t/s in total (`SEQS=4`, `KVM=2600000000`) | 216 / 407 / 429 t/s |
| Peak VRAM per GPU | 14550 MiB | 13936 MiB |
| Retrieval, 8k + 32k tokens | 83/88 | 83/88 |
| RAM of the container | 43 GB (the n-gram table once, in shared memory) | 48 GB (the BF16 n-gram table pinned once) |

With TP 2, both images answered 8/8 short questions (`chat_stream.py`) and scored 83/88 in retrieval; the image of
`vllm-rtx3090-qwen4` scored 40/44 at 8k tokens, where the RTX 3090 (one GPU, the same image and checkpoint) scored
37-38/44, and its draft acceptance was the same as there. `qwen4.patch` was written for one GPU and ran unchanged; no
logprob comparison against one GPU was made (TODO.md). Of its kernels, the draft vocabulary reads the whole
lm_head on every rank (`draft_vocab.py`); the others were not reviewed for TP. HyperQwen used vLLM's custom all-reduce (its
launcher does not set `expandable_segments`), the other image PyNCCL (`disable-custom-all-reduce`, as the custom
all-reduce does not work with `expandable_segments`; [`../vllm/OPTIMIZATIONS.md`](../vllm/OPTIMIZATIONS.md#tensor-parallelism-2x-rtx-a4000)).
HyperQwen's lead in edits comes from the drafts copied from the prompt (`spec-lookup`), which also copy the repeated
text of `bench_http.py`'s concurrency prompts (one request: 1330 t/s, against 235 t/s in chat), so that row overstates
the difference. With distinct code contexts and questions (`vllm/concurrent_agents.py`), both images served 4 and 8
agents about equally fast with 4 slots; HyperQwen with 8 slots served 8 agents at 675 t/s
([below](#hyperqwens-settings-on-two-gpus-2026-12-15); the other image was not tried with 8).
In chat, HyperQwen's custom all-reduce is worth ~5 % (quick runs with `SEQS=4`: 217 t/s, 207 t/s with
`--disable-custom-all-reduce`, which took no less memory); the other image runs without it. Its two-GPU setup had
been measured upstream too (PR #499 of HyperQwen: MTP prose 177 t/s on 2x A4000).

## HyperQwen's settings on two GPUs (2026-12-15)

HyperQwen's launcher sizes its CUDA graphs and buffers from `SEQS`, `KVM` and `KCOPY` (the most draft rows of a step
that copies from the prompt: 63 while `KVM` has room for that, 325 MB per sequence, else the drafter's own 8):

| `SEQS` / `KVM` per GPU / `KCOPY` | KV cache | VRAM at rest | Chat | Code context 6.4k / 32k / 100k | Edits | 1 / 4 / 8 concurrent agents | Peak |
|---|---|---|---|---|---|---|---|
| 8 / 2.6 GB / 63 | 350291 tokens | 15880 MiB | - | - / - / 255 t/s | - | - | 15950 MiB: too close |
| **8 / 2.4 GB / 8 (below 8 x 325 MB; `tp2`)** | 361333 | 14956 MiB | 239 t/s | 242 / 244 / 208 t/s | 493 t/s | 157 / 492 / **675 t/s** | 15102 MiB |
| 4 / 2.6 GB / 63 | 350291 | 15044 MiB | 233 t/s | 224 / 224 / 223 t/s | **1434 t/s** | **271** / 397 / 462 t/s | 15622 MiB |
| 4 / 1.6 GB / 24 + embedding server | 226824 | 15601 MiB | 231 t/s | 222 / 223 / 225 t/s | 977 t/s | - | 15827 MiB |
| 8 / 1.4 GB / 8 + embedding server | 207677 | 15731 MiB | - | - | - | 216 / 491 / 662 t/s | the embedding server ran out of memory |
| **8 / 1.2 GB / 8 + embedding server (`tp2-embedding`)** | 175729 | 15603 MiB | 230 t/s | 218 / 227 / 226 t/s | 495 t/s | 216 / 492 / 658 t/s | 15879 MiB |

The concurrent agents each have their own 4000-token code context and question, so their answers are not copied from
the prompt. With 8 slots, 8 agents run at once (675 instead of 462 t/s in total, the first token after 0.3-0.8 s
instead of up to 5 s for the four that waited), so both two-GPU variants take 8, as configurations 1 and 2 of
`../vllm-rtx-a4000`. Edits are then 493 instead of 1434 t/s: with less than 325 MB of KV cache per sequence, the
launcher drafts at most the MTP head's 8 tokens per step instead of 63 copied ones (whose CUDA graphs and buffers took
~0.9 GiB per GPU). A single request with code is faster with 4 slots (271 t/s), for the same reason.
Next to the embedding server (1.7 GiB per GPU), 1.4 GB of KV cache passed the stress test, but the embedding server
then ran out of memory in the embedding test after the full benchmark (20 MiB free on GPU 0, which also has the
desktop); 1.2 GB leaves ~190 MiB more. Stress tests with the files as committed: `tp2` a 260644-token prompt (4248 t/s) and 4 and 8 concurrent 30k-token prompts, peak 15066 MiB; `tp2-embedding` a 162340-token prompt (4786 t/s), 4 and 8 concurrent 30k-token prompts with embedding batches, the embedding test after the full benchmark, peak 15879 MiB, ~100 MiB below what CUDA sees on GPU 0 (as configuration 3 of `../vllm-rtx-a4000`).

## NVFP4 KV cache: 262144 tokens next to the embedding model (2026-12-15)

HyperQwen keeps the K/V of the QSA layers in fp8 by default (1,088 bytes per token and layer with the indexer's
keys) and in NVFP4 with `KV=nvfp4` (640 bytes; `qsa-nvfp4-sm86`, the format the model was trained for). The
compose file passes `QWEN4_KV` to it. With the same 1.2 GB per GPU next to the embedding server (`tp2-embedding`), the
KV cache holds 285262 instead of 175729 tokens, enough for the 262144 tokens that `tp2` has (the model's
`max_position_embeddings` is 1048576), at the same speed and the same peak VRAM:

| `tp2-embedding`, `SEQS=8 KVM=1200000000` | KV cache | Chat | Code context 6.4k / 32k / 100k | Edits | Prompts | 1 / 4 / 8 concurrent agents | Peak GPU 0 |
|---|---|---|---|---|---|---|---|
| `KV=fp8`, `MML=163840` (before) | 175729 tokens | 230 t/s | 218 / 227 / 226 t/s | 495 t/s | 4620-5210 t/s | 216 / 492 / 658 t/s | 15879 MiB |
| **`KV=nvfp4`, `MML=262144`** | **285262 tokens** | 230 t/s | 222 / 227 / 205 t/s | 490 t/s | 4520-5290 t/s | 236 / 501 / 713 t/s | 15869 MiB |

(`--repeat 2`; the 100k row's draft acceptance was 44 % against 48 %, within the run-to-run spread of HyperQwen's
adaptive drafts.) The stress test passed: a 260644-token prompt at 4275 t/s, 4 and 8 concurrent 30k-token prompts
with embedding batches, and the embedding test after the full benchmark (the one that ran out of memory with
1.4 GB of fp8), without a restart of either server.

Quality: `quality_http.py --tests retrieval --depth 32000 120000 --lookups 16 --pairs 6 --logprobs 20` with
`MODE=conc` (no drafts, so that every token has its log-probabilities), `MML=131072 SEQS=2 KVM=2400000000`, against
fp8, and a noise floor from a change that loses nothing (fp8 with prefill chunks of 2048 instead of 1024 tokens):

| Against `KV=fp8` (44/44; 410427 KV tokens) | Score | Mean KLD (32k / 120k) | 99th percentile | Top-token flips (285 positions) |
|---|---|---|---|---|
| Noise floor: fp8, `--max-num-batched-tokens 2048` | 42/44 | 0.012 (0.018 / 0.007) | 0.52 | 2 |
| **`KV=nvfp4`** (666196 KV tokens) | 42/44 | 0.023 (0.038 / 0.007) | 0.80 | 2 |
| `KV=nvfp4` and the QSA indexer's keys in fp8 (`--attention-config '{"indexer_kv_dtype":"fp8"}'`, 680989 KV tokens: +2 %) | 42/44 | 0.018 (0.029 / 0.007) | 0.42 | 2 |

The score and the flips are those of the noise floor (one run of it); the KL divergence is twice the floor's at 32k
tokens and the same at 120k, so NVFP4 is a small, measurable loss. As served (`uv run agx-ai start`, `MODE=mtp`, the default retrieval test at
8k and 32k tokens with 44 questions each), against the fp8 `tp2` of the day before (83/88): 84/88, 86/88 answers
identical, mean KLD 0.023, 2 top-token flips in 572 positions. Upstream measured the next-token NLL over 100k-token texts at +0.0015 against fp8 and HumanEval
149/164 against fp8's 152 (HyperQwen's `docs/serving.md`). For 60 % more context next to the embedding model this
is the default of `tp2-embedding`; `QWEN4_KV=fp8` with `QWEN4_MML=163840` in [`.env`](.env) restores fp8.

## 524288 and 1048576 tokens (2026-12-15)

`tp2` with NVFP4 (`KV=nvfp4`, `MML=524288`, the same 2.4 GB per GPU): 594336 KV tokens, so twice the context of fp8
at the same speed (`--repeat 2`: chat 232 t/s, code context 229 / 224 / 263 t/s at 6.4k / 32k / 100k, edits 488 t/s,
prompts 4530-5310 t/s; fp8: 239, 242 / 244 / 208, 493) and the same peak (15138 vs 15102 MiB). The stress test: a
522788-token prompt at 3697 t/s (141 s), then 4 and 8 concurrent 60k-token prompts, no restart. Retrieval at 500245
tokens (`quality_http.py --depth 500000 --lookups 4 --pairs 2`): 4/4 single and 1/2 two-step lookups, the rate of
32k and 120k.

The launcher gives a step the 63 draft rows that copy from the prompt only when `KVM` has 325 MB per sequence
(counted in bytes, whatever the KV format), so with 8 slots `tp2` drafted at most the MTP head's 8 tokens. 1.2 GB of
the cards were still free, and `KCOPY=24` takes 24 rows as asked: edits 972 instead of 488 t/s, chat 235 t/s, code
context 233 / 244 t/s at 6.4k / 32k (quick runs), 581074 KV tokens (still 1.11x the 524288), and the stress test
(the 522788-token prompt at 3672 t/s, 8 concurrent 60k-token prompts) peaked at 15384 MiB. So the `tp2` block of
[`.env`](.env) has `QWEN4_KCOPY=24`. `tp2-embedding` has no room for it (15869 MiB peak).

Past that, HyperQwen's host tier (`HOST_KV`, vLLM's HiSparse connector: the QSA layers' K/V in pinned host memory,
the card keeps the selection index and the rows a step reads) worked with TP 2 as it is: `MODE=conc HOST_KV=11`
holds 1153280 tokens (11 GiB per replica, 5.5 GiB pinned per rank), and a 1040000-token prompt was read at 2940 t/s
(354 s; upstream's RTX 3090: 295 s), with a peak of 13616 MiB per GPU and 50 GiB of the host (the lowest free RAM of
the host 60 GB). Short chats then ran at 150-152 t/s (`conc` has no drafts), and the 8 short questions of
`chat_stream.py` were right. It serves one request at a time and keeps fp8 (`KV=nvfp4` is refused), so it is the
`.env` block `tp2-1m` for single very long documents, not a default; `MODE=mtp` takes `HOST_KV` up to 524288 tokens,
which `tp2` now has with 8 slots. The embedding server would fit next to it (2.3 GB free per GPU) but was not tried.

## Decode kernels on the A4000 (2026-12-15)

A torch profile of one 300-token answer (`tp2` settings, MTP; `--profiler-config`, rank 0, summed with
[`profile_kernels.py`](../agx_ai/benchmark/vllm/profile_kernels.py) over 148 target steps; the profiler slows the
kernels, so only the shares count):

| Share of the GPU time per step | Kernels |
|---|---|
| 18.9 % | the routed experts (Marlin MoE on the NVFP4 experts) |
| 17.3 % | HyperQwen's Triton int8 GEMV `hq_w8a16` (QSA projections, shared experts, MTP layer) |
| 15.5 % | the hyper-connections (`_down_fused`, `_up_mix`, `_hc_combine_norm`; ~10 µs per call, 88 calls per step) |
| 13.5 % | Marlin int4 for the GDN projections (HyperQwen's W4 sidecar) |
| 5.8 % | tensor parallelism: the custom all-reduce 4.6 %, the vocabulary all-gather 1.2 % |
| 4.1 % each | the router and gate projections (`_small_linear_fused`), `act_and_mul` |
| 3.6 % | the LM-head screen |
| ~4 % | the GDN recurrence and the QSA attention |

HyperQwen's kernels were tuned on one RTX 3090 (82 SMs); the A4000 has 48. The int8 GEMV picks its launch config
from tables keyed by the weight's shape (`hq_w8a16_op.py`: `_SMALL` for up to 16 rows, i.e. decode and MTP
verification). With TP 2 the shapes are halved, and four of the six per-rank shapes (logged by an overlay of the
module) were not in the tables and ran the generic config (BLOCK_N 32, no split-K): 10240x2048 (once per step, not
identified), 5248x2048 (the QSA q/k/v and indexer projections), 512x2048 and 2048x256 (the shared expert). A sweep on the A4000 (BLOCK_N 16-128,
split-K 1-8, 2-4 stages; 40 distinct weights per CUDA graph, M = 1, 4 and 9 rows) against the config in use:

| Shape (N x K, per rank) | In use | Best on the A4000 | µs at M = 1 / 4 / 9 |
|---|---|---|---|
| 512x2048 (shared expert gate_up) | generic (32, 1, 4, 3) | split-K 8 (32, 8, 4, 2) | 10.9 / 10.9 / 11.0 -> 6.1 / 6.0 / 6.2 |
| 10240x2048 (once per step) | generic (32, 1, 4, 3) | (32, 1, 4, 2) | 58.7 / 59.3 / 60.9 -> 56.3 / 56.5 / 57.0 |
| 5248x2048 (QSA q/k/v + indexer) | generic | (64, 1, 4, 2) | 1 % less: at the memory bandwidth (10.7 MB in 30 µs) |
| 2048x256 (shared expert down) | generic | - | 4.1 µs, 2 % less |
| 2048x2048, 1024x2048 (in the 3090 tables) | 3090 | - | 0-2 % less |

The shared expert runs on a side stream next to the routed experts (its gate_up, `act_and_mul` and down took ~47 µs
of a layer's ~59 µs of routed experts in the profile, 14 and 17 µs instead of 11 and 4 µs alone), so it is not on the
critical path, and a faster gate_up only leaves the routed experts more of the GPU. End to end (quick runs, `tp2`
settings, the tables of the 3090 (A) against the two A4000 entries (B), alternating):

| Generation, t/s | Chat | Code context 6.4k | 32k | Edits |
|---|---|---|---|---|
| A: the 3090's tables | 214.3, 213.2 | 235.6, 236.0 | 240.3, 240.4 | 496.4, 496.5 |
| B: + 512x2048 split-K 8, 10240x2048 (32, 1, 4, 2) | 219.0, 215.6 | 233.1, 234.7 | 239.3, 241.0 | 498.6, 493.4 |

No difference (the edit test repeats within ±0.5 %), so the entries were not adopted. What is left on the A4000: the
routed experts and the GDN projections are Marlin kernels reading the weights; the next candidate is the
hyper-connection kernels (15.5 %, launch configs from the 3090), which are on the critical path (TODO.md). The sweep is
[`sweep_hq_w8.py`](sweep_hq_w8.py); the shapes came from a copy of `hq_w8a16_op.py` that prints each new
(M, N, K) in `_impl`, mounted over the image's.

## Combining the two images? (2026-12-15)

What each image has for Qwen4-35B-A3B, and what moving it to the other would take. The two are built on different
vLLM commits (HyperQwen: 3a3294feb with the Qwen4 PR #71659 and ~60 patch topics; `vllm-qwen4`: the nightly
b94097132 with `qwen4.patch`), so a merged image means porting one series onto the other, worth it only for a
measured gain:

| | `vllm-qwen4` (`qwen4.patch`) | HyperQwen | Verdict on two A4000 |
|---|---|---|---|
| KV cache | fp8 | fp8, or NVFP4 (1.6x the tokens) | HyperQwen's NVFP4 is in use (`tp2-embedding`) |
| KV cache in host memory | `kv_cache_host` (UVA) | `HOST_KV` (vLLM's HiSparse tier, up to the model's 1M tokens) | Both serve one request at a time: not for PaperQA2's 8; HyperQwen's is the `tp2-1m` block |
| Routed experts | GPTQ int4 (processreap) | NVFP4 (the trained format); int4 through `moe-int4-experts` | The only checkpoint-level combination: upstream, int4 experts took 1.45 GB less of one 3090 at the same speed (QA 64/65 vs 65/65). `int4_experts.py` reads GPTQModel's tensors (`qweight`, `qzeros`, `scales`, an identity `g_idx`); processreap's checkpoint is compressed-tensors (`weight_packed`, static act-order, whose layout was not checked), so it needs at least a conversion of the tensors (TODO.md) |
| Speculative decoding | MTP 3, drafts from part of the vocabulary | MTP with 1-8 drafts by acceptance, drafts copied from the prompt (edits 3x), DFlash2 | HyperQwen's |
| All-reduce | PyNCCL (`expandable_segments` rules out the custom one) | custom all-reduce (+5 % in chat) | HyperQwen's |
| Prompts | of code ~25 % faster (a synthetic 8k-token prompt equally fast: 4672 vs 4617 t/s) | | Not explained; a profile of the prefill of both is the next step |
| One GPU | fits, with the experts of ~12 layers in RAM | 20.2 GiB, does not fit | `vllm-qwen4` (`1gpu`) |

So on two GPUs, HyperQwen already has the better form of everything but the prompts of code, and the one cheap
combination is the int4 experts of the GPTQ checkpoint in HyperQwen.

## One GPU (2026-12-15)

The models need ~18 GiB (the GPTQ checkpoint with the token embedding in RAM) or 20.2 GiB (HyperQwen), more than the
16 GB of a card:
- **HyperQwen** ran out of memory while loading in the one attempt, with `HQ_MOE_MANAGED=1` (the experts in CUDA
  managed memory, paged in on demand): it moves the experts to managed memory only after they are created on the GPU
  (`modelopt.py` `create_weights`), so all of them must fit there first. Upstream uses it for contexts beyond the card
  on 24 GB, and two cards for 12-16 GB ones. Its image with vLLM's UVA offloading of the experts was not tried.
- **The image of `../vllm-rtx3090-qwen4`** with the token embedding and the experts of the first layers in pinned RAM
  (UVA): with `cpu-offload-gb: 6.0` (~13 layers), 12.84 GiB of weights on the GPU, 69532 KV tokens in 1.2 GB.

| `num_speculative_tokens`, `cpu-offload-gb` | Chat | Code context 6.4k / 32k | Edits | Prompts (8k) | Peak |
|---|---|---|---|---|---|
| 3, 6.0 (quick) | 80 t/s | 83 / 97 t/s | 119 t/s | 2575 t/s | 15335 MiB |
| 2, 6.0 (quick) | 82 t/s | 87 / 98 t/s | 105 t/s | 2666 t/s | 15325 MiB |
| 3, 6.0 | 81 t/s | 79 / 84 t/s | 119 t/s | 2661 t/s | 15335 MiB |
| **3, 5.6 (`1gpu`)** | **84 t/s** | **84 / 83 t/s** | **123 t/s** | **2758 t/s** | **15735 MiB** |

(The last two with `--repeat 2`.) The decode steps read the experts of ~12-13 layers over PCIe (on the RTX 3090:
~7 % of generation per layer); generation is ~35-40 % of the two-GPU variants'. 3 drafted tokens, as on the RTX
3090; 2 are within the noise except in edits. One layer fewer in RAM (5.6 GB, 13.23 GiB of weights on the GPU) gave
+3-5 % and 400 MiB more: the peak (also with a 64036-token prompt, 2860 t/s, and 4 concurrent 16k-token prompts) is
~240 MiB below the 15.6 GiB that CUDA sees; GPU 1 has no desktop session.

## Qwen3-VL-Embedding-2B and Qwen3-VL-Reranker-2B (2026-12-17)

The default has these two models instead of Qwen3-Embedding-4B, one on each GPU: one server per GPU has less overhead
than two servers split over both. With everything that is not needed at the moment in pinned RAM, each takes ~1.0 GiB at rest
(Qwen3-Embedding-4B: 1.6 GiB, 1.9 GiB under load), although each has 4.3 GB of weights:

| Part | In VRAM | How |
|---|---|---|
| The 28 decoder layers, 2.8 GB | 2 layers, 0.2 GB | vLLM's prefetch offloading, as for Qwen3-Embedding-4B |
| The token embedding, 0.6 GB | - | `VLLM_EMBED_TOKENS_UVA=1`: the GPU reads the rows of a batch from pinned RAM (4 KB per token) |
| The vision tower, 0.8 GB | only during an image: two buffers of 50 MB and the activations | `VLLM_STREAM_VISION_TOWER=1`: copied module by module while vLLM's own tower computes, with its deepstack features |
| KV cache | 480 MB, 4160 tokens | one input of the longest length |

The last two settings are new in the image ([`streamed_tower.py`](../agx_ai/vllm/patches/streamed_tower.py),
[`../vllm/README.md`](../vllm/README.md)).

**Correct.** Against transformers in FP32 on the CPU: cosine similarity of the embeddings 0.9998 for texts, 0.998-0.999 for
images; the scores of the reranker for two texts and two images differ by at most 0.006 (0.870 / 0.084 / 0.147 / 0.468
against 0.869 / 0.085 / 0.147 / 0.473).

**Speed.** Embeddings 14819 t/s with 64 x 500 tokens and 16600 t/s with requests of 16 x 700 tokens, 4 at once
(Qwen3-Embedding-4B: 8700-8900 t/s); a single text 0.11 s, an image of 1060x255 to 1060x515 pixels 0.12-0.37 s. Reranking
~16000 t/s: 10 / 20 / 30 documents of ~900 tokens in 0.6 / 1.2 / 1.7 s.

**With PaperQA2** (details and method in `phd-research`, `literature/paperqa.md`): 397 questions on the 5010 chunks of 173
papers, and 80 complete answers.

| | R@1 | R@5 | R@10 | Answers judged correct | Time per question |
|---|---|---|---|---|---|
| Qwen3-Embedding-4B | 0.574 | 0.806 | 0.877 | 0.725 | 15.1 s |
| Qwen3-VL-Embedding-2B alone | 0.569 | 0.831 | 0.892 | | |
| **+ Qwen3-VL-Reranker-2B, the best 10 of 20 chunks** | 0.786 | 0.924 | 0.932 | 0.763 | 17.9 s |
| the same, the best 5 | | | | 0.763 | 13.9 s |

The retrieval is clearly better (R@5 +0.118, 95 % interval +0.083 to +0.156), the answers within the noise (+0.037, -0.050 to
+0.125), probably as PaperQA2 selects the papers with a keyword search before.

**The stress test:** a 313246-token prompt with 64 images and a video, then twice 5 concurrent prompts of 30k and 50k tokens
with 16 images, a video and an image, while both VL servers got texts and images without a pause: 550 requests to them, no
failure, no restart, peak 15831 MiB. All answers of Qwen4 were right, except that it left out the number in the last of the 64 images
([as before](#images-and-videos-2026-12-17)). With `KVM=1300000000` and 262144 tokens, the peak was 15469 MiB.

**Why not Qwen3-Embedding-4B with 1.2 GB of KV cache any more:** its ~10 MiB of free VRAM were not enough. While PaperQA2
indexed papers with images, the embedding server crashed with a `CUBLAS_STATUS_INTERNAL_ERROR` at 15983 MiB. With
`KVM=1120000000` (266272 tokens of KV cache, still the 262144 tokens of context), the whole index was built without an error,
peak 15947 MiB. Use that with the profile `embedding-text` ([`.env`](.env)).

## The embedding model (2026-12-15)

(Since 2026-12-17 the alternative in the profile `embedding-text`, without a reranker.)

`QWEN4_EMBEDDING_CONFIG` in [`.env`](.env) selects the configuration of the embedding service (a file of
[`../vllm-rtx-a4000`](../vllm-rtx-a4000)): Qwen3-Embedding-4B with its layers in RAM (the default, 1928 MiB per GPU,
8860 t/s on PaperQA2's chunks), or EmbeddingGemma 2 as one copy per GPU
([`config-embedding-dp2-gemma2.yaml`](../vllm-rtx-a4000/config-embedding-dp2-gemma2.yaml), 886 MiB per GPU, 142200 t/s;
~1 GiB less per GPU). Qwen3-Embedding-4B retrieves better on the PaperQA2 corpus (R@10 0.884 vs 0.846 with
the prefixes of both; [`../vllm-rtx-a4000/README.md`](../vllm-rtx-a4000/README.md#embeddinggemma-2-on-the-gpus-with-its-prefixes-2026-12-15)),
so it stays the default. Switch with `docker compose up -d embedding` after editing `.env`; Qwen4 keeps running.

## Images and videos (2026-12-17)

The vision tower (27 layers, 0.83 GiB in BF16) computes on the GPUs with its weights in pinned RAM
(`QWEN38_VISION_DEVICE=stream`, [`streamed_vision.py`](../agx_ai/vllm/hyperqwen/streamed_vision.py)): each block is copied
over PCIe while the one before it computes, so it takes VRAM only while it computes, and the KV caches and contexts are as
large as without vision. With two GPUs, the workers split the images and frames between them, and a single image goes to
GPU 1, as GPU 0 has the desktop. `QWEN4_VISION_DEVICE=cpu` (in the shell or in `.env`) computes it on the CPU in FP32 as
before. The limits: 64 images per request, each scaled down to 1 megapixel, and 1 video at 2 frames per second, at most 64
frames and 12.6 megapixels over all frames.

The time of the whole request, with new media, greedy and without thinking
([`media_check.py`](../agx_ai/benchmark/media_check.py), after a warm-up; in parentheses on the CPU, 2026-12-15):

| Input | Prompt tokens | `tp2-embedding` | `tp2` | `tp2-1m` | `1gpu` |
|---|---|---|---|---|---|
| 1280x960 image with text and shapes | 1012 | **0.5 s** (8.3) | **0.5 s** (11.0) | **0.6 s** (10.5) | **1.2 s** (8.4) |
| 16 1280x960 images with numbers | 15624 | 7.4 s (123) | 7.1 s (117) | 5.6 s (126) | 10.9 s (118) |
| 64 images | 62376 | 28 s | 29 s | 22 s | 49 s |
| 20-s 640x360 video | 4620 | 1.6 s (25-26) | 1.6 s (27-28) | 1.7 s (24-26) | 3.0 s (29-30) |
| 30-s 1920x1080 video | 6010 | 3.6 s (31) | 3.0 s (89) | 3.0 s (133) | 5.1 s (44) |
| Text to almost the full context, 64 images (`1gpu`: 16) and the 1080p video | 253435 / 513246 / 1033435 / 59683 | 137 s, with embeddings | 153 s | 361 s | 41 s |
| Peak VRAM (GPU 0; `1gpu`: GPU 1) | | 15973 MiB with embeddings all the time, 15777 MiB without | 15516 MiB | 13770 MiB | 15779 MiB |
| RAM of the container after the tests (processes and shared memory) | | 44 GiB | 45 GiB | 54 GiB | 50 GiB |

The first image after a start takes 1.5-9 s. The text is as fast as before: `tp2-embedding` chat 236 t/s, code context
222-232 t/s, edits 492 t/s; `tp2` chat 234 t/s, code context 212-291 t/s, edits 944 t/s; `1gpu` in an A/B of the same
night with the tower on the GPU and on the CPU (two quick runs each): chat 82-86 and 85-86 t/s, code context 83-88 and 82-88
t/s, edits 123 t/s and prompts 2290-2430 t/s with both.

**Other requests wait for less than a second** ([`media_overlap.py`](../agx_ai/benchmark/media_overlap.py),
`tp2-embedding`), as the encoder still runs within the engine's step: the longest pause of an answer that is being
generated is 0.38 s for an image and 0.73 s for a 10-s 720p video. On the CPU the engine stood still for the whole encoding.

**Quality.** On the same pixels, the mean cosine similarity of the embeddings with FP32 on the CPU is 0.9996-0.9997 (the
lowest of a token 0.938; noise as input). All the answers of the tests above were right (numbers, colours, directions; 64 of
64 numbers in order) except for one number at the end of two prompts: at 59683 tokens (`1gpu`) the model gave the number of image
15 instead of 16, with the tower on the CPU too, so this is the model's; at 1033435 tokens (`tp2-1m`) it left the number
out (no control on the CPU). Other prompts of the same kind failed at 253k and 513k tokens during the development, the former
with the same answer on the CPU.

### Fitting next to the embedding model

`tp2-embedding` had ~110 MiB free on GPU 0. As written for the RTX 3090, the tower took 362 MiB for an image, and the
embedding server ran out of memory (2026-12-16). Now it takes ~200 MiB, with the same accuracy and speed (0.22 s for an
image of 1280x960 on one GPU, 0.75 s for 18432 patches of video):

| Change | Temporary VRAM for a 1280x960 image |
|---|---|
| As for the RTX 3090 | 362 MiB |
| The rotary embedding (FP32 copies of the queries and keys) and the MLPs for 512 patches at a time; the merger's weights (61 MB) in place of the blocks' buffers | 205 MiB |
| The position embeddings for 512 patches at a time | 193 MiB, and no allocation of 64-75 MB |

Two settings in [`docker-compose.yml`](docker-compose.yml) do the rest: `VLLM_ENCODER_EMPTY_CACHE=1` returns PyTorch's
cached memory to the driver before and after the tower (without it, 407 MiB were reserved but in too small pieces when 64
MiB failed), and, with HyperQwen, `VLLM_ENCODER_OUTPUTS_CPU=1` keeps the finished embeddings (4 KB per token, 250 MB for
64 images) in RAM until their part of the prompt is computed. The test that failed before then passed: 93 rounds of
embedding batches without a pause next to images, videos, a 253435-token prompt with 64 images and a video, and 5 concurrent 30k-token
prompts with 16 images and a video; no error and no restart. **The margin is small:** the peak was 15973 MiB of the ~15985 that CUDA
sees (also with the tower on the CPU, under a lighter load). The embedding server did crash with it on
2026-12-17; the default now has smaller models ([above](#qwen3-vl-embedding-2b-and-qwen3-vl-reranker-2b-2026-12-17)).

Make the test media before starting a server ([why](../agx_ai/benchmark/README.md#clients-next-to-a-large-model-and-systemd-oomd)).

## The n-gram table on the SSD (2026-12-18)

Qwen4's PLE layer looks up 16 rows of an n-gram embedding table per token (FP8 in HyperQwen's checkpoint:
`ple-ngram.safetensors`, 20.5 GB on disk). HyperQwen keeps it in pinned shared memory, 32 GiB (one copy for both
GPUs). Its launcher's `LOW_RAM=1` passes `--engram-config.disk_offload=true` instead: the distinct rows of each step are
read from the checkpoint's file (`Qwen4ExpPLEDiskOffloadEmbedding`), with the same answers (upstream: the same tokens
and log-probs). `docker-compose.yml` now sets it explicitly (`QWEN4_LOW_RAM`, default 1), as the launcher would
otherwise choose by the container's memory limit, and the limit is `QWEN4_MEM_LIMIT` (24g; 64g for the table in memory).

`tp2-embedding`, both VL servers running, `bench_http.py --repeat 2`, the same session (the SSD first, so that the ZFS
ARC held less of the file):

| | In memory (`LOW_RAM=0`) | From the SSD (`LOW_RAM=1`) | Change |
|---|---|---|---|
| Generation, 256 tokens | 217.2 t/s | 188.2 t/s | -13 % |
| Chat | 238.8 t/s | 190.7 t/s | -20 % |
| Code context 6.4k / 32k / 100k: generation | 230.9 / 222.9 / 232.6 t/s | 186.1 / 182.2 / 187.9 t/s | -18 to -19 % |
| Code context 6.4k / 32k / 100k: prompt | 4770 / 4612 / 4515 t/s | 2062 / 2225 / 2216 t/s | -51 to -57 % |
| Edits: generation / prompt | 490.6 / 4765 t/s | 398.4 / 1996 t/s | -19 % / -58 % |
| Prompt of 8192 tokens of repeated text | 5339 t/s | 5012 t/s | -6 % |
| 4 / 8 concurrent requests (8000-token prompts; 8 with embeddings) | 124.7 / 63.6 t/s | 118.0 / 62.1 t/s | -5 / -2 % |
| Embeddings | 14082 t/s | 14046 t/s | |
| Container: process (anon) + shared memory | 5.0 + 34.3 GiB | 8.1 + 2.3 GiB (8.6 + 2.4 at the peak) | -29 GiB |

`tp2` (`KCOPY=24`, no VL servers, `--repeat 1`): chat 191 against 230 t/s (-17 %), code context 6.4k / 32k 188 / 203
against 216 / 235 t/s (-13 %), edits 816 against 954 t/s (-14 %), their prompts 2940-3080 against 4390-4850 t/s
(-33 to -36 %); 8.4 + 2.3 against 8.4 + 34.3 GiB. `tp2-1m` (`HOST_KV=11`) was not measured; upstream measured 15.4 GiB
of the host with `LOW_RAM=1` and its 300k-token prompt answered after 86 instead of 58 s (`QWEN4_MEM_LIMIT=32g` in
`.env`).

So generation loses less than the 30 % that was the limit for the default, but **prompts of real text are about half
as fast** (PaperQA2's prompts too). Repeated text loses little, as it has few distinct n-grams. The reader is the
cause: it reads each distinct row with one `os.preadv` from Python, one after the other, in the step, so the GPU waits
(a 1024-token chunk has up to 16384 rows). `../vllm`'s `ple_rows.py` (threaded direct reads into a row cache,
overlapped with the GPU's first layers) removes most of it ([below](#the-threaded-reader-2026-12-18), now the default).

**Memory.** The saving is memory that cannot be reclaimed: the table was pinned shared memory, and now the rows go
through ZFS's ARC (the file's 128K records, compressed), which is outside the container's cgroup and shrinks under
memory pressure. `MemAvailable` plus the ARC: 142.8 GiB with the SSD against 111.8 GiB in memory. During the first run
the pool read up to 3820 operations/s (10-s samples, ~200/s on average): part of the rows came from the NVMe SSD (Samsung
9100 PRO). Generation with a cold ARC (the whole file evicted) was not measured. The 260644-token stress prompt (4182
t/s, repeated text), images (0.73 s; 16 images 7.8 s; a video 1.9 s) and retrieval (84/88 at 8k + 32k tokens;
83/88 with the table in memory and the fp8 KV cache on 2026-12-14) worked with the table on the SSD, at most 11.0 GiB of process and shared memory, under the 24 GiB limit.

### The threaded reader (2026-12-18)

The slow part was HyperQwen's reader, so the disk offload now uses the reader of `../vllm` instead
(`../agx_ai/vllm/patches/ple_rows.py` with `ple_rows.cpp` and `ple_rows_gpu.cu`, `VLLM_PLE_DIRECT_IO=1`): C++ threads (32)
read the rows of a step, repeated ids once, through a 64 MiB row cache, and a step's rows are read on the extension's
thread while the GPU computes the layers before the PLE layer (`AsyncStage`: posted and awaited by two kernels in the
step's stream, so also in CUDA graphs).
[`hyperqwen-qwen4-ple-rows.patch`](../vllm-hyperqwen-qwen4/hyperqwen-qwen4-ple-rows.patch) has the hunks of `../vllm/v0.35-offload.patch`
(now a part of `../vllm/v0.36.patch`) that call it; they applied unchanged to HyperQwen's files. The reader compiles on the first start
(`TORCH_EXTENSIONS_DIR=/cache/torch_extensions`, in the cache volume). `VLLM_PLE_BUFFERED=1` (new, the default here) reads
buffered, through ZFS's ARC; `QWEN4_PLE_READER=0` restores HyperQwen's reader.

`tp2-embedding`, `bench_http.py --repeat 2`, both VL servers running:

| | In memory | SSD, HyperQwen's reader | SSD, threaded reader | Threaded against in memory |
|---|---|---|---|---|
| Generation, 256 tokens | 217.2 t/s | 188.2 t/s | **218.5 t/s** | +1 % |
| Chat | 238.8 t/s | 190.7 t/s | **234.0 t/s** | -2 % |
| Code context 6.4k / 32k / 100k: generation | 230.9 / 222.9 / 232.6 t/s | 186.1 / 182.2 / 187.9 t/s | **215.2 / 207.0 / 221.7 t/s** | -5 to -7 % |
| Code context 6.4k / 32k / 100k: prompt | 4770 / 4612 / 4515 t/s | 2062 / 2225 / 2216 t/s | **4321 / 4387 / 4285 t/s** | -5 to -9 % |
| Edits: generation / prompt | 490.6 / 4765 t/s | 398.4 / 1996 t/s | **490.6 / 4546 t/s** | 0 / -5 % |
| Prompt of 8192 tokens of repeated text | 5339 t/s | 5012 t/s | 5342 t/s | 0 % |
| 4 / 8 concurrent requests | 124.7 / 63.6 t/s | 118.0 / 62.1 t/s | 125.0 / 63.7 t/s | 0 % |
| Process + shared memory of the container | 5.0 + 34.3 GiB | 8.1 + 2.3 GiB | 8.3 + 2.3 GiB (11.0 at the peak) | -29 GiB |

The 260644-token stress prompt took 4381 t/s (4182 with HyperQwen's reader), images and videos worked (0.67 s, 16 images
7.75 s, a video 1.83 s), retrieval scored 84/88 with the same answers per context as HyperQwen's reader (9/12 and 11/12
two-step lookups), and `tests/vllm/patches/test_vllm_ple_rows.py` passed in the image. With `O_DIRECT` (`QWEN4_PLE_BUFFERED=0`, `--repeat 1`)
the speeds were the same within the noise (chat 229.7, code context 215-225, prompts 4261-4430, edits 490.2 t/s), and
the pool read only ~4 operations/s: ZFS 2.4 served these direct reads from the ARC too. Buffered reads are the default,
as they use the ARC by design. With the file evicted from the ARC (not measured), each missing row reads a 128K record
from the NVMe SSD.

## Not tried

- HyperQwen's `MODE=dflash` (DFlash2 drafter): upstream measured it slower than `MODE=mtp` on prose (205 vs 226 t/s on
  the RTX 3090), which is what PaperQA2 generates; faster on code and math.
- The custom all-reduce for the other image (without `expandable_segments`).
- HyperQwen's own `VISION=1` (the tower's weights in VRAM, no videos), and encoding in the API server instead of the engine's
  step (`vision_prefetch.py` of `../vllm-rtx3090-hyperqwen-qwen4`, for a service on another device).
- `1gpu`: fewer experts in RAM with `--hc-bits 8` (-312 MiB), and llama.cpp with `--n-cpu-moe` for comparison.
- PaperQA2 timings with Qwen4-35B-A3B.
- HyperQwen's int4 experts from a GPTQ checkpoint (`moe-int4-experts`; [above](#combining-the-two-images-2026-12-15)).
- The hyper-connection kernels and HyperQwen's other 3090-tuned launch configs retuned for the A4000.

## Commands

```sh
cd ..
# Images and videos: make them before starting the server, then send them
uv run -m agx_ai.benchmark.media_check --save benchmark/scratch/media.json \
    image repeat images=16 video video1080 full=185000,64 mixed=5,30000
uv run -m agx_ai.benchmark.media_check --load benchmark/scratch/media.json --env-file llama-cpp/llama-cpp.env
# Speed, with the embedding server (tp2-embedding)
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9931 --embedding-url http://localhost:9933 \
    --env-file llama-cpp/llama-cpp.env --tests generation prompt concurrency embedding chat depth edit \
    --prompt-tokens 8192 --concurrency 1 4 8 --concurrent-prompt-tokens 8000 --depth 6400 32000 100000 --repeat 2 \
    --mixed --server-config vllm-rtx-a4000-hyperqwen-qwen4/docker-compose.yml --label "..."
# Stress test: a prompt of almost the full context (tp2-embedding: 260644; tp2: 522788), then concurrent long
# prompts (with embeddings: --mixed)
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests prompt concurrency --prompt-tokens 260644 --concurrency 4 --concurrent-prompt-tokens 30000 --repeat 1 \
    --timeout 3600 --server-config vllm-rtx-a4000-hyperqwen-qwen4/docker-compose.yml --label "..."
# Retrieval quality
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env \
    --tests retrieval --depth 8000 32000 --logprobs 20 --label "..."
```
