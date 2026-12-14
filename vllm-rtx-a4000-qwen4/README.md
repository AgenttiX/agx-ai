# Qwen4-35B-A3B with vLLM on 2x RTX A4000

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on the Big Machine (2x RTX A4000, 16 GB each), as an
alternative LLM for PaperQA2 and other clients of [`../vllm-rtx-a4000`](../vllm-rtx-a4000/README.md), with the same
ports and API key (the LLM on 9932, the embedding model on 9934). Two images were compared on both GPUs
([below](#hyperqwen-or-the-image-of-vllm-rtx3090-qwen4-2026-12-14)):
[HyperQwen's Qwen4 track](https://github.com/syv-ai/HyperQwen/tree/main/qwen4) and the image of
[`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md) (`ghcr.io/agenttix/agx-ai/vllm-qwen4`). HyperQwen generates
~20 % faster, copies text 3-5 times as fast and serves concurrent requests twice as fast, so the two-GPU variants
use it; the other image processes prompts ~25 % faster and holds twice the tokens per byte of KV cache. HyperQwen does
not fit on one 16 GB card, so the one-GPU variant uses the other image.

| Variant | Model | Context | VRAM | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|---|
| **`tp2`** (the default) | HyperQwen 5db33c8, [syvai/Qwen4-35B-A3B-HyperQwen](https://huggingface.co/syvai/Qwen4-35B-A3B-HyperQwen) (NVFP4 experts, int8 dense layers), MTP with 1-8 drafted tokens per step, 4 requests at once, TP 2 | 262144 (KV cache 350291 tokens) | 15622 MiB peak per GPU with a 260644-token prompt and 4 concurrent 30k-token prompts | ~41 GB (32 GiB of it the n-gram table in shared memory) | chat 233 t/s, 223-224 t/s at 6.4k-100k tokens of code context, edits 1434 t/s; 4 / 8 concurrent requests 595 / 741 t/s in total | 4600-5440 t/s at 6.4k-100k, 4387 t/s over 260644 tokens | Retrieval 83/88 (8k and 32k tokens), as the other image |
| **`tp2-embedding`** | The same with 1.6 GB of KV cache per GPU and 24 rows for drafts copied from the prompt; Qwen3-Embedding-4B on both GPUs with its layers in RAM (as configuration 3 of [`../vllm-rtx-a4000`](../vllm-rtx-a4000/README.md#configurations)) | 196608 (KV cache 226824 tokens) | 15827 MiB peak per GPU (with the embedding server) | ~41 GB + the embedding server's | chat 231 t/s, 222-225 t/s at 6.4k-100k, edits 977 t/s | 4590-5280 t/s; a 195108-token prompt at 4649 t/s; embeddings 8575 t/s | |
| **`1gpu`** | The image of `../vllm-rtx3090-qwen4` (vLLM nightly b94097132 + `qwen4.patch`), processreap/Qwen4-35B-A3B-W4A16 with int4 MTP experts, Qwen's MTP head of 2026-12-07 and an int8 lm_head; the token embedding and the experts of ~13 layers in pinned RAM (6 GB), MTP 3, 4 requests at once, GPU 1 ([`config-qwen4-35b-a3b-1gpu.yaml`](config-qwen4-35b-a3b-1gpu.yaml)) | 65536 (KV cache 69532 tokens) | 15335 MiB peak | ~47 GB of process memory (the pinned n-gram table, 41.9 GB) | chat 81 t/s, 79-84 t/s at 6.4k-32k, edits 119 t/s; 4 concurrent requests 135 t/s in total | 2210-2660 t/s, 2762 t/s over 64036 tokens | The experts read over PCIe are the limit. llama.cpp not measured on this machine |

Measured on 2026-12-14/15 with `bench_http.py` (`--repeat 2` for the final rows). See
[`../vllm-rtx-a4000/README.md`](../vllm-rtx-a4000/README.md#hardware) for the hardware: Ubuntu 24.04.5, Threadripper
PRO 3975WX, 192 GB DDR4-3200 ECC (shared with other users), 2x RTX A4000 (Ampere GA104, sm_86, 16 GB GDDR6 each,
PCIe 4.0 x16, no NVLink, peer-to-peer copies between them), no NPU.

Files:
- [`docker-compose.yml`](docker-compose.yml): the services `qwen4-hyperqwen` (profile `hyperqwen`), `qwen4-1gpu`
  (profile `1gpu`) and `embedding` (profile `embedding`, with
  [`../vllm-rtx-a4000/config-embedding-tp2-qwen-4b.yaml`](../vllm-rtx-a4000/config-embedding-tp2-qwen-4b.yaml)),
- [`.env`](.env): the variant that `docker compose up -d` starts (`tp2` by default; uncomment another block),
- [`config-qwen4-35b-a3b-1gpu.yaml`](config-qwen4-35b-a3b-1gpu.yaml): the `vllm serve --config` of the `1gpu`
  variant, every setting commented. HyperQwen has no YAML: its launcher (`qwen4/serve.sh` in its image) sets the
  arguments from `MODE`, `MML`, `SEQS`, `KVM` and `KCOPY` (the compose file and [`.env`](.env)).

```sh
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
| 1 / 4 concurrent requests (1024 + 256 tokens) | **623 / 583 t/s** in total | 227 / 318 t/s |
| Peak VRAM per GPU | 14550 MiB | 13936 MiB |
| Retrieval, 8k + 32k tokens | 83/88 | 83/88 |
| RAM of the container | 43 GB (the n-gram table once, in shared memory) | 48 GB (the BF16 n-gram table pinned once) |

Both images run correctly with TP 2: 8/8 short questions (`chat_stream.py`), the same retrieval score as each other
and as the RTX 3090 (37-38/44 at 8k there, 40/44 here), and the draft acceptance of the RTX 3090.
`qwen4.patch` (written for one GPU) needed no change: its draft vocabulary reads the whole lm_head on every rank, and
the hyper-connection and routing kernels see the full hidden size. HyperQwen used vLLM's custom all-reduce (its
launcher does not set `expandable_segments`), the other image PyNCCL (`disable-custom-all-reduce`, as the custom
all-reduce does not work with `expandable_segments`; [`../vllm/OPTIMIZATIONS.md`](../vllm/OPTIMIZATIONS.md#tensor-parallelism-2x-rtx-a4000)).
HyperQwen's lead in edits comes from the drafts copied from the prompt (`spec-lookup`); in generation, presumably
from its kernels and adaptive drafting (not profiled here). Its two-GPU setup had been measured upstream too (PR #499 of HyperQwen: MTP prose 177 t/s on 2x
A4000).

## HyperQwen's settings on two GPUs (2026-12-15)

HyperQwen's launcher sizes its CUDA graphs and buffers from `SEQS`, `KVM` and `KCOPY` (the most draft rows of a step
that copies from the prompt: 63 while `KVM` has room for that, 325 MB per sequence, else the drafter's own 8):

| `SEQS` / `KVM` per GPU / `KCOPY` | KV cache | VRAM at rest | Chat | Code context 6.4k / 32k / 100k | Edits | 4 / 8 concurrent | Peak |
|---|---|---|---|---|---|---|---|
| 8 / 2.6 GB / 63 | 350291 tokens | 15880 MiB | - | - / - / 255 t/s | - | - / 143 t/s with 8k prompts | 15950 MiB: too close |
| 8 / 2.4 GB / 8 (below 8 x 325 MB) | 361333 | 14956 MiB | 239 t/s | 242 / 244 / 208 t/s | 493 t/s | 633 / 629 t/s | 15102 MiB |
| **4 / 2.6 GB / 63 (`tp2`)** | 350291 | 15044 MiB | 233 t/s | 224 / 224 / 223 t/s | **1434 t/s** | 595 / **741 t/s** | 15622 MiB |
| 4 / 1.6 GB / 24 + embedding server (`tp2-embedding`) | 226824 | 15601 MiB | 231 t/s | 222 / 223 / 225 t/s | 977 t/s | - | 15827 MiB |

With 4 sequences, 8 concurrent requests still ran faster in total than with 8 (the 4 others wait), and the copied
drafts make edits 3 times as fast, so `tp2` takes 4. The 63 copy rows cost ~0.9 GiB of graphs and buffers per GPU;
next to the embedding server (1.7 GiB per GPU), 24 rows and 1.6 GB of KV cache fit. Both variants passed the stress
test with their files as committed: `tp2` a 260644-token prompt (4387 t/s, 59 s) and 4 concurrent 30k-token
prompts; `tp2-embedding` a 195108-token prompt (4649 t/s) and 4 and 8 concurrent 30k-token prompts with embedding
batches at the same time.

## One GPU (2026-12-15)

The models need ~18 GiB (the GPTQ checkpoint with the token embedding in RAM) or 20.2 GiB (HyperQwen), more than the
16 GB of a card:
- **HyperQwen** ran out of memory while loading: its `HQ_MOE_MANAGED=1` (the experts in CUDA managed memory, paged
  in on demand) moves the experts to managed memory only after they are created on the GPU, which needs all of them
  there first (`modelopt.py` `create_weights`). Upstream uses it for contexts beyond the card on 24 GB, and two cards
  for 12-16 GB ones.
- **The image of `../vllm-rtx3090-qwen4`** with the token embedding and the experts of the first ~13 layers in pinned
  RAM (UVA, `cpu-offload-gb: 6.0`): 12.84 GiB of weights on the GPU, 69532 KV tokens in 1.2 GB.

| `num_speculative_tokens` | Chat | Code context 6.4k / 32k | Edits | Prompts (8k) | Peak |
|---|---|---|---|---|---|
| **3** | 80 t/s | 83 / 97 t/s | 119 t/s | 2575 t/s | 15335 MiB |
| 2 | 82 t/s | 87 / 98 t/s | 105 t/s | 2666 t/s | 15325 MiB |

(Quick runs; the final file with `--repeat 2`: chat 81 t/s, 79 / 84 t/s, edits 119 t/s, prompts 2210-2660 t/s; a 64036-token prompt at 2762 t/s and 4 concurrent 16k-token prompts, peak 15335 MiB.) The decode steps read the experts of 13 layers over PCIe, as on the RTX 3090 (~7 % of generation per
layer there): generation is ~40 % of the two-GPU variants'. 3 drafted tokens, as on the RTX 3090; 2 are within the
noise except in edits.

## Not tried

- HyperQwen's `MODE=dflash` (DFlash2 drafter): upstream measured it slower than `MODE=mtp` on prose (205 vs 226 t/s on
  the RTX 3090), which is what PaperQA2 generates; faster on code and math.
- HyperQwen with `--disable-custom-all-reduce` (less memory per GPU, more KV cache for `tp2-embedding`).
- The custom all-reduce for the other image (without `expandable_segments`).
- Images and videos (the vision tower: HyperQwen's `VISION=1`, or `QWEN38_VISION_DEVICE=cpu` of `qwen4.patch`).
- `1gpu`: fewer experts in RAM with `--hc-bits 8` (-312 MiB), and llama.cpp with `--n-cpu-moe` for comparison.
- PaperQA2 timings with Qwen4-35B-A3B.

## Commands

```sh
cd ..
# Speed, with the embedding server (tp2-embedding)
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9932 --embedding-url http://localhost:9934 \
    --env-file llama-cpp/llama-cpp.env --tests generation prompt concurrency embedding chat depth edit \
    --prompt-tokens 8192 --concurrency 1 4 8 --concurrent-prompt-tokens 8000 --depth 6400 32000 100000 --repeat 2 \
    --mixed --server-config vllm-rtx-a4000-qwen4/docker-compose.yml --label "..."
# Stress test: a prompt of almost the full context, then concurrent long prompts (with embeddings: --mixed)
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9932 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests prompt concurrency --prompt-tokens 260644 --concurrency 4 --concurrent-prompt-tokens 30000 --repeat 1 \
    --timeout 3600 --server-config vllm-rtx-a4000-qwen4/docker-compose.yml --label "..."
# Retrieval quality
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9932 --env-file llama-cpp/llama-cpp.env \
    --tests retrieval --depth 8000 32000 --logprobs 20 --label "..."
```
