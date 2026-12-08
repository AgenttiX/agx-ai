# llama.cpp optimizations in this repository

A catalog of the llama.cpp settings that were tried in the configurations of this repository, what they did,
and when they were rejected. The measurements and their full context are in the README files of the
configurations; this file collects them by topic, so that a new configuration can start from what is known.
The Claude Code skill [`optimize-llama-cpp`](../.claude/skills/optimize-llama-cpp/SKILL.md) applies them.

Abbreviations: tg = generation, pp = prompt processing, ub = `ubatch-size`, ncmoe = `n-cpu-moe`,
acceptance = MTP draft acceptance. Configurations: [radeon-vii](../llama-cpp-radeon-vii),
[rtx-a4000](../llama-cpp-rtx-a4000), [rtx3070](../llama-cpp-rtx3070), [rtx3090](../llama-cpp-rtx3090),
[t550](../llama-cpp-t550), [t480](../llama-cpp-t480), [l14](../llama-cpp-l14), [frame](../llama-cpp-frame),
[windows](../llama-cpp-windows).

## Order of priority

What has given the largest gains, roughly in order:

1. **All layers on the GPU** (`n-gpu-layers = all`). Dense models lose a lot from partial offload (Gemma 12B with
   48/44/40 layers on the GPU: 53/36/29 t/s; Gemma 4 31B on the RTX 3090: a q8_0 KV cache that let all 60 layers
   fit doubled tg). For MoE models that do not fit, keep `n-gpu-layers = all` and move experts with `n-cpu-moe`
   instead (rtx3070: +60 % chat speed compared with `ngl 13`); since b12973, try all experts in RAM with a GPU MoE
   cache (`moe-cache-mib`) first (rtx3090 Qwen4-35B-A3B: +45-54 % over static `n-cpu-moe` in the same VRAM).
2. **Flash attention** (`flash-attn = on`): 14-50 % faster almost everywhere, and needed for a quantized V cache.
3. **MTP speculative decoding** (`spec-type = draft-mtp`) with a short draft (`spec-draft-n-max = 2`): +18-25 %
   on GPUs. Re-check the draft length when a model's MTP head is updated: Qwen4-35B-A3B's head of 2026-12-07 made 3
   drafted tokens pay (edits +9-20 % over 2, same chat; with the old head 3 were slower) on the RTX 3090, with 262144
   and 524288 tokens of context.
4. **Context from the memory that is left**: the KV cache type, the vision encoder's placement, the ubatch size and
   the number of expert layers on the CPU are all trades between speed and context. Measure each one's cost per
   token and in MiB, and spend the VRAM where it gains the most.

## KV cache type (`cache-type-k`, `cache-type-v`)

- **Quality:** q8_0 for K, V or both is within the noise floor (no larger than a change of the ubatch size) for
  every model tested (Qwen3.8-27B, Gemma 4 26B-A4B, Gemma 4 31B, E4B), on CUDA and ROCm, and on Vulkan (Adreno 750:
  E2B, E4B, Qwen3.5-9B). **Exception:** Gemma 4 12B on Vulkan (frame) degrades with q8_0 K, V or both (KLD 0.16-0.18,
  89 % the same top token), with two Mesa versions, probably a bug; it keeps f16. q4_0 is clearly above it:
  2-17x the noise KLD for Qwen, 4-30x for Gemma, and the first answer token is affected the most. Retrieval
  accuracy did not change even with q4_0, so accuracy alone is too blunt to see the loss. Use q8_0, not q4_0,
  unless the context is otherwise far too small.
- **Speed:** a quantized cache slows tg more the longer the context: rtx3090 Qwen3.8-27B -2 to -5 % up to 16k,
  -10 % at 36k, -15 % at 60k; rtx3070 -18 % at 70k; t550 -9 % at 30k; t480 -10 %; frame (Vulkan, Adreno) E2B -9 %
  at 16k, but E4B -1 % and Qwen3.5-9B +3 %. pp is only 2-3 % slower.
  q4_0 is no faster than q8_0.
- **Only matched types are fast.** The CUDA build of the ggml-org images handles f16/f16, bf16/bf16, q8_0/q8_0 and
  q4_0/q4_0 efficiently. Other types and mixed pairs (q8_0/q4_0) fall back to the CPU for parts of the attention:
  17 t/s pp at depth 16k. On ROCm gfx906, mixed pairs were 5-13 % slower. K-only or V-only q8_0 (with f16 for the
  other) does work and was measured on radeon-vii (V-only q8_0 was the fastest quantized variant there).
- **CUDA saves less than the size suggests:** for batches of more than one token, the CUDA flash attention converts
  a quantized cache to f16 in a temporary buffer that grows with the context, and the model and the MTP drafter
  each reserve one. Gemma 4 26B-A4B on the RTX 3090 saves only 7 % per token with q8_0; on the RTX 3070 q8_0 saves
  a fixed ~670 MiB; on the T550 with MTP it saves nothing. Measure the VRAM before choosing.
- **Head size 512 (Gemma 4's global layers) converts for every token:** the CUDA vector kernels, which read a
  quantized cache directly, exist only for head sizes up to 256 (b12250), so a quantized cache goes through the tile
  kernel and its f16 conversion also when generating. On the T550 (Gemma 4 E4B, no MTP), q8_0 generated 35-50 %
  slower than f16 with MTP (11.9 vs 19.3 t/s at 32k), and q4_0 with MTP was slower still (11.7 t/s at 32k).
  q8_0 without MTP is kept there only as a long-context variant (98k instead of 70k tokens).
- **Where q8_0 was chosen:** Qwen3.8-27B (rtx3090: 64k -> 102k context; radeon-vii: 28k -> 47k), Gemma 4 31B (all
  layers fit), Gemma 4 26B-A4B on radeon-vii and t550, Qwen3.8-Flash-Next, Qwen4-35B-A3B on the t480 (25 -> 13 KiB per token
  including the indexer keys, mean KLD 0.008 vs. a noise floor of 0.021, generation within the noise). **f16 kept:** Gemma 4 26B-A4B on the
  RTX 3090 and 3070 (little saving, 14 % slower), t480 (slower).
- `cache-type-k-draft`/`cache-type-v-draft` for the MTP drafter made no difference (radeon-vii).
- **Vulkan's `maxStorageBufferRange` caps the context:** each layer's KV cache is one storage buffer, and Turnip
  (Adreno) allows only 128 MiB: Gemma 4 E4B (2 KV heads x 512) and Qwen3.5-9B fail to load at 131072 tokens with
  q8_0 (`cannot run the operation (SET_ROWS)`) but work at 122880 (E4B: 65536 with f16). Check `vulkaninfo` for
  `maxStorageBufferRange` on mobile GPUs.
- The memory per token depends on the architecture: Qwen3.8 has a KV cache in only 16 of 64 layers (the rest are
  Gated DeltaNet with a fixed state of ~450 MiB per slot), Gemma 4 only in the global-attention layers (the others
  have a 1024-token sliding window, which grows with the ubatch size). Read the per-token cost from two loads
  instead of computing it.

## Context size and VRAM headroom

- **Probe:** load, then send one prompt of `ctx-size - 1500` tokens; record the VRAM after loading and the peak.
  Step the context in multiples of 1024-4096 tokens, extrapolate by the measured cost per token, and confirm the
  final value with the full benchmark, a concurrent or mixed load, and, for routers, unload/reload cycles
  (`POST /models/unload`). On the rtx3070, 10-20 consecutive near-full prompts were also run.
- **Mobile GPUs: long dispatches hit the kernel's hang check.** On the Adreno 750 (frame, Turnip), a flash attention
  dispatch of a prompt batch takes ubatch x context x a per-model constant (E4B 0.116 us, 12B 0.238 us, Qwen3.5-9B
  0.038 us; measure with `GGML_VK_PERF_LOGGER=1`), and the msm kernel resets the GPU beyond ~1.9 s (E4B ub 512 at
  32.8k tokens). Size ubatch x ctx-size for <= ~1 s; `GGML_VK_MAX_NODES_PER_SUBMIT` does not help, as one dispatch
  is the problem. A smaller ubatch costs ~5 % pp (128 vs 512); Gemma's image tokens were not limited by it (565
  tokens with ub 128 and 512), but an image is one large batch, so it can still hang deep in a long context.
- **Loading is not enough:** several contexts loaded but died on the first long prompt (radeon-vii 75000 at 20k
  tokens; rtx-a4000 106496 in `cudaGraphInstantiate`; 67584 on the A4000 died under load).
- **Headroom targets:** frame (unified memory, VR headset) keeps >= 3 GiB of `MemAvailable` with SteamVR running;
  radeon-vii peak ≤ ~16300 of 16368 MiB (16331 crashed later; within ~50 MiB of the total is
  too close); rtx3070 ~7650-7720 of 7839 MiB (7751+ too tight); rtx3090 ~21.5 GiB for llama-server so that ≥1 GiB
  stays free next to the desktop; T550 (Windows WDDM) ~3940 of 4096 MiB.
- **Windows spills silently:** beyond the dedicated VRAM, WDDM moves memory to shared memory and tg drops (18 vs
  30 t/s) without an error. Watch `Get-Counter "\GPU Adapter Memory(*)\Dedicated Usage","\GPU Adapter Memory(*)\Shared Usage"`
  (150-190 MiB shared is normal).
- Record the cost per 1024 tokens and the alternatives in the preset comments (e.g. "With f16 caches, the
  maximum would be ~64000"), so that later changes can be re-planned without re-probing.
- `fit = off` everywhere: the sizes are set by hand from the measurements.

## Experts and tensors on the CPU (`n-cpu-moe`, `override-tensor`, `no-host`, `no-op-offload`)

- **`n-cpu-moe` instead of partial `n-gpu-layers`** for MoE models. Each expert layer moved to the CPU frees its
  size (Gemma 4 26B-A4B: ~408 MiB ≈ 16-19k tokens) at a cost of ~2-5 % chat speed (rtx3070: ncmoe 25 -> 28 grew
  the context from 77824 to 122880). This was cheaper than a q8_0 KV cache for the same context (-10 % vs -18 % at
  70k).
- **The MoE cache (`moe-cache-mib`, b12973+) beats static `n-cpu-moe` layers:** with all experts in RAM
  (`n-cpu-moe` = all layers), the GPU keeps the most used experts in a cache of that size and uploads the misses.
  Qwen4-35B-A3B on the RTX 3090, the same VRAM: chat 114 vs 74 t/s, edits 136 vs 88 t/s (+45-54 %), prompts 15 %
  slower at the same ubatch (every layer's experts are uploaded per ubatch). Leave `moe-cache-cpu-share` at 0 (0.5 /
  1: 5-30 % slower). Beyond ~9 GiB the cache size hardly matters (chat 104-115 t/s for 9.3-12.7 GiB), so spend the
  rest on ubatch (2048: +32-40 % prompts for -2-6 % generation) or the vision encoder. 10 static GPU layers plus a
  smaller cache were 6-9 % slower. Threads hardly matter then (8-32 within 2 %). The quality noise floor between two
  runs is several times higher (mean KLD 0.018) than with static placement.
- **Qwen4/Flash-Next (`qwen4exp`) compute buffers grow with ubatch x context** (the sparse-attention indexer scores
  every query against all compressed keys): Qwen4-35B-A3B at 262144 tokens 1.7 / ~2.7 / 4.2 GiB at ub 1024 / 2048 /
  4096, at 524288 tokens 3.0 / 5.0 GiB at ub 1024 / 2048. The MTP drafter gets its own context with an f16 KV cache
  and the main ubatch (2.5 GiB at 262144 tokens): `spec-draft-type-k/v = q8_0` and `spec-draft-n-ubatch = 256` halve
  it. The n-gram embedding table stays in RAM without an `override-tensor` rule.
- **Expert offload suffers from a busy CPU:** with `stress-ng` on all threads, tg fell 78 % with ncmoe 1 but only
  4-5 % with everything on the GPU (radeon-vii). On a desktop or a shared host, prefer everything on the GPU. On
  the 2-GPU A4000, ncmoe 6 was slower than splitting the model over both GPUs (94 vs 135 t/s).
- **Bandwidth-bound:** with most experts on the CPU, more GPU layers help little (Qwen3.8-Flash-Next on the RTX
  3090: 5 more layers on the GPU = +7 %), and the IQ quant types are slow to decode on the CPU (~13 GB/s vs ~41 GB/s
  for Q4_K experts).
- **Op offload:** during pp, the CPU-resident experts are copied to the GPU for each ubatch, so a larger ubatch
  speeds up pp. `no-op-offload = 1` avoids the PCIe traffic but makes pp ~12x slower; use it only if the GPU is
  unstable.
- **`no-host = true`** repacks the CPU weights (AVX2/ARM layouts): tg +16-40 %, but pp runs on the CPU (3-3.7x
  slower) and it makes an anonymous copy of the CPU weights (12.5 GiB; swapped on WSL). It wins only when the
  answers are longer than the new prompt tokens (break-even: prompt ≈ 1.1-1.3x the answer, t480).
- **Very small GPUs:** `override-tensor = ffn_|token_embd|output=CPU` keeps only the attention projections and the
  KV cache on a 2 GB MX150 (t480): a 5.8k-token document in 145 s instead of 412 s CPU-only.
  For Qwen4-35B-A3B, `hc_|ssm_out` in the same rule moves the hyper-connection mixers (153 MiB) and the Gated
  DeltaNet output projections (255 MiB) to RAM too, for 0-5 % of tg; the whole Gated DeltaNet layers on the CPU cost
  ~15 % chat speed.
- **The non-expert part depends on the quant more than on its size:** Unsloth's UD-Q4_K_XL and UD-Q4_K_S and
  bartowski's IQ4_XS keep the attention and Gated DeltaNet projections of Qwen4-35B-A3B in Q8_0 (~1380 MiB), while
  Unsloth's UD-IQ4_XS quantizes them too (1070 MiB); for Qwen3.6 it was the other way round (bartowski IQ4_XS 4-bit,
  Unsloth Q8_0). Read the tensor types (e.g. with HTTP range requests of the GGUF header) before downloading.
- **Do not mix CPU and Vulkan layers on an iGPU** (l14): tg 0.17-0.5 t/s.
- **Op offload cannot use repacked CPU weights:** with a GPU device present, the CPU weights go into a host buffer
  of the GPU backend and are not repacked, so the CPU loses its fast kernels (frame E4B tg 12.7 -> 9.1 t/s, the
  same as its GPU). `no-host` restores the repacking but moves pp back to the CPU. On a UMA SoC whose CPU generates
  faster than its GPU, no split (layers, attention/FFN, op offload) beat the better device alone (frame).
- **Prompts on the GPU and generation on the CPU is not possible** (l14, b12723, Vulkan iGPU): with all weights on
  the CPU (`n-gpu-layers = 0`, `no-host`, `no-repack`, ubatch 2048), op offload processed 3.5k-token prompts at
  79 t/s (iGPU alone 128, CPU 31), but generation fell to 1.2 t/s (CPU alone 10.8), and to 0.33 t/s at depth 2048,
  also with `no-op-offload` and `no-kv-offload`: with a GPU device present, the weightless ops (attention, norms)
  run on the GPU, with copies between the devices for every token. Without `no-repack`, it stalled.
- Gemma 4 26B-A4B with offload beat a dense Gemma 12B that fits (rtx3070); on a CPU, the 26B-A4B (4B active)
  out-generates E4B and 12B (t480).

## Batch sizes (`ubatch-size`, `batch-size`)

- The ubatch size is a trade between pp and VRAM (compute buffers): rtx3090 dense models ub 1024 = +1-5 % pp for
  +240-480 MiB, so they use 512; the MoE Gemma 4 26B-A4B gains +22-34 % from 2048 for ~870 MiB, so it uses 2048;
  radeon-vii Gemma 256/512/1024 = 1133/1501/1851 t/s; t550 26B 1024 = +30 % over 512, 2048 no faster; t550 E4B
  (b12686, everything on the GPU) ub 128/256/512/1024 = 227/231/227/226 t/s, i.e. flat. MoE models and
  configurations with experts on the CPU gain the most.
- Lowering the ubatch is a way to free VRAM (radeon-vii Qwen: ub 256 = -116 MiB, 1024 = +250 MiB vs 512).
- **Large vocabularies make the compute buffer grow with the ubatch:** Qwen3.5's 248k-token vocabulary needs ~1 MiB
  of logits per ubatch token (4B: 128 / 256 / 512 = 128 / 257 / 509 MiB). On the T550, ub 128 freed 130 MiB
  (~4k tokens of context) and was even faster for prompts than 256 (147-151 vs 135 t/s).
  `llama bench` reserves much more for this than the server: Qwen4-35B-A3B at ub 1024 needed a 1437 MiB compute
  buffer in `llama bench` and ran out of VRAM on 2 GB, while the server needed ~300 MiB. Measure generation with `-ub 128 -p 0` there and prompts through the server.
- **Gemma vision encodes an image in one ubatch**, so the ubatch caps the image tokens (ub 512: 512 instead of
  1120 tokens per image). Not seen on the frame (b12723, Vulkan): a 1280x960 image took the same 565 prompt tokens
  with ub 128 and ub 512.
- **Crashes:** T550 flash attention + MTP at ub 512 crashed on long prompts (CUDA VMM, `cuMemSetAccess`): ub 256;
  Adreno 750: long flash attention dispatches hang the GPU (see the context section): ub 128 for long contexts;
  radeon-vii Vulkan ub 2048: `DeviceLostError`.
- `batch-size` stays at the default 2048, except 4096 for embedding servers.

## Flash attention (`flash-attn`)

- `on` (explicitly, though `auto` enables it on CUDA and ROCm). Off was slower everywhere it was measured: rtx3090
  -14-22 % pp and -33 % tg, Gemma 4 31B -20-50 %, radeon-vii -35 % tg at 16k, rtx3070 39 vs 47 t/s, Vulkan 73 vs
  85-89 t/s, T550 52 vs 84 t/s pp and +230 MiB.
- **Exception:** Intel iGPU (l14, Vulkan): flash attention is slow and hangs the GPU, so it is off. Adreno: no
  difference.
- **Not available for Qwen3.6-35B-A3B on Pascal** (MX150, b12843: "Flash Attention over K/V rows not supported,
  set to disabled"): the KV cache stays F16 and the compute buffers grow with the context (32768 tokens did not fit
  with ub 2048 on 2 GB, 24576 did). **Qwen4-35B-A3B** works with flash attention on the same GPU (b12977, "Flash
  Attention over K/V rows enabled"), so its cache can be q8_0.

## Speculative decoding (MTP)

- `spec-type = draft-mtp` with the model's MTP drafter. **`spec-draft-n-max = 2` is the usual optimum**
  (radeon-vii, rtx3090 Qwen and Gemma 26B-A4B); Gemma 4 31B accepts more and is fastest with 4 (3 for the
  uncensored one). Measure 1-4 (or 5) with the realistic `chat` and `depth` tests, two alternating runs each.
  The frame's E4B is fastest with 1 (chat 14.0 vs 13.2 t/s with 2 and 9.4 with 3; no MTP 11.8), and so is the
  t550's E2B (chat 65-68 vs 59-62 t/s with 2 and 58 with 3; no MTP 48-50): the shorter the target's step, the more a
  rejected draft costs.
- **Re-tune after the matrix-vector path changes:** on the frame, MTP gave E4B +4 % with the scalar shaders but +19 %
  with MMVQ (Mesa main + `GGML_VK_FORCE_MMVQ=1`), where verifying a 2-token batch costs little more than 1 token.
- **Finetunes can accept longer drafts than their base model:** Terminal-RSI-27B (a Qwen3.8-27B terminal-agent
  finetune, rtx3090) is fastest with 4 (+8-27 % at depth, +31 % in edits over 2), while the base model is fastest
  with 2. Measure the draft length again for each finetune.
- Gains on GPUs: +18-25 % (radeon-vii Qwen), Gemma 4 31B +40 % with 4. Costs VRAM: the drafter (500-900 MiB) and its
  own compute buffers.
- **Not always worth it:** slower on the t480 CPU (Gemma 4 26B-A4B; Qwen4-35B-A3B with only the attention on the
  MX150: chat 3.9 vs. 5.3 t/s at 52-55 % acceptance, and it needs the ubatch reduced to 512 for its context), on the l14 (dense models on the CPU, E4B, Vulkan 26B) and for
  Qwen3.8-Flash-Next with the drafter on the CPU (verification selects more distinct experts). Faster on the l14
  CPU 26B (+10-20 %), frame E4B (+6-7 %), t550 E4B (~+50 %), the rtx3070 CPU model (+45 %), l14 Vulkan Qwen3.5-9B
  (+24 % in chat, +7 % at depth).
- Benchmarks with repeated text or temperature 0 overstate the acceptance (85-90 %); `llama bench` has no
  speculative decoding at all.
- The Unsloth drafter of Gemma 4 26B-A4B also works with an uncensored finetune; give it by snapshot path
  (`model-draft`), since `hf-repo-draft` picks the main model's file.
- **Drafter load bug** ([llama.cpp#29044](https://github.com/ggml-org/llama.cpp/issues/29044)): when VRAM is nearly
  full, the drafter fails to load (`vector::_M_range_check`); `tensor-split = 1` on a single GPU works around it.
- `device-draft = CUDA1` places the drafter on another GPU.
- **Separate draft models with recurrent layers** (`spec-type = draft-simple`, e.g. nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft
  for Qwen3.8-27B) need [`../llama-cpp-draft`](../llama-cpp-draft/README.md): upstream (b12627) gives them no rollback
  snapshots, restores host checkpoints and replays the accepted tokens through the target (rtx3090 chat 21 t/s, less
  than without speculation, 35 t/s patched). Even patched, the 4B draft was slower than MTP (35 vs 59 t/s) with 40 %
  of the context: a drafted token costs ~20 % of a target step, while an MTP head is almost free. Use 4-6 drafts,
  `IQ4_XS` (faster than `Q8_0`), q8_0 draft KV cache. Only code edits gain from long drafts (10: 81 vs 76 t/s).
- **A draft model on a slower device does not pay off:** drafting and verification are serial, and the draft also
  processes every prompt. The 4B draft on the Radeon VII (Vulkan, `device-draft = Vulkan0` in a CUDA+Vulkan build)
  with the target on the RTX 3090: 22 t/s and 700 t/s of prompt processing, slower than no speculative decoding (34.5
  t/s); on the Threadripper CPU it drafts at 17 t/s, slower than the target itself.

## Multiple GPUs (`split-mode`, `tensor-split`, `device`)

- `split-mode = tensor` with `tensor-split = 1,1` for Qwen3.8-27B on 2x RTX A4000 (needs flash attention and an
  f16 cache). Gemma 4 26B-A4B crashes with tensor split (`fattn.cu:762`), and so does the embedding model
  (`ggml-backend-meta.cpp` assert): use `split-mode = layer` for them.
- Layer split keeps several compute-buffer copies (pipeline parallelism), so it needs a smaller ubatch (1024). The
  last GPU holds the output layer: use an uneven split (4,3) when 1:1 OOMs on it.
- NCCL (since ~b11500) on a board with broken PCIe P2P: `NCCL_P2P_DISABLE=1` and `shm_size: 2g` (64 MiB gives
  "unhandled system error"). Its buffers cost ~1.5 GiB per GPU.
- `device = CUDA1` / `CUDA0` puts one model on each GPU; `device = none` keeps a CPU model off the GPUs.

## Threads (`threads`, `threads-batch`)

- Fewer threads than the CPU has is usually best for tg, and pp may want more: rtx3070 host 12 of 16 (4/8/12/16 =
  35/48/59/56 t/s); t480 and frame `threads = 4`, `threads-batch = 8`; t550 8 (16 uses E-cores and halves tg); l14
  8-10 (LP E-cores slow it down); rtx3090 Flash-Next 24 = 32 (bandwidth-bound). CPU pinning (`-C`, `--cpu-strict`)
  did not help, except ~3 % for the compute-bound embedding model on the Threadripper (`cpu-range = 0-31`,
  `cpu-strict = 1` and the `-batch` variants).
- **Never the SMT siblings for compute-bound work:** EmbeddingGemma 2 on the Threadripper 3970X with 8/16/32/64
  threads = 1000/1650/2300/880 t/s (500-token texts).
- In an LXC container, check the cpuset (`/sys/fs/cgroup/cpuset.cpus.effective`) to avoid oversubscribing SMT
  siblings.
- Two models on one CPU at once (rtx3070 GPU + CPU models): 16 threads each collapsed the GPU model to 3-4 t/s; use
  8 each.

## Vision encoder (`no-mmproj-offload`, `no-mmproj`, `image-min-tokens`)

- The vision encoder takes ~1.1-1.3 GiB of VRAM. On the CPU (`no-mmproj-offload = 1`), that is ~22-26k tokens of
  context (rtx3090: +22-28 % for Qwen and Gemma 4 26B-A4B, +58 % and +138 % for the Gemma 4 31B models), and each
  image takes 3-5 s longer (a 20-s video ~80-90 s on radeon-vii).
- Keep the encoder on the GPU when the context is already large, and move it when the context is otherwise too
  small. Put the other choice's `ctx-size` in the preset as a comment. The t550's E2B has its whole context (131k,
  ~7 KiB per token) and the encoder on the GPU natively: an image in 6 s instead of 30 s on the CPU.
- **WSL 2: leave ~0.4 GiB for the encoder's buffers.** In Docker on the t550, the E2B's encoder failed on the GPU
  with `CUDA error: device not ready` at 3491 MiB after loading (the CUDA memory pool cannot grow near ~3.5 GiB
  under WSL 2), and worked at 3267 MiB (ctx 98304); natively, it peaked at 3639 MiB.
- On WSL with memory-mapped experts, the CPU encoder evicted experts from the page cache (tg 9.3 vs 19.7 t/s), so
  t550 Docker uses `no-mmproj = true`.
- Qwen-VL warns that grounding needs `image-min-tokens = 1024` (left as a comment).
- **On a CPU without BF16 instructions** (AVX2 only), the F16 encoder was only ~5-10 % faster than the BF16 one that
  `hf` picks (t480, Gemma 4 26B-A4B, 1280x960 image: 84-95 s vs. 99-102 s; F32 93 s), so the BF16 file stays.
- Test images with the `image` test of `bench_http.py`; the media peaks should stay below the text
  stress peaks.
- **Check the text answers after an image** when changing the encoder file: on the l14 (Vulkan, b12723), Qwen3.5-9B's
  `mmproj-F16` took 252 s per image (BF16: 38 s) and the server answered text with garbage afterwards (0/80
  arithmetic answers vs 80/80). `hf` picks the BF16 file, which warns about unsupported operators but works.

## Loading (`load-mode`)

- `dio` for models entirely on the GPU (radeon-vii, rtx3090); it also works with `n-cpu-moe` without warnings on
  radeon-vii.
- `none` (pinned RAM) for hybrid CPU+GPU models, to avoid the "tensor overrides to CPU are used with mmap enabled"
  warning. On Windows, it counts against the commit limit, so the t550 does not use it.
  **Measure it:** on the t480 (b12843, everything but the attention in RAM, op offload over PCIe 3.0 x4), it was no
  faster (chat 5.4 vs. 5.3 t/s, pp4096 82.0 vs. 82.8 t/s), but pinned 14 GB that the page cache could otherwise
  free, so the t480 keeps `mmap`.
- `mmap` where models are unloaded when idle (rtx-a4000): reloading from the page cache takes seconds instead of
  ~50 s.
- `mmap` + `mlock` for CPU-only models; in LXC this needs `lxc.prlimit.memlock: unlimited` and compose `ulimits`.
  In presets, this is `load-mode = mmap+mlock` (b12004 has no `mlock` preset key) and compose `ulimits: memlock: -1`.

## Router, slots and caches (`config.ini`)

- `kv-unified = 1` shares one KV pool between the slots; `parallel` matches the client (1 for a single user,
  2 for Gemma 4 26B-A4B on the RTX 3090, 4 for PaperQA2).
- `models-max = 1` (one model at a time), 2 for an LLM and an embedding model or a GPU and a CPU model. The router
  cannot make GPU models exclusive: unload one (`/models/unload`) before loading another, or it OOMs.
- `cache-ram = 16384` (default 8192) keeps the prompt caches of evicted slots in RAM: restoring a 35k-token
  conversation took 1.0 s instead of 19 s (~0.7-1 GB each). Set it to 0 when RAM is short (t550 WSL).
- `ctx-checkpoints = 0` on Vulkan (l14): the SWA checkpoints cost ~10 s per request; follow-up turns still reuse
  the cache.
  **Not for models with recurrent layers** (Qwen3.5 Gated DeltaNet): without checkpoints, every follow-up turn
  reprocesses the whole conversation (l14 Qwen3.5-9B, 5k-token chat: 63 s vs 3 s per turn), and the checkpoints cost
  nothing measurable there.
- `sleep-idle-seconds = 600` unloads idle models (rtx-a4000).
- The ROCm backend sampler does not support `top-k` (harmless error).

## Quantization

- Prefer the largest quant that fits with a useful context; on gfx906 UD-IQ4_XS was even faster than the smaller
  UD-Q3_K_XL and UD-IQ3_S.
- **Check the quant with KLD, not accuracy:** bartowski's imatrix IQ4_XS of Terminal-RSI-27B had the same retrieval
  accuracy as its Q4_K_M (166/176) but a mean KLD of 0.0078 against it, 14 times the noise floor (ub 256: 0.00054),
  and 4-12 % more speed (rtx3090). Q4_K_M was kept, with the vision encoder on the CPU for the context.
- **Unsloth Dynamic 3.1** (2026-11): Qwen3.8-27B `UD-Q4_K_M` was as fast as Dynamic 3.0 with the same retrieval
  accuracy (165 vs 166/176) for +96 MiB of VRAM, and was adopted (rtx3090). For Qwen3.8-Flash-Next, ISTA's GSQ-RCO
  `IQ3_S` (83.6 GB) beat the larger `UD-Q3_K_XL` (89.5 GB) in speed (3-10 %) and retrieval (169 vs 162/176).
  Qwen3.8-27B `UD-IQ4_XS` Dynamic 3.1 was also as fast, retrieval 124 vs 123/132, +95 MiB (~2k tokens of context on
  radeon-vii). Both new files have a mean KLD 10-30x the noise floor against the old ones (0.0037 and 0.0048), i.e.
  they are different weights, but without a BF16 reference it is unknown which is closer to the original model.
- **Fine-tunes without an MTP head** (Phai-A1-35B-1M): graft the base model's head with
  [`../agx_ai/vllm/graft_mtp.py`](../agx_ai/vllm/graft_mtp.py), convert and quantize with a published imatrix (it has no entries for
  the MTP layer: fine for IQ4_XS, IQ3_XXS needs `--tensor-type 'blk\.40\.=iq4_xs'`). MTP then gave +14-36 % on the
  RTX 3090. IQ3_XXS was clearly lossy for this MoE model (KLD 0.068 vs IQ4_XS, 19x the noise floor, 148 vs 154/176):
  on the Radeon VII, IQ4_XS with 12 expert layers on the CPU was preferred over IQ3_XXS entirely on the GPU, although
  it is 10-20 % slower and slows down to 27 t/s (from 64) when the CPU is busy.
- QAT models (Gemma 4) are worth it: E4B QAT was ~39 % faster, accepted more drafts (66 vs 52 %) and had 2.7x the
  context. Unsloth UD-Q4_K_XL beat Google's Q4_0 GGUF (frame).
- **Qwen3.5-4B and 9B on a 4 GB Turing GPU** (t550, KLD against Q8_0 with `llama-perplexity`, 6x1024 scored
  tokens of Python source; noise floor with another ub 0.0004-0.0005): 4B Q4_0 / IQ4_NL / UD-Q4_K_XL / UD-Q5_K_XL =
  0.033 / 0.024 / 0.013 / 0.005; 9B UD-Q4_K_XL 0.0086, UD-IQ3_XXS 0.080 (99 % KLD 0.78, PPL +7.9 %). The 3-bit
  quant that would fit the 9B entirely on the GPU is too lossy; UD-Q4_K_XL with 12 of 32 layers on the CPU was used
  instead. Q4_0 and IQ4_NL generate a little faster on Turing (the MMVQ Turing table gives the K-quants 2 warps
  instead of 4), but not enough for 2-2.5x the KLD of UD-Q4_K_XL.
- **Check the types of the non-expert tensors for MoE models on small GPUs** (t480, Qwen3.6-35B-A3B, 2026-12-01):
  Unsloth's UD quants (UD-Q4_K_XL, UD-Q4_K_S, UD-IQ4_XS) and ggml-org's Q4_K_M keep the attention and Gated DeltaNet
  projections in Q8_0 (~1.2 GB), which left only ub 512 on 2 GB; bartowski's IQ4_XS quantizes them to 4 bits
  (~0.8 GB), which allowed ub 2048 with experts in RAM: chat 7.2 vs. 6.5 t/s, prompts 98 vs. 51 t/s, 24576 instead of
  16384 tokens, retrieval 41/44. The tensor types can be read from the GGUF header with HTTP range requests, without
  downloading the file.
- On the CPU, the IQ types are decode-bound with AVX2; Q2_0 without an AVX2 kernel was 2.5x slower. Q4_0 is
  repacked on the CPU at load (more RAM).
- **CPU (Zen 2, AVX2), compute-bound embedding models:** the speed does not follow the bits per weight. Qwen3-Embedding-4B:
  f16/Q8_0/Q4_0/Q4_K_M/Q5_K_M/Q6_K = 200/220/253/295/295/300 t/s; Qwen3-Embedding-0.6B: f16/Q8_0/Q6_K/Q4_K_M =
  1155/1285/1385/1575 t/s; EmbeddingGemma 2: BF16 = F16 = F32 = Q8_0 within 5 %. The repacked Q4_0 lost to the
  K-quants. Check the embeddings against FP32 (0.6B: Q8_0 0.998-0.999, Q6_K 0.989-0.995, 4-bit 0.91-0.98).

## Embedding servers

- `embedding = 1`, `pooling = last` (Qwen3-Embedding), `parallel = 1`, `ctx-size = 4096`, `batch-size = 4096`,
  `ubatch-size = 2048` (rtx-a4000). The compute buffer grows ~600 MiB per 1024 ubatch. Qwen3-Embedding-4B retrieved
  as well as 8B at 1.6x the speed and 1.5 GiB less VRAM per GPU.
- **Bidirectional models (EmbeddingGemma 2):** an input has to fit into one ubatch, so `ubatch-size = batch-size =
  ctx-size = 8192`. On the Threadripper 3970X CPU (zen2-embeddinggemma2): 8 slots (the texts of a request share a
  ubatch; 4 was as fast for 500-token texts, 16 slower), BF16 = F16 = F32 = Q8_0 within 5 % (compute-bound), flash
  attention off 2.4x slower, 2200-2300 t/s. vLLM's CPU image was 2x faster for the same model.
- **Causal embedding models (Qwen3-Embedding) on the CPU:** `pooling = last`, any ubatch of 1024-8192 (inputs are
  split), 4 slots, Q8_0 for 0.6B (1290 t/s on the Threadripper 3970X) and Q6_K for 4B (300 t/s). vLLM was 1.5x faster
  for 0.6B but 1.7x slower for 4B (FP32). A test server without the router needs `--kv-unified`, or each slot gets
  only `ctx-size / parallel` tokens.
- **Routers list the whole Hugging Face cache:** a request for another cached model loads it and, with
  `models-max = 1`, evicts the embedding model. Dedicated embedding routers set `LLAMA_ARG_MODELS_AUTOLOAD=false`
  (the `load-on-startup` model still loads). `bench_http.py --tests embedding` triggered this until
  2026-10-31.

## Backends, images and builds

- Compare backends on the same GGUF with `llama_cpp/bench_container.py --image` and `llama_cpp/test_server.py`.
  On radeon-vii, Vulkan (RADV) was ~10 % faster in short chats but slower beyond ~6k tokens and ~20 % slower in pp,
  so the gfx906 ROCm image ([`mixa3607/llama.cpp-gfx906`](https://github.com/mixa3607/ML-gfx906)) stays. On the
  l14, Vulkan beat SYCL for MoE models.
- **gfx906 MoE prompt regression:** llama.cpp v0.8.0 and v0.9.0 processed prompts 40-45 % slower with Gemma 4
  26B-A4B on the Radeon VII (`llama bench` pp2048 838 vs 1461 t/s; ROCm 7.14 vs 10.1 made no difference, nor did
  `ROCBLAS_USE_HIPBLASLT` or disabling graphs), while the dense Qwen3.8-27B was unaffected. Fixed by b12230 (120 commits
  after v0.9.0, probably #31679 on the MoE MMVQ batch limit), which also generates 4-9 % faster than v0.6.0 with MTP.
  Check the release tags of `mixa3607/llama.cpp-gfx906` with a MoE model before updating (radeon-vii).
- Pin build tags and measure updates A/B in alternating order: compute buffers change between builds (b11176 needed
  3.2 GiB vs 2.0 GiB for Flash-Next; b11552 peaked lower for Gemma), which can break a tight context.
- **Measure the update at depth and through the server with MTP, not only `llama bench` at depth 0.** On the T550
  (Turing without tensor cores, t550), b12100-b12250 processed prompts ~70-90 % faster than b11262 for Gemma 4 E4B
  (pp4096 145 -> 249 t/s, from the fused FFN gate/up + GLU in MMQ, ggml-org/llama.cpp#29948, between b11900 and
  b12100), but a build after b12250 (b12686 still has it) generated 29 % slower at 32k context with MTP (13.6 vs
  19.1 t/s) and 16 % slower without MTP at 32k (`llama bench -d 32768`), while depth 0 was unchanged. b12250 keeps
  both the prompt speed and the old generation speed, so the T550 is pinned to it. For Gemma 4 26B-A4B with the
  experts in RAM (op offload), b12250 processed 4096-token prompts 29 % faster than b11262 and generated as fast.
- **Bisecting on a laptop:** the GPU clock follows the shared CPU/GPU power budget (tg at depth 0 varied 15-24 t/s
  between runs of the same build), so single `llama bench` runs cannot resolve a 5-10 % change. Compare the ratio of
  tg at depth to tg at depth 0 within one run, and confirm with the server benchmark. Old build releases are
  downloadable for a few weeks (b11262 was still there 8 weeks later), so a bisect can use the release binaries.
- **Turing (sm_75) kernels are JIT-compiled from PTX** in both the Windows CUDA 12.4 builds and the Docker CUDA 13
  images (native SASS only for sm_86, sm_89 and newer; `cuobjdump --list-elf`/`--list-ptx` on `ggml-cuda.dll` or
  `libggml-cuda.so`). The PTX is compute_75, so the Turing code paths (MMVQ Turing table, MMA flash attention) are
  used; a native sm_75 build would only save the first-start JIT, which the CUDA cache already avoids.
- CUDA images: `NVIDIA_DISABLE_REQUIRE=1` if the image needs a newer CUDA than the driver; the images set
  `LLAMA_ARG_PORT=8080`, which overrides `config.ini`. Pascal/Turing: keep a `cuda-cache` volume with
  `CUDA_CACHE_MAXSIZE=4G` (JIT; restart 343 -> 121 s). Windows: the CUDA 12.4 build for Turing with an older driver;
  native was faster than WSL (+4-11 % tg, 4-6x faster loading).
- ARM big.LITTLE (frame): do not build with `GGML_NATIVE` (it detects the small core).
- **Intel iGPU, Vulkan (l14):** b12723 processed 3.5k-token prompts 20-80 % faster than b11176 (Gemma 4 26B-A4B
  106 -> 125-129 t/s, E4B 155 -> 275-288 t/s) and generated 3-10 % faster, without GPU hangs.
- **Pascal (MX150, CUDA 12.8 image), Gemma 4 26B-A4B with only the attention on the GPU (t480):** b12843 was 9-13 %
  faster than b11176 in chat and with a 6.4k-token context (chat tg 4.7 -> 5.3 t/s, pp 60.9 -> 68.6 t/s), and
  processed a 23k-token prompt at 52.7 instead of 47.5 t/s; the compute buffers grew by 38 MiB.
- **CUDA 12 images for Pascal are now `server-cuda12-*`** (e.g. `server-cuda12-v1.1.1` = b12977, 2026-12-05); the
  plain `server-cuda-*` tags of the new releases are CUDA 13, which Pascal (sm_61) and the 580 driver cannot use.
  The ghcr tag list is paginated: query `/v2/ggml-org/llama.cpp/tags/list?n=1000&last=<tag>` with an anonymous
  token. The build-tagged images of the newest releases appear some hours after the release.
- **Build-tagged images exist only for some builds:** e.g. `server-vulkan-b12282` and `server-vulkan-b12723` (amd64
  and arm64), but not b12283, b12290, b12400, b12500, b12600, b12650, b12700-b12722 or b12724-b12730 (checked
  2026-11-26 with `podman manifest inspect`). Pin a tag when the wanted build has one, or else the digest; the
  l14's digest `sha256:4e888900...` is the same image as `server-vulkan-b12723`.
- **Vulkan int8 dot products on Adreno (Turnip):** Turnip accelerates only the unsigned and mixed-signedness int8
  dot products (signed only in Mesa 27+). llama.cpp b11870 required signed ones and used the scalar shaders;
  newer builds also accept mixed ones (`int dot: 1` in the log). frame b11870 -> b12723: pp 2.7-6.8x faster (E2B
  pp512 119 -> 814 t/s, E4B 58 -> 255 t/s), tg unchanged. Check the `int dot` and `matrix cores` fields of the
  `ggml_vulkan: 0 = ...` log line on new GPUs. The Vulkan driver (Mesa) is in the container, so a newer Mesa can be
  tested and used without changing the host.
- **MMVQ (int8 matrix-vector shaders) on Vulkan** needs *signed* int8 dot products, which Turnip accelerates only
  since Mesa 27.0-devel, and llama.cpp selects it for single-token generation only on NVIDIA, AMD and Intel.
  frame: Turnip from Mesa main + `GGML_VK_FORCE_MMVQ=1` = tg +24-55 % (E4B 9.1 -> 12.5 t/s, 12B 4.3 -> 6.7 t/s),
  pp unchanged, KLD within the noise. Built into a custom image (`llama-cpp-frame/Dockerfile`).

## Block-diffusion models (DiffusionGemma)

DiffusionGemma 26B-A4B is not in upstream llama.cpp (2026-11-20); the images of
[`../llama-cpp-diffusion-gemma`](../llama-cpp-diffusion-gemma/README.md) build the server of the draft pull request
ggml-org/llama.cpp#24427 (rtx3090, radeon-vii).

- **Memory:** the KV cache is full-size in all layers, also the sliding-window ones (~200 KiB per token with f16), and
  the server adds an F16 copy of the embedding on the GPU (1.4 GiB). q8_0 halves the KV cache for ~8 % slower
  denoising steps on CUDA; on rtx3090, 16384 tokens fit with q8_0 vs 8192 with f16.
- **`n-cpu-moe`** works once the server passes the common model parameters on (the patch of the image): on
  radeon-vii, 10 layers in RAM to fit 16384 tokens, ~4 % slower steps per layer (measured with a busy CPU).
- The context size itself costs ~4 % per 8192 tokens per step (radeon-vii). `--diffusion-cuda-mmq-max-x 64` made no
  difference on either GPU.
- **Speed:** each denoising step is a forward pass over 256 tokens (~0.12 s on rtx3090, ~0.6 s on radeon-vii), 10-35
  steps per block, so chat speed is ~106 t/s (rtx3090) and ~17 t/s (radeon-vii), 2-7 times slower than autoregressive
  Gemma 4 26B-A4B with MTP. vLLM runs it 2.7 times as fast on rtx3090.
- **Benchmarking:** use `bench_http --tests prompt chat depth`; the raw-completion `generation` test stops after a few
  tokens without the chat template.

## Power, clocks and the OS

- RTX 3070 "fell off the bus" (Xid 79) under long full-load prompts: a 170 W power limit or a clock lock
  (`nvidia-smi -lgc 210,1600`: -25 % power, -6 % pp, same tg), set at boot by
  [`../nvidia-limit`](../nvidia-limit).
- Laptops: check the actual power limit (`nvidia-smi -q -d POWER`; the T550 was capped at 20 W instead of 30 W, -35 %)
  and close background apps ([`../llama-cpp-t550/free-ram.ps1`](../llama-cpp-t550/free-ram.ps1)).
- **A 20 W laptop GPU clocks down during generation:** the T550 at its 20 W platform cap ran prompts at
  ~1500-1700 MHz but generation (memory traffic) at only 400-800 MHz, and sometimes dropped to the 300 MHz floor,
  where the Qwen3.5-4B generated exactly ~5 t/s instead of 13-17 t/s. Sample the clocks during each run
  (`nvidia-smi --query-gpu=clocks.sm,power.draw,clocks_event_reasons.sw_power_cap -lms 500`) and compare only runs
  at similar clocks. Also check that no other program renders on the dGPU (`\GPU Engine(*)\Utilization Percentage`
  per process): a desktop app's plug-in using ~20 % of the T550's 3D engine took part of its power budget.
- **Partial offload of a dense model on a laptop CPU is CPU-bound:** Qwen3.5-9B UD-Q4_K_XL with 12-14 of 32 layers
  on the i7-1260P generated 4-5 t/s while the GPU waited (11-15 W); each layer moved to the GPU gained ~8 %.
- **Gemma 4 E-models run their per-layer embeddings on the CPU** even with `n-gpu-layers = all`, so a busy CPU
  slows down generation of a model that is otherwise entirely on the GPU (T550 E4B: 15 instead of 23 t/s while a
  download was being unpacked).
- **Docker Desktop's WSL 2 VM keeps the page cache of the models after the container stops** (7.1 GB on the T550),
  which Windows cannot use. Before running a large model natively, drop it:
  `docker run --rm --privileged --entrypoint sh <image> -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`.

## Methodology

- Benchmark the serving configuration on a test server
  ([`../agx_ai/benchmark/llama_cpp/test_server.py`](../agx_ai/benchmark/llama_cpp/test_server.py), production container stopped)
  with [`../agx_ai/benchmark/bench_http.py`](../agx_ai/benchmark/bench_http.py) `--tests generation prompt chat depth image`.
  Judge speed by the `chat` and `depth` tests; the default generation test uses repeated text that flatters MTP.
- Raw model speed (quants, ubatch, KV types, builds): `llama_cpp/bench_container.py` (`llama bench`).
- Quality of a setting that saves memory: [`../agx_ai/benchmark/quality_http.py`](../agx_ai/benchmark/quality_http.py)
  against an f16 reference with MTP off, and a noise floor from lossless changes (another ubatch size). Compare the
  KLD (mean, 99 %, first token) and the changed top tokens with the noise, not just the accuracy. `llama-perplexity`
  KLD is unusable for some instruction-tuned models (Gemma 4 26B-A4B).
- Noise is ±1-4 % on desktops and up to ~10 % on laptops: repeat twice in alternating order. Turn off the LiteLLM
  health check during benchmarks (see the benchmark README).
- Document every non-default setting in the preset with the measured reason and the rejected alternatives, keep the
  summary table at the start of the README, and store the results in `../benchmark/results/`.
