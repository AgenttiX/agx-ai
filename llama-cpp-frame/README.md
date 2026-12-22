# llama.cpp on the Steam Frame

llama.cpp router server for agx-frame, a Valve Steam Frame VR headset
(Snapdragon 8 Gen 3, Adreno 750 GPU, 16 GB of unified LPDDR5X).
It runs in rootless Podman from a custom image, `ghcr.io/agenttix/agx-ai/llama-cpp-frame` (arm64, [Dockerfile](Dockerfile)):
the official `ghcr.io/ggml-org/llama.cpp:server-vulkan-b12723` image with Turnip (the Mesa Vulkan driver for Adreno)
built from Mesa main and `GGML_VK_FORCE_MMVQ=1`. It runs as a Quadlet systemd user unit
([llama-cpp.container](llama-cpp.container)), with the models from the host's Hugging Face cache. The models and their
settings are in [preset.ini](preset.ini), and the server-wide settings in
[`../llama-cpp/config.ini`](../llama-cpp/config.ini). Measured on 2026-11-25/26 with build b12723 (abca69200).

| Model | Context | VRAM = RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|
| Gemma 4 E4B QAT UD-Q4_K_XL (default) | 65536, q8_0 KV, ubatch 128 | 6.4 GiB (model 3.9 GiB, vision/audio encoder, MTP drafter, KV cache) | 14.6 t/s, chat 14.1 t/s with MTP 1 (draft acceptance 65-69 %); 11.4 t/s at 16k, 10.0 t/s at 30k and 7.9 t/s at 64k tokens of context | 216 t/s (2048 tokens); 132 t/s at 16k and 86 t/s at 30k (ubatch 512); 64k tokens in 26 min | Faster than the CPU now (12.6 t/s in short chats); an image (1280x960) takes 15 s |
| Gemma 4 E2B QAT UD-Q4_K_XL | 65536, f16 KV, ubatch 128 | 4.4 GiB | 17.1 t/s | 642 t/s (2048 tokens) | The CPU generates 26 t/s with a short context, but processes prompts 13x slower |
| Gemma 4 12B QAT UD-Q4_K_XL | 16384, f16 KV, ubatch 128 | 8.0 GiB | 6.6 t/s | 48 t/s (2048 tokens) | q8_0 KV degrades this model on Vulkan; `ubatch-size = 128`; leaves only ~2.4 GiB free |
| Qwen3.5-9B Q4_0 | 49152, q8_0 KV | 7.4 GiB | 9.0 t/s | 83 t/s (2048 tokens) | |

All on the GPU (Vulkan), measured with the server ([../agx_ai/benchmark/bench_http.py](../agx_ai/benchmark/bench_http.py)):
generation of 256 tokens, a 2048-token prompt, and for E4B also the chat and depth tests (a code context and a question,
up to 512 tokens generated). The memory use is the drop of `MemAvailable` (~10.5 GiB without llama.cpp, with SteamVR
running) when the model is loaded into a freshly started server. All results are in
`../benchmark/results/agx-frame*.jsonl`.

**Summary:**

- Everything runs on the GPU with Vulkan. **Since 2026-11, llama.cpp uses the Adreno's int8 dot products**
  (b11870 -> b12723): prompt processing is 2.5-6.8x faster than in October (E4B 52 -> 228 t/s, E2B 106 -> 674 t/s).
  See [Integer dot products](#integer-dot-products-b11870---b12723).
- **Turnip from Mesa main with `GGML_VK_FORCE_MMVQ=1`** makes generation 24-55 % faster than the official image (E4B
  9.1 -> 12.5 t/s, 12B 4.3 -> 6.7 t/s in `llama bench`), with the same output quality, so a custom image is used. See
  [Turnip from Mesa main and MMVQ](#turnip-from-mesa-main-and-mmvq).
- **MTP with 1 draft token** now gives E4B +19 % (chat 14.0 vs 11.8 t/s); 2 tokens gave 13.2 and 3 gave 9.4 t/s.
- **q8_0 KV cache** for E4B and Qwen3.5-9B (not for the 12B, which it degrades, nor E2B, which it slows down) and larger
  contexts: E4B and E2B 32k -> 64k, Qwen3.5-9B
  16k -> 48k. The limit is not the memory but GPU hangs: a flash attention dispatch longer than ~1.9 s resets the GPU,
  so ubatch x context is kept at ~1 s per dispatch (ubatch 128 for E2B, E4B and the 12B). See
  [KV cache and context size](#kv-cache-and-context-size).
- In short chats, the CPU generates faster than the GPU only with E2B (4 threads: 25.6 vs 17.4 t/s), but it processes
  prompts 9-16x slower than the GPU, falls behind with a longer context, heats up to 95 °C within minutes and
  competes with the VR runtime for the CPU. Splitting the work between the CPU and the GPU does not beat the better
  of the two alone, see [CPU + GPU](#cpu--gpu-hybrid-configurations).
- Podman works without drawbacks: the container is as fast as a native build with SteamOS' own Mesa. Docker is not
  available on SteamOS, but rootless Podman 5.5 is preinstalled and keeps its images in `/home`, so the setup
  survives SteamOS upgrades.
- The Adreno 750 has no matrix cores in Turnip (`VK_KHR_cooperative_matrix` is not implemented, not even in Mesa
  main), Qualcomm's OpenCL and Vulkan drivers cannot run on SteamOS' kernel, and Mesa's Rusticl OpenCL is rejected
  by llama.cpp. See [Backends and drivers](#backends-and-drivers). vLLM and SGLang have no backend for this GPU, and
  no alternative engine is expected to beat llama.cpp here, see [Alternative inference engines](#alternative-inference-engines).
- Long prompts hung the GPU with ubatch 512 (E4B beyond 32.8k tokens); with the presets, 64k-token prompts work.
- Under sustained load, the GPU reaches ~90 °C (its first trip point is 95 °C) but did not throttle in the tests.

## Installation

```sh
mkdir -p ~/.config/containers/systemd
ln -s ~/Git/agx-ai/llama-cpp-frame/llama-cpp.container ~/.config/containers/systemd/
# Only if it does not exist yet (it is not in Git):
echo "LLAMA_API_KEY=$(openssl rand -base64 32)" > ~/Git/agx-ai/llama-cpp/llama-cpp.env
systemctl --user daemon-reload
systemctl --user start llama-cpp
journalctl --user -u llama-cpp -f
```

The models are downloaded by llama-server into `~/.cache/huggingface/hub` on first use.
The unit starts with the user's systemd session (`WantedBy=default.target`); to start it at boot without a login,
enable lingering (`sudo loginctl enable-linger steamos`). Installing the unit is the only step that was not done
during the setup: the server was tested by running the same `podman run` command by hand.

The image is built by [`deploy-docker-llama-cpp-frame.yml`](../.github/workflows/deploy-docker-llama-cpp-frame.yml)
on each change of the [Dockerfile](Dockerfile), which pins the llama.cpp build and the Mesa commit. Before updating
either, compare the new image with `bench_container.py --image`, `kld.py` and the server's depth test (see
[`../llama-cpp/OPTIMIZATIONS.md`](../llama-cpp/OPTIMIZATIONS.md#backends-images-and-builds)). To update the running
server: `podman pull ghcr.io/agenttix/agx-ai/llama-cpp-frame:latest && systemctl --user restart llama-cpp`.

Use `127.0.0.1` instead of `localhost` on the Frame itself: Podman's port forwarding (pasta) resets connections to
`[::1]:9931`, and `localhost` resolves to `::1` first. For example:

```sh
cd ..
uv run -m agx_ai.benchmark.bench_http --url http://127.0.0.1:9931 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat --prompt-tokens 2048
uv run -m agx_ai.benchmark.llama_cpp.bench_container --image ghcr.io/ggml-org/llama.cpp:full-vulkan-b12723 \
    --model /root/.cache/huggingface/hub/models--unsloth--gemma-4-E4B-it-qat-GGUF/snapshots/.../gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf \
    -- -ngl 99 -fa 1 -p 512 -n 128
```

`llama_cpp/bench_container.py` uses Podman automatically when Docker is not installed, and `--exe` runs a local
build instead of a container.

## Hardware and OS

| | |
|---|---|
| Computer | Valve Steam Frame (VR headset) |
| OS | SteamOS 0.4.5 "holo", VR variant (build 20261022.6150929), Linux 6.18.0, aarch64 |
| SoC | Qualcomm Snapdragon 8 Gen 3 (SM8650) |
| CPU | 8 cores, ARMv9.2-A: 1x Cortex-X4 @ 3.05 GHz (CPU 7), 3x Cortex-A720 @ 3.15 GHz (CPUs 2-4), 2x Cortex-A720 @ 2.96 GHz (CPUs 5-6), 2x Cortex-A520 @ 2.27 GHz (CPUs 0-1); 12 MiB L3 |
| CPU features | NEON, dotprod, fp16, i8mm, bf16, SVE, SVE2 (128-bit vector length); no SME |
| RAM | 16 GB (15.3 GiB visible to the OS), unified with the GPU |
| RAM type | LPDDR5X (the frequency is not visible from userspace; the SoC supports up to LPDDR5X-9600, 76.8 GB/s) |
| GPU | Qualcomm Adreno 750 (integrated), 231-903 MHz (`simple_ondemand` governor; it runs at 903 MHz under load) |
| GPU architecture | Adreno 7xx (A7xx, `a7xx_gen3` in Mesa), driver Mesa Turnip 26.3.0-devel (Vulkan 1.4) on the host, 26.0.8 in the container |
| VRAM | Unified with the RAM: Vulkan reports a single 14.34 GiB device-local heap (11.5 GiB in the container's Mesa) |
| NPU | Qualcomm Hexagon (CDSP), not usable by llama.cpp (see below) |
| Storage | `/home` 929 GB, root 10 GB |
| Swap | 7.6 GiB |

## Free memory

In desktop mode with Steam, the SteamVR services and Plasma running (no VR game). Since 2026-11-26, the Babble eye
tracking runtime (`babble-runtime`) also runs in the background; while the headset was idle, it used ~1 % of a CPU
core and did not change the benchmark results (E4B pp512 255.9 vs 255.3 t/s, tg128 9.25 vs 9.14 t/s):

| | Without llama.cpp | With E4B loaded (Vulkan, 32k context, vision/audio encoder, MTP) |
|---|---|---|
| `MemAvailable` | 10.0-10.4 GiB | 4.2-4.4 GiB |
| Vulkan heap budget | 9.38 GiB of 14.34 GiB | - |
| Swap | 7.6 GiB free | 7.3 GiB free |

The RAM and the "VRAM" are the same pool, so the ~10 GiB is shared by the model, the KV cache and everything else.
Only one model is loaded at a time (`models-max = 1`). Models of up to ~7 GiB (e.g. Gemma 4 12B at Q4) fit, but
then little is left for anything else; the 26B-A4B MoE (13.6 GiB at UD-Q4_K_XL) does not fit.
A VR game running at the same time would leave much less memory and GPU time.

With E4B, ~2.6 GiB of the memory is anonymous memory of llama-server itself (resident on the CPU side, e.g. the
per-layer embeddings), and the rest is GPU memory. The October measurement of 4.8 GiB for E4B could not be
reproduced: on 2026-11-26, b11870 took 6.0-6.1 GiB and b12723 6.3-6.6 GiB in the same conditions. The other models
also took 1.2-1.8 GiB more than measured in October (E2B 4.2 vs 2.4, 12B 8.0 vs 6.8, Qwen3.5-9B 7.2 vs 5.4 GiB), so the
October numbers were probably measured differently.

## Integer dot products (b11870 -> b12723)

Turnip accelerates the int8 dot products of `VK_KHR_shader_integer_dot_product` with unsigned and mixed signedness,
but (in Mesa 26.0-26.3) not with signed operands:

```
integerDotProduct4x8BitPackedUnsignedAccelerated        = true
integerDotProduct4x8BitPackedSignedAccelerated          = false
integerDotProduct4x8BitPackedMixedSignednessAccelerated = true
```

b11870 required the signed variant and used its scalar shaders. Newer llama.cpp also accepts the mixed variant
(`integer_dot_signed || integer_dot_mixed`), so b12723 reports `int dot: 1` and uses the int8 (MMQ) shaders for
prompt processing. `llama bench`, `-ngl 99 -fa 1`, t/s:

| Model | b11870 pp512 | b12723 pp512 | b11870 tg128 | b12723 tg128 |
|---|---|---|---|---|
| Gemma 4 E2B QAT UD-Q4_K_XL (2.4 GiB) | 119 | **814** | 14.1 | 14.0 |
| Gemma 4 E4B QAT UD-Q4_K_XL (3.9 GiB) | 58 | **255** | 9.1 | 9.1 |
| Qwen3.5-9B Q4_0 (5.0 GiB) | 32 | **87** | 6.2 | 6.2 |
| Gemma 4 12B QAT UD-Q4_K_XL (6.2 GiB, `-ub 128`) | 21 | **57** | 4.3 | 4.3 |
| E4B at 4096 tokens of context (pp512 / pp2048 / tg128) | 43 / 42 / 8.7 | **174 / 166** / 8.7 | | |

With `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`, b12723 processed the 2048-token E4B prompt of the server at 92 t/s
instead of 221 t/s, so the int8 dot products give 2.4x and the other shader changes between the builds 1.8x. The
output stayed correct (a fact retrieved from a 6k-token prompt, arithmetic). Generation is unchanged, as it uses
the matrix-vector shaders.

Through the server (E4B with MTP, 2048-token prompt): 228 t/s vs 51.6 t/s. A 2k-token prompt now takes 9 s instead of
39 s on the GPU (78 s on the CPU).

**Long context:** E4B through the server's depth test (a code context and a question, up to 512 tokens generated):

| E4B, b12723 | Prompt | Generation with MTP | Generation without MTP |
|---|---|---|---|
| 16k tokens | 133 t/s | 7.9 t/s (draft acceptance 59 %) | 7.9 t/s |
| 30k tokens | 89 t/s | 7.1 t/s (draft acceptance 62 %) | 7.2 t/s |

b11870 could not be compared: on the 16k-token prompt, it hung the GPU (`vk::Device::waitForFences: ErrorDeviceLost`,
`hangcheck detected gpu lockup` and `a6xx_recover` in the kernel log; SteamVR's compositor survived the reset).
b12723 passed 30k tokens, but hung beyond 32.8k tokens with ubatch 512 too: the faster shaders only moved the limit,
see [KV cache and context size](#kv-cache-and-context-size). At 4k tokens of context, both builds generated 8.7 t/s, so the generation regression at depth seen on the
T550 (a build after b12250, 16-29 % slower at 32k) did not show up here.

**Thermals:** the long depth tests keep the GPU at 903 MHz for minutes, and its sensors (`gpuss-*`) reached
81-83 °C (the October note of ~41 °C was from short runs). It did not throttle during the tests.

## Turnip from Mesa main and MMVQ

Generation uses llama.cpp's matrix-vector shaders. Their int8 variant (MMVQ) needs *signed* int8 dot products
(`quantize_y = device->integer_dot_signed && ...` in `ggml-vulkan.cpp`), which Turnip accelerates only since Mesa
27.0-devel (`has_compliant_dp4acc` for `a7xx_gen3`). Even then, llama.cpp does not select MMVQ for single-token
generation on Qualcomm GPUs (`ggml_vk_should_use_mmvq` has heuristics only for NVIDIA, AMD and Intel), so it has to
be forced with `GGML_VK_FORCE_MMVQ=1`. The image's own Mesa 26.0.8 ignores the variable (no signed dot products).
`llama bench`, b12723, `-ngl 99 -fa 1`, t/s:

| Model | Mesa 26.0.8 pp512 | Mesa main + MMVQ pp512 | Mesa 26.0.8 tg128 | Mesa main tg128 | Mesa main + MMVQ tg128 |
|---|---|---|---|---|---|
| Gemma 4 E2B QAT UD-Q4_K_XL | 814 | 829 | 14.0 | - | **17.4** (+24 %) |
| Gemma 4 E4B QAT UD-Q4_K_XL | 255 | 254 | 9.1 | 9.4 | **12.5** (+37 %) |
| E4B at 4096 tokens of context | 174 | 171 | 8.7 | - | **11.7** (+35 %) |
| Qwen3.5-9B Q4_0 | 87 | 86 | 6.2 | - | **9.2** (+48 %) |
| Gemma 4 12B QAT UD-Q4_K_XL (`-ub 128`) | 57 | 57 | 4.3 | - | **6.7** (+55 %) |

The GPU now generates faster than the CPU with every model except E2B in short chats (CPU 25.6 t/s), and MTP gains
more (see [llama-server](#llama-server)). MMVQ quantizes the activations to q8_1, as on NVIDIA and AMD. KL divergence
of E4B against the image's own driver ([kld.py](../agx_ai/benchmark/llama_cpp/kld.py), Python source + bash man page;
`-ub 1` runs every token through the matrix-vector path; results in `../benchmark/results/agx-frame-kld.jsonl`):

| E4B | Mean KLD | Same top token |
|---|---|---|
| Noise floor: `-ub 1` vs `-ub 512` (Mesa 26.0.8) | 0.00094 | 98.5 % |
| Mesa main + MMVQ, `-ub 1` | 0.00112 | 99.0 % |
| Mesa main, `-ub 512` (prompt path) | 0.00000 | 100 % |

The difference is within the noise, and the answers were the same (17 * 23 = 391, the capital of Finland).

**The image:** [Dockerfile](Dockerfile) builds Turnip from Mesa `66e82ef1` (2026-11-25) on Ubuntu 26.04 and copies it
into the official `server-vulkan-b12723` image, with `VK_DRIVER_FILES` pointing to it and `GGML_VK_FORCE_MMVQ=1`.
[`deploy-docker-llama-cpp-frame.yml`](../.github/workflows/deploy-docker-llama-cpp-frame.yml) builds it natively on a
GitHub arm64 runner and publishes it as `ghcr.io/agenttix/agx-ai/llama-cpp-frame`. To build it locally:
`podman build -t llama-cpp-frame llama-cpp-frame`. When Ubuntu's Mesa reaches 27.0 and llama.cpp selects MMVQ on
Qualcomm by itself, the official image can be used again.

## KV cache and context size

**q8_0 KV cache:** KL divergence against the f16 cache with the new image ([kld.py](../agx_ai/benchmark/llama_cpp/kld.py)),
with a lossless change (`-ub 256`) as the noise floor:

| Model (chunk length) | Noise floor | K+V q8_0 | Same top token (noise / q8_0) | Used |
|---|---|---|---|---|
| Gemma 4 E4B (4096) | 0.0012 | 0.0014 | 99.1 / 98.9 % | q8_0 |
| Gemma 4 E2B (4096) | 0.0021 | 0.0026 | 98.6 / 98.4 % | f16 (speed, see below) |
| Qwen3.5-9B (4096) | 0.0000 | 0.0008 | 100 / 98.8 % | q8_0 |
| Gemma 4 12B (2048, `-ub 128`) | 0.0000 | **0.167** (K only 0.155, V only 0.179) | 100 / 89.0 % | f16 |

**Generation speed:** `llama bench` tg128, custom image, ubatch 128, f16 / q8_0 KV cache:

| Model | Empty context | 16k tokens of context |
|---|---|---|
| Gemma 4 E4B | 12.52 / 12.30 t/s (-1.8 %) | 10.39 / 10.34 t/s (-0.5 %) |
| Gemma 4 E2B | 17.30 / 16.87 t/s (-2.5 %) | 13.44 / 12.19 t/s (-9.3 %) |
| Qwen3.5-9B | 9.08 / 9.08 t/s | 7.81 / 8.01 t/s (+2.6 %) |

E2B keeps f16: q8_0 would save only 0.2 GiB at 64k tokens (4.2 vs 4.4 GiB), and memory does not limit its context.
For E4B, q8_0 costs ~1 % and saves the memory for the larger context.

The 12B degrades badly with any quantized K or V cache, identically with Mesa 26.0.8 and Mesa main, so it is probably
a bug in llama.cpp's Vulkan path for this model rather than the quantization error.
The chunks are short because llama-perplexity keeps all logits of a chunk in RAM (Gemma's 262144-token vocabulary:
a 16k-token chunk needs 17 GB, and was killed).

**Maximum context:** Turnip's `maxStorageBufferRange` is 128 MiB, and the KV cache of each global attention layer is one
buffer. E4B's global layers have 2 KV heads of 512 dimensions, 1088 bytes per token with q8_0 and 2048 with f16, so
its maximum is 122880 tokens with q8_0 and 65536 with f16. At 131072 tokens, E4B and Qwen3.5-9B failed to load (E4B:
`pre-allocated tensor (cache_k_l5 (view)) in a buffer (Vulkan0) that cannot run the operation (SET_ROWS)`), while E2B
loaded at its trained maximum of 131072 with q8_0.

**GPU hangs limit the context more than the memory.** The flash attention of a prompt batch is one GPU dispatch per
layer, and its duration grows with ubatch x context: E4B's global attention layers (head size 512) took 515 ms per
dispatch at 8.7k tokens with ubatch 512. When a dispatch runs longer than ~1.9 s, the kernel's hang check resets the
GPU (`hangcheck detected gpu lockup`, `vk::Queue::submit: ErrorDeviceLost`; SteamVR's compositor survived the resets).
With ubatch 512, E4B hung at 32.8k tokens of context (so the original 32k preset was at the edge) and E2B before 115k,
with both Mesa versions and with `GGML_VK_MAX_NODES_PER_SUBMIT=10`, while `-ub 128` passed 34k. The time per
(ubatch token x context token), from `GGML_VK_PERF_LOGGER=1` at 8k tokens of context:

| Model | us per (ubatch x context) | Preset | Longest dispatch at full context |
|---|---|---|---|
| Gemma 4 E4B | 0.116 | 65536 x ubatch 128 | 0.97 s |
| Gemma 4 E2B | 0.108 (f16), 0.112 (q8_0) | 65536 x ubatch 128 | 0.90 s |
| Qwen3.5-9B | 0.038 | 49152 x ubatch 512 | 0.95 s |
| Gemma 4 12B | 0.238 | 16384 x ubatch 128 | 0.50 s |

The presets keep the longest dispatch at ~1 s, half of the hang limit, which leaves room for a throttled GPU. A smaller
ubatch costs little prompt speed (E4B pp512 with ubatch 64/128/256/512: 210/236/245/254 t/s at an empty context,
70/78/80/81 t/s at 16k). The image tokens are not limited by the ubatch: a 1280x960 image took 565 prompt tokens and
15 s with both ubatch 128 and 512. But an image is processed as one batch, so by the constant above, an image after
~29k tokens of E4B context could exceed the hang limit (calculated, not tested). With ubatch 64, E4B 98304 (0.73 s,
7.2 GiB) and E2B 131072 (0.94 s, 4.7 GiB) would also fit, for ~10 % slower prompts; they were not validated with a
full-length prompt (~1 hour each), so the presets use 65536. Fixing the hang for good would need llama.cpp to split long
flash attention dispatches (or a longer `hangcheck_period_ms` in debugfs, which needs root and would also delay the
recovery from real hangs). Long prompts also occupy the GPU for up to a second at a time, which would make a VR game
running at the same time stutter.

**Memory:** with ubatch 128 (and q8_0 for E4B), memory is no longer the limit for E2B and E4B. Drop of `MemAvailable` with the new
image, a freshly started server and one request (~10.5 GiB without llama.cpp, with SteamVR running):

| Model | KV cache | Context: memory |
|---|---|---|
| Gemma 4 E4B | q8_0 | **65536: 6.4 GiB**, 98304: 7.2 GiB, 122880: 7.5 GiB (f16 32768, ubatch 512: 6.6 GiB) |
| Gemma 4 E2B | f16 | **65536: 4.4 GiB** (q8_0: 4.2 GiB), q8_0 131072: 4.7 GiB (f16 32768, ubatch 512: 4.2 GiB) |
| Qwen3.5-9B | q8_0 | 32768: 7.2 GiB, **49152: 7.4 GiB**, 65536: 7.7 GiB, 122880: 8.9 GiB (f16 16384: 7.2 GiB) |
| Gemma 4 12B | f16 | **16384: 8.0 GiB**, 32768: 8.3 GiB |

The 12B already leaves less than 3 GiB, so its context was not increased.

**Long prompts with the final presets** (one depth test each at ctx-size - ~1500 tokens):

| Model | Prompt | Prompt speed (mean over the prompt) | Generation at that depth | GPU resets |
|---|---|---|---|---|
| Gemma 4 E4B (65536, ubatch 128, MTP 1) | 64027 tokens | 41.6 t/s (26 min) | 7.9 t/s | 0 |
| Gemma 4 E2B (65536, ubatch 128, q8_0 KV) | 64027 tokens | 60.7 t/s (18 min) | 6.8 t/s | 0 |
| Qwen3.5-9B (49152, ubatch 512) | 47520 tokens | 52.2 t/s (15 min) | 6.4 t/s | 0 |
| Gemma 4 12B (16384, ubatch 128) | 14831 tokens | 29.7 t/s (8 min) | 5.4 t/s | 0 |

E2B generates slower than E4B at 64k because E4B has MTP. Prompts this long take a quarter of an hour or more on the
Frame, so the large contexts are mainly useful for conversations that grow over many turns (the prompt cache keeps
the processed tokens).


## llama bench

`-fa 1`, `-ngl 99` for Vulkan, `-dev none -ngl 0` for the CPU, t/s. Vulkan with b12723, the CPU with b11870
(the CPU code paths did not change for these models):

| Model (size) | Vulkan pp512 | Vulkan tg128 | CPU 4 thr pp512 | CPU 4 thr tg128 | CPU 8 thr pp512 | CPU 8 thr tg128 |
|---|---|---|---|---|---|---|
| Gemma 4 E2B QAT UD-Q4_K_XL (2.4 GiB) | **814** | 14.0 | 50 | **25.6** | 67 | 19.0 |
| Gemma 4 E4B QAT UD-Q4_K_XL (3.9 GiB) | **255** | 9.1 | 34 | **13.3** | 46 | 10.5 |
| Gemma 4 E4B QAT Q4_0, Google (4.8 GiB) | 58 (b11870) | 8.5 (b11870) | 33 | **11.3** | 45 | 9.4 |
| Qwen3.5-4B Q4_0 (2.4 GiB) | 59 (b11870) | 9.4 (b11870) | 46 | **11.0** | 57 | 8.9 |
| Qwen3.5-9B Q4_0 (5.0 GiB) | **87** | 6.2 | 28 | **6.5** | 37 | 5.7 |
| Gemma 4 12B QAT UD-Q4_K_XL (6.2 GiB) | **57** (`-ub 128`) | 4.3 | 14 | **5.3** | 19 | 4.6 |

(Google's E4B Q4_0 and Qwen3.5-4B were deleted after the October tests and not re-measured.)
With a longer context (E4B, `-d 4096`), the CPU falls behind:

| E4B at 4096 tokens of context | pp512 | pp2048 | tg128 |
|---|---|---|---|
| Vulkan (b12723) | **174** | **166** | **8.7** |
| CPU 8 threads (b11870) | 10.7 | - | 7.6 |

- **Vulkan:** flash attention on or off makes no difference (b11870, E4B: pp512 57.8 vs 57.3, tg 9.1 vs 9.0).
  The generation speed barely depends on the model size (E4B 9.1, Qwen3.5-4B 9.4 t/s at 3.9 vs 2.4 GiB), so it is
  limited by the GPU's compute or per-kernel overhead rather than by the memory bandwidth.
- **GPU hang:** with b11870, Gemma 4 12B with the default `ubatch-size` 512 crashed with `vk::DeviceLostError`, and the
  kernel reset the GPU (`a6xx_recover` in the kernel log). With b12723, `-ub 512` works at an empty context (pp512
  57.4 vs 57.1 t/s with `-ub 128`), but long contexts hang with large ubatches, see
  [KV cache and context size](#kv-cache-and-context-size).
- **CPU threads:** generation is fastest with 4 threads and gets slower with more (the A520 cores and memory
  contention), prompt processing is fastest with all 8. llama-server can use both (`threads = 4`,
  `threads-batch = 8`). Pinning to the big cores (`-C 0xFC --cpu-strict 1`) did not help: E4B tg 13.7 t/s with
  4 threads, pp512 40 t/s with 6 threads.
- **Thermals:** after ~15 minutes of CPU benchmarks, the CPU reached 95 °C. The CPU numbers above are therefore
  partly throttled, and the repeat runs drifted by a few percent.
- **Q4_0 repacking:** the QAT models are almost entirely Q4_0. On the CPU they are repacked at load time to
  `q4_0_4x8` for the dotprod/i8mm kernels, a 2.5 GiB copy for E4B in addition to the mmapped model.
- Google's own E4B QAT GGUF (`google/gemma-4-E4B-it-qat-q4_0-gguf`) is 0.9 GiB larger than Unsloth's and slightly
  slower, so Unsloth's UD-Q4_K_XL is used.

## llama-server

Measured with [bench_http.py](../agx_ai/benchmark/bench_http.py) (results in
`../benchmark/results/agx-frame.jsonl`), Gemma 4 E4B, 1 slot:

| Configuration | Generation (256 tokens) | Prompt processing (2048 tokens) | Chat (18 requests, up to 512 tokens) |
|---|---|---|---|
| **Custom image, MTP 1, q8_0, 64k, ubatch 128 (preset.ini)** | **14.6 t/s** (acceptance 69 %) | 216 t/s | **14.1 t/s** (13.5-15.6, acceptance 65 %) |
| Custom image, MTP 1, q8_0, 96k, ubatch 512 | 14.5 t/s (acceptance 69 %) | 229 t/s | 14.0 t/s (13.3-15.6, acceptance 65 %) |
| Custom image, MTP 2 | 13.5 t/s (acceptance 57 %) | - | 13.2 t/s (12.1-16.0, acceptance 56 %) |
| Custom image, MTP 3 | 10.0 t/s (acceptance 50 %) | - | 9.4 t/s (8.2-11.8, acceptance 46 %) |
| Custom image, no MTP | 12.0 t/s | - | 11.8 t/s (11.8-11.9) |
| Official b12723 image, MTP 2, f16, 32k | 9.4 t/s (acceptance 56 %) | 228 t/s | 9.3 t/s (8.4-11.6, acceptance 56 %) |
| Official b12723 image, no MTP | 9.0 t/s | 228 t/s | 8.9 t/s (8.9-9.0) |
| Official b11870 image, MTP 2 | 9.6 t/s (acceptance 56 %) | 51.6 t/s | 9.5 t/s (8.7-11.5, 6 requests) |
| CPU b11870, `threads = 4`, `threads-batch = 8` | 12.8 t/s | 26.1 t/s | 12.6 t/s (12.5-12.8, 6 requests) |

With the depth test (custom image, MTP 1, ubatch 512): 16k tokens of context 132 t/s prompt and 11.4 t/s generation (official
image: 7.9 t/s), 30k tokens 86 t/s and 10.0 t/s (official image: 7.1 t/s).

MTP (Unsloth's 57 MB drafter) is fastest with 1 draft token. With the scalar matrix-vector shaders of the official
image, MTP 2 gave only 4-5 % in short chats and nothing at 16-30k tokens, as verifying the draft cost almost as much
as generating it. With MMVQ, the 2-token verification batch costs little more than a single token, so MTP 1 now gives
+19 % in chats and +40 % at depth (11.4 vs 7.9 t/s at 16k, the official image without MTP). Longer drafts lose: the
acceptance falls, and a 4-token batch (MTP 3) is much slower than a 2-token one.
The CPU is now slower than the GPU with E4B even in short chats, and it processes the 2048-token prompt ~9x slower
(78 s instead of 9 s).
While the CPU configuration was loaded, 2.6 GiB of swap were in use, since the repacked Q4_0 weights take another
2.5 GiB of RAM.

## CPU + GPU (hybrid configurations)

Since the CPU generates faster and the GPU processes prompts faster, these combinations were tested on 2026-11-25
with b11870 (before the int8 dot products), E4B, 8k context, a 31- and a 2041-token prompt, 128 generated tokens:

| Configuration | Prompt (2041 tokens) | Generation (short / 2k context) |
|---|---|---|
| GPU only (`-ngl 99`) | 51 | 8.9 / 8.6 |
| CPU only (`-dev none -ngl 0`, `-t 4 -tb 8`) | 25 | **12.7** / 10.3 |
| CPU only, `--no-repack` | 16 | 9.1 / 7.9 |
| Weights on the CPU, prompts offloaded to the GPU (`-ngl 0 -dev Vulkan0`, op offload) | 49 | 9.1 / 7.9 |
| The same with `--no-host` (repacked CPU weights) | 31 | 12.2 / 9.9 |
| Half of the layers on the GPU (`-ngl 21`) | 49 | 8.7 / 8.0 |
| Attention on the GPU, FFN on the CPU (`-ngl 99 -ot 'ffn_(up\|down\|gate)=CPU' --no-host`) | **59** | 9.0 / 8.5 |
| The same with `--no-repack` | 50 | 7.2 / 7.0 |

- **The CPU is fast only with repacked weights:** without repacking (`q4_0_4x8`), it generates 9.1 t/s, the same
  as the GPU.
- **Repacked weights cannot be offloaded:** op offload (the GPU processing the prompts of CPU-resident weights)
  works only with plain CPU buffers. With a GPU device present, llama.cpp puts the CPU weights into a
  `Vulkan_Host` buffer, which is not repacked (2134 MiB of the 3.9 GiB model; only 360 MiB was repacked), so the
  CPU generates at the slow, non-repacked speed. `--no-host` restores the repacking, but then the prompts mostly
  run on the CPU. Having both would need two copies of the weights, which llama.cpp does not support.
- **The layers run one after another,** so a split averages the speeds and adds a CPU/GPU synchronization per split.
  The attention/FFN split processed prompts slightly faster than the GPU alone, but generated no faster.
- With the int8 dot products of b12723, the GPU processes prompts 4-9x faster than the CPU, so none of these splits
  is worth it. The best option for short chats remains the CPU-only configuration, and for everything else the GPU.

## Container vs. local build

To see whether the container or a local build loses performance, llama.cpp b11870 (the same commit as the image)
was built on the host with SteamOS' own GCC 15.1 and Mesa 26.3 (SPIRV-Headers had to be installed to `~/.local`
first, and the include path passed by hand):

```sh
cmake -B build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$HOME/.local/spirv-headers \
    -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv9.2-a+fp16 -DCMAKE_C_FLAGS=-mtune=cortex-a720 \
    -DCMAKE_CXX_FLAGS="-mtune=cortex-a720 -isystem $HOME/.local/spirv-headers/include" -DGGML_VULKAN=ON
```

| E4B UD-Q4_K_XL | Vulkan pp512 | Vulkan tg64 | CPU 4 thr pp512 | CPU 4 thr tg64 | CPU 6 thr pp512 | CPU 6 thr tg64 |
|---|---|---|---|---|---|---|
| Container (`full-vulkan`, Mesa 26.0.8, `armv8.6_2` CPU variant) | 57.8 | 9.1 | 30.5 | 13.7 | 40.4 | 13.3 |
| Local build (Mesa 26.3, `-march=armv9.2-a+fp16 -mtune=cortex-a720`) | 57.4 | 9.0 | 29.9 | 12.8 | 41.1 | 12.5 |
| Local build with KleidiAI (`-DGGML_CPU_KLEIDIAI=ON`) | - | - | 28.1 | 12.4 | 37.7 | 12.1 |

(CPU runs pinned to CPUs 2-7, `-C 0xFC --cpu-strict 1`.) The differences are within the run-to-run and thermal
variation, so there is no reason to build locally. GCC's `-march=native`/`-mcpu=native` would detect the CPU as
`cortex-a520` (a little core), so a local build should not use `GGML_NATIVE=ON`.
KleidiAI found I8MM kernels for Q4_0 and Q8_0 but none for F32 or Q4_K.
The local builds were deleted afterwards.

## Backends and drivers

### Vulkan drivers

Turnip (Mesa) is the only GPU driver for the Adreno 750 on SteamOS: `/usr/share/vulkan/icd.d/` has only
`freedreno_icd`, and even the Android guest (`/usr/share/guestos/android`) ships Mesa's Turnip and freedreno. There
are no Qualcomm GPU libraries on the system. Qualcomm's proprietary Vulkan driver needs the KGSL kernel driver,
like its OpenCL driver (see below). Lavapipe (Vulkan on the CPU) is not installed and would be pointless.

**The Vulkan driver is in the container, not on the host.** The container brings its own Mesa (userspace), and only
the kernel driver (`msm`, `/dev/dri/renderD128`) is shared with the host. A newer Turnip can therefore be used without
changing the host: the [Dockerfile](Dockerfile) builds Turnip from a pinned Mesa commit on the same base as the
llama.cpp image (Ubuntu 26.04) and points the Vulkan loader at it (`VK_DRIVER_FILES`), see
[Turnip from Mesa main](#turnip-from-mesa-main-and-mmvq). There is no prebuilt Mesa 27 for glibc on arm64 to download
instead: Ubuntu 26.04 has 26.0.8, and the community Turnip builds are for Android (bionic). Building the driver alone
takes ~10 minutes on the Frame or on a GitHub arm64 runner.

### Matrix cores (`VK_KHR_cooperative_matrix`)

Not available, and there is nothing to enable: Turnip does not implement `VK_KHR_cooperative_matrix` at all, not in
the host's Mesa 26.3 nor in Mesa main (`docs/features.txt`, 2026-11-25: anv, lvp, nvk, panvk, radv, vn), and there is no
`TU_DEBUG` flag or driconf option for it. Neither does it support `VK_KHR_shader_bfloat16`. If a future Mesa adds it,
it can be used in the container as above, without changes on the host (the kernel driver does not need to know
about it). Qualcomm's own stack exposes cooperative matrices to llama.cpp's OpenCL backend only on the Adreno 8xx
(`cl_qcom_kernel_cooperative_matrix`, "A850 only" in `ggml-opencl.cpp`), so the A750 may not have usable matrix
hardware at all.

Other `vulkaninfo` properties (Turnip on the host):

- fp16 arithmetic, 16-bit and 8-bit storage, int8: supported
- Subgroup size 64-128, 32 KiB shared memory per workgroup
- `maxMemoryAllocationSize` = 4 GiB, `maxStorageBufferRange` = 128 MiB. This did not cause problems with any of the
  models above.
- No `VK_EXT_external_memory_host`.

### OpenCL

- **Qualcomm's OpenCL driver** (`libOpenCL_adreno.so`, needed by llama.cpp's Adreno OpenCL kernels) talks to
  Qualcomm's downstream KGSL kernel driver (`/dev/kgsl-3d0`), not to the upstream `msm` DRM driver that SteamOS
  uses. Installing it would require (1) porting Qualcomm's open-source KGSL driver to Linux 6.18 and building it as
  a module (the kernel accepts unsigned modules, `CONFIG_MODULE_SIG` is not set, but the kernel sources/headers are
  needed), (2) device-tree nodes for it and unbinding the GPU from `msm`, which takes the GPU away from Turnip and
  thus from SteamVR's compositor and the desktop, and (3) a glibc build of the library, which Qualcomm ships only in
  its Qualcomm Linux BSPs for IoT chips (QCS6490, QCS8550 etc.; Android builds would need libhybris). Not practical
  on a VR headset.
- **Mesa's Rusticl** works on the Adreno 750 in a container (Ubuntu 26.04, `mesa-opencl-icd`,
  `RUSTICL_ENABLE=freedreno`; SteamOS' own Mesa has no Rusticl): OpenCL 3.0, OpenCL C 1.2, fp16, device name
  `FD750`. llama.cpp's OpenCL backend rejects it: the name is not recognized as Adreno (it looks for "Adreno" or
  "Qualcomm"), it requires OpenCL C 2.0, and Rusticl does not expose `cl_khr_subgroups` on freedreno. Even if patched,
  it would use the same shader compiler (ir3) as Turnip, without Qualcomm's extensions.

### Others

- **Hexagon NPU:** llama.cpp's Hexagon backend (and the `linux-arm64-snapdragon` release) needs Qualcomm's FastRPC
  (`/dev/fastrpc-*`, `libcdsprpc`). The kernel has the upstream FastRPC driver built in (`CONFIG_QCOM_FASTRPC=y`), but
  the device tree has no FastRPC nodes, so there are no devices, and the userspace libraries are missing. Instead,
  Valve's own driver (`dsp-sm8650`) exposes the CDSP as `/dev/cdsp` (group `cdsp`, of which the user is a member),
  and SteamVR uses it for eye tracking (`eyetracking -b CDSP`) and for `dsp_service`. That interface is undocumented,
  so the NPU is not usable for LLMs.
- **KleidiAI and local CPU builds:** no gain, see above.
- **vLLM, SGLang and other engines:** see [Alternative inference engines](#alternative-inference-engines).

## Alternative inference engines

A survey of 2026-11-26, from the projects' documentation (nothing was installed or tested). llama.cpp is expected to
remain the best fit: all GPU paths go through the same driver (Turnip) and shader compiler (ir3) without matrix
cores, and llama.cpp is mature on Turnip and tuned here (Mesa main, MMVQ, MTP, the ubatch and context limits).

**Server engines:**

- **vLLM:** no Vulkan or OpenCL backend, and PyTorch's own Vulkan backend is
  [no longer maintained](https://docs.pytorch.org/tutorials/unstable/vulkan_workflow.html) (its successor, the
  ExecuTorch Vulkan delegate, compiles models ahead of time and cannot serve as a PyTorch device); vLLM's Triton
  kernels have no Vulkan target either. It runs here only on the CPU ([../vllm-frame](../vllm-frame), E4B with
  KleidiAI's W4A8 kernels and two patches: 10.4 t/s, chat 8.5 t/s, 49k tokens of context in 8.7 GiB).
  The community plugin [vllm-vulkan](https://github.com/ericcurtin/vllm-vulkan) runs vLLM on its CPU device and
  offloads to Vulkan with its own Rust code and shaders. It is validated only on desktop GPUs (Radeon RX 7900 XTX and
  6900 XT, NVIDIA GB10), pins vLLM 0.20.1 (the update to 0.29 is a [draft](https://github.com/ericcurtin/vllm-vulkan/pull/18)),
  runs only the decode attention on Vulkan (fp16 KV cache; prompts use vLLM's CPU attention), and supports GGUF only
  in its own LFM2 engine. To use it here, it would need at least: selecting an integrated GPU (it picks the first
  discrete one), splitting tensors for Turnip's 128 MiB `maxStorageBufferRange` (Gemma's embedding alone is ~1.3 GiB
  in fp16), shaders that fit the Adreno's subgroups (64-128) and 32 KiB of shared memory, avoiding duplicate CPU and
  GPU copies of the weights in the unified memory, and prompt processing on Vulkan. With PyTorch's overhead and fp16
  weights, only ~1-3B models would fit. vLLM's strengths (continuous batching, many concurrent users) do not matter
  on a single-user headset. Rechecked on 2026-11-29 (commit `7585de3`, which added a Gemma 4 path for E2B, 12B and
  31B): still not usable for E4B here, see
  [../vllm-frame](../vllm-frame/changelog.md#the-vllm-vulkan-plugin-2026-11-29).
- **SGLang:** supports NVIDIA and AMD GPUs, Ascend NPUs, CPU servers, Jetson Orin, TPUs and Intel XPUs
  ([platforms](https://docs.sglang.io/docs/hardware-platforms/overview.md)), no Vulkan, and there is no community
  Vulkan plugin. Since 2026 it runs BF16 models on Arm Neoverse CPUs
  ([Arm blog](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/bringing-sglang-high-performance-llm-inference-to-arm-neoverse)),
  so here it would be CPU-only with unquantized weights: worse than llama.cpp on the CPU.
- **TensorRT-LLM, LMDeploy, TGI, Aphrodite, ExLlama:** CUDA and/or ROCm only.

**llama.cpp front-ends** (Ollama, KoboldCpp, llamafile, LM Studio, Jan): the same engine, so at most as fast as this
configuration, and they would lose the Mesa main driver and MMVQ unless built on the [custom image](Dockerfile).
They only add convenience (a UI, model management).

**Engines with a GPU path that could work on Turnip:**

| Engine | GPU path | Status here |
|---|---|---|
| MLC-LLM (Apache TVM) | Vulkan or OpenCL, models compiled ahead of time | The most plausible alternative. Qualcomm's Adreno tuning targets OpenCL ([Qualcomm](https://www.qualcomm.com/developer/blog/2025/02/harnessing-qualcomm-adreno-gpu-generative-ai-open-source-approach)), which needs Qualcomm's driver (see [OpenCL](#opencl)); the Vulkan path needs only a working Vulkan driver ([MLC docs](https://llm.mlc.ai/docs/install/gpu.html)), but no report of it on Turnip was found. The 128 MiB buffer limit may apply too. |
| ExecuTorch Vulkan delegate | Vulkan, made for Android GPUs including Adreno | A fork of PyTorch's old Vulkan backend for ahead-of-time compiled models. Linux builds are possible, but it is not validated on Turnip, and its LLM coverage is limited. |
| ONNX Runtime, WebGPU execution provider | WebGPU via Dawn, which uses Vulkan on Linux ([ORT docs](https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html)) | Native Linux WebGPU in onnxruntime-genai (its LLM library) is unclear, and a benchmark reported shader failures on Linux Vulkan ([arXiv 2604.02344](https://arxiv.org/html/2604.02344)). |
| MNN, mllm | Mobile OpenCL and Vulkan backends | Tuned mostly for Qualcomm's OpenCL driver; Rusticl lacks the features, as for llama.cpp. Not verified. |
| Qualcomm Genie / QNN, llama.cpp's Hexagon backend | Hexagon NPU | Not possible: no FastRPC devices and no Qualcomm userspace (see [Others](#others)). |

If an independent comparison is wanted, MLC-LLM with Vulkan is the one worth testing (build TVM and MLC-LLM for
aarch64 with Vulkan, compile Gemma 4 or Qwen3.5, and compare with the numbers above).
