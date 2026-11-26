# llama.cpp on the Steam Frame

llama.cpp router server for agx-frame, a Valve Steam Frame VR headset
(Snapdragon 8 Gen 3, Adreno 750 GPU, 16 GB of unified LPDDR5X).
It runs in rootless Podman from the official `ghcr.io/ggml-org/llama.cpp:server-vulkan-b12723` image (arm64), as a
Quadlet systemd user unit ([llama-cpp.container](llama-cpp.container)), with the models from the host's Hugging Face
cache. The models and their settings are in [preset.ini](preset.ini), and the server-wide settings in
[`../llama-cpp/config.ini`](../llama-cpp/config.ini). Measured on 2026-11-25/26 with build b12723 (abca69200).

| Model | Context | VRAM = RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|
| Gemma 4 E4B QAT UD-Q4_K_XL (default) | 32768 | 6.6 GiB (model 3.9 GiB, vision/audio encoder, MTP drafter, KV cache) | 9.4 t/s, chat 9.3 t/s with MTP (draft acceptance 56 %); 7.9 t/s at 16k and 7.1 t/s at 30k tokens of context | 228 t/s (2048 tokens); 133 t/s at 16k, 89 t/s at 30k | The CPU generates faster in short chats (12.6 t/s), but processes prompts 9x slower |
| Gemma 4 E2B QAT UD-Q4_K_XL | 32768 | 4.2 GiB | 13.9 t/s | 674 t/s (2048 tokens) | The CPU generates 26 t/s with a short context |
| Gemma 4 12B QAT UD-Q4_K_XL | 16384 | 8.0 GiB | 4.2 t/s | 48 t/s (2048 tokens) | `ubatch-size = 128` (512 no longer hangs the GPU, but is not faster); leaves only 2.9 GiB free |
| Qwen3.5-9B Q4_0 | 16384 | 7.2 GiB | 6.2 t/s | 84 t/s (2048 tokens) | |

All on the GPU (Vulkan), measured with the server ([../agx_ai/benchmark/bench_http.py](../agx_ai/benchmark/bench_http.py)):
generation of 256 tokens, a 2048-token prompt, and for E4B also the chat and depth tests (a code context and a question,
up to 512 tokens generated). The memory use is the drop of `MemAvailable` (~10 GiB without llama.cpp) when the model is
loaded into a freshly started server. All results are in `../benchmark/results/agx-frame*.jsonl`.

**Summary:**

- Everything runs on the GPU with Vulkan. **Since 2026-11, llama.cpp uses the Adreno's int8 dot products**
  (b11870 -> b12723): prompt processing is 2.5-6.8x faster than in October (E4B 52 -> 228 t/s, E2B 106 -> 674 t/s),
  while generation is unchanged. See [Integer dot products](#integer-dot-products-b11870---b12723).
- The CPU still generates 5-80 % faster with a short context (4 threads; the smaller the model, the bigger the
  difference), but it now processes prompts ~9x slower than the GPU, falls behind with a longer context (E4B at 4k
  tokens: generation 7.6 vs 8.7 t/s), heats up to 95 °C within minutes and competes with the VR runtime for the CPU.
- Splitting the work between the CPU and the GPU does not beat the better of the two alone, see
  [CPU + GPU](#cpu--gpu-hybrid-configurations).
- Podman works without drawbacks: the container (Ubuntu 26.04, Mesa 26.0.8) is as fast as a native build
  with SteamOS' own Mesa 26.3. Docker is not available on SteamOS, but rootless Podman 5.5 is preinstalled
  and keeps its images in `/home`, so the setup survives SteamOS upgrades.
- The Adreno 750 has no matrix cores in Turnip (`VK_KHR_cooperative_matrix` is not implemented, not even in Mesa
  main), Qualcomm's OpenCL and Vulkan drivers cannot run on SteamOS' kernel, and Mesa's Rusticl OpenCL is rejected
  by llama.cpp. See [Backends and drivers](#backends-and-drivers).
- MTP speculative decoding gives E4B 4-5 % in short chats, but nothing at 16-30k tokens of context.
- b11870 hung the GPU on a 16k-token E4B prompt; b12723 processed 16k and 30k tokens without problems.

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

The image is pinned to a build tag. Before updating it, compare the new build with
`bench_container.py --image` and with the server's depth test (see
[`../llama-cpp/OPTIMIZATIONS.md`](../llama-cpp/OPTIMIZATIONS.md#backends-images-and-builds)).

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
`hangcheck detected gpu lockup` and `a6xx_recover` in the kernel log; SteamVR's compositor survived the reset). The
int8 shaders of b12723 finish their dispatches before the kernel's hang check, and b12723 caused no GPU hangs in any
of the tests. At 4k tokens of context, both builds generated 8.7 t/s, so the generation regression at depth seen on the
T550 (a build after b12250, 16-29 % slower at 32k) did not show up here.

**Thermals:** the long depth tests keep the GPU at 903 MHz for minutes, and its sensors (`gpuss-*`) reached
81-83 °C (the October note of ~41 °C was from short runs). It did not throttle during the tests.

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
  kernel reset the GPU (`a6xx_recover` in the kernel log). With b12723, `-ub 512` works (pp512 57.4 vs 57.1 t/s
  with `-ub 128`), probably because the int8 shaders finish before the kernel's hang check. Since it is not faster,
  the preset keeps `ubatch-size = 128`: a hang may also affect the VR compositor.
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
`../benchmark/results/agx-frame.jsonl`), Gemma 4 E4B, 1 slot, 32k context:

| Configuration | Generation (256 tokens) | Prompt processing (2048 tokens) | Chat (18 requests, up to 512 tokens) |
|---|---|---|---|
| Vulkan b12723, MTP 2 (`spec-type = draft-mtp`, preset.ini) | 9.4 t/s (acceptance 56 %) | **228 t/s** | 9.3 t/s (8.4-11.6, acceptance 56 %) |
| Vulkan b12723, no MTP | 9.0 t/s | 228 t/s | 8.9 t/s (8.9-9.0) |
| Vulkan b11870, MTP 2 | 9.6 t/s (acceptance 56 %) | 51.6 t/s | 9.5 t/s (8.7-11.5, 6 requests) |
| Vulkan b11870, no MTP | 9.0 t/s | 52.7 t/s | 8.9 t/s (6 requests) |
| CPU b11870, `threads = 4`, `threads-batch = 8` | **12.8 t/s** | 26.1 t/s | **12.6 t/s** (12.5-12.8, 6 requests) |

MTP (Unsloth's 57 MB drafter, 2 draft tokens) makes generation 4-5 % faster in short chats (6-7 % with b11870) for
~0.3 GiB of memory, and does not slow down prompt processing. With 16k and 30k tokens of context, it gives nothing
(7.9 vs 7.9 and 7.1 vs 7.2 t/s, although the draft acceptance is ~60 %). It is kept enabled, since most chats are short.
The CPU is 35 % faster in short chats, but processes the 2048-token prompt ~9x slower than the GPU (78 s instead of
9 s), and with a longer context it falls behind in generation too (see above).
For short chats without a system prompt, the CPU configuration in the comment of [preset.ini](preset.ini) is faster.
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
changing the host, by building Mesa in a container with [build-turnip.sh](build-turnip.sh) (~10 minutes on the
Frame) and pointing the Vulkan loader at it:

```sh
# Build Turnip from Mesa main into ./turnip (in an Ubuntu 26.04 container, the same base as the llama.cpp image)
podman run --rm -v $PWD/build-turnip.sh:/build.sh:ro -v $PWD/turnip:/out docker.io/library/ubuntu:26.04 /build.sh
# Use it in the llama.cpp container (the ICD file refers to /out)
podman run ... -v $PWD/turnip:/out:ro -e VK_ICD_FILENAMES=/out/share/vulkan/icd.d/freedreno_icd.aarch64.json ...
```

Mesa main (27.0.0-devel, 66e82ef1, 2026-11-25) also accelerates the signed int8 dot products on the A750
(`has_compliant_dp4acc` for `a7xx_gen3`). With b12723, E4B `llama bench` (3 repetitions):

| E4B UD-Q4_K_XL, b12723 | pp512 | pp2048 | tg128 |
|---|---|---|---|
| Mesa 26.0.8 (the image's own) | 254.9 | 233.8 | 9.11 |
| Mesa main (27.0.0-devel) | 254.1 | 233.5 | 9.36 |

Generation is 2.7 % faster, prompt processing the same. That is not worth a custom image (and its CI workflow), so
the official image is used; Ubuntu's Mesa will get the change in a later release.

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
- **vLLM:** CPU only, see [../vllm-frame](../vllm-frame).
