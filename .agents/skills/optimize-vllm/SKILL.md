---
name: optimize-vllm
description: Optimize a vLLM configuration of this repository for maximum speed and context size while keeping the output quality, by measuring each setting (kv-cache-memory-bytes, int8 KV cache and attention backend, CUDA graph sizes, max-num-seqs and prefill chunk, speculative decoding, CPU KV offloading, quantized embeddings, CPU vision towers, tensor parallelism) with the scripts in ./benchmark. Use when asked to tune, optimize or create a vLLM config YAML or configuration, or to fit a larger context or a model on a GPU with vLLM. Optional argument, a model, a configuration or its directory (default, all of this computer that the skill covers, the most intelligent model first). Not for configurations of other computers.
argument-hint: "[model | configuration | configuration directory]"
---

# Optimize a vLLM configuration

The goal: the fastest configuration with the largest context that fits the hardware safely, without a measurable
loss of output quality. Every change is measured; nothing is set from assumptions alone.


## Scope

Arguments: `$ARGUMENTS`

The argument is the name of a model or a configuration, or a configuration directory. Without one, run this skill for
all configurations of this computer that it covers, starting from the default configuration of the most intelligent
model. Follow [`optimize-scope.md`](../../../.agents/optimize-scope.md) for finding the configurations, their order, and
testing the other configurations of the same model. Do not run this skill for configurations that cannot be run on this
computer.

This skill covers the vLLM configurations (`vllm*`). Go through the sections below for one configuration at a time.


## Before starting

1. Follow [`AGENTS.md`](../../../AGENTS.md): `git pull --rebase`, `uv run -m agx_ai.hostname` (if it prints "censored", use the
   hardware model instead of the hostname and pass `--hostname` or `LLAMA_BENCH_HOSTNAME` to the benchmarks).
2. Read [`vllm/OPTIMIZATIONS.md`](../../../vllm/OPTIMIZATIONS.md), the catalog of everything already measured in
   this repository, and [`vllm/README.md`](../../../vllm/README.md) for what the generic image and the appropriate `vllm/v*.*.patch`
   provide. Do not re-measure what the catalog already settles for the same model, image and GPU architecture unless
   something relevant has changed.
3. Read the configuration to optimize (README, `config*.yaml`, compose file, Dockerfile) and the most similar
   existing configuration (same GPU architecture, VRAM size or model) as a starting point.
4. Record the hardware for the README (see AGENTS.md) and check what else uses the GPU (desktop session, other
   servers) and the actual power limit.
5. Read [`agx_ai/benchmark/README.md`](../../../agx_ai/benchmark/README.md) and check that the LiteLLM health check is off
   (`background_health_checks: false` in `litellm/config.yaml`); if not, remind the user to turn it off on the agx-ai
   server during the benchmarks.
6. Check whether llama.cpp is known to be better for this model and hardware (the catalog's "vLLM or llama.cpp?"
   section and [`llama-cpp/OPTIMIZATIONS.md`](../../../llama-cpp/OPTIMIZATIONS.md)), and say so before investing in
   vLLM.


## Work on test servers

Stop the production container and start test servers with
[`agx_ai/benchmark/vllm/test_server.py`](../../../agx_ai/benchmark/vllm/test_server.py) and a copy of the YAML in the scratchpad
(`GPUS`, `DOCKER_ARGS="-e ..."`, `CACHE_VOLUME=<production compile cache volume>` to avoid recompiling). Startup
takes 1.5-7 min (longer the first time), so run it in the background. Restart the production container at the end,
and before that whenever the user needs the server.

Measure:
- **Memory:** the startup log ("Available KV cache memory", "GPU KV cache size", "Maximum concurrency", graph
  capture memory) and the peak VRAM per process during a prompt of `max-model-len - 1500` tokens.
- **Serving speed:** `bench_http.py --no-embedding --tests generation prompt chat depth edit
  --depth 6400 32000 100000 --prompt-tokens <max-model-len - 1500> --server-config <yaml> --repeat 2 --label "..."`.
  Judge generation by `chat`, `depth` and `edit`; the default `generation` test overstates speculative decoding. Add
  `concurrency` (and `vllm/concurrent_agents.py`) when `max-num-seqs` > 1, and `vllm/prefix_return.py` for CPU KV
  offloading.
- **Quality:** `quality_http.py --tests retrieval --logprobs N` with speculative decoding off, a reference
  run, and a noise floor from a lossless change (e.g. `max-num-batched-tokens` 2048 -> 1024). A setting is acceptable
  if its KL divergence and changed top tokens are within the noise floor. Accuracy alone is too blunt.

A single run varies ±5-10 % (chat ±10 %): repeat close results, alternating the variants.


## Order of the optimization

Go through these in order, since the earlier ones change the memory budget of the later ones. For each one, try the
candidates from the catalog, measure, and keep the winner.
If this skill is run for an existing configuration, which already has all the optimizations listed below,
then start directly from the optimizations in `TODO.md`.

1. **Image.** Prefer the generic image of [`vllm/`](../../../vllm) (stock vLLM + `vX.XX.patch` + pth-flash-attn).
   However, if the only GPU in this machine is an Intel iGPU, prefer [`vllm-intel/`](../../../vllm-intel).
   If something is missing, extend it there, keeping it compatible with the other configurations (AGENTS.md);
   a separate image (with a workflow in `.github/workflows/`) only for another base image.
2. **Checkpoint.** Int4 weights (Marlin on Ampere, exllama on gfx906) with a quantized embedding and lm_head (BF16
   ones cost ~2.4 GiB for Qwen3.8-27B); for Gemma 4 QAT, the bit-exact repack of `agx_ai/vllm/repack/gemma4_qat.py` with
   `dtype: float16`.
3. **Memory baseline.** `kv-cache-memory-bytes` set explicitly, `gpu-memory-utilization` just below what other GPU
   users leave, `hf-overrides` for `max_position_embeddings`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
   `max-num-seqs` as small as the client allows, `mamba-ssm-cache-dtype: float16` for Gated DeltaNet models, and the
   vision tower either off (`language-model-only`) or on the CPU (the CPU vision towers of the catalog).
4. **KV cache and attention.** `kv-cache-dtype: int8_per_token_head` with `attention-backend: CUSTOM` where its shapes
   are supported (Ampere/Ada, x86-64), else `TRITON_ATTN` with the split-KV fix. Compare tg at depth: it should stay
   nearly flat. FP8 or int4 KV only with a quality check and a measured gain (see the catalog for the GPU
   architecture).
5. **CUDA graphs.** `compilation-config: {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [...]}`
   with exactly the sizes `max-num-seqs` x (1 + drafted tokens) that occur.
6. **Speculative decoding.** MTP with `num_speculative_tokens` 2 (try 1 and 3), or DFlash2 with the hyperqwen image.
   Weigh the drafter's VRAM against the context; skip it for MoE models with experts behind PCIe or on the CPU.
7. **Prefill chunk.** `max-num-batched-tokens` 512-2048 (larger rarely helps, and costs KV for sliding-window
   models); it must hold one image or video for Gemma 4.
8. **Context size.** Raise `max-model-len` to the KV tokens in the log divided by ~1.05-1.1, stress-test with prompts
   of `max-model-len - 1500` tokens (and concurrent requests, embeddings and media if served), and adjust
   `kv-cache-memory-bytes` and `max-model-len` together until the peak keeps the headroom (~1 GiB next to a desktop,
   ~80-250 MiB on a dedicated GPU). A successful startup proves nothing; the first long request must succeed. If the
   context is still the limit, go back to steps 2-6.
9. **Returning conversations.** `enable-prefix-caching: true`, and `kv-offloading-size` with
   `kv-offloading-backend: native` if the RAM allows (measure with `vllm/prefix_return.py`; check the gotchas in the
   catalog first).
10. **Multiple GPUs or CPU offload** if needed: TP with the P2P workarounds, UVA offload of experts and embeddings,
    or the CPU-expert runtime; measure against llama.cpp on the same hardware.
11. **Optimizations in TODO.md**: Investigate and implement the optimizations in `TODO.md`,
    starting from those optimizations that are likely to result in the biggest improvements,
    or which other optimizations would depend on.
    Skip those optimizations that require user intervention (e.g. sudo) or system-wide changes,
    unless requested by the user.
    Prefer to work on one optimization or a few closely related optimizations at a time.
    Commit each optimization or set of closely related optimizations
    when they're ready, and before moving on to the next optimizations.
    If an optimization is infeasible or doesn't improve the results, then don't enable it, but report it to the user.
    If the code you have already developed for the optimization would be useful for other setups,
    then store it in the repository, but disable it by default, e.g. with an environment variable.

Stop when the remaining candidates are within the noise. Leave stable, measured choices over fragile peaks.

When the settings are exhausted and more speed has to come from the kernels themselves (profiling the decode step,
replacing slow or fragmented kernels, drafting from part of the vocabulary, other kernel backends such as
`linear-backend`), follow the [`optimize-vllm-kernel-cuda`](../optimize-vllm-kernel-cuda/SKILL.md) skill (for
the Vulkan shaders of `vllm-frame`: [`optimize-vllm-kernel-vulkan`](../optimize-vllm-kernel-vulkan/SKILL.md); for
CPU kernels such as experts in RAM or vLLM's CPU backend:
[`optimize-vllm-kernel-cpu`](../optimize-vllm-kernel-cpu/SKILL.md)).


## Finish

1. Run the final configuration once more with the full benchmark and a full-context prompt, and check the logs.
2. Comment every YAML key with the measured reason and the rejected alternatives.
3. Update the configuration's README per AGENTS.md: the summary table at the start (model, context, VRAM, RAM, tg,
   pp, notes, and whether llama.cpp is better for the same model and hardware), the hardware, the current setup, a
   "not tried" list, and the exact commands. The README describes only the current configuration: put a dated section
   per experiment with tables in the configuration's `changelog.md` (newest first), and move the README's results
   that are no longer current there too (whole sections, with a script, so that no number changes; then fix the
   links to them).
4. Add new findings that apply beyond this configuration to `vllm/OPTIMIZATIONS.md`.
5. Add the opportunities you have encountered for further optimization in `TODO.md`.
6. If the model is listed for this host in `litellm/config.yaml`,
   and if context size or modalities of the model changed (e.g. added vision, video or audio) or are not up to date there,
   then update `litellm/config.yaml` accordingly, as instructed in `AGENTS.md`.
7. Keep the results in `benchmark/results/`, run `./lint.sh` if Python was changed, restart the production
   container if not running on a shared server (on a shared server, stop all your containers when ready),
   and commit (directly to main is fine).
