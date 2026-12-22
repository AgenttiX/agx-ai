---
name: optimize-vllm-kernel-cuda
description: Speed up the compute kernels of a model served with vLLM in this repository (mostly the decode step of small batches) by profiling the served model with the torch profiler, attributing the GPU time per step to kernels by name and grid, and replacing the slow parts with Triton kernels, vLLM settings or algorithmic shortcuts (e.g. drafting from part of the vocabulary), each checked for exactness, speed in CUDA graphs and end-to-end quality. Use when asked to optimize, profile or write the kernels of a vLLM configuration, or when a configuration is already tuned (see optimize-vllm) and more speed has to come from the kernels. For CPU kernels (experts in RAM, vLLM's CPU backend) use optimize-vllm-kernel-cpu, for Vulkan shaders optimize-vllm-kernel-vulkan. Optional argument, a model, a configuration or its directory (default, all of this computer that the skill covers, the most intelligent model first). Not for configurations of other computers.
argument-hint: "[model | configuration | configuration directory]"
---

# Optimize the CUDA kernels of a vLLM configuration

The goal: less GPU time per decode step (or prefill chunk) with the same output, found by measurement rather than
guesswork. The worked example is `vllm-rtx3090-qwen4` ([changelog](../../../vllm-rtx3090-qwen4/changelog.md#decode-kernels-2026-12-09),
`qwen4.patch`): Qwen4-35B-A3B on an RTX 3090, generation +23-33 %.

## Scope

Arguments: `$ARGUMENTS`

The argument is the name of a model or a configuration, or a configuration directory. Without one, run this skill for
all configurations of this computer that it covers, starting from the default configuration of the most intelligent
model. Follow [`optimize-scope.md`](../../../.agents/optimize-scope.md) for finding the configurations, their order, and
testing the other configurations of the same model. Do not run this skill for configurations that cannot be run on this
computer.

This skill covers the vLLM configurations that run on an NVIDIA GPU. Go through the sections below for one configuration
at a time.

## Before starting

1. Follow [`AGENTS.md`](../../../AGENTS.md) (`git pull --rebase`, the hostname, no sensitive data in this public
   repository).
2. The configuration should already be tuned with the `optimize-vllm` skill (memory, KV cache, CUDA graphs, MTP,
   chunk size). Read its README and [`vllm/OPTIMIZATIONS.md`](../../../vllm/OPTIMIZATIONS.md), especially "Decode
   kernels of a small batch", "CUDA graphs and compilation" and "Speculative decoding": do not redo what is settled.
3. Find where the model's code lives: the image's own patch (e.g. `qwen4.patch`, applied to a pinned base image), or
   the generic image's `vllm/v0.34.patch` with new Python modules in `agx_ai/vllm/patches/` and CUDA/C++ in
   `vllm/patches/`. Copy the model's source out of the image to read it
   (`docker run --rm --entrypoint sh -v $PWD/src:/out IMAGE -c "cp -r .../vllm/models/<model> /out"`).
4. Check whether the model is torch.compiled (`compilation_config` `mode` in the startup log): with `NONE` (eager +
   CUDA graphs), plain Python branches on the token count are fine; with Dynamo, put new kernels behind
   `direct_register_custom_op`.

## Profile

1. Start a test server (`agx_ai/benchmark/vllm/test_server.py`, the production container stopped) with the
   production YAML plus `profiler-config: {"profiler": "torch", "torch_profiler_dir": "/prof"}` and a mount for
   `/prof`. Mount everything the production compose file mounts (e.g. the Hugging Face cache at its host path when a
   checkpoint view links to it by absolute path).
2. Warm up with a request or two, then `POST /start_profile`, one request of ~100-300 tokens (`temperature: 0`),
   `POST /stop_profile`: `uv run -m agx_ai.benchmark.vllm.capture_profile --url URL --env-file llama-cpp/llama-cpp.env`.
   The trace (`*.pt.trace.json.gz`, one per GPU with tensor parallelism) contains the kernels inside the CUDA graphs
   with their grids and streams. Add `"torch_profiler_with_stack": false, "ignore_frontend": true, "max_iterations": 80`
   to the profiler config (~13 MB per GPU for 80 steps), and mount `/prof` on a disk with space, not `/tmp`: on the big
   machine `/tmp` shares the root volume with Docker's image store, which was nearly full.
3. Sum the kernel time (`cat` `kernel`, `gpu_memcpy`, `gpu_memset`) by name and grid, divided by the number of
   decode steps. Count the steps by a kernel that runs once per layer and step (e.g. the recurrent-state kernel of
   one layer type: count / number of such layers). The profiler's own step annotations are CPU-side and misattribute
   graph kernels.
4. Print one layer's kernel sequence with timestamps and streams to see what is on the critical path (what runs on
   a side stream next to something longer costs nothing), and the structure of a step (target forward, lm_head,
   each draft step) from the gaps between recognizable kernels (the lm_head is the largest GEMV).
5. For each part, estimate the ideal: bytes of weights read per step / memory bandwidth (936 GB/s on an RTX 3090,
   ~850 GB/s reachable). Parts near the ideal (e.g. Marlin MoE GEMMs reading the selected experts) have nothing to
   give; parts far from it, many small launches (1-2 µs each plus gaps in a graph), and work that does not affect
   the output are the candidates.

Under the profiler kernels run a bit slower and concurrent ones stretch; use it for attribution, not for final
numbers. Its Python stacks also slow the CPU several times, so its gaps between steps and its `cudaGraphLaunch` times
say nothing about the host overhead: measure that with Nsight Systems (`--cuda-graph-trace=graph`, see "Methodology" in
[`vllm/OPTIMIZATIONS.md`](../../../vllm/OPTIMIZATIONS.md)) before optimizing anything on the CPU.

## Typical candidates (see OPTIMIZATIONS.md for measured numbers)

- **Work that does not change the output:** e.g. the MTP drafter's argmax over the whole vocabulary (greedy
  drafting): draft from the most frequent tokens only (`agx_ai/vllm/draft_vocab.py` ranks them; a Triton GEMV over
  their int8 rows; scatter into -inf logits). The target verifies every token, so the output stays the same; measure
  the draft acceptance, especially in the edit test (rare identifiers).
- **Skinny GEMMs through cuBLAS** with split-K and a separate reduction (small N or K, 1-16 tokens): Triton split-K
  with FP32 partials, the reduction in the last program of each column block (an atomic counter per block that the
  last program resets: CUDA-graph safe, deterministic order), fused with the elementwise ops around it.
- **Chains of tiny kernels** (e.g. MoE routing: router GEMM, top-k, block alignment): one launch, with a tail
  sized by a constexpr power of two >= the token count (a fixed 16-row tail was as slow as the chain).
- **Another existing kernel:** vLLM's backend settings (`linear-backend`, `moe-backend`, attention backends) and its
  Triton fallbacks (e.g. forced through a small overlay of the dispatch function). Cheap to test first.

Look at the existing kernels for other architectures in the model's code (e.g. CuTe DSL kernels for sm_90/sm_100
only): they show what upstream found worth fusing, and often have a reference implementation to match.

## Write and check a kernel

1. **Exactness first**, in the image (`docker run --gpus all ... -v $PWD:/work IMAGE python3 /work/test.py`), against
   the original ops on random inputs for every token count that occurs (1-16): the same results up to the rounding
   of the original (round where the original rounds, e.g. F.linear's BF16 output before the next op; one ulp of
   difference is expected from another summation order). For selections (top-k, sorting), compare sets and the
   tie-breaking; match the reference's input dtype (vLLM's router returned BF16 logits, and FP32 ones chose other
   experts for 1-3 of 16 tokens).
2. **Speed in CUDA graphs**, not with launches: capture the op for 40 layers' distinct weights (so that they are not
   in L2), replay 50 times, divide. Compare with the original path captured the same way. Sweep the tiles (block
   sizes, warps, split-K, `tl.range(..., num_stages=...)` for pipelined loads) per token count. Watch for
   pathological results (10x slower: register spills from large tiles, redundant reads of partials by every
   program; split the work into chunks).
3. **Integrate** behind a switch (an environment variable, on by default) for A/B tests, only where it applies (GPU
   architecture, dtypes, token count; the original path otherwise). Allocate persistent buffers (counters) outside
   CUDA graph capture. When a path depends on the layer's internals (quantization method, weights after repacking),
   set it up at the first eager call and check it there against the original on random inputs (the warmup may feed
   zeros), falling back to the original on a mismatch.
4. **Test on the served model** through overlays before building: mount the changed files into the production image
   (`-v file:/usr/local/lib/.../file:ro` in `DOCKER_ARGS`).

## Measure

- `bench_http --tests chat depth edit --depth 6400 32000 100000`, alternating the variants with the production
  image as the baseline on the same day (the benchmark may change between days). The edit test repeats within
  ±0.5 % and shows steps of 1-2 %; chat and code context vary ±5-10 % with the draft acceptance.
- Quality: `quality_http --tests retrieval --logprobs 20` with speculative decoding off, against the original path
  and the earlier reference; within the noise floor (another prefill chunk size, or two identical runs) is fine.
- Then build the image from the patch (`docker build -f <dir>/Dockerfile -t <local tag> .`), check that the files
  are in it, and run the final benchmark with a full-context prompt for every configuration of the directory
  (through the production compose file with an override of the image), with the peak VRAM. A change that helps one
  configuration may cost VRAM in another (humming took 460 MiB more with int8 weights of one layer type).

## Finish

1. Regenerate the patch from the base image's files (extract them, apply the committed patch, copy the changed files
   in, `diff -ruN o b`, keep the old headers of unchanged files) and check that it applies to the base image. Add new
   data files to the Dockerfile, its `.dockerignore` and the image workflow's `paths`.
2. Document in a dated section of the configuration's `changelog.md`: the profile table, each change with its
   microbenchmark, the A/B table, the quality table, what was not adopted and what is left per step. Update the
   README's summary table (and its description of the setup if it changed; the README describes only the current
   configuration), the YAML comments, the patch's item list, `vllm/OPTIMIZATIONS.md` (findings that apply beyond
   this model) and `structure/generate.py` for a new record.
3. Run `./lint.sh` and `uv run pytest` for new code in `agx_ai/` (with tests in `tests/`), keep the results in
   `benchmark/results/`, restart the production container, and commit.
