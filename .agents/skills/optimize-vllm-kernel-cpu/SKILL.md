---
name: optimize-vllm-kernel-cpu
description: Speed up the CPU kernels of vLLM configurations in this repository - MoE experts in RAM computed on the CPU next to a GPU (the nemochonk expert server, flash-next's cpu_moe, dp4a_w4a8_cpu on the laptops), CPU attention and indexers, and vLLM's CPU backend on Arm (vllm-frame's KleidiAI and NEON/I8MM ops) - by checking first that the GPU waits for the CPU, telling bandwidth-bound from compute-bound, benchmarking offline through the server's own request path, keeping the results bit-identical, and comparing served variants within one start and across alternating starts. Use when asked to optimize, profile or write CPU kernels (AVX2, AVX-VNNI, NEON, I8MM), CPU thread placement or prefetching for vLLM. For CUDA and Triton kernels use optimize-vllm-kernel-cuda, for Vulkan shaders optimize-vllm-kernel-vulkan. Optional argument, a model, a configuration or its directory (default, all of this computer that the skill covers, the most intelligent model first). Not for configurations of other computers.
argument-hint: "[model | configuration | configuration directory]"
---

# Optimize the CPU kernels of a vLLM configuration

The goal: a shorter decode step (or prompt chunk) with the same output. The worked example is the MXFP4 expert kernel
of Mistral 5 Nano ([`expert_kernel.h`](../../../vllm-mistral5/experts/expert_kernel.h),
[`bench_server.cpp`](../../../vllm-mistral5/experts/bench_server.cpp);
[part 2](../../../vllm-rtx-a4000-mistral5/changelog.md#the-cpu-kernel-part-2-2026-12-20)): one expert for one token
210 -> 138 µs on one thread from the L3 cache, bit-identical, but decode steps only 1.5-2.2 % shorter on the RTX A4000
server and at most ~1 % (edits; chat unchanged) on the RTX 3090's Threadripper 3970X, as the experts mostly come from
the RAM and the GPU rarely waits for them. That gap between the kernel and the server is the main lesson. Others:
flash-next's AVX2 kernel, prefetch and loader threads, +15 % edits
([changelog](../../../vllm-rtx3090-flash-next/changelog.md#cpu-kernel-and-prefetch-2026-11-24));
the T480's experts at the RAM's speed, chat +5 %
([changelog](../../../vllm-t480/changelog.md#the-cpu-experts-kernel-2026-12-13)); the Steam Frame's decoding steps as
whole-layer C++ ops, chat 7.3 -> 10.2 t/s
([changelog](../../../vllm-frame/changelog.md#qwen4-35b-a3b-decoding-steps-without-the-compiled-graph-2026-12-11)).

## Scope

Arguments: `$ARGUMENTS`

The argument is the name of a model or a configuration, or a configuration directory. Without one, run this skill for
all configurations of this computer that it covers, starting from the default configuration of the most intelligent
model. Follow [`optimize-scope.md`](../../../.agents/optimize-scope.md) for finding the configurations, their order, and
testing the other configurations of the same model. Do not run this skill for configurations that cannot be run on this
computer.

This skill covers the vLLM configurations in which the CPU computes a part of the model (e.g. MoE experts in RAM), or
all of it with vLLM's CPU backend. Go through the sections below for one configuration at a time.

## Before starting

1. Follow [`AGENTS.md`](../../../AGENTS.md) (`git pull --rebase`, the hostname, no sensitive data; name machines by
   their CPU model, as the READMEs do).
2. Read the sections "MoE and weights on the CPU" and "Arm CPUs (frame)" of
   [`vllm/OPTIMIZATIONS.md`](../../../vllm/OPTIMIZATIONS.md) and the configuration's README: most ideas (prefetch,
   splits, thread counts, huge pages) have been measured, some twice with opposite results on different CPUs. Treat
   the *explanations* there as hypotheses: the first "the socket reads ~55-62 GB/s, threads do not matter" on the
   RTX A4000 server came from single samples on a loaded machine and was wrong (~90 GB/s, a ~42 GB/s limit per CCD).
3. **Check that the CPU is on the critical path**, and how much: the GPU's wait for the CPU per step (Nsight Systems,
   the time in the kernel that waits, e.g. `finish_kernel`; the profile of `optimize-vllm-kernel-cuda`), or the
   server's counters (`NEMOCHONK_STATS`, `VLLM_DP4A_CPU_MOE_PROFILE`, `QWEN38_DECODE_TRACE`). The gain is bounded by
   that wait, not by the CPU's time: with ~1.1 ms of waiting in a ~13 ms step (RTX 3090 + 3970X), a prefetch that made
   decode steps 1-4 % shorter within one start gained nothing across starts, once the GPU's share of it was counted.
   If the CPU is not the limit, work on what is (often the GPU's kernels, or starting the CPU's work earlier, e.g. the
   experts before the mixer).
4. Record the CPU: model, cores per L3 cache (`/sys/devices/system/cpu/cpu*/cache/index3/{size,shared_cpu_list}`),
   SMT siblings, big and little cores, the ISA (AVX2, AVX-VNNI, AVX-512; NEON dot product, I8MM, BF16), the RAM.
   `agx-ai info` reported 2666 MT/s for RAM that read as fast as its overclock: measure, do not trust the setting.
   Note what else runs (other servers, desktop programs, other users' jobs), the governor, and on laptops the
   temperature limit (the T480's CPU runs at ~2.2 GHz at its 72 °C limit next to the GPU).

## Find out what limits the kernel

Do this before writing variants:

1. **The RAM's read bandwidth** with plain loads on the kernel's cores, over a working set larger than all caches, on
   an idle machine, best of three: the read test of `bench_server.cpp`, `cpu_moe_bench/bw.cpp`,
   [`vllm-frame/bench_read_bandwidth.c`](../../../vllm-frame/bench_read_bandwidth.c). Per core set: on Zen 2 each
   CCD's link reaches its limit with one CCX (~42 GB/s on a 3975WX), so threads spread over all CCDs read most. A
   GEMV over one 13 MB matrix repeated in a loop reads from the caches (it seemed to reach ~68 GB/s on the
   Snapdragon, whose plain reads reach 44 GB/s; over all weights ~37 GB/s).
2. **Three numbers per case** (tokens per expert, rows): the kernel on one thread with its data in the L3, all threads
   with the data in the RAM, and a plain read of the same bytes. Example, µs per expert:

   | Tokens | 1 thread, L3 | 16 threads, RAM | reading the bytes |
   |---|---|---|---|
   | 1 | 138 | 47.7 | 47.1 |
   | 3 | 358 | 56.8 | 53.0 |

   At the read time, only fewer bytes help; a kernel that computes faster but reads more loses (w2 in pairs of
   neurons: 1.3x faster per thread, 16 % more bytes, slower served). Data that is in the cache (a prefetch, shared
   experts, few threads) is where arithmetic counts. Check both regimes for every change: 4 rows at a time were 11 %
   faster in the cache and 1.5 times as slow from the RAM.
3. **Test a "bandwidth-bound" claim** by halving the bytes or putting the data in the cache: the T480's indexer
   scores "at ~14 GB/s, near the RAM's speed" took the same time with FP8 keys and from the L3, i.e. core-bound.
   Count all bytes (scales included: KleidiAI's GEMV read 37 GB/s, not 33).
4. **Profile the loop:** `perf stat` (IPC, stalls; with `kernel.perf_event_paranoid=0` the memory controller's
   counters show whether bytes are read twice; it needs root, so give the user the `sudo sysctl` command, and see
   `uv run agx-ai info`), `perf record` / `perf annotate` on the worker's PID, `objdump -d` of
   the hot loop for spills (vector stores to the stack). The T480's experts: 0.88 IPC, ~41 % of the samples on the
   first load of each cache line, as the L2 prefetcher stops at every 4 KiB boundary (also on huge pages). Count the
   vector instructions per multiply-add against the peak of a probe of independent instructions (`smmla` ~123 GMAC/s
   per A720: KleidiAI's tile issued 32 `smmla` + ~50 others).
5. **What surrounds the kernel:** in the server the same kernel is often slower (T480: 0.60 vs 0.50 ms per layer at
   a lower clock; the Frame's experts 2.5 times, from the SSD reads' cache maintenance). Time the phases in the server
   and skip the computation (`VLLM_DP4A_CPU_MOE_FAKE=1`, wrong outputs) to bound what the kernel can give. On the
   Frame, ~46 of 131 ms per token were PyTorch's small ops between the kernels: there the target was the overhead.

## Set up an offline loop of seconds per variant

A server start takes minutes and varies by more than most kernel gains. Build the kernel's own source into a
standalone program, in the image (the same compiler and flags), and drive it the way the server does:

- **Through the server's request path** (`bench_server.cpp`: the shared-memory doorbell answered by the spinning
  threads, as the GPU sends requests), not through a wait that sleeps: the prompt path's wait sleeps in steps of
  20-70 µs and hid a 1.37x faster kernel.
- **With the GPU's gaps** between requests (e.g. 300-600 µs): a prefetch needs the idle time, and back-to-back
  requests hide clock and wake-up effects. Several servers (one per GPU with tensor parallelism) rung at the same
  moment and timed by the slower, with random uneven shares, or the benchmark cannot show one waiting for the other.
- **With the real routing:** flash-next records it (`QWEN38_DECODE_TRACE`,
  [`analyze_trace.py`](../../../agx_ai/vllm/flash_next/cpu_moe_bench/analyze_trace.py)) and replays it with the traced
  GPU gaps ([`cpu_moe_bench`](../../../vllm-rtx3090-flash-next/README.md#offline-benchmark-of-the-cpu-expert-kernel),
  within 7-12 % of the server, differences between versions carried over).
- **Weights from the RAM**, in an arena larger than the caches, and **the same part of the RAM for both variants**:
  each run gets other pages, whose speed differs (1.7x in time on the 3975WX with DIMMs of different sizes;
  `POOL_GB=6 PLACE=fast` of `bench_server.cpp`, without which the same kernel took 271-302 µs).
- In a container with a memory limit (`-m`), the server's cores (`--cpuset-cpus`), and no `--ipc=host` if the server
  opens shared segments of a running configuration. Stop the production server first; nothing else running.
- Alternate the variants, 3-4 runs each, and report the range. Other examples:
  [`bench_dp4a_cpu_moe.py`](../../../agx_ai/vllm/bench_dp4a_cpu_moe.py) (`--sustain` for a laptop past its turbo
  budget), [`gemv_proto.cpp`](../../../vllm-frame/cpu_ops/gemv_proto.cpp),
  [`bench_kai8_tiles.cpp`](../../../vllm-frame/qwen4/bench_kai8_tiles.cpp).

## What helped (see the catalog for the numbers)

- **Load the weights' bytes once, use them for all tokens:** decode a block (lookup tables, signs, scales) once,
  then loop over the tokens; prepare the activations once per request, not per job; share the activation's loads
  between rows (gate and up in one loop, down rows in pairs). With lookups inside the token loop, 4 tokens x 10
  experts took 835 instead of 486 µs (gfx906, the same lesson).
- **Exact integer sums:** `vpmaddubsw` products of 4-bit weights and int8 activations summed in int16 (each lane at
  most 3810, so 8 fit), widened once; AVX-VNNI `vpdpbusd` where present. Scales that are powers of two as additions to
  exponents. Independent dependency chains (two rows at a time, 8 instead of 4 accumulators).
- **Skip work by data, without branches per element:** the active neurons from a bit mask, with one function
  compiled per count (a template for 1-16) chosen per block, as loops of varying length cost more in mispredicted
  branches than the arithmetic.
- **Keep the compiler honest:** GCC hoisted all products and spilled them (an empty `asm` barrier), kept NEON vector
  arrays on the stack (unroll by hand or `#pragma GCC unroll`), and called the scalar `expf` (glibc 2.35 has no
  vector one on aarch64). Read the disassembly after each change.
- **Work split:** one thread reads ~4-5 GB/s of the ~70 GB/s that 16 get, so split a step's few experts into parts of
  whole 32-neuron blocks until each thread has at least 2 jobs (388 -> 324 µs per block); hand out blocks from an
  atomic counter (fast cores take more; a 32-column block stays in the cache for all row tiles). Contiguous parts
  only: strided column slices halved the bandwidth, as the hardware prefetchers read the neighbours' lines.
- **Fill the caches during the GPU's gap with plain loads:** on Zen 2, lines of `prefetcht0/t2/nta` are not kept in
  the L3 when the L2 evicts them (30 vs 114 GB/s afterwards). Give the jobs to the cores that share that L3, read
  first what saves most per byte (w1 of all predicted experts before w2), and stop at the next request. In-loop
  software prefetch is CPU-specific: on the T480 (Kaby Lake R) row pairs and prefetches 1 KiB ahead read 28 instead
  of 23 GB/s, on the T550 (Alder Lake) prefetches of an older kernel were slower.
- **Threads:** the slowest thread sets the pace. Spread over the L3 caches and CCDs (2 per CCX on the 3970X), keep
  vLLM's threads off the spinning threads' cores and SMT siblings (-9 % per step), big cores only on Arm (the 2 little
  cores: 1.8 instead of 10.6 t/s), `SCHED_FIFO` against other load (`QWEN38_CPU_EXPERTS_FIFO`), I/O threads off the
  compute cores. Spin between layers (sleeping lost on Kaby Lake without `umwait`); on Arm spin briefly, then `wfe`
  (-8 % energy per token, the same speed). One wake-up costs the waker ~5 µs.
- **Fewer, larger ops:** one C++ op per layer with one parallel region beat ~20 small compiled ops; build PyTorch
  extensions with `-fopenmp`, or the inlined `at::parallel_for` runs on one thread, silently.
- **Fewer bytes** once at the RAM's speed: compact scales (one per 128 values: 8 % fewer bytes, chat +3 %), BF16
  instead of FP32 from the GPU, widened on the CPU.
- **Flush denormals** (MXCSR `|= 0x8040`, restored afterwards): random test data made the T480's attention 3x slower.

Not better, so far: column slices, row-streaming loop orders, longer prefetch distances, more threads than the RAM
needs (24 on the 3970X), huge pages for a large pinned arena next to a large page cache (minutes of compaction at
start), a second prefetched expert per thread, `-march=znver2` over `-mtune=znver2`, newer GCC or clang.

## Check a variant

1. **Bit-identical first** where the integer sums are unchanged: whole experts or layers against the old kernel over
   many cases (420 comparisons: 1-12 tokens, random, extreme and tiny values; sizes that are not multiples of the
   tiles, all-zero inputs, ties for a top-k, tiny values: blocks of inputs below 2^-64 count as zeros, so that added
   exponents cannot wrap around). A bit-identical kernel needs no quality test if the server's split and order of
   sums are unchanged too.
2. **The server's path, not only the kernel:** a split of the jobs that is not a multiple of the kernel's block gives
   wrong outputs without an error (parts of the prefetch's L3 groups that were not multiples of 32 neurons, e.g. with
   the core list `1-16` over 5 CCXs). Run the server path with the core lists and cache counts of every host and
   compare whole blocks against the kernel on one thread.
3. If float sums change order, explain the difference and compare against a float64 reference, not against vLLM's
   kernel (its CPU Gated DeltaNet rounds a gate to BF16). The noise floor: two runs of the old kernel (its threads sum
   in varying order: 7e-8). Then `quality_http --tests retrieval --logprobs 20`, KLD against the noise floor; for a
   change that affects only drafts, check the drafted positions.
4. Check every path that uses the kernel: tensor parallelism, prompt chunks, parallel requests (`parallel_check`),
   restarts of a helper process (tell it by its own number, not its PID: always 1 in a container).

## Measure in the server

- **A kernel-only change: switch within one start.** Two starts differ by 4-10 %, more than most kernel gains. Put
  both kernels in the library and switch between the tests (an environment variable read at start is not enough: a
  file in `/dev/shm` that the server maps, as `NEMOCHONK_PREDICT_SWITCH=1`), 4 rounds alternating. A file that the
  container creates belongs to root: give the user the `sudo rm` command afterwards.
- **A change that also changes the GPU's work** (a prediction, a new stream, anything captured in CUDA graphs):
  alternate whole starts too, at least 3 per variant. A switch cannot remove captured kernels; the prediction looked
  -1 to -4 % per step within a start and gained nothing across 14 starts.
- **Time per decode step from vLLM's counters**, not t/s: the difference of `vllm:request_decode_time_seconds_sum`
  over that of `vllm:spec_decode_num_drafts_total` (one draft per step with speculative decoding; without it, use the
  generated tokens) before and after each test, so that the drafts' luck drops out. The edit test repeats within
  ~0.5 %. `bench_http --tests chat depth edit --depth 6400 32000`, plus `concurrent_agents` if `max-num-seqs` > 1.
- Keep the cores of the benchmark free: samplers that ran `podman inspect` every 5-30 s made prompts 20-27 % slower.
  On laptops, check the fan and the temperature limit (a run with a failed fan control was discarded).

## Finish

1. **Compile flags:** the image must run on every computer that pulls it. Use the feature level they all have
   (`-march=znver2` in the nemochonk image, whose hosts are both Zen 2; flash-next `-mavx2 -mfma -mf16c
   -mtune=znver2`), or compile at runtime on the host (`-march=native` in `dp4a_w4a8.py`'s `load`). List every
   configuration that shares the image (`git grep` the image name) and test or name each one.
2. Build the image, check that the kernel in it is the new one, and run the final benchmark with it, the peak VRAM and
   RAM, and `parallel_check` if the server takes parallel requests.
3. Document in a dated section of the configuration's `changelog.md`: the limit table (cache, RAM, read), the
   offline table, the served table with ranges, what did not help. Update the README's summary table (and its
   description of the setup if it changed; the README describes only the current configuration),
   `vllm/OPTIMIZATIONS.md` (findings beyond this model) and `structure/generate.py` for a record.
4. Run `./lint.sh` and `uv run pytest` if Python changed, keep the results in `benchmark/results/` (remove invalid
   runs, also in `full/`), restore the production containers and remove the test images, and commit.
