---
name: optimize-vllm-kernel-vulkan
description: Speed up the Vulkan compute shaders (GLSL) that vLLM configurations of this repository run on GPUs without a vLLM backend, such as the int4 GEMMs and the int8 attention of prompt chunks on the Adreno 750 (vllm-frame/vulkan_gemm), by timing each dispatch with GPU timestamps, reading the compiled loop in the driver's disassembly (issue cycles, shared-memory loads, register conflicts), measuring the GPU's limits with small probes, and checking each variant for exactness and end-to-end speed. Use when asked to optimize, profile or write Vulkan shaders or kernels for vLLM, or the GPU part of vllm-frame. For CUDA and Triton kernels use optimize-vllm-kernel-cuda, for CPU kernels optimize-vllm-kernel-cpu. Optional argument, a model, a configuration or its directory (default, all of this computer that the skill covers, the most intelligent model first). Not for configurations of other computers.
argument-hint: "[model | configuration | configuration directory]"
---

# Optimize the Vulkan kernels of a vLLM configuration

The goal: less GPU time per prompt chunk with the same output. The worked example is
[`vllm-frame/vulkan_gemm`](../../../vllm-frame/vulkan_gemm/README.md#the-gemm-shader-again-2026-12-10) on the Adreno 750
of the Steam Frame with Turnip: the int4 GEMMs in 30-36 % less GPU time with bit-identical results and prompts
16-26 % faster in the server, after an earlier round had concluded that there was "no quick fix".

## Scope

Arguments: `$ARGUMENTS`

The argument is the name of a model or a configuration, or a configuration directory. Without one, run this skill for
all configurations of this computer that it covers, starting from the default configuration of the most intelligent
model. Follow [`optimize-scope.md`](../../../.agents/optimize-scope.md) for finding the configurations, their order, and
testing the other configurations of the same model. Do not run this skill for configurations that cannot be run on this
computer.

This skill covers the vLLM configurations with Vulkan shaders. At the moment these are only those of
[`vllm-frame`](../../../vllm-frame/README.md), so this skill can be run only on the Steam Frame. Go through the sections
below for one configuration at a time.

## Before starting

1. Follow [`AGENTS.md`](../../../AGENTS.md) (`git pull --rebase`, the hostname, no sensitive data).
2. Read `vllm-frame/vulkan_gemm/README.md` (also what did not help) and the Adreno entries of
   [`vllm/OPTIMIZATIONS.md`](../../../vllm/OPTIMIZATIONS.md). Treat their *explanations* as hypotheses: the measured
   times are reliable, but "bound by X" was wrong before, and a tile that was slower in an old shader may be the
   fastest in a new one.
3. Find the share of the GPU in the end-to-end time (`FRAME_VK_STATS`, `FRAME_VK_PIPELINE_STATS`). The CPU and the GPU
   are pipelined over the two halves of a chunk, so a faster shader helps only until the CPU's half is the longer one.
4. Stop other servers, and note what else uses the GPU (SteamVR's compositor) and the temperature.

## Set up the loop of a few seconds per variant

[`bench_shaders.py`](../../../vllm-frame/vulkan_gemm/bench_shaders.py) compares shader variants without rebuilding the
image: it compiles GLSL files with `-D` defines, loads them into the extension (`FRAME_VK_SHADER_DIR`), and prints the
GPU time per dispatch from timestamps, the difference of the outputs and, with `--stats`, the counts of the compiled
main loop. Its docstring has the commands. It needs the build stage of the image (`podman build --target vulkan`) for
glslangValidator, and the extension from `build.sh` (20 s).

- GPU timestamps at the full clock repeat within ±0.2 % (wall times: ±5-10 %), so one round suffices to choose, and
  2-3 to report. Warm up for 0.5 s first: the GPU idles at a quarter of its clock.
- Copy the shader to a scratch directory and edit the copy. Keep the old one as the first variant of every run.
- Use the shapes and token counts of the server (half a chunk: 512 tokens), with weights larger than the caches.
- Add a shader that the script does not know: a case in `worker()`, and the tile constants that the host code needs for
  the number of workgroups as `FRAME_VK_*` variables.

## Find out what limits the shader

Do this before writing variants. In order:

1. **Read the compiled loop:** `--stats`, or the whole disassembly with `IR3_SHADER_DEBUG=cs
   MESA_SHADER_CACHE_DISABLE=1`. Count the cycles to issue one iteration (instructions + `rptN` + `nopN`) by opcode.
   What is not arithmetic of the algorithm is a candidate: addresses computed again in each iteration (the compiler
   does not hoist them), branches (with their nops), stores of single components, sign extensions, copies, spills
   (`stp`, `ldp`: always far slower, reduce the registers).
2. **Compare with the time.** If a variant with fewer instructions is slower, the limit is elsewhere. Do not guess:
   take parts out (`#ifdef`: no barrier, no buffer loads, no shared-memory loads). The results are wrong, but the
   times bound what each part can give. Check that the compiler did not fold the rest away, and that the replacement
   is not slower itself.
3. **Measure the GPU's limits** with a small GLSL probe loaded in place of a shader: loads per clock from shared memory
   and from buffers in the shader's access pattern, the cost of subgroup operations. Give it divergent data (an
   accumulator that starts as a constant is uniform, and the compiler folds subgroup operations on it).
4. **Compare two variants of similar code but different speed** in the disassembly. Identical schedules with other
   register numbers mean that the register assignment is the difference.
5. For the cost of single instructions with chosen registers, Mesa's `computerator` runs assembly (configure Mesa with
   `-Dtools=freedreno`, `ninja src/freedreno/computerator/computerator`). Replaying only the arithmetic of the real
   loop there splits its time into arithmetic and memory.

Then write down a budget per workgroup and iteration (arithmetic + loads) and check that it explains the measured time.
If it does not, look further before optimizing.

## What limits the Adreno 750 (measured on 2026-12-10)

With Turnip of Mesa 27.0.0-devel; measure again for another GPU or a much newer Mesa.

- **Shared memory: ~3.7 loads per clock and core, a vec4 for the price of a scalar.** For these shaders it costs as much
  as the arithmetic. Load and store whole uvec4s, keep int4 data packed there and expand it in registers, and choose
  tiles with few loads per output (8 x 8 per thread instead of 16 x 4).
- **Scattered addresses are ~4x slower.** In each load instruction, the threads of a wave should read neighboring
  addresses: put the index over the threads last in the shared arrays (`Xs[stage][row of the thread][thread]`).
- **Three distinct source registers of the same parity** (r0.x and r0.z are both even) make a 3-source instruction
  (`dp4acc`, `mad.f32`) take ~3x as long. vec4s from loads occupy 4 consecutive registers, so the components that meet
  in a dot product collide or not depending on the base registers. Storing one operand with its components swapped in
  pairs (`.yxwz`) flips that for free. `--stats` counts the conflicts; below ~75 per 512 dot products, fewer gained
  nothing. A change anywhere in the shader can shift the assignment, so **compare each structure with and without the
  swap**, or a good idea looks bad by chance.
- **Buffers:** ~2 vec4 per clock and core through the texture path (`isam`), if cached.
- **Broadcasts** (`subgroupBroadcast` with a constant lane) are one `movs` per scalar, ~5x cheaper than shared memory,
  but need loops unrolled by hand or `[[unroll]]`, and the compiler copies the values to ordinary registers. A GEMM
  without shared memory and barriers was still slower (19.7 vs 17.6 ms). Other shuffles cost ~10x a broadcast.
- **Int8 dot products** only with mixed signedness. A nibble in the high half of a byte is 16 * w and needs no sign
  extension; scale by 1/16 at the end (exact).
- Barriers are cheap with two stages in shared memory. Waves of 64 and 128 threads issue equally fast. 48 vec4
  registers (4 waves per core) are fine, more spill.

## Check a variant

1. **Exact first:** integer parts must stay bit-identical ("same" in the table). Floating-point sums in another order
   give a small difference (3e-6 to 1e-5 relative RMS here); explain each one, and compare the error against an exact
   product before and after ([`test_frame_vk.py`](../../../vllm-frame/vulkan_gemm/test_frame_vk.py),
   [`test_frame_vk_attn.py`](../../../vllm-frame/vulkan_gemm/test_frame_vk_attn.py): they run against any extension
   mounted over the image's).
2. Run [`compare_versions.py`](../../../vllm-frame/vulkan_gemm/compare_versions.py) on the old and the new extension:
   sizes that are not multiples of the tile, the float32 and bf16 variants, windows.
3. Sweep the tiles again after each change of the structure, and change the host's constants with the shader's.

## Measure in the server

- Mount the new extension over the image's
  (`-v ext.so:/opt/venv/lib/python3.14/site-packages/vllm/_C_frame_vk.abi3.so:ro`) and alternate old and new on the same
  day, at the same temperature: `bench_http --tests prompt depth --prompt-tokens 2048 --depth 16000 40000`.
- A faster GPU moves the balance: measure the CPU's shares again (`FRAME_VK_PIPELINE_ATTN_CPU_SHARE`,
  `FRAME_VK_PIPELINE_CPU_SHARE`).
- A server start and one round take ~12 minutes: run the variants from a script that writes a log (detached with
  `setsid nohup`), and keep the machine idle meanwhile. Wait for a marker in the log, not for the process: `pgrep -f`
  also finds the waiting command itself.
- If outputs changed at all: `quality_http --tests retrieval --logprobs 20` without MTP, old and new, **and the old
  version a second time**: E4B's repeated run was identical (KL divergence 0), so any difference is the change's. A
  rounding of 1e-5 in the attention still gave 0.0047 with 4 changed top tokens. The kernel's error against fp32
  (`test_frame_vk_attn.py`) then tells whether it is another rounding or a larger error.
- Check that decoding did not change, and every model of the directory that uses the shaders.

## Finish

1. Build the image and run the final benchmark with it: a server that mounts the extension does not test the image. The
   generated code depends on the Mesa commit of the [Dockerfile](../../../vllm-frame/Dockerfile): after changing it, run
   `bench_shaders.py` again, with and without `SWAP`.
2. Document in `vulkan_gemm/README.md` the budget, each change with its time, and what did not help with its numbers;
   correct earlier explanations that turned out wrong where they stand. Update `vllm-frame/README.md` (summary
   table; it describes only the current configuration), the end-to-end results in a dated section of
   `vllm-frame/changelog.md`, [`vllm/OPTIMIZATIONS.md`](../../../vllm/OPTIMIZATIONS.md) and, for a record,
   `structure/generate.py`.
3. Run `./lint.sh` and `uv run pytest`, and remove the development images (several GB).
