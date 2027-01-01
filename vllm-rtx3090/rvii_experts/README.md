# Radeon VII expert worker for Qwen4-35B-A3B

vLLM serves Qwen4-35B-A3B on the RTX 3090 ([`../README.md`](../qwen4.md)). This worker keeps the routed experts of
some or all of its 40 layers in the 16 GB of HBM2 of the otherwise idle Radeon VII and computes them for vLLM. The RTX
3090 then needs no VRAM for those layers' experts (0.39 GiB per layer, 15.5 GiB for all), which goes to the KV cache:
the configurations with 262144 tokens at nearly the speed of the 129024-token one, and with 1048576 tokens (the model's
maximum). The kernels are those of [Flash-Next's worker](../../vllm-rtx3090-flash-next/rvii_experts/README.md), for
Qwen4's sizes (hidden 2048, expert intermediate 512, int4 in groups of 128).

| | |
|---|---|
| Experts | all 256 of each layer of `Q4R_LAYERS` (the compose file sets it and vLLM's `QWEN4_RVII_LAYERS` from the config's line `# rvii-layers: ...`; vLLM could also use fewer); all 40 layers: 15.47 GiB, 16.9 of 17.2 GB of the Radeon VII used |
| Decode (1-8 tokens) | 1 token: 47-50 µs median, 3 tokens: 91 µs, 8 tokens: 203-206 µs (random routing, 8 different experts per token; before the 3 waves per SIMD of 2026-12-06: 48, 100 and 234 µs), error 1e-5 of the output's range against an FP64 reference |
| Prefill (up to 2304 tokens per slot, two slots) | 2304 tokens with random routing, from the request to the answer: 7.6-7.8 ms with 8-bit activations (the default, `Q4R_PF_PLANES=2`), 9.6 ms with 12-bit (`3`), 11.6 ms with the FP16 kernels (`0`); RMS error 1.1e-2, 1.8e-3 and 1.7e-3 of the output's range (FP16 and 12-bit: the BF16 output's rounding) |
| vLLM's own experts vs the worker's | max \|y - ref\| / max \|ref\| = 2e-3 to 1e-2 per layer (Marlin's BF16 rounding vs the worker's), in all 40 layers, prefill and decode (`QWEN4_RVII_CHECK`) |

Files (the Python scripts are in [`../../agx_ai/vllm/qwen4_rvii`](../../agx_ai/vllm/qwen4_rvii); the image copies them
into `/opt/q4rvii`):

- [`qwen4_rvii_protocol.h`](qwen4_rvii_protocol.h): the shared-memory protocol (`/dev/shm/qwen4-rvii`; both containers
  use `ipc: host`).
- [`qwen4_rvii_worker.hip`](qwen4_rvii_worker.hip): the worker (HIP, gfx906).
- [`q4r_prepare.py`](../../agx_ai/vllm/qwen4_rvii/q4r_prepare.py): packs the experts of the layers from the checkpoint
  (`processreap/Qwen4-35B-A3B-W4A16` in the HF cache, compressed-tensors int4) into the layout of the kernels, in
  `~/.cache/vllm-models/qwen4-rvii/layers-{layers}/` (7 s for all 40 layers from the page cache).
- [`bench.py`](../../agx_ai/vllm/qwen4_rvii/bench.py): a test and benchmark client that plays the RTX 3090's side.
- [`rvii.py`](../../agx_ai/vllm/patches/qwen4_exp/rvii.py), a module of the image: vLLM's side.
- [`Dockerfile`](Dockerfile), [`entrypoint.sh`](entrypoint.sh): the image `ghcr.io/agenttix/agx-ai/qwen4-rvii-experts`
  (built by [`../../.github/workflows/deploy-docker-qwen4-rvii-experts.yml`](../../.github/workflows/deploy-docker-qwen4-rvii-experts.yml)),
  based on the [vLLM gfx906 image](../../vllm-radeon-vii) for its ROCm and Python with numpy.

On vLLM v0.33.0 of the gfx906 image (2026-12-13), the worker's binary is byte for byte the same (the same hipcc of
ROCm 7.14), and so are its times: decode 49-50/91/203 µs for 1/3/8 tokens and prefill 4.2-4.7 ms for 1152 tokens and
7.5-7.7 ms for 2304 tokens on both images, back to back with layers 0-28. The vision service on the new image
(transformers 5.20.2 instead of 5.19.0) encoded 1280x960 images in 1.09 s, 1.4-1.9 s per request.

## Run

The compose file of [`..`](../qwen4.md) runs the worker as the service `rvii-experts`, with the layers of the config's line
`# rvii-layers: ...` (it idles with the configurations without one; see [`../README.md`](../qwen4.md)). Stop
[`../../vllm-rtx3090-flash-next`](../../vllm-rtx3090-flash-next)'s `rvii-experts` and
[`../../llama-cpp-radeon-vii`](../../llama-cpp-radeon-vii) first. vLLM waits for the worker at its startup (up to
`QWEN4_RVII_WAIT_S`, default 600 s). Test and benchmark the worker (while vLLM does not use it):

```sh
docker exec qwen4-rvii-experts python /opt/q4rvii/bench.py --prefill 1152 2304
```

The worker keeps its segment when it exits, so vLLM's mapping stays valid across its restarts; but vLLM cannot fall
back to its own experts (it released them), so a request without an answer for ~5 s gives zeros and the next eager step
raises an error. Restart vLLM with the worker.

## How it works

- **vLLM** (`rvii.py`): for the layers in `QWEN4_RVII_LAYERS`, the MoE block computes the router as usual and calls the
  custom op `qwen4_rvii_moe` instead of the fused MoE. It copies x, the top-8 ids and weights into the segment (mapped
  into the RTX 3090's address space with `cudaHostRegister`), writes T and the layer and, after a system-scope fence,
  the request's seq from a counter in GPU memory; then a one-program kernel polls the response's seq in host memory,
  and a copy kernel reads y with `.cv` loads (uncached). As all of it is GPU work, it is captured in the decode CUDA
  graphs, and the shared expert runs meanwhile on its own stream. The layers' expert weights are loaded as usual and
  released at the first forward pass (the startup's profiling run), before the KV cache is allocated. Since
  2026-12-09, a decode request takes two launches instead: `_route_commit` (the router GEMV in split-K slices, whose
  programs also write x, and whose last program writes the top-8 ids and weights, T, the layer, the fence and the
  seq) and `_wait_copy` (one program polls, the others copy y once it has seen the seq), ~20 µs less per layer
  ([`../README.md`](../changelog.md#the-requests-to-the-radeon-vii-2026-12-09)). Prefill keeps the separate kernels.
- **Decode requests** (up to 8 tokens): the worker's CPU thread groups the tokens' top-8 experts by expert into jobs
  of up to 4 tokens and launches one kernel, whose workgroups copy x (zero-copy, from host memory) to 24-bit planes,
  compute gate/up and SiLU, and down with `v_dot8_u32_u4` integer dot products, and write y (FP32) and the response's
  seq into the segment themselves (see Flash-Next's README for the details of the kernel).
- **Prefill requests** (up to `Q4R_PF_MAXT` = 2304 tokens per micro-batch): a counting sort of the (expert, token)
  pairs on the CPU, x (BF16) copied into VRAM and quantized per 64 values to 8-bit integers (`Q4R_PF_PLANES`: 4-bit
  planes; 3 = 12-bit, 0 = the former FP16 kernels), gate/up for all pairs in one launch (a wave per 64 columns and 8
  pairs of an expert, `v_dot8_u32_u4` with the int4 weights as they are, SiLU(gate) * up quantized again), down for all
  pairs in one launch (4 pairs per wave, each pair's FP32 output), and a kernel that sums each token's 8 outputs with
  their weights into BF16 y. The integer kernels apply the weights' zero point (8) to the sum of the quantized values,
  not the exact ones (otherwise the rounding errors are weighted by q instead of q - 8: ~5 times the error).
  The copies of x in and y out run on their own streams, so they overlap with the kernels of the other slot.
- **Two prefill slots** (protocol version 2), one per micro-batch of vLLM's `dbo-schedule: offload-overlap`: vLLM
  commits the first micro-batch's request of a layer and, while the worker computes it, the RTX 3090 computes the
  attention of the second micro-batch (each with its own response seq to wait for). The worker serves the pending slot
  with the lowest seq first, each slot with its own buffers and events, and answers a slot when its y is copied out
  (`Q4R_PF_STATS=1` prints the time of each phase). Decode requests use the decode slot as before.

Changes from Flash-Next's worker: Qwen4's sizes; the routing comes from the GPU (the worker builds the jobs); one
segment for both kinds of requests; down in prefill in one launch for all experts instead of one launch per expert
(64 tokens: 7.8 to ~3 ms, 1152 tokens: 14.5 to 6.4 ms), as Qwen4's prefill chunks are small (1152 tokens) and use most
of the 256 experts of a layer.

Tried and dropped on vLLM's side: polling the response's seq in every program of the copy kernel, with volatile loads
of y: 6.7 ms for the y of 1152 tokens instead of 0.19 ms, and 49 instead of 28 µs for 3 tokens (eager, including the
launches); prompts at 1780 instead of 3250 t/s with all 40 layers on the Radeon VII. Atomics to host memory are not
used, as they would need PCIe AtomicOps.

Decode (2026-12-06, `bench.py --tokens 1 3 8 --gap-us 300`, layers 0-28): of the 91-100 µs for 3 tokens, the CPU's
part (polling, the jobs) is ~1 µs and the launch ~9 µs (an empty kernel instead: 10 µs); the kernel reads the
weights of the 3 tokens' experts (up to 39 MB) at ~430 GB/s, but a plain read of 39 MB in the same pattern (a
wave per 1 KiB, ~1000 short workgroups) takes as long (90 µs), and its best pattern (60-120 looping workgroups)
54 µs. The decode kernel now runs 3 waves per SIMD (84 VGPRs, 2 spilled) instead of 2: 3 tokens 91 instead of
100 µs, 8 tokens 203-206 instead of 234 µs. Tried, none faster: gate/up workgroups looping over 2-4 units with the
next unit's weights prefetched, or capped at 60-240 workgroups (with more down units per wave); a 64-k block per
wave in gate/up (4 loads instead of 8: 115 µs); a workgroup per job and 64 columns over all 16 groups, without the
sum across workgroups (127 µs, 191 VGPRs). A persistent kernel would save at most the launch, ~1 % of generation:
not done. With vLLM's ~300 µs between the requests of a decode step the clocks stay up (1000 MHz HBM); with gaps of
1 ms, 3 tokens take 121 µs.

Tried and dropped in the prefill kernels (2026-12-06, `bench.py --prefill 2304`, layers 0-28): 16-bit activations
(`Q4R_PF_PLANES=4`, 11.1 ms, hardly faster than FP16); 8-bit activations only in down (no faster than 12-bit, as x
dominates the error); 4, 12 or 16 tokens per wave in gate/up instead of 8 (slower); 8 tokens per wave in down instead of 4
(0.2 ms slower). The quality of the 8-bit activations in vLLM: retrieval mean KLD 0.0174 vs 0.0182 for the noise
floor, the same 12 changed top tokens (99 % KLD 0.51 vs 0.46; 12-bit: 0.0118 and 0.35), and the prompt logprobs of a
5904-token prompt deviate from the FP16 kernels' as much as the 12-bit ones' (mean |Δ| 0.070 vs 0.067; two runs of the
same worker: 0.035-0.038).
