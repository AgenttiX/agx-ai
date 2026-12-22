# The Intel iGPU for the MoE experts (not used)

Measurements of whether an integrated GPU could compute the experts of Gemma 4 26B-A4B's decode steps instead of (or
together with) the CPU cores: the T550's Intel Iris Xe (96 EUs, in the i7-1260P) from a Docker Desktop container
under WSL 2 ([`../changelog.md`](../changelog.md#the-intel-igpu-not-used) has the results and the conclusion), and the
T480's Intel UHD 620 (Gen 9.5, 24 EUs) under Linux ([`../../vllm-t480/changelog.md`](../../vllm-t480/changelog.md#the-intel-igpu-not-used-2026-12-01)).

- [`Dockerfile`](Dockerfile): Ubuntu 26.04 with Intel's OpenCL runtimes, `clinfo`, gcc and the OpenCL headers:
  `intel-opencl-icd` (26.05) for Gen 12 and newer, `intel-opencl-icd-legacy` (24.35.30872.45, the last version of
  Intel's branch for Gen 8-11) for older iGPUs. Under WSL 2 the iGPU is reached through `/dev/dxg`, with
  `/usr/lib/wsl` mounted; under Linux through `/dev/dri` and the `render` group.
- [`moe.cl`](moe.cl): one MoE layer of q4_0 experts x q8 activations for one token (gate_up of the 8 selected experts,
  act(gate) * up quantized, down summed with the router weights), with `dot_acc_sat_4x8packed_us_int` (DP4A), or with
  16-bit multiply-adds for Gen 9, which has no DP4A (`CLOPTS=-DNO_DP4A`).
- [`probe.c`](probe.c): times an empty kernel, the layer with the experts wrapped zero-copy (`CL_MEM_USE_HOST_PTR`)
  and copied into the driver's buffers, checked against a CPU reference; then without profiling, 1 ms apart.
  `BURST=ms` pauses that long before every 5th call (as 5 layers of a decode step), `KEEP=ms` submits an empty kernel
  that often during the pause. `SUSTAIN=s` instead runs the layer for that long and prints its time each second,
  with `GAP=us` between the calls (the GPU's part of a decode layer) and `TOPK=n` for only n of the 8 experts (the
  iGPU's share of a split with the CPU).
- [`resid2.c`](resid2.c): with N layers of 0.4 GB registered with CUDA (as vLLM's offloaded experts), wraps them for
  the iGPU one by one until a kernel fails, then times a kernel on the wrapped ones.

```bash
docker build -t igpu-dev vllm-t550/igpu
docker run --rm --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl -v ./vllm-t550/igpu:/src -e LD_LIBRARY_PATH=/usr/lib/wsl/lib \
    igpu-dev sh -c "gcc -O2 -o /tmp/probe /src/probe.c -lOpenCL -lm && /tmp/probe 300 /src/moe.cl"
# resid2 needs CUDA: built in igpu-dev, run in the agx vLLM image with intel-opencl-icd added

# Linux, Gen 9 (T480):
docker run --rm --device /dev/dri --group-add $(getent group render | cut -d: -f3) -e CLOPTS=-DNO_DP4A \
    -v ./vllm-t550/igpu:/src igpu-dev sh -c "gcc -O2 -o /tmp/probe /src/probe.c -lOpenCL -lm && /tmp/probe 300 /src/moe.cl"
```
