# The Intel iGPU for the MoE experts (not used)

Measurements of whether the T550's integrated GPU (Intel Iris Xe, 96 EUs, in the i7-1260P) could compute the experts
of Gemma 4 26B-A4B's decode steps instead of the CPU cores, from a Docker Desktop container under WSL 2
([`../README.md`](../README.md#the-intel-igpu-not-used) has the results and the conclusion).

- [`Dockerfile`](Dockerfile): Ubuntu 24.04 with Intel's OpenCL runtime (`intel-opencl-icd` 23.43), `clinfo`, gcc and
  the OpenCL headers. Under WSL 2 the iGPU is reached through `/dev/dxg`, with `/usr/lib/wsl` mounted.
- [`moe.cl`](moe.cl): one MoE layer of q4_0 experts x q8 activations for one token (gate_up of the 8 selected experts,
  act(gate) * up quantized, down summed with the router weights), with `dot_acc_sat_4x8packed_us_int` (DP4A).
- [`probe.c`](probe.c): times an empty kernel, the layer with the experts wrapped zero-copy (`CL_MEM_USE_HOST_PTR`)
  and copied into the driver's buffers, checked against a CPU reference; then without profiling, 1 ms apart.
  `BURST=ms` pauses that long before every 5th call (as 5 layers of a decode step), `KEEP=ms` submits an empty kernel
  that often during the pause.
- [`resid2.c`](resid2.c): with N layers of 0.4 GB registered with CUDA (as vLLM's offloaded experts), wraps them for
  the iGPU one by one until a kernel fails, then times a kernel on the wrapped ones.

```bash
docker build -t igpu-dev vllm-t550/igpu
docker run --rm --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl -v ./vllm-t550/igpu:/src -e LD_LIBRARY_PATH=/usr/lib/wsl/lib \
    igpu-dev sh -c "gcc -O2 -o /tmp/probe /src/probe.c -lOpenCL -lm && /tmp/probe 300 /src/moe.cl"
# resid2 needs CUDA: built in igpu-dev, run in the agx vLLM image with intel-opencl-icd added
```
