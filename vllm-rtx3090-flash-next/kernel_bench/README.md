# GPU kernel benchmarks of Qwen3.8-Flash-Next (RTX 3090)

Microbenchmarks of the RTX 3090's work in a decode step, run in the runtime's image. See
[the runtime's README](../changelog.md#gpu-kernels-the-radeon-vii-and-cpu-isolation-2026-11-24) for the results.

- [`dense_gemm.py`](../../agx_ai/vllm/flash_next/kernel_bench/dense_gemm.py) (in `agx_ai/vllm/flash_next/kernel_bench`):
  the int8 (W8A16) projections of the Gated DeltaNet and attention layers with vLLM's Marlin kernel against the runtime's int8 skinny Triton kernel, at 4 tokens and in prefill, and the BF16
  projections of the hyper-connections with several configurations of the BF16 skinny kernel.
- [`gdn_decode.py`](../../agx_ai/vllm/flash_next/kernel_bench/gdn_decode.py) (2026-11-29): the Gated DeltaNet's MTP
  decode kernel of the runtime (the CUDA op, one program per request and value head) against the Triton port of
  vLLM 0.34 ([`gdn_mtp_triton.py`](../../agx_ai/vllm/flash_next/gdn_mtp_triton.py), `QWEN38_GDN_MTP_TRITON=1`)
  with 32-128 value rows per program, against an FP32 reference, for 1-2 requests of 4 tokens.
- [`bridge_submit.cu`](bridge_submit.cu): how fast the GPU writes a decode request of the CPU experts (40 KB) into
  pinned host memory, with several variants of the runtime's submit kernel.

From the root of the repository:

```sh
docker run --rm --gpus all -v "$PWD/agx_ai/vllm/flash_next/kernel_bench":/kb --entrypoint python3 \
    ghcr.io/agenttix/agx-ai/vllm-flash-next:latest /kb/dense_gemm.py
docker run --rm --gpus all -v "$PWD/agx_ai/vllm/flash_next":/fn --entrypoint python3 \
    ghcr.io/agenttix/agx-ai/vllm-flash-next:latest /fn/kernel_bench/gdn_decode.py
docker run --rm --gpus all -v "$PWD/vllm-rtx3090-flash-next/kernel_bench":/w -w /w --entrypoint sh \
    ghcr.io/agenttix/agx-ai/vllm-flash-next:latest -c "nvcc -O3 -arch=sm_86 -std=c++17 bridge_submit.cu -o /tmp/b && /tmp/b"
```

Both need ~2 GB of free VRAM, so the production server can keep running (it adds some noise).
