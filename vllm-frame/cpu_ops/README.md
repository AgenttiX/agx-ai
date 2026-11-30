# CPU ops for vLLM on the Steam Frame (not used)

An experiment of 2026-11-30, kept for reference; it is not built into the image. See
[Gated GELU split across the threads](../README.md#gated-gelu-split-across-the-threads-2026-11-30).

- [frame_ops.cpp](frame_ops.cpp): the extension `_C_frame` with `gelu_tanh_and_mul`, Gemma's gated GELU split into
  chunks of 1024 values across the threads (Inductor's kernel and vLLM's `_C.gelu_tanh_and_mul` parallelize only
  over the tokens).
- [build.sh](build.sh): builds `_C_frame.abi3.so` against the PyTorch of the image (~30 s).
- [test_frame_ops.py](test_frame_ops.py): checks the op against PyTorch and times it against Inductor's compiled
  version.

```sh
podman run --rm -v "$PWD":/ops:ro -e OMP_NUM_THREADS=5 -e GOMP_CPU_AFFINITY=3-7 --entrypoint sh \
    ghcr.io/agenttix/agx-ai/vllm-frame:latest \
    -c 'sh /ops/build.sh /tmp/_C_frame.abi3.so && taskset -c 3-7 python3 /ops/test_frame_ops.py /tmp/_C_frame.abi3.so'
```

To use it in vLLM, `GeluAndMul.forward_native` (`vllm/model_executor/layers/activation.py`) called the op on Arm CPUs
when `vllm/_C_frame.abi3.so` existed, with a fake implementation registered for `torch.compile`
(`torch.library.register_fake`). It was 2.5x as fast in isolation for one token (24 vs 61 µs), but generation in the
server did not change, and prompt processing was 8.5 % slower, as Inductor could no longer fuse the GELU in prefill.
