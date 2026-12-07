#!/usr/bin/env python3
"""Throughput of one matrix multiplication y [T, N] = x [T, K] W^T on an OpenVINO device, for prefill-like shapes.

Measured for the question whether the NPU could take part of the prompt processing of Qwen4-35B-A3B from vLLM on
Meteor Lake's iGPU (../../vllm-l14/README.md). The weights are fp16, or int4 in groups of 128 (decompressed to fp16
by the graph, as the NPU compiler expects), and the activations fp16 or, with ``i4a8``, quantized to int8.
Each inference includes the copy of x and y between the host and the device.

The converter image has OpenVINO 2026.4 without the NPU compiler, and the image of OpenVINO Model Server has the
compiler without Python. Copy /ovms/lib (with the Python bindings, Python 3.14) and the NPU user-mode driver
(libze_intel_npu.so*, libze_loader.so*) out of openvino/model_server:weekly into LIB and NPULIB, then:

    docker run --rm --device /dev/accel --group-add $(stat -c %g /dev/accel/accel0) \
        -v LIB:/ovmslib:ro -v NPULIB:/npulib:ro -e LD_LIBRARY_PATH=/ovmslib:/npulib -e PYTHONPATH=/ovmslib/python \
        -v $PWD/agx_ai/openvino/npu_matmul_bench.py:/w/bench.py:ro --entrypoint python \
        ghcr.io/agenttix/agx-ai/openvino-npu-convert:latest /w/bench.py --types f16 i4 i4a8

The driver's own compiler rejected these models on this NPU (ZE_RESULT_ERROR_UNSUPPORTED_FEATURE), so the NPU uses
the compiler of the plugin (NPU_COMPILER_TYPE PLUGIN).
"""

import argparse
import time

import numpy as np
import openvino as ov
import openvino.opset13 as ops

GROUP = 128
# (T, K, N): 512-2048 prompt tokens times Qwen4-35B-A3B's hidden size of 2048 and larger or smaller projections.
SHAPES = [(512, 2048, 2048), (1024, 2048, 2048), (2048, 2048, 2048), (2048, 2048, 8192), (2048, 8192, 2048),
          (2048, 2048, 512)]


def model(t: int, k: int, n: int, wtype: str) -> ov.Model:
    """The model of one matrix multiplication with random weights of type wtype (f16, i4 or i4a8)."""
    x = ops.parameter([t, k], ov.Type.f16, name="x")
    rng = np.random.default_rng(0)
    if wtype == "f16":
        w = ops.constant((rng.standard_normal((n, k)) * 0.02).astype(np.float16))
    else:
        q = ops.constant(rng.integers(-8, 8, (n, k // GROUP, GROUP)).astype(np.int8), ov.Type.i4)
        s = ops.constant((rng.random((n, k // GROUP, 1)) * 0.01).astype(np.float16))
        w = ops.reshape(ops.multiply(ops.convert(q, ov.Type.f16), s), [n, k], False)
    xin = x
    if wtype == "i4a8":
        lo, hi = ops.constant(np.float16(-4.0)), ops.constant(np.float16(4.0))
        xin = ops.fake_quantize(x, lo, hi, lo, hi, 256)
    y = ops.matmul(xin, w, False, True)
    # The stubs type self as _pyopenvino.Model, which the Python wrapper class is not.
    return ov.Model([y], [x])  # pyrefly: ignore[no-matching-overload]


def bench(core: ov.Core, device: str, t: int, k: int, n: int, wtype: str, reps: int) -> None:
    """Compile and time one shape, and print the time and the throughput."""
    config = {"NPU_COMPILER_TYPE": "PLUGIN"} if device == "NPU" else {}
    t0 = time.perf_counter()
    compiled = core.compile_model(model(t, k, n, wtype), device, config)
    t_compile = time.perf_counter() - t0
    request = compiled.create_infer_request()
    x = (np.random.default_rng(1).standard_normal((t, k)) * 0.1).astype(np.float16)
    request.infer({0: x})
    t0 = time.perf_counter()
    for _ in range(reps):
        request.infer({0: x})
    dt = (time.perf_counter() - t0) / reps
    print(f"{device} T={t} K={k} N={n} {wtype}: {dt * 1e3:.2f} ms, {2 * t * k * n / dt / 1e12:.2f} TFLOPS "
          f"(compile {t_compile:.1f} s)", flush=True)


def main() -> None:
    """Time the shapes for each weight type."""
    parser = argparse.ArgumentParser(description="Throughput of prefill-like matrix products on an OpenVINO device")
    parser.add_argument("--device", default="NPU", help="OpenVINO device (default NPU)")
    parser.add_argument("--types", nargs="+", default=["f16", "i4", "i4a8"], choices=["f16", "i4", "i4a8"])
    parser.add_argument("--reps", type=int, default=20, help="timed inferences per shape")
    args = parser.parse_args()
    core = ov.Core()
    print("Devices:", core.available_devices, flush=True)
    for wtype in args.types:
        for t, k, n in SHAPES:
            bench(core, args.device, t, k, n, wtype, args.reps)


if __name__ == "__main__":
    main()
