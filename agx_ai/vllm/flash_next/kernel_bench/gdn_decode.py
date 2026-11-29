r"""The Gated DeltaNet MTP decode kernel of the runtime (CUDA op) against the vendored Triton port (gdn_mtp_triton.py).

The shapes of Qwen3.8-Flash-Next (16 key and 48 value heads of 128) with 1-2 requests of 4 tokens (MTP 3): the
outputs and the stored states are compared, and each kernel is timed in a CUDA graph (one decode step has 36 of these
calls). Run it in the image with this directory and the module mounted, from the root of the repository:

    docker run --rm --gpus all -v "$PWD/agx_ai/vllm/flash_next":/fn --entrypoint python3 \\
        ghcr.io/agenttix/agx-ai/vllm-flash-next:latest /fn/kernel_bench/gdn_decode.py
"""

import argparse
from collections.abc import Callable
import importlib
import os
from pathlib import Path
import sys
from typing import Any

import torch  # pyrefly: ignore[missing-import]

from vllm import _custom_ops as _ops  # pyrefly: ignore[missing-module-attribute]

ops: Any = _ops
H: int = 16
HV: int = 48
K: int = 128
V: int = 128


def graph_time(fn: Callable[[], Any], reps: int = 5, iters: int = 200) -> float:
    """Median time of fn in µs, replayed in a CUDA graph."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10):
            fn()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters // 10):
            g.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / iters)
    return sorted(times)[len(times) // 2]


def make_inputs(requests: int, tokens: int, state_dtype: torch.dtype) -> dict[str, Any]:
    """Random inputs of one decode step; each request has its own state slots (one per token)."""
    torch.manual_seed(0)
    dev = "cuda"
    t = requests * tokens
    slots = 1 + requests * tokens + requests
    return {
        "mixed_qkv": torch.randn(t, 2 * H * K + HV * V, device=dev, dtype=torch.bfloat16),
        "a": torch.randn(t, HV, device=dev, dtype=torch.bfloat16),
        "b": torch.randn(t, HV, device=dev, dtype=torch.bfloat16),
        "A_log": torch.randn(HV, device=dev, dtype=torch.float32) * 0.5,
        "dt_bias": torch.randn(HV, device=dev, dtype=torch.float32) * 0.5,
        "state_indices": (1 + torch.arange(requests * tokens, device=dev, dtype=torch.int32)).view(requests, tokens),
        "cu_seqlens": torch.arange(0, t + 1, tokens, device=dev, dtype=torch.int32),
        # the first request starts from its second slot (one accepted token before), the others from their first
        "num_accepted_tokens": torch.tensor([2] + [1] * (requests - 1), device=dev, dtype=torch.int32),
        "state": torch.randn(slots, HV, V, K, device=dev, dtype=torch.float32).mul_(0.05).to(state_dtype),
        "output_gate": torch.randn(t, HV, V, device=dev, dtype=torch.bfloat16),
        "norm_weight": torch.rand(V, device=dev, dtype=torch.float32) + 0.5,
        "out": torch.empty(t, HV, V, device=dev, dtype=torch.bfloat16),
        "scale": K ** -0.5,
        "norm_eps": 1e-6,
        "output_gate_activation": "silu",
    }


def reference(x: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """The gated delta rule and the gated RMSNorm in FP32 PyTorch: (out [T, HV, V], state after the step)."""
    state = x["state"].float().clone()
    out = torch.empty(x["out"].shape, dtype=torch.float32, device="cuda")
    cu = x["cu_seqlens"].tolist()
    for n in range(len(cu) - 1):
        src = int(x["state_indices"][n, int(x["num_accepted_tokens"][n]) - 1])
        h = state[src].clone()  # [HV, V, K]
        for t in range(cu[n + 1] - cu[n]):
            row = cu[n] + t
            qkv = x["mixed_qkv"][row].float()
            q = qkv[:H * K].view(H, K).repeat_interleave(HV // H, 0)
            k = qkv[H * K:2 * H * K].view(H, K).repeat_interleave(HV // H, 0)
            v = qkv[2 * H * K:].view(HV, V)
            q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * x["scale"]
            k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            a = x["a"][row].float() + x["dt_bias"].float()
            decay = torch.exp(-torch.exp(x["A_log"].float()) * torch.nn.functional.softplus(a))
            beta = torch.sigmoid(x["b"][row].float())
            h = h * decay[:, None, None]
            vn = (v - (h * k[:, None, :]).sum(-1)) * beta[:, None]
            h = h + vn[:, :, None] * k[:, None, :]
            o = (h * q[:, None, :]).sum(-1).bfloat16().float()
            z = x["output_gate"][row].float()
            o = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + x["norm_eps"]) * x["norm_weight"].float()
            out[row] = o * z * torch.sigmoid(z)
            state[int(x["state_indices"][n, t])] = h
    return out, state


def main() -> None:
    """Compare and time the kernels."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--requests", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--bv", type=int, nargs="+", default=[32, 64, 128])
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    for state_dtype in (torch.float32, torch.bfloat16):
        for r in args.requests:
            ref = make_inputs(r, args.tokens, state_dtype)
            state0 = ref["state"].clone()
            want_out, want_state = reference(ref)
            ops.fused_gdn_decode_post_conv_mtp(**ref)
            d_out = (ref["out"].float() - want_out).abs().max().item()
            d_state = (ref["state"].float() - want_state).abs().max().item()
            t_cuda = graph_time(lambda ref=ref: ops.fused_gdn_decode_post_conv_mtp(**ref))
            print(f"state {str(state_dtype)[6:]}, {r} request(s) x {args.tokens} tokens: CUDA op {t_cuda:.1f} µs, "
                  f"max |diff| from the FP32 reference: out {d_out:.2e} state {d_state:.2e}")
            for bv in args.bv:
                os.environ["QWEN38_GDN_MTP_BV"] = str(bv)
                mod = importlib.reload(importlib.import_module("gdn_mtp_triton"))
                x = make_inputs(r, args.tokens, state_dtype)
                x["state"].copy_(state0)
                mod.fused_gdn_decode_post_conv_mtp_triton(**x)
                d_out = (x["out"].float() - want_out).abs().max().item()
                d_state = (x["state"].float() - want_state).abs().max().item()
                t = graph_time(lambda x=x, mod=mod: mod.fused_gdn_decode_post_conv_mtp_triton(**x))
                print(f"  Triton BV={bv:3d}: {t:6.1f} µs, max |diff| from the reference: out {d_out:.2e} "
                      f"state {d_state:.2e}")


if __name__ == "__main__":
    main()
