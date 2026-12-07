"""Checks moe.cl (vllm.agx_intel.xpu_moe) against a PyTorch reference and times it.

Run in the vllm-intel image with the GPU: python test_moe.py [--quick] [--gemma|--qwen] [--g128] [--bf16] [M ...]
(--g128: a group size of 128, as in Qwen4-35B-A3B's GPTQ checkpoint; --bf16: bfloat16 activations)
"""

import importlib
import sys
import time

import torch

xpu_moe = importlib.import_module("vllm.agx_intel.xpu_moe")

# name: (experts, hidden size K, moe intermediate size I, top-k, activation as in xpu_moe.ACT)
SHAPES = {
    "gemma": (128, 2816, 704, 8, 2),  # Gemma 4 26B-A4B, GELU (tanh)
    "qwen": (256, 2048, 512, 8, 0),  # Qwen3.6-35B-A3B and Qwen4-35B-A3B, SiLU
}
GROUP = 128 if "--g128" in sys.argv else 32
DTYPE = torch.bfloat16 if "--bf16" in sys.argv else torch.float16


def make(e, n, k):
    """Random compressed-tensors int4 weights [E, N, K / 8] int32 and scales [E, N, K / GROUP] fp16."""
    packed = torch.randint(-(2**31), 2**31 - 1, (e, n, k // 8), dtype=torch.int32, device="xpu")
    scales = (torch.rand(e, n, k // GROUP, device="xpu") * 0.02 + 0.001).half()
    return packed, scales


def dequant(packed, scales):
    """[N, K / 8] int32 and [N, K / GROUP] -> [N, K] float32."""
    n, k8 = packed.shape
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    vals = ((packed.unsqueeze(-1) >> shifts) & 15).reshape(n, k8 * 8).float() - 8
    return (vals.view(n, -1, GROUP) * scales.float()[..., None]).view(n, k8 * 8)


def act_fn(g, act):
    """The activation of xpu_moe.ACT."""
    if act == 0:
        return torch.nn.functional.silu(g)
    return torch.nn.functional.gelu(g, approximate="tanh" if act == 2 else "none")


def reference(x, w13, s13, w2, s2, tw, ids, act):
    """The MoE output in float32."""
    m, k = x.shape
    i_size = w13.shape[1] // 2
    topk = ids.shape[1]
    y = torch.zeros(m, k, device=x.device)
    flat = ids.reshape(-1)
    for e in flat.unique().tolist():
        slots = (flat == e).nonzero().squeeze(1)
        tok = slots // topk
        h = x[tok].float() @ dequant(w13[e], s13[e]).T
        h = act_fn(h[:, :i_size], act) * h[:, i_size:]
        out = (h @ dequant(w2[e], s2[e]).T) * tw.reshape(-1)[slots, None]
        y.index_add_(0, tok, out)
    return y


def sync():
    """Waits for the queue: torch.xpu.synchronize() did not wait for the kernels launched by ocl.launch()."""
    torch.zeros(1, device="xpu").add_(1).item()


def bench(f, n=20):
    """The best of 3 mean times of f() in seconds (the GPU is shared)."""
    f()
    sync()
    best = float("inf")
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(n):
            f()
        sync()
        best = min(best, (time.perf_counter() - t) / n)
    return best


def main():
    """Check and time the shapes."""
    quick = "--quick" in sys.argv
    names = [n for n in SHAPES if f"--{n}" in sys.argv] or list(SHAPES)
    ms = [int(a) for a in sys.argv[1:] if a.isdigit()]
    if not ms:
        ms = [1, 4, 8, 512] if quick else [1, 2, 3, 4, 5, 8, 16, 64, 256, 512, 2048]
    torch.manual_seed(0)
    for name in names:
        e, k, i_size, topk, act = SHAPES[name]
        w13, s13 = make(e, 2 * i_size, k)
        w2, s2 = make(e, k, i_size)
        expert_bytes = 3 * i_size * k * 0.5625  # int4 weights and fp16 scales of one expert
        for m in ms:
            x = torch.randn(m, k, device="xpu").to(DTYPE)
            logits = torch.randn(m, e, device="xpu")
            tw, ids = torch.softmax(logits, -1).topk(topk, -1)
            tw = (tw / tw.sum(-1, keepdim=True)).float()
            ids = ids.to(torch.int32)
            ref = reference(x, w13, s13, w2, s2, tw, ids, act)
            paths = ["gemv", "gemm"] if m <= 8 else ["gemm"]
            for path in paths:
                xpu_moe.DECODE_MAX_M = 1 << 20 if path == "gemv" else 0
                args = (x, w13, s13, w2, s2, tw, ids, act)
                y = xpu_moe.moe_impl(*args)
                assert y.dtype == DTYPE
                err = ((y.float() - ref).norm() / ref.norm()).item()
                assert err < 0.03, (name, m, path, err)
                dt = bench(lambda args=args: xpu_moe.moe_impl(*args))
                n_exp = ids.unique().numel()
                print(f"{name} M={m} {path}: rel err {err:.4f}, {dt * 1e6:.0f} us, "
                      f"{n_exp * expert_bytes / dt / 1e9:.1f} GB/s ({n_exp} experts), "
                      f"{2 * m * topk * 3 * i_size * k / dt / 1e12:.2f} TOPS", flush=True)


if __name__ == "__main__":
    main()
