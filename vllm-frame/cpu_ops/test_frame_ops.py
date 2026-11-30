"""Check and time the ops of frame_ops.cpp against PyTorch (Inductor-compiled, as in vLLM).

Run in the image after build.sh (see README.md):
    python3 test_frame_ops.py /path/to/_C_frame.abi3.so
"""

import sys
import time

import torch
import torch.nn.functional as F  # noqa: N812

torch.ops.load_library(sys.argv[1])
op = torch.ops._C_frame.gelu_tanh_and_mul  # noqa: SLF001


def reference(x: torch.Tensor) -> torch.Tensor:
    """Gemma's gated GELU in PyTorch."""
    d = x.shape[-1] // 2
    return F.gelu(x[..., :d], approximate="tanh") * x[..., d:]


compiled = torch.compile(reference, dynamic=True)


def timed(fn, x: torch.Tensor, iters: int = 2000) -> float:
    """Seconds per call of fn(x)."""
    for _ in range(50):
        fn(x)
    t = time.perf_counter()
    for _ in range(iters):
        fn(x)
    return (time.perf_counter() - t) / iters


torch.manual_seed(0)
worst = 0.0
for dtype in (torch.float32, torch.bfloat16):
    for tokens, d in ((1, 10240), (3, 10240), (28, 10240), (5, 1000)):
        x = (torch.randn(tokens, 2 * d) * 3).to(dtype)
        ref = reference(x.float())
        err = ((op(x).float() - ref).norm() / ref.norm()).item()
        worst = max(worst, err if dtype == torch.float32 else 0.0)
        print(f"{dtype} tokens {tokens} d {d}: relative RMS error {err:.2e}")
assert worst < 1e-5, worst
print(f"threads {torch.get_num_threads()}")
for tokens in (1, 3, 28):
    x = torch.randn(tokens, 2 * 10240)
    t_compiled, t_op = timed(compiled, x), timed(op, x)
    print(f"tokens {tokens}: compiled PyTorch {t_compiled * 1e6:6.1f} us, _C_frame {t_op * 1e6:6.1f} us")
