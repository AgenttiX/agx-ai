"""Check TwoStageLMHead of quant.py (int4 logits, int8 for the top candidates) against Int8Linear and time both.

On the converted checkpoint's lm_head: the 16 largest logits of each row must be exactly Int8Linear's, the argmax
the same. Run it in the image (README.md): python3 test_lm_head.py /models/Qwen4-35B-A3B-W4A8-frame
"""

from pathlib import Path
import sys
import time

from safetensors import safe_open  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]
from vllm.models.qwen4_exp.cpu import ops  # noqa: F401  # pyrefly: ignore[missing-import] - loads the ops
from vllm.models.qwen4_exp.cpu.quant import Int8Linear, TwoStageLMHead  # pyrefly: ignore[missing-import]

N, K = 248320, 2048


def tensor(root: Path, name: str) -> tuple[torch.Tensor, Path]:
    """The named tensor of the model directory and its file."""
    for path in sorted(root.glob("*.safetensors")):
        with safe_open(path, "pt") as f:
            if name in f.keys():  # noqa: SIM118 - safe_open has no __contains__
                return f.get_tensor(name), path
    raise KeyError(name)


def main() -> None:
    """Hidden states near token rows (as real ones) and random ones; then the time per row."""
    root = Path(sys.argv[1])
    ref, two = Int8Linear(K, N), TwoStageLMHead(K, N)
    weight_q, path = tensor(root, "lm_head.weight_q")
    weight_s, _ = tensor(root, "lm_head.weight_s")
    for m in (ref, two):
        m.weight_q.data, m.weight_s.data = weight_q, weight_s
    two.finish_loading((path, "lm_head.weight_q"))
    torch.manual_seed(0)
    rows = ref.weight_q[torch.randint(0, N, (16,))].float()
    xs = [torch.randn(1, K) for _ in range(8)] + [r / r.norm() * 40 + torch.randn(K) for r in rows.unsqueeze(1)]
    exact = argmax = 0
    for x in xs:
        a, b = ref(x), two(x)
        top = torch.topk(b, 16).indices[0]
        exact += int(torch.equal(a[0, top], b[0, top]))
        argmax += int(a.argmax() == b.argmax())
    print(f"{len(xs)} rows: top 16 exact {exact}, argmax equal {argmax}")
    for name, f in (("int8", ref), ("two-stage", two)):
        x = torch.randn(1, K)
        for _ in range(3):
            f(x)
        start = time.perf_counter()
        for _ in range(30):
            f(x)
        print(f"{name}: {(time.perf_counter() - start) / 30 * 1e3:.2f} ms per row")


if __name__ == "__main__":
    main()
