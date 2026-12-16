"""Checks xpu_sampler.apply_top_k_top_p() against vLLM's function with the sort, and times both.

Run in the image, like the other tests (README.md): python test_sampler.py
"""

import time

import torch
from vllm.agx_intel import ocl, xpu_sampler
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch


def main() -> None:
    """Compare the kept tokens and logits over random logits, then time the functions."""
    torch.manual_seed(0)
    vocab = 248320
    for dtype, scale in ((torch.float32, 1.0), (torch.float32, 4.0), (torch.bfloat16, 3.0)):
        for rows, ks, ps in ((3, (20, 20, 20), (0.95,) * 3), (3, (1, 50, 128), (1.0, 0.5, 0.01)), (1, (20,), None)):
            # BF16 logits have many equal values, as the model's: a tie at the k-th one may keep more tokens in vLLM's.
            x = (torch.randn(rows, vocab, device="xpu") * scale).to(dtype).float()
            k = torch.tensor(ks, dtype=torch.int32, device="xpu")
            p = None if ps is None else torch.tensor(ps, device="xpu")
            ref = apply_top_k_top_p_pytorch(x.clone(), k, p)
            got = xpu_sampler.apply_top_k_top_p(x.clone(), k, p, max(ks))
            kept, ref_kept = got.isfinite(), ref.isfinite()
            same = torch.equal(got, ref)
            print(f"{dtype} x{scale} k {ks} p {ps}: kept {kept.sum(-1).tolist()} vLLM {ref_kept.sum(-1).tolist()} "
                  f"{'identical' if same else 'differs'}")
            if dtype == torch.float32 and not same:
                raise SystemExit("the logits differ")
            if not torch.equal(got[kept], x[kept]):
                raise SystemExit("a kept logit changed")
    x = torch.randn(3, vocab, device="xpu")
    k, p = torch.full((3,), 20, dtype=torch.int32, device="xpu"), torch.full((3,), 0.95, device="xpu")
    for name, f in (("sort", lambda: apply_top_k_top_p_pytorch(x.clone(), k, p)),
                    ("topk", lambda: xpu_sampler.apply_top_k_top_p(x.clone(), k, p, 20))):
        for n in (20, 200):
            ocl.wait()
            t = time.perf_counter()
            for _ in range(n):
                f()
            ocl.wait()
            t = (time.perf_counter() - t) / n
        print(f"{name}: {t * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
