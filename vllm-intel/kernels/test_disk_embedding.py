"""Checks disk_embedding.py: the rows of the token embedding gathered by the host task equal the checkpoint's.

The ids of a decoding step (3), of a drafter's step (1), of a prompt chunk (2304, split between the threads) and a
repeat of them (rows in the page cache), as int32 and int64 on the GPU, against the rows read with plain file reads;
then several calls queued without waiting (the shared buffers reused in order), calls on ids that a GPU kernel
computed just before, and the speed of a 3-token call.

Run in the vllm-intel qwen4 image with the GPU and the checkpoint mounted, with no vLLM server running:
  python test_disk_embedding.py /models/Qwen4-35B-A3B-W4A16-mtp1207-int4-lmh4
"""

import importlib
import sys
import time

import numpy as np
import torch

disk_embedding = importlib.import_module("vllm.agx_intel.disk_embedding")
ocl = importlib.import_module("vllm.agx_intel.ocl")


def main() -> int:
    """Run the checks; the exit code is 1 if any failed."""
    model = sys.argv[1]
    rng = np.random.default_rng(0)
    disk_embedding.checkpoint_rows(model, np.zeros(1, dtype=np.int64))  # sets the model of the module's state
    emb = disk_embedding.DiskTokenEmbedding(248320, 2048)
    failed = 0
    for n, dtype in ((3, torch.int32), (1, torch.int64), (2304, torch.int32), (2304, torch.int32), (65, torch.int64)):
        ids = rng.integers(0, emb.num_embeddings, n)
        ids[0], ids[-1] = 0, emb.num_embeddings - 1  # the first and the last row
        want = disk_embedding.checkpoint_rows(model, ids)
        t0 = time.perf_counter()
        got = emb(torch.from_numpy(ids).to(dtype).to("xpu"))
        ocl.wait()
        ms = (time.perf_counter() - t0) * 1e3
        ok = got.shape == (n, 2048) and np.array_equal(got.cpu().view(torch.uint8).numpy().reshape(n, -1), want)
        print(f"{n} {dtype} ids: {'OK' if ok else 'WRONG'} ({ms:.1f} ms)")
        failed += not ok
    # Several calls queued before reading any of them: each must keep its own rows.
    batches = [rng.integers(0, emb.num_embeddings, 3) for _ in range(8)]
    outs = [emb(torch.from_numpy(b).to(torch.int32).to("xpu")) for b in batches]
    ok = all(np.array_equal(o.cpu().view(torch.uint8).numpy().reshape(3, -1), disk_embedding.checkpoint_rows(model, b))
             for o, b in zip(outs, batches, strict=True))
    print(f"8 calls queued: {'OK' if ok else 'WRONG'}")
    failed += not ok
    # Ids computed by a GPU kernel just before each call (as the sampled tokens in serving), without waiting: the host
    # task must run after the kernels that wrote them.
    base = torch.from_numpy(rng.integers(0, emb.num_embeddings, 3)).to("xpu")
    outs, idss = [], []
    for k in range(16):
        ids = ((base * (k + 3) + k) % emb.num_embeddings).to(torch.int32)
        idss.append(ids)
        outs.append(emb(ids))
    ok = all(np.array_equal(o.cpu().view(torch.uint8).numpy().reshape(3, -1),
                            disk_embedding.checkpoint_rows(model, i.cpu().numpy()))
             for o, i in zip(outs, idss, strict=True))
    print(f"16 calls on ids computed on the GPU: {'OK' if ok else 'WRONG'}")
    failed += not ok
    # A 2-D input keeps its shape.
    two = emb(torch.tensor([[5, 6], [7, 8]], dtype=torch.int32, device="xpu"))
    ok = two.shape == (2, 2, 2048)
    print(f"2-D ids: {'OK' if ok else 'WRONG'} {tuple(two.shape)}")
    failed += not ok
    # Speed of a decoding step's call (rows cached), launched and waited for.
    ids = torch.tensor([11, 12, 13], dtype=torch.int32, device="xpu")
    emb(ids)
    ocl.wait()
    t0 = time.perf_counter()
    for _ in range(100):
        emb(ids)
    ocl.wait()
    print(f"3 tokens: {(time.perf_counter() - t0) * 10:.3f} ms per call (100 calls)")
    print("FAILED" if failed else "OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
