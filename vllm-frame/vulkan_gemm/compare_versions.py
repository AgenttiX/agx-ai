"""Check that two versions of the extension compute the same, at sizes that are not multiples of the shaders' tiles.

Run in the image, once per version of the extension, then compare (see bench_shaders.py for the podman arguments):

python3 /t/compare_versions.py run /w/old.so /w/old.pt
python3 /t/compare_versions.py run /w/new.so /w/new.pt
python3 /t/compare_versions.py compare /w/old.pt /w/new.pt

The GEMMs must be bit-identical (float32 and bf16 output); the attention may differ by the rounding of sums in another
order (4e-5 relative RMS on 2026-12-10). Exits with 1 otherwise.
"""

import sys

import torch

GEMMS = [(3072, 2560), (2560, 2048), (256, 2560), (2560, 256), (2560, 10240), (64, 128), (192, 96), (448, 2560)]
ROWS = (1, 3, 63, 64, 65, 127, 130, 200, 257, 400, 511, 512, 700, 1024)
HEAD_DIMS = (64, 128, 192, 256, 512)
# Tokens of context, query tokens, sliding window (0: none)
ATTENTION = [
    *[(64, 64, 0), (700, 130, 0), (1500, 300, 512), (3000, 511, 512)],
    *[(1025, 1, 0), (5001, 333, 0), (8000, 200, 1000), (9999, 512, 0)],
]
MAX_ATTENTION_DIFF = 1e-4


def run(ext: str) -> dict[str, torch.Tensor]:
    """The outputs of all cases with random inputs from a fixed seed."""
    torch.ops.load_library(ext)
    vk = torch.ops.frame_vk
    gen = torch.Generator().manual_seed(1)
    res = {}
    for n, k in GEMMS:
        q = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=gen)
        s = (torch.rand(n, k // 32, generator=gen) * 0.02 + 0.002).bfloat16()
        w = vk.adopt(torch.ops.aten._dyn_quant_pack_4bit_weight(q, s, None, 32, k, n))  # noqa: SLF001
        for m in ROWS:
            x = torch.randn(m, k, generator=gen) * torch.rand(m, 1, generator=gen) * 10
            for bf16 in (False, True):
                ticket = vk.linear_submit(x, w, 32, k, n, 0, bf16)
                assert ticket, "not on the GPU"
                res[f"gemm {n}x{k}, {m} rows, bf16 {bf16}"] = vk.linear_result(ticket).clone()
    n_kv, n_heads, block = 2, 8, 32
    for d in HEAD_DIMS:
        for length, t, window in ATTENTION:
            blocks = (length + block - 1) // block
            kv = vk.kv_buffer(2 * blocks * n_kv * block * (d + 4))
            kv.random_(-127, 128, generator=gen)
            groups = kv.view(2, blocks, n_kv, block // 16, 16 * (d + 4))
            scales = torch.rand(2, blocks, n_kv, block // 16, 16, generator=gen) * 0.01 + 0.005
            groups[..., 16 * d :] = scales.view(torch.int8)
            key, value = kv.view(2, blocks, n_kv, block, d + 4)
            query = torch.randn(t, n_heads, d, generator=gen).bfloat16()
            out = torch.zeros(t, n_heads, d, dtype=torch.bfloat16)
            table = torch.arange(blocks - 1, -1, -1, dtype=torch.int32)[None]
            start, lens = torch.tensor([0, t], dtype=torch.int32), torch.tensor([length], dtype=torch.int32)
            ticket = vk.attention_submit(query, key, value, out, start, lens, table, d**-0.5, window, 0.0)
            assert ticket, "not on the GPU"
            vk.wait(ticket)
            res[f"attention, head size {d}, {t} tokens at {length}, window {window}"] = out
    return res


def compare(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> int:
    """Print the cases that differ too much; returns their number."""
    bad, worst = 0, 0.0
    for name, x in a.items():
        diff = ((x.float() - b[name].float()).norm() / x.float().norm()).item()
        if name.startswith("gemm"):
            ok = torch.equal(x, b[name])
        else:
            worst = max(worst, diff)
            ok = diff < MAX_ATTENTION_DIFF
        if not ok:
            bad += 1
            print(f"{name}: relative RMS difference {diff:.1e}")
    print(f"{len(a)} cases, {bad} differ; largest difference of the attention {worst:.1e}")
    return bad


if __name__ == "__main__":
    if sys.argv[1] == "run":
        torch.save(run(sys.argv[2]), sys.argv[3])
    else:
        sys.exit(compare(torch.load(sys.argv[2]), torch.load(sys.argv[3])) > 0)
