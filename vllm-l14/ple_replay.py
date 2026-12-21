r"""Replay Qwen4-35B-A3B's PLE n-gram lookups of real text against its table file, with several ways to read the rows.

The n-gram ids are computed on the CPU as by ``ple_ngram_ids`` (Triton) of vLLM's ``qwen4_exp`` (the PLE layer's
dense id 0); the rows are read from a cold page cache of the table (each method first drops the file's pages), as
prefill chunks of 2048 tokens and then as decoding steps of one token. Run it in the vllm-intel:qwen4 image, in a
container whose ``--memory`` is the page cache that the server leaves (Docker's limit counts page cache), from the
root of the repository (changelog.md#the-n-gram-table-on-the-ssd)::

    docker run --rm --memory 3500m -v ~/.cache:/home/mika/.cache:ro -v $PWD:/work:ro -e HF_HUB_OFFLINE=1 \
      --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-intel:qwen4 /work/vllm-l14/ple_replay.py \
      /home/mika/.cache/vllm-models/Qwen4-35B-A3B-W4A16-mtp-int4-lmh4 \
      /usr/lib/python3.14/argparse.py /usr/lib/python3.14/graphlib.py /usr/lib/python3.14/graphlib.py

The last DECODE (2500) tokens are the decoding steps: here a file that the prompt already contains, like an edit.
METHODS (comma-separated): mmap (the original memory map), mmap_random (MADV_RANDOM), pread_threads (pread from
THREADS threads, POSIX_FADV_RANDOM), direct (O_DIRECT from THREADS threads, no cache), module_N (the TableFile of
agx_ai/vllm/intel/ple_table.py with a row cache of N MiB).
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import mmap
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

MODEL = Path(sys.argv[1])
TEXTS = sys.argv[2:]
DECODE = int(os.environ.get("DECODE", "2500"))
THREADS = int(os.environ.get("THREADS", "8"))
METHODS = os.environ.get("METHODS", "mmap,mmap_random,pread_threads,direct,module_256").split(",")
CHUNK = 2048
MASK64 = (1 << 64) - 1
ROW_BYTES = 128 * 2


def splitmix64(v: int) -> int:
    """SplitMix64, as Qwen4ExpNGramEmbedding._splitmix64."""
    v = (v + 0x9E3779B97F4A7C15) & MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & MASK64
    return (v ^ (v >> 31)) & MASK64


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for 64-bit integers, as Qwen4ExpNGramEmbedding._is_prime_64."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


class NGramIds:
    """The n-gram ids of the PLE layer (dense id 0) for a token sequence."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        """The hash multipliers and the vocabulary layout of the heads."""
        self.ngram_size, self.hpn = int(cfg["ngram_size"]), int(cfg["heads_per_ngram"])
        self.heads = (self.ngram_size - 1) * self.hpn
        eos = cfg["eos_token_id"]
        self.eos = int(eos[0] if isinstance(eos, list) else eos)
        half = max(1, (((1 << 63) - 1) // int(cfg["vocab_size"])) // 2)
        seed = int(cfg.get("seed", 1234))
        self.mult = np.array([2 * (splitmix64(seed + 0x9E3779B97F4A7C15 * (i + 1)) % half) + 1
                              for i in range(self.ngram_size)], dtype=np.int64)
        sizes, offsets, offset, prime = [], [], 0, int(cfg["ngram_vocab_size_base"]) - 1
        for _ in range(self.heads):
            c = prime + 1
            c += 1 if c % 2 == 0 else 0
            while not is_prime(c):
                c += 2
            prime = c
            sizes.append(c)
            offsets.append(offset)
            offset += c
        self.sizes, self.offsets = np.array(sizes, np.int64), np.array(offsets, np.int64)
        div = int(cfg["make_ngram_vocab_size_divisible_by"])
        parts = int(cfg["split_ngram_parts"])
        self.shard_size = (-(-offset // div) * div + parts - 1) // parts

    def __call__(self, tokens: list[int]) -> np.ndarray:
        """The ids [T, heads] (int64 products wrap as in the kernel; the remainder is non-negative)."""
        t = np.asarray(tokens, dtype=np.int64)
        order = np.arange(self.heads) // self.hpn + 2
        mixed = np.repeat((t * self.mult[0])[:, None], self.heads, 1)
        crossed = np.zeros(len(t), bool)
        for shift in range(1, self.ngram_size):
            cand = np.concatenate([np.zeros(shift, np.int64), t[:-shift]])
            cand = np.where(crossed, self.eos, cand)
            crossed |= cand == self.eos
            mixed ^= np.where(order[None, :] > shift, (cand * self.mult[shift])[:, None], 0)
        return np.remainder(mixed, self.sizes[None, :]) + self.offsets[None, :]


def load_module(name: str) -> Any:
    """A module of agx_ai/vllm/intel by its file (no vLLM imports)."""
    path = Path(__file__).parents[1] / "agx_ai" / "vllm" / "intel" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    """Compute the rows of the texts' lookups and time each method."""
    cfg = json.loads((MODEL / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    ngram_ids = NGramIds(cfg)
    path = MODEL / "ple-table.safetensors"
    ple_table = load_module("ple_table")
    table = ple_table.TableFile(path, 1, 128, mode="mmap")
    from transformers import AutoTokenizer  # noqa: PLC0415  (in the image)

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    tokens: list[int] = []
    for t in TEXTS:
        tokens.extend(tok.encode(Path(t).read_text(errors="replace")))
    ids = ngram_ids(tokens)
    rows = table.first[ids // ngram_ids.shard_size] + ids % ngram_ids.shard_size
    pages = len(np.unique((table.data_start + rows * ROW_BYTES) // 4096))
    print(f"{len(tokens)} tokens, {rows.size} lookups, {len(np.unique(rows))} distinct rows, {pages} distinct pages")

    fd = os.open(path, os.O_RDONLY)
    with path.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
    mapped = np.frombuffer(mm, np.uint16, table.num_rows * 128, table.data_start).reshape(-1, 128)
    pool = ThreadPoolExecutor(THREADS)

    def split(n: int) -> range:
        return range(0, n, max(1, -(-n // THREADS)))

    def pread_threads(r: np.ndarray) -> np.ndarray:
        out = np.empty((len(r), 128), np.uint16)
        flat = out.view(np.uint8).reshape(len(r), ROW_BYTES)
        rl, k = r.tolist(), max(1, -(-len(r) // THREADS))

        def job(lo: int) -> None:
            for i in range(lo, min(lo + k, len(rl))):
                flat[i] = np.frombuffer(os.pread(fd, ROW_BYTES, table.data_start + rl[i] * ROW_BYTES), np.uint8)

        list(pool.map(job, split(len(rl))))
        return out

    direct = ple_table.TableFile(path, 1, 128, mode="direct", cache_mib=0, threads=THREADS)

    def drop() -> None:
        # Unmap this process's pages first: fadvise does not drop mapped pages.
        mm.madvise(mmap.MADV_DONTNEED)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)

    def cgroup_file_mib() -> int:
        try:
            with Path("/sys/fs/cgroup/memory.stat").open() as f:
                return next(int(line.split()[1]) >> 20 for line in f if line.startswith("file "))
        except (OSError, StopIteration):
            return -1

    def run(name: str, fn: Callable[[np.ndarray], np.ndarray]) -> None:
        drop()
        pre = rows[:-DECODE]
        t0 = time.perf_counter()
        for lo in range(0, len(pre), CHUNK):
            fn(pre[lo:lo + CHUNK].reshape(-1))
        tp = time.perf_counter() - t0
        dts = []
        for i in range(len(rows) - DECODE, len(rows)):
            t = time.perf_counter()
            fn(rows[i])
            dts.append(time.perf_counter() - t)
        d = np.array(dts) * 1e3
        print(f"{name:16s} prefill {len(pre)} tokens {tp:6.2f} s ({len(pre) / tp:6.0f} t/s); decode mean "
              f"{d.mean():.3f} ms, p99 {np.percentile(d, 99):.3f} ms; cgroup page cache {cgroup_file_mib()} MiB",
              flush=True)

    check = rows[:64].reshape(-1)
    want = np.ascontiguousarray(mapped[check])
    assert (pread_threads(check) == want).all()
    assert (direct.read(check) == want).all()
    for method in METHODS:
        if method == "mmap":
            run(method, lambda r: np.ascontiguousarray(mapped[r]))
        elif method == "mmap_random":
            mm.madvise(mmap.MADV_RANDOM)
            run(method, lambda r: np.ascontiguousarray(mapped[r]))
            mm.madvise(mmap.MADV_NORMAL)
        elif method == "pread_threads":
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            run(method, pread_threads)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_NORMAL)
        elif method == "direct":
            run(method, direct.read)
        elif method.startswith("module_"):
            module = ple_table.TableFile(path, 1, 128, mode="direct", cache_mib=int(method[7:]), threads=THREADS)
            run(method, module.read)
    drop()


if __name__ == "__main__":
    main()
