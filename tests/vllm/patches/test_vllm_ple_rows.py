"""Tests of the PLE row reader of the CUDA vLLM image (vllm/patches/ple_rows*) and of agx_malloc_trim.

They need Linux, PyTorch with CUDA, nvcc and a GPU, and are skipped otherwise. E.g. in the vLLM image:
``docker run --rm --gpus all -v .:/w -w /w --entrypoint python3 IMAGE -m pytest
tests/vllm/patches/test_vllm_ple_rows.py``.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types

import pytest

if not sys.platform.startswith("linux"):
    pytest.skip("Linux only (O_DIRECT, glibc)", allow_module_level=True)
torch: types.ModuleType = pytest.importorskip("torch")
cpp_extension: types.ModuleType = pytest.importorskip("torch.utils.cpp_extension")

REPO = Path(__file__).parents[3]
ROW_BYTES = 128
SHARD_ROWS = 300


@pytest.fixture(scope="module")
def ext() -> types.ModuleType:
    """The compiled extension."""
    if shutil.which("c++") is None or cpp_extension.CUDA_HOME is None or not torch.cuda.is_available():
        pytest.skip("no C++ compiler, CUDA toolkit or GPU")
    patches = REPO / "vllm" / "patches"
    arch = "".join(map(str, torch.cuda.get_device_capability()))
    return cpp_extension.load(name="agx_ple_rows_test", sources=[str(patches / "ple_rows.cpp"),
                                                                 str(patches / "ple_rows_gpu.cu")],
                              extra_cflags=["-O2"],
                              extra_cuda_cflags=["-O2", f"-gencode=arch=compute_{arch},code=sm_{arch}"])


def _table(tmp_path: Path, shards: int, header: int) -> tuple[list[Path], list[int], bytes]:
    """Files of `shards` shards (two per file, each after `header` bytes of other data).

    Returns the files, the byte offset of each shard and all rows.
    """
    rows = os.urandom(shards * SHARD_ROWS * ROW_BYTES)
    paths: list[Path] = []
    bases: list[int] = []
    for f in range((shards + 1) // 2):
        path = tmp_path / f"shard{f}.bin"
        data = bytearray(os.urandom(header))
        for s in range(2 * f, min(shards, 2 * f + 2)):
            bases.append(len(data))
            data += rows[s * SHARD_ROWS * ROW_BYTES:(s + 1) * SHARD_ROWS * ROW_BYTES]
        path.write_bytes(bytes(data))
        paths.append(path)
    return paths, bases, rows


@pytest.mark.parametrize(("direct", "cached", "threads", "gil_rows"),
                         [(True, True, 4, 0), (True, False, 1, 256), (False, True, 3, 2)])
def test_read_rows(ext: types.ModuleType, tmp_path: Path, direct: bool, cached: bool, threads: int,
                   gil_rows: int) -> None:
    """Rows of three shards in two files (unaligned offsets), read twice (the second time from the cache)."""
    paths, bases, rows = _table(tmp_path, 3, 1000)
    opened = []
    for p in paths:
        fd = ext.open_direct(str(p)) if direct else os.open(p, os.O_RDONLY)
        if fd < 0:
            pytest.skip(f"no O_DIRECT on {tmp_path}")
        opened.append(fd)
    fds = torch.tensor([opened[s // 2] for s in range(3)], dtype=torch.int64)
    ids = torch.tensor([0, 1, 299, 300, 599, 600, 899, 450, 17, 17], dtype=torch.int64)
    slots = 7 if cached else 0
    cache = torch.zeros((slots, ROW_BYTES), dtype=torch.uint8)
    tags = torch.full((slots,), -1, dtype=torch.int64)
    table = ext.add_table(fds, torch.tensor(bases, dtype=torch.int64), SHARD_ROWS, 3 * SHARD_ROWS, ROW_BYTES, cache,
                          tags, direct)
    for attempt in range(2):
        out = torch.zeros((len(ids) + 2, ROW_BYTES), dtype=torch.uint8)
        misses = ext.read_rows(table, ids, out, threads, 2, gil_rows)
        for i, r in enumerate(ids.tolist()):
            assert bytes(out[i].tolist()) == rows[r * ROW_BYTES:(r + 1) * ROW_BYTES], (attempt, i, r)
        assert not out[len(ids):].any()
        if attempt == 0:
            assert misses == len(set(ids.tolist()))  # each distinct row read once
        elif cached:
            assert misses < len(ids)  # some rows from the cache (7 slots for 9 distinct rows)
    for fd in opened:
        os.close(fd)


def test_read_rows_out_of_range(ext: types.ModuleType, tmp_path: Path) -> None:
    paths, bases, _ = _table(tmp_path, 1, 0)
    fd = os.open(paths[0], os.O_RDONLY)
    empty = torch.zeros((0,), dtype=torch.int64)
    table = ext.add_table(torch.tensor([fd], dtype=torch.int64), torch.tensor(bases, dtype=torch.int64), SHARD_ROWS,
                          SHARD_ROWS - 1, ROW_BYTES, torch.zeros((0, ROW_BYTES), dtype=torch.uint8), empty, False)
    with pytest.raises(RuntimeError, match="out of range"):
        ext.read_rows(table, torch.tensor([SHARD_ROWS - 1], dtype=torch.int64),
                      torch.zeros((1, ROW_BYTES), dtype=torch.uint8), 1, 4, 0)
    os.close(fd)


def test_async_stage(ext: types.ModuleType, tmp_path: Path) -> None:
    """Rows posted and awaited by kernels, eagerly and replayed in a CUDA graph, for two planes of the table."""
    paths, bases, rows = _table(tmp_path, 3, 1000)
    fds = [os.open(p, os.O_RDONLY) for p in paths]
    fd_t = torch.tensor([fds[s // 2] for s in range(3)], dtype=torch.int64)
    base_t = torch.tensor(bases, dtype=torch.int64)
    empty_c, empty_t = torch.zeros((0, ROW_BYTES), dtype=torch.uint8), torch.zeros((0,), dtype=torch.int64)
    cache, tags = torch.zeros((5, ROW_BYTES), dtype=torch.uint8), torch.full((5,), -1, dtype=torch.int64)
    tables = [ext.add_table(fd_t, base_t, SHARD_ROWS, 3 * SHARD_ROWS, ROW_BYTES, empty_c, empty_t, False),
              ext.add_table(fd_t, base_t, SHARD_ROWS, 3 * SHARD_ROWS, ROW_BYTES, cache, tags, False)]
    stage = ext.add_stage(tables, 16, 4, 2, 50)
    ids = torch.zeros(8, dtype=torch.int64, device="cuda")
    outs = [torch.zeros(8 * ROW_BYTES, dtype=torch.uint8, device="cuda") for _ in tables]

    def step() -> None:
        ext.stage_post(stage, ids)
        torch.cuda._sleep(1000000)  # noqa: SLF001  (the layers before the PLE layer)
        ext.stage_wait(stage, outs)

    def check(values: list[int]) -> None:
        expected = b"".join(rows[r * ROW_BYTES:(r + 1) * ROW_BYTES] for r in values)
        for out in outs:
            assert bytes(out.cpu().tolist()) == expected

    for values in ([0, 1, 299, 300, 599, 600, 899, 17], [17, 17, 5, 450, 451, 2, 3, 4]):
        ids.copy_(torch.tensor(values))
        step()
        check(values)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for values in ([7, 8, 9, 10, 11, 12, 13, 14], [899, 0, 899, 0, 1, 2, 3, 4]):
        ids.copy_(torch.tensor(values))
        graph.replay()
        check(values)
    # a prefill chunk's rows: the wait kernel's blocks share the copy
    big = ext.add_stage(tables, 4096, 8, 64, 50)
    many = torch.randint(0, 3 * SHARD_ROWS, (3000,), dtype=torch.int64)
    big_outs = [torch.zeros(3000 * ROW_BYTES, dtype=torch.uint8, device="cuda") for _ in tables]
    ext.stage_post(big, many.cuda())
    ext.stage_wait(big, big_outs)
    expected = b"".join(rows[r * ROW_BYTES:(r + 1) * ROW_BYTES] for r in many.tolist())
    for out in big_outs:
        assert bytes(out.cpu().tolist()) == expected
    for fd in fds:
        os.close(fd)


def test_malloc_trim_thread() -> None:
    """agx_malloc_trim starts its thread only with VLLM_MALLOC_TRIM_INTERVAL, also in a forked child."""
    path = REPO / "agx_ai" / "vllm" / "patches" / "malloc_trim.py"
    code = (
        "import importlib.util, os, threading, time\n"
        f"spec = importlib.util.spec_from_file_location('agx_malloc_trim', {str(path)!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "names = lambda: [t.name for t in threading.enumerate()]\n"
        "print('parent', 'agx_malloc_trim' in names(), flush=True)\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    print('child', 'agx_malloc_trim' in names(), flush=True); os._exit(0)\n"
        "os.waitpid(pid, 0)\n"
    )
    for interval, expected in (("0.05", "True"), ("", "False")):
        env = {**os.environ, "VLLM_MALLOC_TRIM_INTERVAL": interval}
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
        assert out.split() == ["parent", expected, "child", expected]
    assert importlib.util.find_spec("ctypes") is not None
