"""Tests of agx_ai/vllm/patches."""

from collections.abc import Sequence
import hashlib
import os
from pathlib import Path
import shutil

import pytest

REPO: Path = Path(__file__).parents[3]


def kernel_dir(modules: Sequence[str], sources: Sequence[str], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A directory with these modules of agx_ai/vllm/patches next to their kernel sources of vllm/patches.

    With $AGX_KERNEL_CACHE (agx_ai.vllm.kernel_tests), it is named after the contents of the files: PyTorch's extension
    loader compiles them again only if their path or time has changed.
    """
    paths = [REPO / "agx_ai" / "vllm" / "patches" / f for f in modules]
    paths += [REPO / "vllm" / "patches" / f for f in sources]
    cache = os.environ.get("AGX_KERNEL_CACHE")
    if not cache:
        work = tmp_path_factory.mktemp("kernels")
    else:
        digest = hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in paths)).hexdigest()
        work = Path(cache) / "sources" / digest[:16]
        work.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if not (work / path.name).exists():
            shutil.copy(path, work)
    return work
