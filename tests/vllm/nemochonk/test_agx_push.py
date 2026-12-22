"""Tests of the choice of the push kernels (agx_ai/vllm/nemochonk/agx_push.py); check_push.py checks the kernels."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("torch")

import torch


@pytest.fixture
def agx_push(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The module with a stand-in for the image's library."""
    ampere = ModuleType("agx_ampere")
    for name in ("check", "library", "pointer", "stream"):
        setattr(ampere, name, lambda *_: None)
    monkeypatch.setitem(sys.modules, "vllm.models.mistral.mistral_large5.nvidia.agx_ampere", ampere)
    monkeypatch.delitem(sys.modules, "agx_ai.vllm.nemochonk.agx_push", raising=False)
    return importlib.import_module("agx_ai.vllm.nemochonk.agx_push")


@pytest.mark.parametrize(("shape", "dtype", "expected"), [
    ((3, 3072), torch.bfloat16, True),
    ((1, 768), torch.bfloat16, True),
    ((17, 3072), torch.bfloat16, False),  # a prompt chunk
    ((3, 3072), torch.float32, False),
    ((3, 3), torch.bfloat16, False),  # not in vectors of 16 bytes
    ((3072,), torch.bfloat16, False),
])
def test_reducible(agx_push: Any, shape: tuple[int, ...], dtype: torch.dtype, *, expected: bool) -> None:
    assert agx_push.reducible(shape, dtype) == expected


@pytest.mark.parametrize(("shape", "dtype", "dim", "expected"), [
    ((4, 131072), torch.float32, -1, True),
    ((1, 16384), torch.float32, 1, True),
    ((5, 131072), torch.float32, -1, False),  # more than a slot of the inbox
    ((4, 131072), torch.float32, 0, False),
    ((8192, 2048), torch.int32, 0, False),  # the indexer's positions
])
def test_gatherable(agx_push: Any, shape: tuple[int, ...], dtype: torch.dtype, dim: int, *, expected: bool) -> None:
    assert agx_push.gatherable(shape, dtype, dim) == expected


@pytest.mark.parametrize(("value", "world", "custom"), [
    ("0", 2, SimpleNamespace(disabled=False)),
    ("1", 4, SimpleNamespace(disabled=False)),
    ("1", 2, SimpleNamespace(disabled=True)),
    ("1", 1, None),
])
def test_not_installed(agx_push: Any, monkeypatch: pytest.MonkeyPatch, value: str, world: int, custom: Any) -> None:
    monkeypatch.setenv("NEMOCHONK_PUSH", value)
    communicator = SimpleNamespace(ca_comm=custom, world_size=world, all_reduce="original")
    assert agx_push.install(communicator) is None
    assert communicator.all_reduce == "original"
    assert agx_push.install(None) is None  # one GPU
