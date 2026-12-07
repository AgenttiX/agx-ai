"""Tests of the rewrite of Triton's LLVM IR for Intel GPUs without the SPIR-V bfloat16 type (agx_ai/vllm/intel)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import types

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "triton_bf16", Path(__file__).parents[1] / "agx_ai" / "vllm" / "intel" / "triton_bf16.py")
assert _SPEC is not None
assert _SPEC.loader is not None
triton_bf16: types.ModuleType = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(triton_bf16)


@pytest.mark.parametrize(("before", "after"), [
    # The layout conversion through shared memory of Qwen4's hyper-connection kernel
    ("%49 = bitcast i32 %48 to <2 x bfloat>", "%49 = bitcast i32 %48 to <2 x i16>"),
    ("store <4 x bfloat> %116, ptr addrspace(3) %115, align 8", "store <4 x i16> %116, ptr addrspace(3) %115, align 8"),
    # Typed constants: decimal and hexadecimal, negative values as signed i16
    ("store bfloat 0xR3F80, ptr %p", "store i16 16256, ptr %p"),
    ("<2 x bfloat> <bfloat 0.000000e+00, bfloat -1.000000e+00>", "<2 x i16> <i16 0, i16 -16512>"),
    # Untyped phi constants and the fast-math flags that integer phis and selects cannot have
    ("%89 = phi bfloat [ %76, %.thread ], [ 0.000000e+00, %70 ]", "%89 = phi i16 [ %76, %.thread ], [ 0, %70 ]"),
    ("%9 = phi nnan bfloat [ 1.000000e+00, %a ], [ %x, %b ]", "%9 = phi i16 [ 16256, %a ], [ %x, %b ]"),
    ("%3 = select nnan i1 %c, bfloat %a, bfloat 2.000000e+00", "%3 = select i1 %c, i16 %a, i16 16384"),
    # Other IR is unchanged
    ("%5 = fadd nnan float %a, 1.000000e+00", "%5 = fadd nnan float %a, 1.000000e+00"),
])
def test_rewrite_llir(before: str, after: str) -> None:
    assert triton_bf16.rewrite_llir(before) == after


def test_inexact_constant() -> None:
    with pytest.raises(ValueError, match="not exact"):
        triton_bf16.rewrite_llir("store bfloat 1.000001e+00, ptr %p")
