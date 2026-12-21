# SPDX-License-Identifier: Apache-2.0
"""agx-ai: Triton's bf16 kernels on GPUs whose driver rejects the SPIR-V bfloat16 type (Meteor Lake's Xe-LPG).

Triton (Intel backend) emulates bf16 arithmetic in fp32 and converts with integer bit operations, but some lowerings
still move bf16 data as LLVM ``bfloat`` values, e.g. a layout conversion through shared memory
(``bitcast i32 to <2 x bfloat>``, ``store <4 x bfloat>``). The SPIR-V translator then needs SPV_KHR_bfloat16, which
the driver of Meteor Lake's iGPU disables: the module is rejected at load time and the process exits
("Invalid SPIR-V module: input SPIR-V module uses extension 'SPV_KHR_bfloat16'"), e.g. in Qwen4-35B-A3B's
hyper-connection kernels.

``install()`` adds a compile stage hook that rewrites ``bfloat`` to ``i16`` in the LLVM IR before the SPIR-V
translation. Data moves (loads, stores, bitcasts, shuffles, selects) keep their bits; any bf16 arithmetic left
would become invalid integer IR and fail to compile instead of computing wrong values. The hook also builds every
kernel for buffers larger than 4 GiB (LARGE_BUFFERS). The hook's key is part of Triton's cache key, so kernels cached
without it are recompiled.
"""

from __future__ import annotations

import os
import re
import struct
from typing import Any

_BFLOAT = re.compile(r"\bbfloat\b")
# A bfloat literal: LLVM prints exact decimals (1.000000e+00) or the bits (0xR3F80).
_LITERAL = r"0xR[0-9A-Fa-f]{4}|[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|[-+]?(?:inf|nan)"
_BF16_CONST = re.compile(rf"\bbfloat(\s+)({_LITERAL})(?![\w.])")
# A scalar bfloat phi: its incoming values have no type prefix ("phi bfloat [ %a, %bb0 ], [ 0.000000e+00, %bb1 ]").
_PHI = re.compile(r"(=\s*phi\s+)(?:[a-z]+\s+)*(bfloat\s[^\n]*)")
# Fast-math flags, invalid on the i16 phis and selects (the flags of the remaining float ops stay).
_FMF = r"(?:(?:nnan|ninf|nsz|arcp|contract|afn|reassoc|fast)\s+)+"
_SELECT = re.compile(rf"(=\s*select\s+){_FMF}(?=[^\n]*\bbfloat\b)")
_PHI_CONST = re.compile(rf"\[\s*({_LITERAL})\s*,")


def _bits(literal: str) -> int:
    """The bf16 bits of an LLVM bfloat literal (as a signed i16, LLVM's integer syntax)."""
    if literal.startswith("0xR"):
        bits = int(literal[3:], 16)
    else:
        f32 = struct.unpack("<I", struct.pack("<f", float(literal)))[0]
        if f32 & 0xFFFF and literal.lstrip("+-").lower() != "nan":
            raise ValueError(f"bfloat constant {literal} is not exact in bf16")
        bits = f32 >> 16
    return bits - 0x10000 if bits >= 0x8000 else bits


def _phi(m: re.Match[str]) -> str:
    """A bfloat phi with its incoming constants (untyped in LLVM's syntax) as i16."""
    return m.group(1) + _PHI_CONST.sub(lambda c: f"[ {_bits(c.group(1))},", m.group(2))  # without its flags


def rewrite_llir(llir: str) -> str:
    """LLVM IR text with the bfloat type and constants replaced by i16 (the same bits)."""
    if "bfloat" not in llir:
        return llir
    llir = _PHI.sub(_phi, llir)
    llir = _SELECT.sub(r"\1", llir)
    llir = _BF16_CONST.sub(lambda m: f"i16{m.group(1)}{_bits(m.group(2))}", llir)
    return _BFLOAT.sub("i16", llir)


# The driver's compiler assumes by default that no buffer is larger than 4 GiB and addresses a pointer argument as a
# 32-bit offset from the start of its allocation. PyTorch's caching allocator gives one allocation to the KV cache
# (more than 4 GiB from ~550k tokens of Qwen4-35B-A3B on), and a tensor placed in the allocator's 2 MiB tail of it,
# or the cache's own blocks above 4 GiB, were then silently not written (hc_silu: all zeros; the model's output
# garbage; vllm-l14/changelog.md#1048576-tokens-2026-12-21). VLLM_XPU_LARGE_BUFFERS=0: the driver's default.
LARGE_BUFFERS = os.environ.get("VLLM_XPU_LARGE_BUFFERS", "1") == "1"
LARGE_BUFFER_FLAG = "-cl-intel-greater-than-4GB-buffer-required"


def _with_large_buffers(make_spv: Any) -> Any:
    """The spv stage with the flag for buffers above 4 GiB added to the driver's build flags."""

    def stage(src: Any, metadata: dict[str, Any]) -> Any:
        spirv = make_spv(src, metadata)
        metadata["build_flags"] = f"{metadata.get('build_flags', '')} {LARGE_BUFFER_FLAG}".strip()
        return spirv

    return stage


def _hook(*args: Any) -> Any:
    """Triton's add_stages_inspection_hook: the cache key without arguments, else wraps the llir and spv stages."""
    if not args:
        # Triton's disk cache keys on the first value only (compiler.py), so the flag is part of it.
        return ("agx_bf16_as_i16_4gb" if LARGE_BUFFERS else "agx_bf16_as_i16"), "1"
    stages = args[1]
    make_llir = stages["llir"]
    stages["llir"] = lambda src, metadata: rewrite_llir(make_llir(src, metadata))
    if LARGE_BUFFERS:
        stages["spv"] = _with_large_buffers(stages["spv"])
    return None


def install() -> None:
    """Install the hook (once; keeps no other hook, as the vllm-intel image sets none)."""
    from triton import knobs  # noqa: PLC0415  (only in the image)

    hook = knobs.runtime.add_stages_inspection_hook
    if hook is not None and hook is not _hook:
        raise RuntimeError(f"another Triton stages hook is installed: {hook}")
    knobs.runtime.add_stages_inspection_hook = _hook  # pyrefly: ignore[bad-assignment]  (the hook protocol is stricter than *args)
