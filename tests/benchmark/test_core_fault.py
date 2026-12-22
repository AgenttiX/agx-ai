"""Tests of agx_ai.benchmark.core_fault with a small synthetic dump."""

from pathlib import Path
import struct

import pytest

from agx_ai.benchmark import core_fault

STACK: int = 0x7000_0000_0000
CODE: int = 0x5000_0000_0000
RSP: int = STACK + 0xF00


def note(kind: int, data: bytes) -> bytes:
    """An ELF note of the name CORE."""
    return struct.pack("<III", 5, len(data), kind) + b"CORE\0\0\0\0" + data + b"\0" * (-len(data) % 4)


def write_core(path: Path, trapno: int, err: int, cr2: int) -> str:
    """Write a dump of one thread with a signal frame at STACK + 0x400."""
    registers = dict.fromkeys(core_fault.REGISTERS, 0) | {"rsp": RSP, "rip": CODE + 0x10}
    status = bytearray(336)
    struct.pack_into("<i", status, 32, 42)
    struct.pack_into("<27Q", status, 112, *registers.values())
    files = struct.pack("<QQQQQ", 1, 4096, CODE, CODE + 0x1000, 2) + b"/lib/x.so\0"
    notes = note(core_fault.NT_PRSTATUS, bytes(status)) + note(core_fault.NT_FILE, files)
    frame = dict.fromkeys(core_fault.FRAME, 0) | {
        "rip": CODE + 0x10, "rsp": RSP, "segments": 0x2B000000000033, "trapno": trapno, "err": err, "cr2": cr2}
    stack = bytearray(0x1000)
    struct.pack_into(f"<{len(frame)}Q", stack, 0x400, *frame.values())
    start = 64 + 3 * 56
    header = bytearray(64)
    header[:4] = b"\x7fELF"
    struct.pack_into("<Q", header, 32, 64)
    struct.pack_into("<H", header, 56, 3)
    segments = (struct.pack("<IIQQQQQQ", core_fault.PT_NOTE, 0, start, 0, 0, len(notes), 0, 4)
                + struct.pack("<IIQQQQQQ", core_fault.PT_LOAD, 5, start + len(notes), CODE, 0, 0, 0x1000, 4096)
                + struct.pack("<IIQQQQQQ", core_fault.PT_LOAD, 6, start + len(notes), STACK, 0, 0x1000, 0x1000, 4096))
    path.write_bytes(bytes(header) + segments + notes + bytes(stack))
    return str(path)


@pytest.mark.parametrize(("trapno", "err", "cr2", "text"), [
    (14, 6, 0x1234, "page fault at 0x1234: missing page, write"),
    (14, 5, 0x1234, "page fault at 0x1234: protected page, read"),
    (13, 0, 0, "general protection fault"),
])
def test_report(tmp_path: Path, capsys: pytest.CaptureFixture[str], trapno: int, err: int, cr2: int, text: str) -> None:
    """The fault is found in the signal frame, and the code address in the mapped file."""
    core_fault.report(write_core(tmp_path / "core", trapno, err, cr2))
    out = capsys.readouterr().out
    assert "crashed thread 42" in out
    assert text in out
    assert "/lib/x.so+0x2010" in out


def test_not_a_dump(tmp_path: Path) -> None:
    """Another file is refused."""
    path = tmp_path / "core"
    path.write_bytes(b"x" * 100)
    with pytest.raises(ValueError, match="not an ELF"):
        core_fault.Core(str(path))
