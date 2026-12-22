#!/usr/bin/env python3
"""The original fault of a core dump whose SIGSEGV handler raised the signal again (as tvm_ffi's does in vLLM).

    sudo python3 agx_ai/benchmark/core_fault.py /var/lib/systemd/coredump/core.NAME.zst... > dev/faults.txt

``coredumpctl`` shows only the second signal (``SI_TKILL``) of such a dump. This prints the crashed thread's
registers, the signal frame that the kernel left on its stack (trap number, error code, fault address), the mappings
of the addresses, the memory that the registers point to, and the system calls of the other threads. It does not print
the environment or the arguments, but the memory may hold parts of e.g. prompts: do not commit the output. x86-64
only. Needs only Python's standard library and zstd, so that it runs with sudo outside of the virtual environment.
"""

from collections.abc import Sequence
from pathlib import Path
import struct
import subprocess
import sys
from typing import IO, NamedTuple

REGISTERS: Sequence[str] = [
    "r15", "r14", "r13", "r12", "rbp", "rbx", "r11", "r10", "r9", "r8", "rax", "rcx", "rdx", "rsi", "rdi",
    "orig_rax", "rip", "cs", "eflags", "rsp", "ss", "fs_base", "gs_base", "ds", "es", "fs", "gs",
]
FRAME: Sequence[str] = [
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "rdi", "rsi", "rbp", "rbx", "rdx", "rax", "rcx", "rsp",
    "rip", "eflags", "segments", "err", "trapno", "oldmask", "cr2",
]
NOT_ADDRESSES: set[str] = {"segments", "eflags", "orig_rax"}
PAGE_FAULT: int = 14
GENERAL_PROTECTION: int = 13
PT_LOAD: int = 1
PT_NOTE: int = 4
NT_PRSTATUS: int = 1
NT_FILE: int = 0x46494C45
CHUNK: int = 1 << 20
STACK: int = 1 << 16


class Segment(NamedTuple):
    """A program header of the dump."""

    kind: int
    flags: int
    offset: int
    address: int
    physical: int
    file_size: int
    size: int
    align: int


class Stream:
    """A forward-only reader of a dump, decompressed if it ends with .zst."""

    def __init__(self, path: str) -> None:
        """Open the dump."""
        self.process: subprocess.Popen[bytes] | None = None
        if path.endswith(".zst"):
            self.process = subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            assert self.process.stdout is not None
            self.file: IO[bytes] = self.process.stdout
        else:
            self.file = Path(path).open("rb")  # noqa: SIM115
        self.position: int = 0

    def read(self, n: int) -> bytes:
        """The next n bytes, or fewer at the end."""
        out = bytearray()
        while len(out) < n:
            chunk = self.file.read(min(CHUNK, n - len(out)))
            if not chunk:
                break
            out += chunk
        self.position += len(out)
        return bytes(out)

    def skip_to(self, position: int) -> None:
        """Read up to the position."""
        while self.position < position:
            if not self.read(min(CHUNK, position - self.position)):
                return

    def close(self) -> None:
        """Stop reading."""
        if self.process is not None:
            self.process.kill()
            self.process.wait()
        self.file.close()


class Core:
    """The headers and notes of a dump, and its memory on request."""

    def __init__(self, path: str) -> None:
        """Read the headers and the notes."""
        self.path: str = path
        stream = Stream(path)
        header = stream.read(64)
        if header[:4] != b"\x7fELF":
            raise ValueError(f"{path} is not an ELF file (or not readable)")
        stream.skip_to(struct.unpack_from("<Q", header, 32)[0])
        count = struct.unpack_from("<H", header, 56)[0]
        self.segments: list[Segment] = [Segment(*struct.unpack("<IIQQQQQQ", stream.read(56))) for _ in range(count)]
        self.threads: list[tuple[int, dict[str, int]]] = []
        self.files: list[tuple[int, int, int, str]] = []
        note = next(s for s in self.segments if s.kind == PT_NOTE)
        stream.skip_to(note.offset)
        self._notes(stream.read(note.file_size))
        stream.close()

    def _notes(self, data: bytes) -> None:
        position = 0
        while position + 12 <= len(data):
            name_size, size, kind = struct.unpack_from("<III", data, position)
            start = position + 12 + (name_size + 3 & ~3)
            note = data[start:start + size]
            position = start + (size + 3 & ~3)
            if kind == NT_PRSTATUS:
                registers: dict[str, int] = dict(zip(REGISTERS, struct.unpack_from("<27Q", note, 112), strict=True))
                self.threads.append((struct.unpack_from("<i", note, 32)[0], registers))
            elif kind == NT_FILE:
                count, page = struct.unpack_from("<QQ", note)
                names = note[16 + 24 * count:].split(b"\0")
                for i in range(count):
                    lo, hi, offset = struct.unpack_from("<QQQ", note, 16 + 24 * i)
                    self.files.append((lo, hi, offset * page, names[i].decode(errors="replace")))

    def where(self, address: int) -> str:
        """The mapping of an address, and its offset in the mapped file."""
        s = next((s for s in self.segments if s.kind == PT_LOAD and s.address <= address < s.address + s.size), None)
        if s is None:
            return "not mapped"
        rights = "".join(c if s.flags & bit else "-" for c, bit in (("r", 4), ("w", 2), ("x", 1)))
        file = next((f" {name}+{address - lo + offset:#x}" for lo, hi, offset, name in self.files
                     if lo <= address < hi), "")
        return f"[{s.address:#x}-{s.address + s.size:#x} {rights}]{file}"

    def memory(self, ranges: list[tuple[int, int]]) -> list[tuple[int, bytes]]:
        """The parts of the ranges (address, size) that are in the dump, by address."""
        parts = []
        for start, size in ranges:
            for s in self.segments:
                lo, hi = max(start, s.address), min(start + size, s.address + s.file_size)
                if s.kind == PT_LOAD and lo < hi:
                    parts.append((s.offset + lo - s.address, hi - lo, lo))
        stream, out = Stream(self.path), []
        for offset, size, address in sorted(parts):
            if offset < stream.position:  # overlaps with the previous one
                stream.close()
                stream = Stream(self.path)
            stream.skip_to(offset)
            out.append((address, stream.read(size)))
        stream.close()
        return sorted(out)

    def signal_frames(self) -> list[dict[str, int]]:
        """The registers and the fault in the signal frames on the crashed thread's stack, the newest first."""
        rsp = self.threads[0][1]["rsp"]
        frames = []
        for _, data in self.memory([(rsp - STACK, STACK)]):
            for i in range(0, len(data) - 8 * len(FRAME) + 1, 8):
                frame: dict[str, int] = dict(zip(FRAME, struct.unpack_from(f"<{len(FRAME)}Q", data, i), strict=True))
                user_code = frame["segments"] & 0xFFFF == 0x33
                if user_code and frame["trapno"] <= 32 and self.where(frame["rip"]) != "not mapped":
                    frames.append(frame)
        return frames


def describe(frame: dict[str, int]) -> str:
    """The kind of a fault in words."""
    err = frame["err"]
    if frame["trapno"] == PAGE_FAULT:
        return (f"page fault at {frame['cr2']:#x}: {'protected' if err & 1 else 'missing'} page, "
                f"{'instruction fetch' if err & 16 else 'write' if err & 2 else 'read'}")
    if frame["trapno"] == GENERAL_PROTECTION:
        return "general protection fault, e.g. an impossible (non-canonical) address: compare the registers with memory"
    return f"trap {frame['trapno']}"


def report(path: str) -> None:
    """Print the fault of a dump."""
    core = Core(path)
    print(f"==== {Path(path).name}")
    thread, registers = core.threads[0]
    frames = core.signal_frames()
    if not frames:
        print("No signal frame: the registers are those of the fault itself.")
    wanted = set()
    for title, values in [(f"crashed thread {thread}", registers), *((describe(f), f) for f in frames)]:
        print(title)
        for name, value in values.items():
            address = value > 0xFFFF and name not in NOT_ADDRESSES
            print(f"  {name:9} {value:#018x}" + (f" {core.where(value)}" if address else ""))
            if address and name not in {"rsp", "rip"}:
                wanted.add((value & ~15) - 64)
    for address, data in core.memory([(a, 192) for a in sorted(wanted) if a > 0]):
        print(f"memory at {address:#x}")
        for i in range(0, len(data) - 31, 32):
            print("  " + " ".join(f"{word:016x}" for word in struct.unpack_from("<4Q", data, i)))
    print("other threads (system call, -1: none)")
    for other, values in core.threads[1:]:
        call = struct.unpack("<q", struct.pack("<Q", values["orig_rax"]))[0]
        print(f"  {other} system call {call}, rip {values['rip']:#x} {core.where(values['rip'])}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for dump in sys.argv[1:]:
        report(dump)
