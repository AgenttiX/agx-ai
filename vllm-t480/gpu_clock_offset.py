#!/usr/bin/env python3
"""Show or set the clock offsets of the NVIDIA GPU through NVML, without an X server (gpu-undervolt.md).

Needs only Python's standard library and the NVIDIA driver. Showing the offsets works for every user, setting them
needs root. The driver forgets them when it is unloaded, at the latest at a reboot.

Examples:
    python3 vllm-t480/gpu_clock_offset.py                     # show the offsets and the clocks
    sudo python3 vllm-t480/gpu_clock_offset.py --core 50      # core clock +50 MHz at each voltage
    sudo python3 vllm-t480/gpu_clock_offset.py --core 0 --memory 0  # back to the defaults
"""

from __future__ import annotations

import argparse
import ctypes
import sys

# The highest offsets that are accepted without --force. The driver itself takes far more (the MX150: 1200 and 2000).
MAX_CORE = 200
MAX_MEMORY = 400
CLOCK_GRAPHICS = 0
CLOCK_MEMORY = 2


class Nvml:
    """The few NVML functions needed here, for one GPU."""

    def __init__(self, index: int) -> None:
        self.lib: ctypes.CDLL = ctypes.CDLL("libnvidia-ml.so.1")
        self.lib.nvmlErrorString.restype = ctypes.c_char_p
        self.device: ctypes.c_void_p = ctypes.c_void_p()
        self.check("nvmlInit_v2", self.lib.nvmlInit_v2())
        self.check("nvmlDeviceGetHandleByIndex_v2",
                   self.lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(self.device)))

    def check(self, name: str, code: int) -> None:
        """Exit with NVML's message if a call failed."""
        if code != 0:
            raise SystemExit(f"{name}: {self.lib.nvmlErrorString(code).decode()}")

    def offset(self, clock: str) -> int:
        """The current offset in MHz of the clock Gpc (core) or Mem."""
        value = ctypes.c_int()
        name = f"nvmlDeviceGet{clock}ClkVfOffset"
        self.check(name, getattr(self.lib, name)(self.device, ctypes.byref(value)))
        return value.value

    def offset_range(self, clock: str) -> tuple[int, int]:
        """The lowest and the highest offset that the driver accepts."""
        low, high = ctypes.c_int(), ctypes.c_int()
        name = f"nvmlDeviceGet{clock}ClkMinMaxVfOffset"
        self.check(name, getattr(self.lib, name)(self.device, ctypes.byref(low), ctypes.byref(high)))
        return low.value, high.value

    def set_offset(self, clock: str, value: int) -> None:
        """Set the offset of the clock Gpc (core) or Mem."""
        name = f"nvmlDeviceSet{clock}ClkVfOffset"
        self.check(name, getattr(self.lib, name)(self.device, ctypes.c_int(value)))

    def clock_mhz(self, kind: int) -> int:
        """The present clock in MHz."""
        value = ctypes.c_uint()
        self.check("nvmlDeviceGetClockInfo",
                   self.lib.nvmlDeviceGetClockInfo(self.device, ctypes.c_int(kind), ctypes.byref(value)))
        return value.value

    def show(self) -> None:
        """Print the offsets, their ranges and the present clocks."""
        for label, clock, kind in (("core", "Gpc", CLOCK_GRAPHICS), ("memory", "Mem", CLOCK_MEMORY)):
            low, high = self.offset_range(clock)
            print(f"{label}: offset {self.offset(clock):+d} (the driver accepts {low} to {high}), "
                  f"now at {self.clock_mhz(kind)} MHz")


def main() -> int:
    """Set the given offsets, then show all of them."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", type=int, default=0, help="index of the GPU (default 0)")
    parser.add_argument("--core", type=int, help="offset of the core clock in MHz")
    parser.add_argument("--memory", type=int, help="offset of the memory clock, in NVML's units")
    parser.add_argument("--force", action="store_true",
                        help=f"accept offsets above {MAX_CORE} (core) and {MAX_MEMORY} (memory)")
    args = parser.parse_args()
    for name, value, limit in (("--core", args.core, MAX_CORE), ("--memory", args.memory, MAX_MEMORY)):
        if value is not None and value > limit and not args.force:
            parser.error(f"{name} {value} is above {limit}; give --force if this is intended")
    nvml = Nvml(args.gpu)
    if args.core is not None:
        nvml.set_offset("Gpc", args.core)
    if args.memory is not None:
        nvml.set_offset("Mem", args.memory)
    nvml.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
