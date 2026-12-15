"""Information about this computer, printed by ``uv run agx-ai info``.

This includes the hostname to be used in this repository (see :mod:`agx_ai.utils.hostname`), the default
configuration of ``agx-ai start``, the OS and the kernel, the CPU, the RAM with its type and speed, and whether the
kernel and the GPU drivers allow profiling (``kernel.perf_event_paranoid``, ``RmProfilingAdminOnly`` of the NVIDIA
driver and ``dev.xe.observation_paranoid`` of the Intel xe driver, on Linux), and whether the packages of the
profiling tools are installed (see :mod:`agx_ai.utils.packages`).

Works on Linux and Windows. The Windows code paths have not been tested yet (see the TODO comments).
"""

from collections import Counter
import ctypes
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys

from agx_ai.utils import packages
from agx_ai.utils.hostname import repo_hostname

PERF_EVENT_PARANOID: Path = Path("/proc/sys/kernel/perf_event_paranoid")
#: The command that allows the profilers (e.g. perf, Nsight Systems and the CPU part of the torch profiler) to read
#: the performance counters of the user's own processes (1) and of the whole system (0), including the uncore
#: counters, e.g. the memory controller's DRAM traffic (``perf stat -a -e uncore_imc/data_reads/``)
PERF_COMMAND: str = "sudo sysctl kernel.perf_event_paranoid=0"
#: The highest value of ``kernel.perf_event_paranoid`` that needs no advice
PERF_EVENT_PARANOID_MAX: int = 0
NVIDIA_PARAMS: Path = Path("/proc/driver/nvidia/params")
#: The command that allows the users to read the GPU performance counters (e.g. Nsight Compute and the CUPTI of the
#: torch profiler). It takes effect when the nvidia kernel module is loaded again, i.e. after a reboot.
NVIDIA_PROFILING_COMMAND: str = (
    "echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf"
)
XE_OBSERVATION_PARANOID: Path = Path("/proc/sys/dev/xe/observation_paranoid")
#: The command that allows the users to read the hardware counters of Intel GPUs with the xe driver (the OA metrics of
#: e.g. unitrace and VTune: busy and stalled compute units, memory bandwidth). It lasts until the next reboot, and it
#: also lets the user's programs observe the GPU work of the other programs.
XE_PROFILING_COMMAND: str = "sudo sysctl dev.xe.observation_paranoid=0"


def os_name() -> str:
    """The name and version of the OS, as in ``lsb_release -d``, e.g. "Ubuntu 26.04 LTS" or "Windows 11 (Home)"."""
    if sys.platform == "win32":
        # TODO: test on Windows. platform.release() gives "11" on Windows 11 only with Python >= 3.12.
        edition = platform.win32_edition()
        return f"Windows {platform.release()}" + (f" ({edition})" if edition else "")
    try:
        release = platform.freedesktop_os_release()
    except OSError:
        return platform.platform(terse=True)
    return release.get("PRETTY_NAME") or release.get("NAME") or platform.system()


def kernel_version() -> str:
    """The version of the kernel, e.g. "7.0.0-48-generic" on Linux and "10.0.26100" on Windows."""
    if sys.platform == "win32":
        # TODO: test on Windows. platform.version() gives the build number, e.g. "10.0.26100".
        return platform.version()
    return platform.release()


def cpu_model() -> str | None:
    """The model name of the CPU, or None if unknown."""
    if sys.platform == "win32":
        # TODO: test on Windows. platform.processor() gives only e.g. "Intel64 Family 6 Model 154 Stepping 3,
        # GenuineIntel", so the marketing name is read from the registry.
        import winreg  # noqa: PLC0415  (Windows only)

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            return platform.processor() or None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def ram_gib() -> float | None:
    """The total RAM visible to the OS in GiB, or None if unknown."""
    if sys.platform == "win32":
        return _windows_ram_gib()
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1024**2
    except (OSError, ValueError, IndexError):
        pass
    return None


class _MemoryStatusEx(ctypes.Structure):
    """The MEMORYSTATUSEX structure of the Windows API."""

    _fields_ = (
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    )


def _windows_ram_gib() -> float | None:
    """The total RAM in GiB on Windows (GlobalMemoryStatusEx), or None if unknown."""
    # TODO: test on Windows.
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    windll = getattr(ctypes, "windll", None)
    if windll is None or not windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullTotalPhys / 1024**3


def memory_device_properties() -> dict[str, str]:
    """The udev properties of the memory modules (``MEMORY_DEVICE_*``), or an empty dict if not available.

    systemd's udev reads the SMBIOS tables at boot (``dmi_memory_id``) and stores the memory modules in its database,
    which any user can read, whereas ``dmidecode`` and ``/sys/firmware/dmi/entries`` need root.
    """
    try:
        out = subprocess.run(
            ["udevadm", "info", "--query=property", "/sys/devices/virtual/dmi/id"],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    props = {}
    for line in out.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.startswith("MEMORY_DEVICE_"):
            props[key] = value
    return props


def ram_modules(props: dict[str, str]) -> str | None:
    """A summary of the installed memory modules, e.g. "8 x 16 GiB DDR4, 2666 MT/s", or None if unknown.

    Modules of the same size, type and speed are grouped. If the configured speed differs from the rated speed of the
    module (e.g. XMP/EXPO not enabled), the rated speed is shown as well. Serial numbers are left out, as the output may
    end up in this public repository.
    """
    modules: Counter[tuple[int, str, str, str]] = Counter()
    for key, size in props.items():
        match = re.fullmatch(r"MEMORY_DEVICE_(\d+)_SIZE", key)
        if not match or not size.isdigit() or int(size) == 0:
            continue
        prefix = f"MEMORY_DEVICE_{match[1]}_"
        mem_type = props.get(prefix + "TYPE", "")
        configured = props.get(prefix + "CONFIGURED_SPEED_MTS", "")
        rated = props.get(prefix + "SPEED_MTS", "")
        modules[int(size), mem_type, configured, rated] += 1
    if not modules:
        return None
    groups = []
    for (size, mem_type, configured, rated), count in sorted(modules.items(), reverse=True):
        text = f"{count} x {size / 1024**3:g} GiB"
        if mem_type:
            text += f" {mem_type}"
        speed = configured or rated
        if speed:
            text += f", {speed} MT/s"
            if rated and configured and rated != configured:
                text += f" (rated {rated} MT/s)"
        groups.append(text)
    return "; ".join(groups)


def ram_modules_info() -> str | None:
    """A summary of the installed memory modules of this computer, or None if unknown."""
    if sys.platform == "win32":
        # TODO: implement on Windows. Win32_PhysicalMemory can be read without admin rights, e.g. with
        # powershell -NoProfile -Command "Get-CimInstance Win32_PhysicalMemory |
        #   Select-Object Capacity, SMBIOSMemoryType, Speed, ConfiguredClockSpeed | ConvertTo-Json"
        # (SMBIOSMemoryType: 26 = DDR4, 34 = DDR5, 30 = LPDDR4, 35 = LPDDR5; the speeds are in MT/s.)
        return None
    return ram_modules(memory_device_properties())


def perf_event_paranoid() -> int | None:
    """The value of ``kernel.perf_event_paranoid``, or None if not on Linux or not readable.

    TODO: Windows has no equivalent setting, but the hardware counters of profilers such as Intel VTune, AMD uProf and
    Nsight Systems may need the profiler's driver or an administrator shell. Check what they need and advise on it.
    """
    try:
        return int(PERF_EVENT_PARANOID.read_text().strip())
    except (OSError, ValueError):
        return None


def perf_advice(value: int | None, agent: str | None) -> list[str]:
    """What to do before profiling, given ``kernel.perf_event_paranoid`` and the ``AI_AGENT`` environment variable.

    Values above 1 deny the performance counters to the profilers of an unprivileged user, and 1 still denies the
    system-wide and uncore counters (e.g. the memory controller's), which ``perf stat -a`` needs.
    """
    if value is None or value <= PERF_EVENT_PARANOID_MAX:
        return []
    if agent:
        return [
            f"AI agent ({agent}): kernel.perf_event_paranoid is {value}. Before starting any profiling work that may "
            f"need it, run `{PERF_COMMAND}`. If you do not have the permissions to run it, ask the user to run it.",
        ]
    return [f"kernel.perf_event_paranoid is {value}: run `{PERF_COMMAND}` before any profiling work."]


def nvidia_profiling_admin_only() -> int | None:
    """The value of ``RmProfilingAdminOnly`` of the NVIDIA driver, or None if there is no NVIDIA driver on Linux.

    TODO: on Windows, the same setting is "Manage GPU Performance Counters" in the Developer settings of the NVIDIA
    Control Panel (or the RmProfilingAdminOnly value in the registry). Check it there as well.
    """
    try:
        text = NVIDIA_PARAMS.read_text()
    except OSError:
        return None
    match = re.search(r"^RmProfilingAdminOnly:\s*(\d+)", text, re.MULTILINE)
    return int(match[1]) if match else None


def nvidia_profiling_advice(value: int | None, agent: str | None) -> list[str]:
    """What to do if the GPU performance counters are restricted to the administrators."""
    if not value:
        return []
    if agent:
        return [
            f"AI agent ({agent}): RmProfilingAdminOnly of the NVIDIA driver is {value}, so the GPU performance "
            f"counters (e.g. Nsight Compute) need root. Before any GPU profiling work that needs them, ask the user "
            f"to run `{NVIDIA_PROFILING_COMMAND}` and to reboot.",
        ]
    return [f"RmProfilingAdminOnly of the NVIDIA driver is {value}: run `{NVIDIA_PROFILING_COMMAND}` and reboot "
            "before any GPU profiling work that needs the performance counters."]


def xe_observation_paranoid() -> int | None:
    """The value of ``dev.xe.observation_paranoid``, or None if there is no Intel xe driver on Linux."""
    try:
        return int(XE_OBSERVATION_PARANOID.read_text().strip())
    except (OSError, ValueError):
        return None


def xe_profiling_advice(value: int | None, agent: str | None) -> list[str]:
    """What to do if the hardware counters of the Intel GPU (xe driver) are restricted to root."""
    if not value:
        return []
    if agent:
        return [
            f"AI agent ({agent}): dev.xe.observation_paranoid is {value}, so the hardware counters of the Intel GPU "
            f"(e.g. the metrics of unitrace and VTune) need root. Before any GPU profiling work that needs them, ask "
            f"the user to run `{XE_PROFILING_COMMAND}` (it lasts until the next reboot).",
        ]
    return [f"dev.xe.observation_paranoid is {value}: run `{XE_PROFILING_COMMAND}` before any GPU profiling work that "
            "needs the hardware counters (it lasts until the next reboot)."]


def collect(default_config: str | None) -> list[tuple[str, str]]:
    """The information as (label, value) pairs."""
    ram = ram_gib()
    paranoid = perf_event_paranoid()
    rows = [
        ("Hostname", socket.gethostname()),
        ("Repository hostname", repo_hostname() or "censored"),
        ("Default configuration", default_config or "none"),
        ("OS", os_name()),
        ("Kernel", kernel_version()),
        ("Architecture", platform.machine()),
        ("CPU", cpu_model() or "unknown"),
        ("CPU threads", str(os.cpu_count() or "unknown")),
        ("RAM", f"{ram:.1f} GiB" if ram is not None else "unknown"),
        ("RAM modules", ram_modules_info() or "unknown"),
    ]
    if paranoid is not None:
        rows.append(("perf_event_paranoid", str(paranoid)))
    admin_only = nvidia_profiling_admin_only()
    if admin_only is not None:
        rows.append(("RmProfilingAdminOnly", str(admin_only)))
    observation = xe_observation_paranoid()
    if observation is not None:
        rows.append(("xe observation_paranoid", str(observation)))
    return rows


def print_info(default_config: str | None) -> None:
    """Print the information and the advice on profiling."""
    rows = collect(default_config)
    missing = None
    if packages.has_dpkg():
        installed, missing = packages.check_packages()
        rows.append(("Installed packages", ", ".join(installed) or "none"))
        rows.append(("Missing packages", ", ".join(missing) or "none"))
    width = max(len(label) for label, _ in rows) + 1
    for label, value in rows:
        print(f"{label + ':':<{width}} {value}")
    agent = os.environ.get("AI_AGENT")
    advice = [
        *perf_advice(perf_event_paranoid(), agent),
        *nvidia_profiling_advice(nvidia_profiling_admin_only(), agent),
        *xe_profiling_advice(xe_observation_paranoid(), agent),
        *packages.package_advice(missing or [], agent),
    ]
    for line in advice:
        print()
        print(line)
