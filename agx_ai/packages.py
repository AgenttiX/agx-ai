"""Check whether the apt packages of the profiling and debugging tools are installed.

``uv run agx-ai info`` prints the installed ones with their versions (so that e.g. AI agents know which tools are
available) and the missing ones with the command to install them. Only Debian-based systems (with
``dpkg-query``) are checked; elsewhere nothing is reported as missing.
"""

from pathlib import Path
import platform
import re
import shutil
import subprocess

#: The package of perf: Debian's linux-perf, or Ubuntu's package of the tools of the running kernel
PERF_PACKAGE = f"linux-perf|linux-tools-{platform.release()}"
#: The packages needed on every computer. "a|b" means that either a or b is enough.
PACKAGES: tuple[str, ...] = ("bpftrace", "gdb", "heaptrack", "likwid", PERF_PACKAGE, "linux-tools-common")
#: The packages needed on computers with an NVIDIA GPU. A trailing "*" matches any version, e.g.
#: nsight-compute-2026.2.1.
NVIDIA_PACKAGES: tuple[str, ...] = ("nsight-compute-*", "cuda-sanitizer-*")


def has_dpkg() -> bool:
    """Whether the packages can be checked (a Debian-based system)."""
    return shutil.which("dpkg-query") is not None


def has_nvidia_gpu() -> bool:
    """Whether the computer has an NVIDIA GPU with its driver loaded."""
    return shutil.which("nvidia-smi") is not None or Path("/proc/driver/nvidia").is_dir()


def installed_versions(pattern: str) -> list[tuple[str, str]]:
    """The installed packages matching a name or a pattern such as ``nsight-compute-*``, as (name, version) pairs."""
    try:
        out = subprocess.run(
            ["dpkg-query", "-W", "-f", "${db:Status-Abbrev}\\t${Package}\\t${Version}\\n", pattern],
            check=False, capture_output=True, text=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in out.splitlines():
        status, _, rest = line.partition("\t")
        name, _, version = rest.partition("\t")
        # The first letter is the wanted state (e.g. "i" install, "h" hold) and the second the current state:
        # "ii" and "hi" (held) are installed, whereas e.g. "un" is not installed and "rc" is removed with its
        # configuration left.
        if status[1:2] == "i" and name:
            found.append((name, version))
    return sorted(found, key=lambda nv: _version_key(nv[0]))


def installed_alternatives(requirement: str) -> list[tuple[str, str]]:
    """The installed packages of a requirement whose alternatives are separated by "|", e.g. ``a|b-*``."""
    return [found for pattern in requirement.split("|") for found in installed_versions(pattern)]


def is_installed(pattern: str) -> bool:
    """Whether a package (or any package matching a pattern such as ``nsight-compute-*``) is installed."""
    return bool(installed_alternatives(pattern))


def _version_key(name: str) -> tuple[int, ...]:
    """A sort key for the version numbers in a package name, e.g. (13, 3) for cuda-sanitizer-13-3."""
    return tuple(int(n) for n in re.findall(r"\d+", name))


def _apt_has(name: str) -> bool:
    """Whether a package of this name is in the apt sources."""
    try:
        out = subprocess.run(
            ["apt-cache", "pkgnames", name], check=False, capture_output=True, text=True, timeout=30
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return name in out.split()


def install_name(pattern: str) -> str:
    """The package to install for a pattern: the newest available version for ``name-*``, else the pattern itself.

    The versioned packages start with a digit after the prefix, which leaves out e.g. ``nsight-compute-target``.
    Of the alternatives ``a|b``, the first one in the apt sources is chosen (the first one if none is).
    """
    if "|" in pattern:
        alternatives = pattern.split("|")
        return next((name for name in alternatives if _apt_has(name)), alternatives[0])
    if not pattern.endswith("*"):
        return pattern
    prefix = pattern[:-1]
    try:
        out = subprocess.run(
            ["apt-cache", "pkgnames", prefix], check=False, capture_output=True, text=True, timeout=30
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return pattern
    candidates = [name for name in out.split() if name.startswith(prefix) and name[len(prefix):][:1].isdigit()]
    return max(candidates, key=_version_key) if candidates else pattern


def required_packages(nvidia: bool | None = None) -> tuple[str, ...]:
    """The packages (or patterns) that this computer should have."""
    if nvidia is None:
        nvidia = has_nvidia_gpu()
    return PACKAGES + (NVIDIA_PACKAGES if nvidia else ())


def check_packages() -> tuple[list[str], list[str]]:
    """The installed required packages ("name version") and the missing ones (names or patterns).

    Both are empty if the packages cannot be checked. A pattern such as ``nsight-compute-*`` lists every installed
    version.
    """
    if not has_dpkg():
        # TODO: on Windows, check the corresponding tools (e.g. Nsight Compute and Compute Sanitizer of the CUDA
        # Toolkit) if they are needed there.
        return [], []
    installed, missing = [], []
    for pattern in required_packages():
        found = installed_alternatives(pattern)
        if found:
            installed.extend(f"{name} {version}" for name, version in found)
        else:
            missing.append(pattern)
    return installed, missing


def missing_packages() -> list[str]:
    """The required packages (or patterns) that are not installed, or an empty list if they cannot be checked."""
    return check_packages()[1]


def package_advice(missing: list[str], agent: str | None) -> list[str]:
    """What to do about the missing packages, given the ``AI_AGENT`` environment variable."""
    if not missing:
        return []
    names = [install_name(pattern) for pattern in missing]
    command = "sudo apt install " + " ".join(names)
    note = ""
    if any(name.endswith("*") for name in names):
        note = (" A package ending in * was not found in the apt sources: add NVIDIA's CUDA repository "
                "(https://developer.nvidia.com/cuda-downloads) and choose the version that matches the CUDA driver.")
    if agent:
        return [f"AI agent ({agent}): these profiling and debugging packages are missing: {', '.join(missing)}. "
                f"Tell the user to install them with `{command}`.{note}"]
    return [f"These profiling and debugging packages are missing: {', '.join(missing)}. "
            f"Install them with `{command}`.{note}"]
