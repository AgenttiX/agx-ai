"""Tests of agx_ai.structure, which draws the figures of ../structure/generate.py."""

from pathlib import Path
import struct
import subprocess
import zlib

import pytest

from agx_ai.structure.draw import Figure, load_logo, text_width
from agx_ai.structure.layout import build
from agx_ai.structure.machine import Machine, pub, spec
from agx_ai.structure.png import crop_png_height, render_png

LOGOS = Path(__file__).resolve().parents[2] / "structure" / "logos"


def _machines() -> list[Machine]:
    return [
        Machine("headset", 100, pub("Headset model"), [], [("vllm.png", "Model D", "3", "4")], ["steam-frame.svg"],
                [("vllm.png", "vLLM", "CPU")]),
        Machine("laptop", 300, pub("Laptop model"), [spec("Secret CPU"), pub("Public GPU")],
                [("llama-cpp.svg", "Model A", "10", "100"), spec("Secret GPU"), ("vllm.png", "Model B", "", "")],
                ["kubuntu.svg"], [("llama-cpp.svg", "llama.cpp", "CUDA")]),
        Machine("desktop", 800, spec("secret-desktop"), [], [], ["windows.svg"], [("vllm.png", "vLLM", "CUDA")]),
        Machine("server", 1400, spec("secret-remote"), [], [("openvino.svg", "Model C", "1", "2")],
                ["proxmox.svg", "ubuntu.svg"], [("openvino.svg", "OpenVINO", "CPU")]),
    ]


def _build(specs: bool) -> str:
    return build(_machines(), specs, LOGOS, "Test title", host="secret-host", remote="Secret remote",
                 ssh_host="secret-ssh")


def test_text_width() -> None:
    assert text_width("W", 1000) == 944
    assert text_width("a", 1000, bold=True) > text_width("a", 1000)


def test_load_logo_svg_and_png() -> None:
    uri, aspect = load_logo(LOGOS / "docker.svg")
    assert uri.startswith("data:image/svg+xml;base64,")
    assert aspect > 0
    uri, aspect = load_logo(LOGOS / "vllm.png")
    assert uri.startswith("data:image/png;base64,")
    assert aspect > 0


def test_machine_public() -> None:
    m = _machines()[1].public()
    assert m.name == ("Laptop model", True)
    assert m.lines == [("Public GPU", True)]
    assert m.models == [("llama-cpp.svg", "Model A", "10", "100"), ("vllm.png", "Model B", "", "")]
    assert m.text_lines() == 4
    assert _machines()[2].public().name == ("", True)


def test_figure_embeds_each_logo_once() -> None:
    f = Figure(LOGOS, "T & T")
    f.logo("docker.svg", 0, 0, 10)
    f.logo("docker.svg", 20, 0, 10)
    svg = f.render()
    assert svg.count("<symbol ") == 1
    assert svg.count("<use ") == 2
    assert "<title>T &amp; T</title>" in svg


def test_build_hides_specs() -> None:
    public = _build(specs=False)
    specs = _build(specs=True)
    for secret in ("Secret CPU", "Secret GPU", "secret-desktop", "secret-remote", "secret-host", "Secret remote",
                   "secret-ssh"):
        assert secret not in public
        assert secret in specs
    for text in ("Mobile", "Laptops", "Desktops", "Servers", "Headset model", "Laptop model", "Public GPU",
                 "Model A", "Model C", "Test title"):
        assert text in public
    assert public.startswith("<svg ")
    assert public.endswith("</svg>\n")


def _png(path: Path, width: int, height: int) -> None:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    # 8-bit grayscale, each row filled with its index
    rows = b"".join(b"\x00" + bytes([y]) * width for y in range(height))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    )


def test_crop_png_height(tmp_path: Path) -> None:
    png = tmp_path / "test.png"
    _png(png, 3, 5)
    crop_png_height(png, 2)
    data = png.read_bytes()
    assert struct.unpack(">II", data[16:24]) == (3, 2)
    idat_len, = struct.unpack(">I", data[33:37])
    assert data[37:41] == b"IDAT"
    assert zlib.decompress(data[41:41 + idat_len]) == b"\x00\x00\x00\x00\x00\x01\x01\x01"
    assert data.endswith(b"IEND\xaeB`\x82")
    # Cropping to a larger height does nothing.
    crop_png_height(png, 10)
    assert png.read_bytes() == data


def _render(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, commands: set[str], flatpaks: set[str],
        program_files: Path | None = None) -> list[str]:
    """Render a figure of 3x5 pixels with fake browsers and return the command that was used."""
    calls = []

    def run(cmd: list[str], **_: object) -> subprocess.CompletedProcess:
        if cmd[:2] == ["/bin/flatpak", "info"]:
            return subprocess.CompletedProcess(cmd, 0 if cmd[2] in flatpaks else 1)
        calls.append(cmd)
        if "--screenshot" in cmd:
            _png(Path(cmd[cmd.index("--screenshot") + 1]), 6, 10)
        else:
            out = next(arg for arg in cmd if arg.startswith("--screenshot="))
            _png(Path(out.removeprefix("--screenshot=")), 6, 100)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("agx_ai.structure.png.shutil.which", lambda name: f"/bin/{name}" if name in commands else None)
    monkeypatch.setattr("agx_ai.structure.png.subprocess.run", run)
    # Hide the browsers that are installed on this computer.
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    if program_files is None:
        monkeypatch.delenv("ProgramFiles", raising=False)
    else:
        monkeypatch.setenv("ProgramFiles", str(program_files))
    svg = tmp_path / "test.svg"
    svg.write_text("<svg/>", encoding="utf-8")
    render_png(svg, tmp_path / "test.png", 3, 5, scale=2)
    assert struct.unpack(">II", (tmp_path / "test.png").read_bytes()[16:24]) == (6, 10)
    assert {path.name for path in tmp_path.iterdir()} == {"test.svg", "test.png"}
    assert len(calls) == 1
    return calls[0]


CHROMIUM = "org.chromium.Chromium"
FIREFOX = "org.mozilla.firefox"


@pytest.mark.parametrize(("commands", "flatpaks", "browser"), [
    ({"firefox", "chromium", "flatpak"}, {FIREFOX, CHROMIUM}, "/bin/firefox"),
    ({"chromium", "flatpak"}, {FIREFOX, CHROMIUM}, FIREFOX),
    ({"chromium", "flatpak"}, {CHROMIUM}, "/bin/chromium"),
    ({"flatpak"}, {CHROMIUM}, CHROMIUM),
])
def test_render_png_browser(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        commands: set[str], flatpaks: set[str], browser: str) -> None:
    cmd = _render(monkeypatch, tmp_path, commands, flatpaks)
    assert browser in cmd
    if browser in flatpaks:
        assert cmd[:2] == ["/bin/flatpak", "run"]
        assert any(arg.startswith(f"--filesystem={tmp_path.resolve()}") for arg in cmd[:cmd.index(browser)])


def test_render_png_program_files(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Firefox is found in Program Files if it is not on PATH, also when Chromium is."""
    program_files = tmp_path_factory.mktemp("Program Files")
    firefox = program_files / "Mozilla Firefox" / "firefox.exe"
    firefox.parent.mkdir()
    firefox.touch()
    assert _render(monkeypatch, tmp_path, {"chromium"}, set(), program_files)[0] == str(firefox)


@pytest.mark.parametrize("commands", [set(), {"flatpak"}])
def test_render_png_no_browser(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, commands: set[str]) -> None:
    with pytest.raises(RuntimeError, match="Firefox"):
        _render(monkeypatch, tmp_path, commands, set())
