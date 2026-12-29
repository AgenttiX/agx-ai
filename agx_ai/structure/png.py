"""Rendering of the SVG figures to PNG with headless Firefox, Chrome or Chromium."""

import os
import pathlib
import shutil
import struct
import subprocess
import tempfile
import zlib

PNG_SCALE = 2  # Pixels of the PNG per pixel of the SVG
# Headless Chrome may reserve part of the window height for the browser UI (87 px in Chrome 130),
# so the PNG is rendered with a taller window and then cropped to the height of the figure.
PNG_EXTRA_HEIGHT = 200
FIREFOX_COMMANDS = ("firefox",)
# Relative to the Program Files directories, as the installer for Windows does not add Firefox to PATH
FIREFOX_WINDOWS_PATHS = ("Mozilla Firefox/firefox.exe",)
FIREFOX_FLATPAKS = ("org.mozilla.firefox",)
CHROME_COMMANDS = ("google-chrome", "chromium", "chromium-browser")
CHROME_FLATPAKS = ("com.google.Chrome", "org.chromium.Chromium")
RENDER_TIMEOUT = 120  # Seconds


def crop_png_height(png: pathlib.Path, height: int) -> None:
    """Crop a non-interlaced PNG to its top height rows.

    Each scanline is filtered only relative to the scanlines above it, so the rows can be cut from the bottom
    without decoding the filters.
    """
    data = png.read_bytes()
    pos = 8
    chunks = []
    while pos < len(data):
        length, = struct.unpack(">I", data[pos:pos + 4])
        chunks.append((data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]))
        pos += 12 + length
    ihdr = chunks[0][1]
    width, old_height, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", ihdr)
    if interlace:
        raise ValueError(f"Interlaced PNGs are not supported: {png}")
    if height >= old_height:
        return
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    row_bytes = 1 + (width * channels * bit_depth + 7) // 8
    pixels = zlib.decompress(b"".join(body for kind, body in chunks if kind == b"IDAT"))[:height * row_bytes]

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    out = [data[:8], chunk(b"IHDR", struct.pack(">II", width, height) + ihdr[8:])]
    for kind, body in chunks[1:]:
        if kind == b"IDAT":
            if pixels is not None:
                out.append(chunk(b"IDAT", zlib.compress(pixels, 9)))
                pixels = None
        else:
            out.append(chunk(kind, body))
    png.write_bytes(b"".join(out))


def browser_command(
        commands: tuple[str, ...], flatpaks: tuple[str, ...], *directories: pathlib.Path,
        windows_paths: tuple[str, ...] = ()) -> list[str] | None:
    """Get the command that starts a browser, preferring native installations over Flatpak.

    :param commands: names of the native executables
    :param flatpaks: application IDs of the Flatpak versions
    :param directories: directories that the browser has to be able to read and write.
        The Flatpak sandbox is given access to them.
    :param windows_paths: paths of the executables in the Program Files directories of Windows,
        for browsers that are not on PATH
    :return: None if the browser is not installed
    """
    for name in commands:
        if path := shutil.which(name):
            return [path]
    # These environment variables exist only on Windows.
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        if program_files := os.environ.get(variable):
            for windows_path in windows_paths:
                executable = pathlib.Path(program_files, windows_path)
                if executable.is_file():
                    return [str(executable)]
    if flatpak := shutil.which("flatpak"):
        for app in flatpaks:
            if subprocess.run([flatpak, "info", app], check=False, capture_output=True).returncode == 0:
                return [flatpak, "run", *(f"--filesystem={directory}" for directory in directories), app]
    return None


def _render_firefox(
        command: list[str], tmp: pathlib.Path, svg: pathlib.Path, png: pathlib.Path,
        width: int, height: int, scale: int) -> None:
    """Render with Firefox, using tmp for its profile and the page."""
    # A separate profile works also when Firefox is already running.
    profile = tmp / "profile"
    profile.mkdir()
    # The screenshots of Firefox ignore the device scale factor, so the SVG is enlarged on a page instead.
    shutil.copyfile(svg, tmp / "figure.svg")
    page = tmp / "page.html"
    page.write_text(
        '<!DOCTYPE html><html><body style="margin:0;overflow:hidden">'
        f'<img src="figure.svg" style="display:block;width:{width * scale}px;height:{height * scale}px">'
        "</body></html>",
        encoding="utf-8",
    )
    subprocess.run(
        [
            *command, "--headless", "--no-remote", "--profile", str(profile),
            f"--window-size={width * scale},{height * scale}", "--screenshot", str(png), page.as_uri(),
        ],
        check=True, capture_output=True, timeout=RENDER_TIMEOUT,
    )


def _render_chrome(
        command: list[str], svg: pathlib.Path, png: pathlib.Path, width: int, height: int, scale: int) -> None:
    """Render with Chrome or Chromium."""
    subprocess.run(
        [
            *command, "--headless", "--disable-gpu", "--hide-scrollbars",
            f"--window-size={width},{height + PNG_EXTRA_HEIGHT}", f"--force-device-scale-factor={scale}",
            f"--screenshot={png}", svg.as_uri(),
        ],
        check=True, capture_output=True, timeout=RENDER_TIMEOUT,
    )
    if png.is_file():
        crop_png_height(png, height * scale)


def render_png(svg: pathlib.Path, png: pathlib.Path, width: int, height: int, scale: int = PNG_SCALE) -> None:
    """Render the SVG of the size width x height to PNG with headless Firefox, or with Chrome or Chromium without it.

    Inkscape would drop the space between the <tspan> elements of the runtime tags.
    """
    svg = svg.resolve()
    png = png.resolve()
    # The temporary directory is next to the PNG, as browsers installed with Snap cannot access /tmp or hidden files.
    with tempfile.TemporaryDirectory(prefix="render-", dir=png.parent) as tmp_name:
        tmp = pathlib.Path(tmp_name)
        tmp_png = tmp / "figure.png"
        if command := browser_command(FIREFOX_COMMANDS, FIREFOX_FLATPAKS, tmp, windows_paths=FIREFOX_WINDOWS_PATHS):
            _render_firefox(command, tmp, svg, tmp_png, width, height, scale)
        elif command := browser_command(CHROME_COMMANDS, CHROME_FLATPAKS, svg.parent, tmp):
            _render_chrome(command, svg, tmp_png, width, height, scale)
        else:
            raise RuntimeError("Firefox, Chrome or Chromium (native or Flatpak) is required for the PNG output")
        if not tmp_png.is_file():
            raise RuntimeError(f"The browser did not create a screenshot: {command}")
        tmp_png.replace(png)
