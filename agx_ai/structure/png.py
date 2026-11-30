"""Rendering of the SVG figures to PNG with headless Chrome or Chromium."""

import pathlib
import shutil
import struct
import subprocess
import zlib

PNG_SCALE = 2  # Device scale factor of the PNG
# Headless Chrome may reserve part of the window height for the browser UI (87 px in Chrome 130),
# so the PNG is rendered with a taller window and then cropped to the height of the figure.
PNG_EXTRA_HEIGHT = 200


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


def render_png(svg: pathlib.Path, png: pathlib.Path, width: int, height: int, scale: int = PNG_SCALE) -> None:
    """Render the SVG of the size width x height to PNG with headless Chrome or Chromium.

    Inkscape would drop the space between the <tspan> elements of the runtime tags.
    """
    chrome = next(
        (shutil.which(name) for name in ("google-chrome", "chromium", "chromium-browser") if shutil.which(name)),
        None,
    )
    if chrome is None:
        raise RuntimeError("Chrome or Chromium is required for the PNG output")
    subprocess.run(
        [
            chrome, "--headless", "--disable-gpu", "--hide-scrollbars",
            f"--window-size={width},{height + PNG_EXTRA_HEIGHT}", f"--force-device-scale-factor={scale}",
            f"--screenshot={png}", svg.as_uri(),
        ],
        check=True,
        capture_output=True,
    )
    crop_png_height(png, height * scale)
