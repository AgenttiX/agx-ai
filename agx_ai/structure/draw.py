"""SVG drawing primitives, components and devices of the structure figure."""

import base64
from collections.abc import Callable, Iterable
import pathlib
import re
import struct
from xml.sax.saxutils import escape

from agx_ai.structure.machine import Machine

WIDTH = 1892
HEIGHT = 900
# The layout has been checked with Noto Sans and with Helvetica-like fonts.
FONT = "'Noto Sans', 'Source Sans Pro', 'Source Sans 3', Helvetica, Arial, sans-serif"

# Colors
INK = "#1f2933"
MUTED = "#52606d"
LINE = "#52606d"
STACK_FILL = "#eef4fb"
STACK_STROKE = "#7b9cc4"
CLOUD_FILL = "#fdf3ea"
CLOUD_STROKE = "#e0a36f"
HW_FILL = "#f1f7ee"
HW_STROKE = "#8fb67f"
LLAMA = "#ff8236"
VLLM = "#30a2ff"
OPENVINO = "#6b4fbb"
MODEL = "#b4531c"


# Character widths of Helvetica in 1/1000 em, which match Arial. Other characters are assumed to be 556 wide.
CHAR_WIDTHS = {
    **dict.fromkeys(" ,./:;!fIt", 278), **dict.fromkeys("ijl", 222), **dict.fromkeys("-()r", 333),
    **dict.fromkeys("cksvxyzJ", 500), **dict.fromkeys("+×", 584), **dict.fromkeys("FTZ", 611),
    **dict.fromkeys("ABEKPSVXY", 667), **dict.fromkeys("CDHNRUw", 722), **dict.fromkeys("GOQ", 778),
    **dict.fromkeys("mM", 833), "W": 944,
}


def text_width(text: str, size: float, bold: bool = False) -> float:
    """Estimate the width of the text for Arial-like fonts. Bold text is about 7 % wider."""
    return sum(CHAR_WIDTHS.get(c, 556) for c in text) * size / 1000 * (1.07 if bold else 1)


def _svg_data(path: pathlib.Path) -> tuple[bytes, float]:
    text = path.read_text(encoding="utf-8")
    root_match = re.search(r"<svg\b[^>]*>", text, re.S)
    if root_match is None:
        raise ValueError(f"No <svg> element in {path}")
    root = root_match.group(0)
    view_box = re.search(r'viewBox="([^"]+)"', root)
    if view_box:
        _, _, w, h = (float(v) for v in view_box.group(1).replace(",", " ").split())
    else:
        # Without a viewBox, an SVG image is not scaled to the size of the <image> element.
        width = re.search(r'\swidth="([\d.]+)', root)
        height = re.search(r'\sheight="([\d.]+)', root)
        if width is None or height is None:
            raise ValueError(f"The SVG {path} has neither a viewBox nor a width and height")
        w = float(width.group(1))
        h = float(height.group(1))
        text = text.replace(root, root[:-1] + f' viewBox="0 0 {w:g} {h:g}">', 1)
    return text.encode("utf-8"), w / h


def _png_data(path: pathlib.Path) -> tuple[bytes, float]:
    data = path.read_bytes()
    w, h = struct.unpack(">II", data[16:24])
    return data, w / h


def load_logo(path: pathlib.Path) -> tuple[str, float]:
    """Return the data URI and the aspect ratio (width / height) of an SVG or PNG logo."""
    if path.suffix == ".svg":
        data, aspect = _svg_data(path)
        mime = "image/svg+xml"
    else:
        data, aspect = _png_data(path)
        mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}", aspect


class Figure:
    """An SVG figure that is built from drawing primitives and collects the used logos.

    The logos are loaded from the directory logos and embedded as data URIs, so that the figure is
    a single self-contained file that works also in an <img> tag.
    """

    def __init__(self, logos: pathlib.Path, title: str) -> None:
        self.logos_dir: pathlib.Path = logos
        self.title: str = title
        self.parts: list[str] = []
        self.logos: dict[str, tuple[str, float]] = {}

    def add(self, s: str) -> None:
        """Append an SVG fragment to the figure."""
        self.parts.append(s)

    # Primitives

    def _logo_id(self, name: str) -> str:
        """Return the <symbol> id of a logo file."""
        return "logo-" + name.rsplit(".", 1)[0]

    def logo_width(self, name: str, h: float) -> float:
        """Return the natural width of a logo at the height h, loading the logo if needed."""
        if name not in self.logos:
            self.logos[name] = load_logo(self.logos_dir / name)
        return h * self.logos[name][1]

    def logo(self, name: str, x: float, y: float, h: float, w: float | None = None) -> float:
        """Draw a logo centered in the box (x, y, w, h) and return w.

        By default, w is the natural width at the height h.

        Each logo is embedded only once as a <symbol>, which is then referenced with <use>.
        """
        if w is None:
            w = self.logo_width(name, h)
        else:
            self.logo_width(name, h)
        self.add(f'<use href="#{self._logo_id(name)}" x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}"/>')
        return w

    def symbols(self) -> str:
        """Return the <symbol> definitions of all used logos."""
        out = []
        for name, (uri, aspect) in self.logos.items():
            w = 100 * aspect
            out.append(
                f'<symbol id="{self._logo_id(name)}" viewBox="0 0 {w:g} 100">'
                f'<image width="{w:g}" height="100" href="{uri}"/></symbol>'
            )
        return "\n".join(out)

    def text(
        self, x: float, y: float, s: str, size: float = 14, weight: str = "normal", color: str = INK,
        anchor: str = "start", style: str = "",
    ) -> None:
        """Draw a text, optionally with a font style."""
        self.add(
            f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" fill="{color}" '
            f'text-anchor="{anchor}"{f" font-style={chr(34)}{style}{chr(34)}" if style else ""}>{escape(s)}</text>'
        )

    def rect(
        self, x: float, y: float, w: float, h: float, fill: str = "#ffffff", stroke: str = LINE, rx: float = 10,
        width: float = 1.5, dash: str | None = None, extra: str = "",
    ) -> None:
        """Draw a rectangle."""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{width}"{dash_attr}{extra}/>'
        )

    def arrow(self, points: Iterable[tuple[float, float]], dashed: bool = False) -> None:
        """Draw a polyline with an arrowhead at the end."""
        d = "M" + " L".join(f"{x:g},{y:g}" for x, y in points)
        dash_attr = ' stroke-dasharray="7 5"' if dashed else ""
        self.add(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="2"{dash_attr} marker-end="url(#arrow)"/>')

    # Components

    def card(
        self, x: float, y: float, w: float, h: float, logo: str | Callable[[float, float, float], None] | None,
        title: str, subtitle: str | None = None, logo_size: float = 44, fill: str = "#ffffff",
        stroke: str = STACK_STROKE,
    ) -> None:
        """Draw a box with a logo, a title and an optional subtitle."""
        self.rect(x, y, w, h, fill=fill, stroke=stroke)
        logo_size = min(logo_size, h - 10)
        pad = (h - logo_size) / 2
        if callable(logo):
            logo(x + 12, y + pad, logo_size)
        elif logo:
            self.logo(logo, x + 12, y + pad, logo_size, logo_size)
        tx = x + 12 + logo_size + 12 if logo else x + 14
        if subtitle:
            self.text(tx, y + h / 2 - 3, title, size=18, weight="bold")
            self.text(tx, y + h / 2 + 16, subtitle, size=13, color=MUTED)
        else:
            self.text(tx, y + h / 2 + 6, title, size=18, weight="bold")

    def terminal_icon(self, x: float, y: float, s: float) -> None:
        """Open Terminal has no logo of its own, so draw a generic terminal icon."""
        self.rect(x, y + s * 0.1, s, s * 0.8, fill="#1f2933", stroke="#1f2933", rx=6)
        self.add(
            f'<path d="M{x + s * 0.18:g},{y + s * 0.32:g} L{x + s * 0.38:g},{y + s * 0.5:g} '
            f'L{x + s * 0.18:g},{y + s * 0.68:g}" fill="none" stroke="#ffffff" stroke-width="3.5" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
        )
        self.add(
            f'<path d="M{x + s * 0.45:g},{y + s * 0.7:g} L{x + s * 0.78:g},{y + s * 0.7:g}" '
            f'stroke="#ffffff" stroke-width="3.5" stroke-linecap="round"/>'
        )

    def key_icon(self, x: float, y: float, s: float) -> None:
        """OpenSSH has no official logo, so draw a key."""
        c = "#1f2933"
        r = s * 0.2
        cx, cy = x + s * 0.3, y + s * 0.5
        self.add(f'<circle cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="none" stroke="{c}" stroke-width="4"/>')
        self.add(
            f'<path d="M{cx + r:g},{cy:g} L{x + s * 0.92:g},{cy:g} '
            f'M{x + s * 0.8:g},{cy:g} L{x + s * 0.8:g},{cy + s * 0.17:g} '
            f'M{x + s * 0.68:g},{cy:g} L{x + s * 0.68:g},{cy + s * 0.13:g}" fill="none" stroke="{c}" '
            f'stroke-width="4" stroke-linecap="round"/>'
        )

    def person_icon(self, x: float, y: float, s: float, color: str = MUTED) -> None:
        """Draw a generic person icon."""
        self.add(f'<circle cx="{x + s / 2:g}" cy="{y + s * 0.28:g}" r="{s * 0.2:g}" fill="{color}"/>')
        self.add(
            f'<path d="M{x + s * 0.1:g},{y + s * 0.95:g} C{x + s * 0.1:g},{y + s * 0.55:g} {x + s * 0.9:g},'
            f'{y + s * 0.55:g} {x + s * 0.9:g},{y + s * 0.95:g} Z" fill="{color}"/>'
        )

    # Devices. (cx, top) is the top center of the drawing, which is 150 px wide and 110 px tall.
    # The screen shows the logos of the operating system and the virtualization.

    def screen_logos(self, cx: float, cy: float, logos: list[str], size: float, gap: float = 8) -> None:
        """Draw the logos centered at (cx, cy), stacked vertically."""
        y = cy - (size * len(logos) + gap * (len(logos) - 1)) / 2
        for logo in logos:
            self.logo(logo, cx - size / 2, y, size, size)
            y += size + gap

    def headset(self, cx: float, top: float, screen: list[str]) -> None:
        """Draw a VR headset (front view, without controllers) showing the screen logos."""
        # Head strap behind the visor, and the top strap
        self.add(
            f'<path d="M{cx - 66:g},{top + 74:g} C{cx - 92:g},{top + 70:g} {cx - 92:g},{top + 36:g} '
            f'{cx - 62:g},{top + 30:g} M{cx + 66:g},{top + 74:g} C{cx + 92:g},{top + 70:g} {cx + 92:g},{top + 36:g} '
            f'{cx + 62:g},{top + 30:g} '
            f'M{cx - 22:g},{top + 22:g} C{cx - 20:g},{top + 4:g} {cx + 20:g},{top + 4:g} {cx + 22:g},{top + 22:g}" '
            f'fill="none" stroke="#7b8794" stroke-width="9" stroke-linecap="round"/>'
        )
        # Visor with a flat front panel
        self.rect(cx - 74, top + 20, 148, 74, fill="#1f2933", stroke="#1f2933", rx=24, width=2)
        self.rect(cx - 64, top + 27, 128, 60, fill="#dbe7f3", stroke="none", rx=17, width=0)
        # Facial interface with the nose cutout
        self.add(
            f'<path d="M{cx - 60:g},{top + 94:g} L{cx - 56:g},{top + 106:g} L{cx - 16:g},{top + 106:g} '
            f'Q{cx:g},{top + 96:g} {cx + 16:g},{top + 106:g} L{cx + 56:g},{top + 106:g} L{cx + 60:g},{top + 94:g} Z" '
            f'fill="#616e7c" stroke="#1f2933" stroke-width="2" stroke-linejoin="round"/>'
        )
        self.screen_logos(cx, top + 57, screen, 44)

    def laptop(self, cx: float, top: float, screen: list[str]) -> None:
        """Draw a laptop showing the screen logos."""
        self.rect(cx - 68, top + 6, 136, 88, fill="#3e4c59", stroke="#1f2933", rx=7, width=2)
        self.rect(cx - 60, top + 13, 120, 74, fill="#dbe7f3", stroke="none", rx=2, width=0)
        self.add(
            f'<path d="M{cx - 82:g},{top + 97:g} L{cx + 82:g},{top + 97:g} L{cx + 76:g},{top + 108:g} '
            f'L{cx - 76:g},{top + 108:g} Z" fill="#9aa5b1" stroke="#1f2933" stroke-width="2" stroke-linejoin="round"/>'
        )
        self.rect(cx - 16, top + 97, 32, 4, fill="#7b8794", stroke="none", rx=2, width=0)
        self.screen_logos(cx, top + 50, screen, 56)

    def desktop(self, cx: float, top: float, screen: list[str]) -> None:
        """Draw a desktop computer showing the screen logos."""
        # Monitor
        mx = cx - 40
        self.rect(mx - 72, top, 144, 94, fill="#3e4c59", stroke="#1f2933", rx=7, width=2)
        self.rect(mx - 64, top + 8, 128, 76, fill="#dbe7f3", stroke="none", rx=2, width=0)
        self.add(
            f'<path d="M{mx - 10:g},{top + 94:g} L{mx + 10:g},{top + 94:g} L{mx + 14:g},{top + 108:g} '
            f'L{mx - 14:g},{top + 108:g} Z" fill="#9aa5b1" stroke="#1f2933" stroke-width="2" stroke-linejoin="round"/>'
        )
        self.rect(mx - 36, top + 106, 72, 5, fill="#9aa5b1", stroke="#1f2933", rx=2, width=2)
        self.screen_logos(mx, top + 46, screen, 58)
        # Tower
        tx = cx + 50
        self.rect(tx, top + 6, 50, 105, fill="#3e4c59", stroke="#1f2933", rx=5, width=2)
        for i in range(3):
            self.rect(tx + 8, top + 16 + i * 10, 34, 5, fill="#7b8794", stroke="none", rx=1.5, width=0)
        self.add(f'<circle cx="{tx + 25:g}" cy="{top + 90:g}" r="5" fill="none" stroke="#9aa5b1" stroke-width="2"/>')

    def server(self, cx: float, top: float, screen: list[str]) -> None:
        """Draw a server rack showing the screen logos."""
        # A rack with three server units and a front display.
        self.rect(cx - 80, top, 160, 111, fill="#1f2933", stroke="#1f2933", rx=5, width=2)
        for y in (top + 6, top + 40, top + 74):
            self.rect(cx - 74, y, 148, 31, fill="#3e4c59", stroke="#52606d", rx=3, width=1)
            for j in range(5):
                self.rect(cx - 66 + j * 9, y + 7, 4, 17, fill="#616e7c", stroke="none", rx=1, width=0)
            self.add(f'<circle cx="{cx + 62:g}" cy="{y + 10:g}" r="3.2" fill="#3ebd93"/>')
            self.add(f'<circle cx="{cx + 62:g}" cy="{y + 21:g}" r="3.2" fill="{LLAMA}"/>')
        # Front display
        self.rect(cx - 12, top + 2, 58, 107, fill="#dbe7f3", stroke="#9aa5b1", rx=4, width=1.5)
        self.screen_logos(cx + 17, top + 55.5, screen, 46 if len(screen) == 1 else 40)

    def runtime_tag(self, cx: float, y: float, logo: str, title: str, detail: str) -> None:
        """A pill that shows what runs on a device, e.g. llama.cpp with CUDA.

        A wordmark logo replaces the title. The text width is estimated for Arial-like fonts,
        as an SVG in an <img> tag can use only the fonts installed on the system.
        """
        wordmark = self.logo_width(logo, 1) > 1.5
        logo_w = self.logo_width(logo, 18) if wordmark else 22
        text_w = text_width(detail, 14) + (0 if wordmark else text_width(title, 14, bold=True) + text_width(" ", 14))
        w = 6 + logo_w + 8 + text_w + 14
        x = cx - w / 2
        stroke = {"llama-cpp.svg": LLAMA, "vllm.png": VLLM}.get(logo, OPENVINO)
        self.rect(x, y, w, 30, fill="#ffffff", stroke=stroke, rx=15, width=1.5)
        if wordmark:
            self.logo(logo, x + 10, y + 6, 18, logo_w)
            self.text(x + 10 + logo_w + 8, y + 20, detail, size=14, color=MUTED)
        else:
            self.logo(logo, x + 6, y + 4, 22, 22)
            self.add(
                f'<text x="{x + 34:g}" y="{y + 20:g}" font-size="14" fill="{INK}">'
                f'<tspan font-weight="bold">{escape(title)}</tspan> '
                f'<tspan fill="{MUTED}">{escape(detail)}</tspan></text>'
            )

    def machine(self, m: Machine, top: float, text_lines: int) -> None:
        """Draw a machine.

        The runtime tags are aligned between the machines,
        so the text block has room for text_lines lines below the device.
        """
        getattr(self, m.kind)(m.cx, top, m.screen)
        y = top + 116
        if m.name[0]:
            y += 18
            self.text(m.cx, y, m.name[0], size=18, weight="bold", anchor="middle")
        for line, _ in m.lines:
            y += 18
            self.text(m.cx, y, line, size=14, color=MUTED, anchor="middle")
        for entry in m.models:
            y += 18
            if len(entry) == 2:
                self.text(m.cx, y, entry[0], size=14, color=MUTED, anchor="middle")
                continue
            runtime, model, *speeds = entry
            speed_text = " | ".join(speed for speed in speeds if speed)
            speed_span = f'<tspan font-weight="normal"> ({escape(speed_text)})</tspan>' if speed_text else ""
            self.add(
                f'<text x="{m.cx:g}" y="{y:g}" font-size="14" font-weight="bold" '
                f'fill="{ {"": INK, "vllm.png": VLLM, "openvino.svg": OPENVINO}.get(runtime, MODEL)}" '
                f'text-anchor="middle">{escape(model)}{speed_span}</text>'
            )
        y = top + 116 + 18 * text_lines + 20
        for logo, title, detail in m.runtimes:
            self.runtime_tag(m.cx, y, logo, title, detail)
            y += 35

    @staticmethod
    def machine_height(text_lines: int, runtimes: int) -> float:
        """Return the height of a machine drawn by machine().

        The height is measured from the top of the device to the bottom of the last runtime tag.
        """
        return 116 + 18 * text_lines + 20 + 35 * runtimes - 5

    def render(self) -> str:
        """Return the complete SVG document."""
        head = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" \
width="{WIDTH}" height="{HEIGHT}" font-family="{FONT}">
<title>{escape(self.title)}</title>
<defs>
<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
<path d="M0,0 L10,5 L0,10 Z" fill="{LINE}"/>
</marker>
{self.symbols()}
</defs>
<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>
"""
        return head + "\n".join(self.parts) + "\n</svg>\n"
