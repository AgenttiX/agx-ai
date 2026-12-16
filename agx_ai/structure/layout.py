"""Layout of the structure figure: the Docker Compose stack, the Internet services and the LLM backends."""

import pathlib

from agx_ai.structure.draw import (
    CLOUD_FILL,
    CLOUD_STROKE,
    HEIGHT,
    HW_FILL,
    HW_STROKE,
    LINE,
    MUTED,
    STACK_FILL,
    STACK_STROKE,
    WIDTH,
    Figure,
)
from agx_ai.structure.machine import Machine

GROUP_NAMES = {"headset": "Mobile", "laptop": "Laptops", "desktop": "Desktops", "server": "Servers"}


def build(
    machines: list[Machine], specs: bool, logos: pathlib.Path, title: str, host: str, remote: str, ssh_host: str,
) -> str:
    """Build the figure, with the hostnames and the hardware specifications if specs is True.

    Args:
        machines: The LLM backends from left to right. The last one is the remote server that is behind
            the SSH jump host.
        specs: Whether to show the hostnames and the hardware specifications.
        logos: The directory of the logo files.
        title: The <title> of the SVG.
        host: The hostname of the server that runs the Docker Compose stack, shown only in the specs version.
        remote: The name of the remote server, shown only in the specs version.
        ssh_host: The name of the SSH tunnel service to the remote server, shown only in the specs version.
    """
    f = Figure(logos, title)
    if not specs:
        machines = [m.public() for m in machines]
    text_lines = max(m.text_lines() for m in machines)
    machines_height = Figure.machine_height(text_lines, max(len(m.runtimes) for m in machines))

    # The backends box at the bottom gets the height that the machines need, and the top half gets the rest.
    first_row = 60
    margin = 24  # Between the machines and the bottom of the group boxes
    group_header = 36  # Between the top of a group box and the top of the devices
    hw_header = 56  # Between the top of the backends box and the top of the group boxes
    hw_top = HEIGHT - 24 - margin - machines_height - group_header - hw_header
    # The cards get lower (down to 50 px) if needed to leave a gap of at least 26 px between the rows for the arrows
    # and their labels.
    rows_height = hw_top - 12 - 18 - first_row  # From the top of the first row to the bottom of the last one
    cw, ch = 230, max(50, min(62, (rows_height - 3 * 26) / 4))  # Card size
    row_spacing = min(100, (rows_height - ch) / 3)
    rows = tuple(first_row + i * row_spacing for i in range(4))  # Card rows of the top half

    def mid(y):
        return y + ch / 2

    # The top half is drawn for a width of 1600 and centered in the figure, but moved right if needed so that the
    # SSH tunnel to the remote server starts from the SSH jump host card (x 1160...1570 before the move).
    dx = min(WIDTH - 1600, max((WIDTH - 1600) / 2, machines[-1].cx + 40 - 1570))
    top_start = len(f.parts)

    # Regions
    stack = (196, 12, 904, rows[-1] + ch + 18 - 12)
    f.rect(*stack, fill=STACK_FILL, stroke=STACK_STROKE, rx=16, width=2)
    docker_w = f.logo("docker.svg", stack[0] + 18, stack[1] + 12, 28)
    stack_title = f"docker-compose.yml on {host}" if specs else "docker-compose.yml"
    f.text(stack[0] + 18 + docker_w + 12, stack[1] + 34, stack_title, size=20, weight="bold")

    internet = (1140, 12, 448, rows[1] + ch + 16 - 12)
    f.rect(*internet, fill=CLOUD_FILL, stroke=CLOUD_STROKE, rx=16, width=2, dash="8 6")
    f.text(internet[0] + 18, internet[1] + 34, "Internet", size=20, weight="bold")

    research = (12, stack[1] + stack[3] - 170, 150, 170)
    f.rect(*research, fill=CLOUD_FILL, stroke=CLOUD_STROKE, rx=16, width=2, dash="8 6")
    f.text(research[0] + 75, research[1] + 25, "Research", size=17, weight="bold", anchor="middle")

    hw_top = stack[1] + stack[3] + 12  # Larger than above if the row spacing was limited
    hw_start = len(f.parts)
    f.rect(12, hw_top, WIDTH - 24, HEIGHT - 12 - hw_top, fill=HW_FILL, stroke=HW_STROKE, rx=16, width=2)
    hw_end = len(f.parts)

    # Users, compact and at the top, as the top of the Research box rises with the height of the machines
    users_y = 16
    f.person_icon(54, users_y, 48)
    f.text(78, users_y + 68, "Users", size=18, weight="bold", anchor="middle")
    for i, line in enumerate(("browser,", "Conduit app,", "OpenCode harness")):
        f.text(78, users_y + 85 + i * 15, line, size=13, color=MUTED, anchor="middle")
    users_bottom = users_y + 85 + 2 * 15 + 4
    if users_bottom > research[1] - 8:
        raise ValueError(f"The Users caption (bottom {users_bottom}) overlaps the Research box (top {research[1]}).")

    # Stack
    col_a = 222
    f.card(col_a, rows[0], cw, ch, f.terminal_icon, "Open Terminal", "shell for the LLMs", logo_size=40)
    f.card(col_a, rows[1], cw, ch, "open-webui.png", "Open WebUI", "chat UI", logo_size=40)
    f.card(col_a, rows[2], cw, ch, "gptr.png", "GPT Researcher", "web UI", logo_size=40)
    f.card(col_a, rows[3], cw, ch, "gptr.png", "GPT Researcher", "research agent", logo_size=40)

    lx, lw, lh = 534, 250, 116
    ly = (mid(rows[1]) + mid(rows[2])) / 2 - lh / 2
    f.rect(lx, ly, lw, lh, fill="#ffffff", stroke=STACK_STROKE, width=2.5)
    f.logo("litellm-icon.png", lx + 14, ly + lh / 2 - 34, 68, 68)
    f.text(lx + 94, ly + lh / 2 - 7, "LiteLLM", size=24, weight="bold")
    f.text(lx + 94, ly + lh / 2 + 15, "LLM proxy and router", size=14, color=MUTED)
    f.text(lx + 94, ly + lh / 2 + 33, "OpenAI API", size=14, color=MUTED)

    col_d = 850
    pg_y = (rows[1] + rows[2]) / 2
    f.card(col_d, rows[0], cw, ch, "claude-symbol.svg", "LiteLLM Claude", "subscription → API", logo_size=36)
    f.card(col_d, pg_y, cw, ch, "postgresql.svg", "PostgreSQL", "LiteLLM database", logo_size=40)
    f.card(col_d, rows[3], cw, ch, f.key_icon, "SSH tunnel", ssh_host if specs else "to the remote server",
           logo_size=40)

    # Internet
    f.card(1160, rows[0], 410, ch, "claude-symbol.svg", "Claude", "Anthropic, Pro/Max subscription", logo_size=36,
           stroke=CLOUD_STROKE)
    f.card(1160, rows[1], 410, ch, f.key_icon, "SSH jump host",
           f"to the network of the {remote if specs else 'remote server'}", logo_size=40,
           stroke=CLOUD_STROKE)

    # Services used by GPT Researcher
    for i, logo in enumerate(("tavily.svg", "arxiv.svg", "gemini-icon.svg")):
        y = research[1] + 36 + i * 42
        f.rect(research[0] + 12, y, 126, 36, fill="#ffffff", stroke=CLOUD_STROKE, rx=8)
        if logo == "arxiv.svg":
            f.logo(logo, research[0] + 26, y + 6, 24, 98)
        else:
            f.logo(logo, research[0] + 22, y + 6, 24, 24)
            f.text(research[0] + 56, y + 24, "Tavily" if logo == "tavily.svg" else "Gemini", size=17, weight="bold")

    # Arrows in the top half
    users_x = 180
    f.arrow([(102, users_y + 26), (users_x, users_y + 26), (users_x, mid(rows[1])), (col_a, mid(rows[1]))])
    f.arrow([(users_x, mid(rows[1])), (users_x, mid(rows[2])), (col_a, mid(rows[2]))])
    # OpenCode uses the API of LiteLLM directly, between the Open WebUI and GPT Researcher cards.
    gap_y = (rows[1] + ch + rows[2]) / 2
    f.arrow([(users_x, gap_y), (lx, gap_y)])
    # Left of the center, so that the label does not overlap the arrowhead
    f.text((col_a + cw + lx) / 2 - 7, gap_y - 6, "OpenCode", size=13, color=MUTED, anchor="middle", style="italic")
    f.arrow([(col_a + cw / 2, rows[1]), (col_a + cw / 2, rows[0] + ch)])
    f.text(col_a + cw / 2 + 8, rows[1] - 7, "tools", size=13, color=MUTED, style="italic")
    f.arrow([(col_a + cw / 2, rows[2] + ch), (col_a + cw / 2, rows[3])])
    f.arrow([(col_a, mid(rows[3])), (research[0] + research[2], mid(rows[3]))])
    f.arrow([(col_a + cw, mid(rows[1])), (lx, mid(rows[1]))])
    f.arrow([(col_a + cw, mid(rows[3])), (lx - 40, mid(rows[3])), (lx - 40, ly + lh - 20), (lx, ly + lh - 20)])
    f.arrow([(lx + lw - 60, ly), (lx + lw - 60, mid(rows[0])), (col_d, mid(rows[0]))])
    f.arrow([(lx + lw, mid(pg_y)), (col_d, mid(pg_y))])
    f.arrow([(lx + lw, ly + lh - 20), (col_d - 30, ly + lh - 20), (col_d - 30, mid(rows[3])), (col_d, mid(rows[3]))])
    f.arrow([(col_d + cw, mid(rows[0])), (1160, mid(rows[0]))])
    f.arrow([(col_d + cw, mid(rows[3])), (1120, mid(rows[3])), (1120, mid(rows[1])), (1160, mid(rows[1]))])

    # Move the top half to the center, except for the backends box that spans the whole width.
    hw_parts = f.parts[hw_start:hw_end]
    del f.parts[hw_start:hw_end]
    f.parts.insert(top_start, f'<g transform="translate({dx:g},0)">')
    f.add("</g>")
    f.parts[top_start:top_start] = hw_parts
    lx += dx

    # LLM backends
    f.text(34, hw_top + 30, "LLM backends", size=20, weight="bold")
    f.text(240, hw_top + 30, "OpenAI-compatible API in the LAN", size=14, color=MUTED, style="italic")
    # Right of the line from LiteLLM to the backends
    f.text(
        lx + 76, hw_top + 30,
        "t/s of a single request: (generation with a short prompt | prompt processing of a 0.7–37k-token prompt;"
        " embeddings: texts of 500 tokens)",
        size=14, color=MUTED, style="italic",
    )

    group_top = hw_top + hw_header
    # The machines of the same kind are grouped. The boxes meet halfway between the machines of different kinds.
    groups: list[tuple[str, float, float]] = []  # (kind, left, right)
    left = 26
    for m, after in zip(machines, [*machines[1:], None], strict=True):
        if after is None or after.kind != m.kind:
            right = WIDTH - 26 if after is None else (m.cx + after.cx) / 2 - 6
            groups.append((m.kind, left, right))
            left = right + 12
    for kind, gx, right in groups:
        name, gw = GROUP_NAMES[kind], right - gx
        f.rect(gx, group_top, gw, HEIGHT - 24 - group_top, fill="#ffffff", stroke=HW_STROKE, rx=12, width=1.5,
               extra=' fill-opacity="0.6"')
        f.text(gx + 14, group_top + 24, name, size=16, weight="bold", color="#3d7a2c")

    # Center the machines vertically in the group boxes.
    space = HEIGHT - 24 - group_top - group_header
    top = group_top + group_header + max(0, (space - machines_height) / 2)
    for m in machines:
        f.machine(m, top, text_lines)

    # LiteLLM to the backends in the LAN
    bus_y = hw_top + 43
    litellm_x = lx + 60
    f.add(f'<path d="M{litellm_x:g},{ly + lh:g} L{litellm_x:g},{bus_y:g} M{machines[0].cx:g},{bus_y:g} '
          f'L{machines[-2].cx:g},{bus_y:g}" '
          f'stroke="{LINE}" stroke-width="2" fill="none"/>')
    f.add(f'<circle cx="{litellm_x:g}" cy="{bus_y}" r="4" fill="{LINE}"/>')
    for m in machines[:-1]:
        f.arrow([(m.cx, bus_y), (m.cx, top - 4)])
    # The remote server is in another network behind the SSH jump host.
    big = machines[-1]
    f.arrow([(big.cx, rows[1] + ch), (big.cx, top - 4)], dashed=True)
    f.text(big.cx + 10, (rows[1] + ch + hw_top) / 2 + 5, "SSH tunnel", size=13, color=MUTED, style="italic")

    return f.render()
