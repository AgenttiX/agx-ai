# SPDX-License-Identifier: Apache-2.0
"""agx-ai: the client of the vision service on the Radeon VII (QWEN38_VISION_DEVICE=rvii of ../cpu_vision.py).

The service is ../../hyperqwen/rvii_vision/server.py; ../../hyperqwen/cpu_vision.py has the same client for HyperQwen's
images.
"""

import json
import os
import socket
import struct

# The module runs in the vLLM image, which has PyTorch; the development environment does not have it.
import torch  # pyrefly: ignore[missing-import]

SOCKET_ENV = "QWEN38_VISION_SOCKET"


def socket_path() -> str:
    """The Unix socket of the vision service."""
    return os.environ.get(SOCKET_ENV, "/run/qwen-vision/vision.sock")


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = conn.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("the vision service closed the connection")
        got += k
    return bytes(buf)


def remote_embeddings(path: str, pixels: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """The embeddings from the vision service (rvii_vision/server.py) for normalized FP32 pixel patches, in BF16."""
    data = pixels.to(torch.float16).contiguous()
    head = json.dumps({"rows": data.shape[0], "cols": data.shape[1], "grid": grid.tolist()}).encode()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(600)
        conn.connect(path)
        conn.sendall(struct.pack("<I", len(head)) + head)
        conn.sendall(data.view(torch.int16).numpy().tobytes())
        reply = json.loads(_recv_exact(conn, struct.unpack("<I", _recv_exact(conn, 4))[0]))
        if "error" in reply:
            raise RuntimeError(f"vision service: {reply['error']}")
        tokens, dim = int(reply["tokens"]), int(reply["dim"])
        out = torch.frombuffer(bytearray(_recv_exact(conn, tokens * dim * 2)), dtype=torch.int16)
    return out.view(torch.bfloat16).view(tokens, dim)
