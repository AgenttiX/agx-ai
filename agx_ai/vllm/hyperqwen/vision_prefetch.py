# SPDX-License-Identifier: Apache-2.0
"""Images and videos encoded on the Radeon VII before their request reaches vLLM's engine (an agx-ai addition).

See ../../../vllm-rtx3090-hyperqwen-qwen4/README.md.

vLLM runs the vision encoder inside the engine's step. With the tower on another device (cpu_vision.py,
QWEN38_VISION_DEVICE=rvii), the RTX 3090 then waits idle for the Radeon VII (1.1 s for an image, 4 s for a video), and
so does every other request. This module moves that wait to the API server: AsyncLLM.add_request (../../../
vllm-rtx3090-hyperqwen-qwen4/hyperqwen-rvii.patch) calls encode_prompt, which sends the pixels of the new images and
videos to the vision service (rvii_vision/server.py) in a thread and replaces them with the embeddings (the image_embeds
and video_embeds that Qwen's vision-language models take in vLLM), and only then gives the request to the engine, which
goes on with the other requests meanwhile. If the service fails, the pixels are left in place, and the engine encodes
them as without this module (with cpu_vision.py's fallback to the CPU).

The requests with media pass through one thread in the order in which they were rendered: a repeated image is sent
to the engine only once (later requests refer to the engine's cache by its hash), so a later request must not overtake
the one that carries it. Turned off with QWEN38_VISION_PREFETCH=0.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import socket
import struct
from typing import Any

# The module runs in the vLLM image, which has these packages; the development environment does not have them.
import torch  # pyrefly: ignore[missing-import]
from vllm.config import set_current_vllm_config  # pyrefly: ignore[missing-import]
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm  # pyrefly: ignore[missing-import]
from vllm.multimodal.inputs import MultiModalFieldElem, MultiModalKwargsItem  # pyrefly: ignore[missing-import]

SOCKET: str = os.environ.get("QWEN38_VISION_SOCKET", "/run/qwen-vision/vision.sock")
ENABLED: bool = (os.environ.get("QWEN38_VISION_DEVICE", "").strip().lower() == "rvii"
                 and os.environ.get("QWEN38_VISION_PREFETCH", "1").strip() != "0")
#: The pixel field of each modality, and the fields of its grid and of its embeddings
FIELDS: dict[str, tuple[str, str, str]] = {
    "image": ("pixel_values", "image_grid_thw", "image_embeds"),
    "video": ("pixel_values_videos", "video_grid_thw", "video_embeds"),
}
logger: logging.Logger = logging.getLogger(__name__)


def _recv_exact(conn: socket.socket, n: int) -> bytearray:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = conn.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("the vision service closed the connection")
        got += k
    return buf


def remote_embeddings(path: str, pixels: torch.Tensor, grid: list[list[int]]) -> torch.Tensor:
    """The embeddings from the vision service (rvii_vision/server.py) for normalized pixel patches, in BF16."""
    data = pixels.to(torch.float16).contiguous()
    head = json.dumps({"rows": data.shape[0], "cols": data.shape[1], "grid": grid}).encode()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(600)
        conn.connect(path)
        conn.sendall(struct.pack("<I", len(head)) + head)
        # Without a copy: the thread holds the GIL during one, and the API server streams other answers meanwhile.
        conn.sendall(memoryview(data.view(torch.uint8).numpy()).cast("B"))
        reply = json.loads(_recv_exact(conn, struct.unpack("<I", _recv_exact(conn, 4))[0]))
        if "error" in reply:
            raise RuntimeError(f"vision service: {reply['error']}")
        tokens, dim = int(reply["tokens"]), int(reply["dim"])
        out = torch.frombuffer(_recv_exact(conn, tokens * dim * 2), dtype=torch.bfloat16)
    return out.view(tokens, dim)


class VisionPrefetch:
    """Replaces the pixels of rendered prompts with the embeddings of the vision service."""

    def __init__(self, vllm_config: Any, path: str = SOCKET) -> None:
        self.path: str = path
        with set_current_vllm_config(vllm_config), torch.device("cpu"):
            self.input_norm: torch.nn.Module = build_mm_input_norm(vllm_config.model_config)
        self.executor: ThreadPoolExecutor = ThreadPoolExecutor(1, thread_name_prefix="vision-prefetch")

    def encode_item(self, modality: str, item: Any) -> Any:
        """The item with embeddings instead of pixels, or the item itself if it has no pixels or the service fails."""
        fields = FIELDS.get(modality)
        if item is None or fields is None or fields[0] not in item or item[fields[0]].data is None:
            return item
        pixel_field, grid_field, embed_field = fields
        elem = item[pixel_field]
        grid = torch.as_tensor(item[grid_field].data).reshape(-1, 3).tolist()
        try:
            with torch.inference_mode():
                pixels = elem.data.to("cpu")
                if hasattr(self.input_norm, "forward_native"):
                    pixels = self.input_norm.forward_native(pixels, torch.float32)
                embeds = remote_embeddings(self.path, pixels, grid)
        except Exception as exc:  # noqa: BLE001 - the service is down or failed: the engine encodes the pixels
            logger.warning("Radeon VII vision service failed (%r); encoding in the engine", exc)
            return item
        rest = {name: value for name, value in item.items() if name != pixel_field}
        rest[embed_field] = MultiModalFieldElem(data=embeds, field=elem.field, skip_mm_cache=elem.skip_mm_cache)
        return MultiModalKwargsItem(rest)

    def encode(self, prompt: Any) -> Any:
        """The rendered prompt with the embeddings of its new images and videos."""
        mm_kwargs = prompt["mm_kwargs"]
        encoded = {modality: [self.encode_item(modality, item) for item in items]
                   for modality, items in mm_kwargs.items()}
        return {**prompt, "mm_kwargs": type(mm_kwargs)(encoded)}


#: One per service socket, made at the first request with media
_instances: dict[str, VisionPrefetch] = {}


async def encode_prompt(prompt: Any, renderer: Any, vllm_config: Any) -> Any:
    """The prompt for the engine: a rendered multimodal prompt after its encoding, any other prompt as it is."""
    if not ENABLED or not isinstance(prompt, dict) or prompt.get("type") != "multimodal":
        return prompt
    if SOCKET not in _instances:
        _instances[SOCKET] = VisionPrefetch(vllm_config)
    prefetch = _instances[SOCKET]
    try:
        return await asyncio.get_running_loop().run_in_executor(prefetch.executor, prefetch.encode, prompt)
    except BaseException:
        # Most likely the client left. The renderer recorded the media as sent to the engine, which they are not: send
        # them again next time.
        renderer.queue_mm_cache_invalidations([h for hashes in prompt["mm_hashes"].values() for h in hashes])
        raise
