"""agx-ai: return the free memory inside glibc's heaps to the system every VLLM_MALLOC_TRIM_INTERVAL seconds.

Installed in the image as the top-level module ``agx_malloc_trim``, which ``agx_malloc_trim.pth`` imports at the start
of every Python process (the API server, the engine core and their helpers), so no file of vLLM needs a change.
glibc returns free memory by itself only from the top of a heap, so the buffers freed after loading the model and
serving the first requests stay in the processes while live allocations lie above them; ``malloc_trim(0)`` also
releases the free pages inside the heaps (vllm-t550/changelog.md#ram-of-qwen4-35b-a3b-2026-12-09). 0 or unset: never
(the default).
"""

import ctypes
import os
import threading
import time

INTERVAL = float(os.environ.get("VLLM_MALLOC_TRIM_INTERVAL", "0") or 0)


def _loop() -> None:
    trim = ctypes.CDLL("libc.so.6").malloc_trim  # ctypes releases the GIL during the call
    while True:
        time.sleep(INTERVAL)
        trim(0)


def _start() -> None:
    threading.Thread(target=_loop, name="agx_malloc_trim", daemon=True).start()


if INTERVAL > 0:
    _start()
    # A forked child (e.g. a multiprocessing worker) inherits no threads.
    os.register_at_fork(after_in_child=_start)
