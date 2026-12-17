"""Pytest configuration that has to be set before NumPy is imported."""

import os

# Without this, NumPy's large arrays wait for huge pages next to a loaded model, and systemd-oomd can kill the terminal
# (agx_ai/benchmark/README.md, Clients next to a large model, and systemd-oomd).
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
