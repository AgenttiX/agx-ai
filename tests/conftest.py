"""Fixtures for the unit tests.

The tests marked ``backend`` use the LLM servers running on this computer. The URLs are taken from the environment
variable ``AGX_AI_TEST_URLS`` (comma-separated, default: the ports of the LLMs, 9931 and 9932, and of the test servers,
9935, of localhost) and the API key from
``LLAMA_API_KEY`` or ``llama-cpp/llama-cpp.env``. Only servers with a loaded chat model are used, so that the tests
do not load models (which would be slow and could evict the production models of a llama.cpp router). If no such
server is found, the tests are skipped.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import os
from pathlib import Path
import socket
import tempfile
from typing import Any
import urllib.parse

import pytest

from agx_ai.benchmark import bench_http, guard
from agx_ai.utils.hostname import REPO_DIR
from tests.fake_server import FakeServer


def _can_symlink() -> bool:
    """Whether symlinks can be created (on Windows this requires Developer Mode or administrator privileges)."""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            (Path(tmp) / "link").symlink_to(Path(tmp))
        except OSError:
            return False
    return True


requires_symlinks: pytest.MarkDecorator = pytest.mark.skipif(not _can_symlink(), reason="symlinks are not available")

DEFAULT_URLS: str = ",".join(f"http://localhost:{port}" for port in (9931, 9932, 9935))
ENV_FILE: Path = REPO_DIR / "llama-cpp" / "llama-cpp.env"


@pytest.fixture(autouse=True)
def _no_benchmark_guard(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests of the benchmarks neither depend on the CPU load nor take the lock of the real benchmarks."""
    monkeypatch.setattr(guard, "LOCK_PATH", tmp_path_factory.getbasetemp() / "benchmark.lock")
    monkeypatch.setattr(guard, "cpu_load", lambda: 0.0)


@dataclass(frozen=True, slots=True)
class Backend:
    """A running LLM server with a loaded chat model."""

    name: str
    server: bench_http.Server
    model: str
    api_key: str | None

    @property
    def is_vllm(self) -> bool:
        """Whether the server is vLLM."""
        return isinstance(self.server, bench_http.VllmServer)


def api_key() -> str | None:
    """The API key of the local servers."""
    if key := os.environ.get("LLAMA_API_KEY"):
        return key
    return bench_http.read_env_key(ENV_FILE) if ENV_FILE.exists() else None


def is_loaded_chat_model(model: dict[str, Any]) -> bool:
    """Whether the model is a chat model that is loaded (always true for servers without a router)."""
    status = model.get("status")
    # Embedding models and rerankers (e.g. of a llama.cpp router) serve no chat completions
    is_pooling = (any(k in model["id"].lower() for k in ("embed", "rerank"))
                  or "--embeddings" in ((status or {}).get("args") or []))
    return not is_pooling and (status is None or status.get("value") == "loaded")


def listens(url: str) -> bool:
    """Whether something accepts connections at the host and port of the URL."""
    parts = urllib.parse.urlsplit(url)
    try:
        socket.create_connection((parts.hostname or "localhost", parts.port or 80), timeout=1).close()
    except OSError:
        return False
    return True


def discover_backends() -> list[Backend]:
    """The local servers that answer and have a loaded chat model."""
    key = api_key()
    backends = []
    for url in (u.strip() for u in os.environ.get("AGX_AI_TEST_URLS", DEFAULT_URLS).split(",")):
        if not url or not listens(url):
            continue
        try:
            server = bench_http.connect(url, key, timeout=120)
            models = server.models()
        except (SystemExit, OSError):  # e.g. a server that is starting or busy resets the connection
            continue
        model = next((m["id"] for m in models if is_loaded_chat_model(m)), None)
        if model is None or isinstance(server, bench_http.OvmsServer):
            continue
        name = "vllm" if isinstance(server, bench_http.VllmServer) else "llama.cpp"
        backends.append(Backend(f"{name}@{url}", server, model, key))
    return backends


_backends: list[Backend] | None = None


def backends() -> list[Backend]:
    """The local backends, discovered once per test session."""
    global _backends  # noqa: PLW0603 (a cache for the parametrization)
    if _backends is None:
        _backends = discover_backends()
    return _backends


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the option for the slow tests."""
    parser.addoption("--run-slow", action="store_true", help="run also the slow tests (e.g. LaTeX builds)")


def pytest_configure(config: pytest.Config) -> None:
    """Register the markers."""
    config.addinivalue_line("markers", "backend: the test needs a running LLM server (skipped if there is none)")
    config.addinivalue_line("markers", "slow: the test takes tens of seconds (run with --run-slow)")


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Run the tests with a ``backend``, ``llama_backend`` or ``vllm_backend`` argument once per local server."""
    for name, kind in (("backend", None), ("llama_backend", "llama.cpp"), ("vllm_backend", "vllm")):
        if name in metafunc.fixturenames:
            found = [b for b in backends() if kind is None or b.name.startswith(kind)]
            if found:
                metafunc.parametrize(name, found, ids=[b.name for b in found])
            else:
                metafunc.parametrize(name, [pytest.param(None, marks=pytest.mark.skip(
                    reason=f"no local {kind or 'LLM'} server with a loaded chat model"))])


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark the tests that use a backend, and skip the slow tests unless --run-slow is given."""
    skip_slow = pytest.mark.skip(reason="slow; run with --run-slow")
    for item in items:
        if {"backend", "llama_backend", "vllm_backend"} & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.backend)
        if "slow" in item.keywords and not config.getoption("--run-slow"):
            item.add_marker(skip_slow)


@pytest.fixture
def fake_llama() -> Iterator[FakeServer]:
    """A fake llama-server router."""
    with FakeServer("llama") as server:
        yield server


@pytest.fixture
def fake_vllm() -> Iterator[FakeServer]:
    """A fake vLLM server."""
    with FakeServer("vllm") as server:
        yield server


@pytest.fixture
def fake_ovms() -> Iterator[FakeServer]:
    """A fake OpenVINO Model Server."""
    with FakeServer("ovms") as server:
        yield server


@pytest.fixture
def results_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the default results directory of the benchmarks to a temporary directory."""
    from agx_ai import benchmark  # noqa: PLC0415

    monkeypatch.setattr(benchmark, "RESULTS_DIR", tmp_path)
    for module in ("bench_http", "quality_http", "embedding_retrieval_eval"):
        monkeypatch.setattr(f"agx_ai.benchmark.{module}.RESULTS_DIR", tmp_path)
    monkeypatch.setenv("LLAMA_BENCH_HOSTNAME", "test-host")
    return tmp_path
