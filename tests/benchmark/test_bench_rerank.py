"""Tests of agx_ai.benchmark.bench_rerank with a fake vLLM server."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agx_ai.benchmark import bench_rerank as br
from tests.fake_server import FakeServer


def test_make_documents_lengths_and_wrap() -> None:
    words = [str(i) for i in range(10)]
    docs = br.make_documents(words, 3, 4, 8)
    assert docs == ["8 9 0 1", "2 3 4 5", "6 7 8 9"]
    assert br.make_documents(words, 1, 4, 0) == ["0 1 2 3"]
    with pytest.raises(ValueError, match="no words"):
        br.make_documents([], 1, 1, 0)


def test_corpus_words_is_deterministic() -> None:
    words = br.corpus_words(limit=1000)
    assert len(words) >= 1000
    assert br.corpus_words(limit=1000) == words


def test_main_appends_result(fake_vllm: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                             capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "out.jsonl"
    monkeypatch.setattr("sys.argv", [
        "br", "--url", fake_vllm.url, "--questions", "3", "--docs", "5", "--doc-tokens", "40", "--concurrency", "2",
        "--hostname", "test-host", "--output", str(output), "--label", "x"])
    br.main()
    result = json.loads(output.read_text().splitlines()[0])
    assert result["host"] == "test-host"
    assert (result["questions"], result["docs"], result["concurrency"]) == (3, 5, 2)
    # The fake tokenizer splits at spaces: 40 words per document, plus the query
    assert 3 * 5 * 40 < result["prompt_tokens"] < 3 * 5 * 50
    assert result["tokens_per_s"] > 0
    reranks = [p for _, path, p in fake_vllm.requests if path == "/rerank"]
    assert len(reranks) == 4  # one warmup and three timed
    assert len({r["cache_salt"] for r in reranks}) == 4
    assert len({r["documents"][0] for r in reranks}) == 4  # other documents for every question
    assert "| x | 5 x ~40 tokens, concurrency 2 |" in capsys.readouterr().out


def test_images(fake_vllm: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    common = ["br", "--url", fake_vllm.url, "--questions", "1", "--warmup", "0", "--docs", "2", "--doc-tokens", "5",
              "--image-size", "16x8", "--hostname", "test-host", "--output", str(tmp_path / "out.jsonl")]
    for extra in ([], ["--embed"]):
        monkeypatch.setattr("sys.argv", common + extra)
        br.main()
    documents = next(p for _, path, p in fake_vllm.requests if path == "/rerank")["documents"]
    embedded = [p["messages"][0]["content"] for _, path, p in fake_vllm.requests if path == "/v1/embeddings"]
    assert [d["content"] for d in documents] == embedded
    assert [part["type"] for part in embedded[0]] == ["image_url", "text"]
    assert embedded[0][0] != embedded[1][0]  # another image for each document
