"""Tests of agx_ai.benchmark.vllm.parallel_check."""

import random
import re

from agx_ai.benchmark.vllm import parallel_check


def number_of(prompt: str) -> str:
    match = re.search(r"# The secret number of project (\d+) is (\d+)\.", prompt)
    assert match is not None
    assert prompt.endswith(f"What is the secret number of project {match[1]}?")
    return match[2]


def test_make_prompt() -> None:
    text = parallel_check.source_text()
    for length in parallel_check.LENGTHS:
        prompt, number = parallel_check.make_prompt(random.Random(length), text, length)
        assert number_of(prompt) == number
        assert length < len(prompt) < length + 200


def test_right_answers() -> None:
    result = parallel_check.run_clients(number_of, clients=3, seconds=0.05)
    assert result.answers >= 3
    assert result.wrong is None


def test_stops_at_a_wrong_answer() -> None:
    result = parallel_check.run_clients(lambda _: "appe appe", clients=2, seconds=60)
    assert result.answers <= 2
    assert result.wrong is not None
    assert result.wrong[1] == "appe appe"


def test_a_dead_server_is_wrong() -> None:
    def ask(_prompt: str) -> str:
        raise ConnectionResetError("gone")

    result = parallel_check.run_clients(ask, clients=1, seconds=60)
    assert result.wrong is not None
    assert "gone" in result.wrong[1]
