"""The scores that choose the experts in the VRAM for Mistral 5 Nano (vllm-rtx3090-nemochonk/experts/placement.h)."""

from pathlib import Path
import shutil
import subprocess

import pytest

EXPERTS: Path = Path(__file__).parents[1] / "vllm-rtx3090-nemochonk" / "experts"

PROGRAM: str = r"""
#include "placement.h"
#include <cstdio>
using namespace nemo;
#define CHECK(x) if (!(x)) { std::printf("failed: %s\n", #x); return 1; }
int main() {
  std::vector<float> prior(BLOCKS * EXPERTS);
  for (int b = 0; b < BLOCKS; ++b)
    for (int e = 0; e < 500; ++e) prior[b * EXPERTS + e] = 500 - e;  // 0 is the most used; 500-511 are not owned
  Scores s(prior.data());
  std::vector<char> hot(BLOCKS * EXPERTS);
  for (int b = 0; b < BLOCKS; ++b)
    for (int e = 0; e < 100; ++e) hot[b * EXPERTS + e] = 1;
  const auto choose = [&] {
    return Scores::replacements([&](int b, int e) { return hot[b * EXPERTS + e] != 0; },
                                [&](int b, int e) { return s.owned(b, e); }, [&](int b, int e) { return s.at(b, e); },
                                1.3f, 2.f);
  };
  CHECK(choose().empty());  // the ranking's own choice
  CHECK(!s.owned(0, 505));
  // A prompt that uses experts 300 and 505 of block 3: only the owned one comes in, for the least used hot expert
  std::vector<int64_t> pairs(EXPERTS);
  pairs[300] = 900;
  pairs[505] = 900;
  s.add_prompt(3, pairs.data());
  s.start_answer();
  auto r = choose();
  CHECK(r.size() == 1 && r[0].block == 3 && r[0].in == 300 && r[0].out == 99);
  // Decode steps: the largest gain first
  std::vector<int32_t> steps(BLOCKS * EXPERTS);
  steps[5 * EXPERTS + 400] = 100;
  steps[6 * EXPERTS + 401] = 5000;
  s.add_steps(steps.data(), 8);
  r = choose();
  CHECK(r.size() == 3 && r[0].block == 6 && r[0].in == 401 && r[1].block == 3 && r[2].block == 5);
  // Batches that depend on each other: 1 replaces 0, then 2 replaces 1. Only in this order do they fit.
  std::vector<int> slots(BLOCKS * EXPERTS, -1);
  slots[0] = 7;
  const std::vector<Replacement> first{{0, 1, 0, 1.f}}, second{{0, 2, 1, 1.f}};
  CHECK(fits(slots.data(), first) && !fits(slots.data(), second));
  slots[0] = -1;
  slots[1] = 7;
  CHECK(!fits(slots.data(), first) && fits(slots.data(), second));
  // The second batch is in the first buffer
  uint64_t number[2] = {2, 1};
  CHECK(oldest(number, 2) == 1);
  number[1] = 0;
  CHECK(oldest(number, 2) == 0);
  number[0] = 0;
  CHECK(oldest(number, 2) == -1);
  // Old usage fades
  const float before = s.at(6, 401);
  std::fill(steps.begin(), steps.end(), 0);
  s.add_steps(steps.data(), 300);
  CHECK(s.at(6, 401) < 0.51f * before && s.at(6, 401) > 0.49f * before);
  return 0;
}
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_scores(tmp_path: Path) -> None:
    """The hot experts change with the prompt's and the steps' usage, and only among this GPU's experts."""
    source = tmp_path / "test.cpp"
    source.write_text(PROGRAM)
    subprocess.run(["g++", "-std=c++20", "-O1", f"-I{EXPERTS}", str(source), "-o", str(tmp_path / "test")], check=True)
    result = subprocess.run([str(tmp_path / "test")], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout
