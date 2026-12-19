// Which experts to keep in the VRAM and on the Radeon VII: scores of the latest usage (placement.cu, agx_offload.py).
//
// The usage depends on the topic: the 104 experts per block of a fixed ranking compute 24-60 % of the (token, expert)
// pairs of an answer, its own most used ones ~83 % (README.md, "Experts that follow the conversation"). Each expert has a
// score per block: the pairs of the decode steps, which halve in half_life steps. A new prompt reduces the old scores to
// `carry` pairs per block and adds the ranking's and the prompt's own usage with theirs, as the prompt says something
// about the answer, also about a new topic.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "bridge.h"

namespace nemo {

struct Replacement {
  int block, in, out;  // the new and the old expert
  float gain;
};

// Whether a batch of replacements fits a slot table [BLOCKS][EXPERTS] (the slot of an expert in the VRAM, negative for the
// others): each old expert has a slot, and each new one has none. A batch is chosen as if all earlier ones were in place,
// so it only fits after them: out of order, it can replace an expert that has no slot yet, and its weights would be
// written in front of the first slot.
inline bool fits(const int* slots, const std::vector<Replacement>& batch) {
  return std::all_of(batch.begin(), batch.end(), [slots](const Replacement& r) {
    return slots[r.block * EXPERTS + r.out] >= 0 && slots[r.block * EXPERTS + r.in] < 0;
  });
}

// The buffer with the oldest batch that is not in its place yet, or -1. Number: the batches' numbers, 0 for a buffer without
inline int oldest(const uint64_t* number, int buffers) {
  int best = -1;
  for (int i = 0; i < buffers; ++i)
    if (number[i] && (best < 0 || number[i] < number[best])) best = i;
  return best;
}

class Scores {
 public:
  double half_life = 300, carry = 1500, prior_pairs = 700, prompt_pairs = 1500;

  // prior [BLOCKS][EXPERTS]: the ranking's usage, 0 for the experts that this GPU does not own
  explicit Scores(const float* prior) : prior_(prior, prior + SIZE), scores_(SIZE), prompt_(SIZE) {
    normalize(prior_);
    for (int i = 0; i < SIZE; ++i) scores_[i] = prior_pairs * prior_[i];
  }

  bool owned(int block, int expert) const { return prior_[block * EXPERTS + expert] > 0.f; }
  float at(int block, int expert) const { return scores_[block * EXPERTS + expert]; }

  // The pairs of a block in a chunk of a prompt [EXPERTS]
  void add_prompt(int block, const int64_t* pairs) {
    for (int e = 0; e < EXPERTS; ++e)
      if (owned(block, e)) prompt_[block * EXPERTS + e] += pairs[e];
  }

  // The prompt is complete
  void start_answer() {
    normalize(prompt_);
    normalize(scores_);
    for (int i = 0; i < SIZE; ++i) scores_[i] = carry * scores_[i] + prior_pairs * prior_[i] + prompt_pairs * prompt_[i];
    std::fill(prompt_.begin(), prompt_.end(), 0.f);
  }

  // The pairs [BLOCKS][EXPERTS] of some decode steps
  void add_steps(const int32_t* pairs, int steps) {
    const float decay = std::pow(0.5, steps / half_life);
    for (int i = 0; i < SIZE; ++i) scores_[i] = scores_[i] * decay + (prior_[i] > 0.f ? pairs[i] : 0);
  }

  // The replacements in a set, the largest gain first: each block's best expert outside replaces its worst one inside, and
  // so on, while its score is at least factor times the old one's plus margin. inside(b, e), outside(b, e): whether an
  // expert is in the set, and whether it can come into it; score(b, e): e.g. at().
  template <typename In, typename Out, typename Score>
  static std::vector<Replacement> replacements(In inside, Out outside, Score score, float factor, float margin) {
    std::vector<Replacement> all;
    std::vector<std::pair<float, int>> in, out;
    for (int b = 0; b < BLOCKS; ++b) {
      in.clear();
      out.clear();
      for (int e = 0; e < EXPERTS; ++e) {
        if (inside(b, e)) in.emplace_back(score(b, e), e);
        else if (outside(b, e)) out.emplace_back(-score(b, e), e);
      }
      std::sort(in.begin(), in.end());
      std::sort(out.begin(), out.end());
      for (size_t i = 0; i < std::min(in.size(), out.size()); ++i) {
        const float s_old = in[i].first, s_new = -out[i].first;
        if (s_new < factor * s_old + margin) break;
        all.push_back(Replacement{b, out[i].second, in[i].second, s_new - s_old});
      }
    }
    std::stable_sort(all.begin(), all.end(), [](const Replacement& x, const Replacement& y) { return x.gain > y.gain; });
    return all;
  }

 private:
  static constexpr int SIZE = BLOCKS * EXPERTS;

  static void normalize(std::vector<float>& v) {  // each block to a sum of 1, if it has any
    for (int b = 0; b < BLOCKS; ++b) {
      double sum = 0;
      for (int e = 0; e < EXPERTS; ++e) sum += v[b * EXPERTS + e];
      if (sum > 0)
        for (int e = 0; e < EXPERTS; ++e) v[b * EXPERTS + e] /= sum;
    }
  }

  std::vector<float> prior_, scores_, prompt_;
};

}  // namespace nemo
