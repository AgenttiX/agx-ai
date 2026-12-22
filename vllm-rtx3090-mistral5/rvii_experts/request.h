// A request as the worker (worker.hip) writes it into the VRAM for the kernels (kernels.hip).
#pragma once
#include <cstddef>
#include <cstdint>

#include "rvii.h"

namespace nemo_request {

constexpr int NEURONS = 4096, LATENT = nemo_rvii::LATENT;
// An expert in the layout of the RAM (../../vllm-mistral5/experts/layout.h): w1, s1, w2, s2
constexpr size_t W1 = static_cast<size_t>(NEURONS) * LATENT / 2, S1 = static_cast<size_t>(NEURONS) * LATENT / 32;
constexpr size_t EXPERT_BYTES = 2 * (W1 + S1);
// (token, expert) pairs: a job of rvii.h with n tokens becomes n of them
constexpr int MAX_PAIRS = nemo_rvii::MAX_JOBS * nemo_rvii::JOB_TOKENS;
// Of the 4 words (8 weights each) of a block of 32 inputs, the kernels decode the first ones with bit operations, which
// needs the inputs k and k + 4 of these words next to each other (x below).
constexpr int BIT_WORDS = 2;

struct Pair {
  int32_t slot, token;
  float weight;
};

struct Request {
  int32_t groups, tokens;  // workgroups of the launch
  uint64_t number;         // written to the flag at the end
  Pair pair[MAX_PAIRS];
  uint16_t x[nemo_rvii::MAX_TOKENS][LATENT];  // FP16
  uint32_t table[256];                        // the two E2M1 values of a byte as FP16
};

// Fixed-point sums of y (gfx906 has no float atomics in global memory): +-8.6e9 in steps of 1e-9
constexpr float FIXED = 0x1p30f;

}  // namespace nemo_request
