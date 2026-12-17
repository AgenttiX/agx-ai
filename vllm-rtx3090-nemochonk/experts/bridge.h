// The shared-memory layout between the RTX 3090 (bridge.cu) and the CPU (server.cpp): pinned host memory.
//
// One request is in flight at a time, as the MoE blocks run one after another: the GPU writes the request of a block to
// the block's slot and then rings the doorbell with the request's number; the CPU computes, writes the result to the
// block's response slot and then its number. Every write of a number is a release, every read of one an acquire.
#pragma once
#include <cstddef>
#include <cstdint>

namespace nemo {

constexpr int LATENT = 768, TOP_K = 10, EXPERTS = 512;
constexpr int BLOCKS = 29;       // MoE blocks of the model (28) and of the MTP drafter
constexpr int STEP_TOKENS = 16;  // most tokens of a decode step

struct alignas(64) Request {
  int32_t tokens, block;
  int32_t pad[14];
  int32_t ids[STEP_TOKENS * TOP_K];  // -1: computed by the GPU, or padding
  float weights[STEP_TOKENS * TOP_K];
  alignas(64) uint16_t x[STEP_TOKENS * LATENT];  // BF16
};

struct alignas(64) Response {
  uint64_t number;
  int32_t pad[14];
  float y[STEP_TOKENS * LATENT];
};

struct alignas(64) Shared {
  uint64_t doorbell;  // number * 64 + block
  uint64_t pad[7];
  Request requests[BLOCKS];
  Response responses[BLOCKS];
};

}  // namespace nemo
