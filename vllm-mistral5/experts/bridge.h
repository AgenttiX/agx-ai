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

// The cold experts that the next block probably needs (NEMOCHONK_PREDICT, predict.cu), the most probable first. The CPU
// reads them into its L3 caches until the next request comes.
constexpr int PREDICTED = 60;

struct alignas(64) Prediction {
  uint64_t bell;  // of the request that it belongs to
  int32_t block, n;
  int32_t ids[PREDICTED];
};

struct alignas(64) Shared {
  uint64_t doorbell;  // number * 64 + block
  uint64_t pad[7];
  Request requests[BLOCKS];
  Response responses[BLOCKS];
  Prediction predictions[BLOCKS];  // by the block of the request
};

// The cold experts that the GPU computes itself in a decode step, in VRAM (bridge.cu: submit_kernel, direct_kernel)
constexpr int DIRECT_TOKENS = 4;  // only in steps of up to this many tokens
constexpr int DIRECT_MAX = 8;     // experts per step and GPU

struct Direct {
  int n;
  int expert[DIRECT_MAX];
  float weight[DIRECT_MAX][DIRECT_TOKENS];
  float sum[DIRECT_TOKENS * LATENT];  // of their outputs
};

// Tensor parallelism: the jobs of one GPU's CPU server, in memory that the servers of the other GPUs can read and claim
// from (server.cpp, "Board"). A job is a range of neurons of one expert. With one GPU and NEMOCHONK_PREDICT, the server
// has a board of its own, for its lists per L3 cache.
constexpr int BOARD_JOBS = 1000;
constexpr int BOARD_LISTS = 8;  // L3 caches: 8 CCXs of the 3970X with 2 threads each (agx-z2e), 4 on the 3975WX's

struct BoardJob {
  int32_t expert;         // of the request's block
  int16_t first, n;       // its pairs in pair_tokens and pair_weights
  int16_t r0, r1;         // its neurons
};

// The jobs of a board for the cores of one L3 cache (all jobs are in the first list without NEMOCHONK_PREDICT)
struct alignas(64) BoardList {
  // The request (its doorbell) * 2^20 + the number of jobs * 2^10 + the next job that nobody has claimed
  uint64_t state;
  int32_t first;  // its first job
};

struct alignas(64) Board {
  BoardList lists[BOARD_LISTS];
  BoardJob jobs[BOARD_JOBS];
  int32_t pair_tokens[STEP_TOKENS * TOP_K];
  float pair_weights[STEP_TOKENS * TOP_K];
};

}  // namespace nemo
