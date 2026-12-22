// The protocol for prompt chunks between the vLLM process (agx_offload.py, server.cpp) and the Radeon VII's expert worker
// (../../vllm-rtx3090-nemochonk/rvii_experts/worker.hip): a segment of its own in /dev/shm, next to that of the decode steps (rvii.h), so that a worker
// without it still serves those.
//
// The worker creates it. The vLLM process writes the batches of one block's (token, expert) pairs, the RTX 3090 copies x
// into it and then writes `number`; the worker computes y and writes done_ns, then `done`. One block at a time. The
// experts stay in their slots meanwhile: the server starts no swaps (Rvii::prompt_begin).
//
// A batch is one expert for up to BATCH tokens. The places without a token have the token MAX_TOKENS and the
// weight 0.
#pragma once
#include <cstdint>

namespace nemo_prompt {

constexpr char SHM_NAME[] = "/nemochonk-rvii-prompt";
constexpr uint64_t MAGIC = 0x52564949'50524f4dull;  // "RVIIPROM"
constexpr int VERSION = 1;
constexpr int LATENT = 768, MAX_TOKENS = 8192, BATCH = 16;
// All 10 experts of all tokens, and one incomplete batch per expert
constexpr int MAX_BATCHES = MAX_TOKENS * 10 / BATCH + 512;

struct alignas(4096) Segment {
  uint64_t magic;
  int32_t version, ready, worker;  // the worker's number, as in rvii.h
  alignas(64) int32_t tokens, batches;
  alignas(64) uint64_t number;
  alignas(64) uint64_t done;
  uint64_t start_ns, done_ns;  // CLOCK_MONOTONIC: when the worker had seen the number, and when y was complete
  alignas(4096) int32_t slot[MAX_BATCHES];
  int32_t token[MAX_BATCHES][BATCH];
  float weight[MAX_BATCHES][BATCH];
  alignas(4096) uint16_t x[MAX_TOKENS][LATENT];  // FP16
  alignas(4096) float y[MAX_TOKENS][LATENT];     // the sum of the weighted outputs of the batches' experts
};

}  // namespace nemo_prompt
