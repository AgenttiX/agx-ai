// The protocol between the CPU expert server (server.cpp) and the Radeon VII's expert worker
// (../../vllm-rtx3090-nemochonk/rvii_experts/worker.hip):
// one segment in /dev/shm (both containers use ipc: host).
//
// The worker keeps some experts of each block in its VRAM and writes which (slot_of) before it sets ready. The CPU
// server sends it the jobs of those experts in a decode step: it writes the request, then req_number (release); the
// worker computes them while the CPU computes the others, and writes y and done_ns (CLOCK_MONOTONIC, the same clock as
// the CPU server's std::chrono::steady_clock), then resp_number. A job has up to 4 tokens.
//
// The server can replace experts of the worker (agx_offload.py: those that the latest steps used more): it stops using
// the old ones, writes a batch of swaps, then swap_number; a thread of the worker copies the new experts from the vLLM
// process's RAM (layout.h) to their slots, updates slot_of, and writes swap_done, after which the server uses them. One
// batch at a time.
#pragma once
#include <cstdint>

namespace nemo_rvii {

constexpr char SHM_NAME[] = "/nemochonk-rvii";
constexpr uint64_t MAGIC = 0x52564949'4e454d4full;  // "NEMORVII"
constexpr int VERSION = 3;
constexpr int BLOCKS = 29, EXPERTS = 512, LATENT = 768, MAX_TOKENS = 16, JOB_TOKENS = 4;
constexpr int MAX_JOBS = MAX_TOKENS * 10, MAX_SWAPS = 16;

struct Job {
  int32_t slot, n;
  int32_t token[JOB_TOKENS];
  float weight[JOB_TOKENS];
};

struct Swap {
  int32_t slot, block, expert;
};

struct alignas(64) Segment {
  uint64_t magic;
  int32_t version, ready;  // ready: 1 once slot_of and the experts are in place
  uint64_t heartbeat;      // increased by the worker every 10 ms
  int32_t worker, slots;   // a number of its own for each start of the worker (its PID is always 1 in a container)
  int32_t slot_of[BLOCKS][EXPERTS];  // the worker's slot of an expert, -1 if it does not have it
  alignas(64) uint64_t req_number;
  int32_t tokens, jobs;
  Job job[MAX_JOBS];
  alignas(64) float x[MAX_TOKENS][LATENT];
  alignas(64) uint64_t resp_number;
  uint64_t done_ns;  // when the worker had the answer: the CPU server measures the worker's latency with it
  alignas(64) float y[MAX_TOKENS][LATENT];
  alignas(64) uint64_t swap_number;
  int32_t swaps;
  Swap swap[MAX_SWAPS];
  alignas(64) uint64_t swap_done;
  int32_t can_swap;  // whether the worker has the vLLM process's experts (layout.h)
};

}  // namespace nemo_rvii
