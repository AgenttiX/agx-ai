// The protocol between the CPU expert server (server.cpp) and the Radeon VII's expert worker (rvii_experts/worker.hip):
// one segment in /dev/shm (both containers use ipc: host).
//
// The worker keeps some experts of each block in its VRAM and writes which (slot_of) before it sets ready. The CPU
// server sends it the jobs of those experts in a decode step: it writes the request, then req_number (release); the
// worker computes them while the CPU computes the others, and writes y and done_ns (CLOCK_MONOTONIC, the same clock as
// the CPU server's std::chrono::steady_clock), then resp_number. A job has up to 4 tokens.
#pragma once
#include <cstdint>

namespace nemo_rvii {

constexpr char SHM_NAME[] = "/nemochonk-rvii";
constexpr uint64_t MAGIC = 0x52564949'4e454d4full;  // "NEMORVII"
constexpr int VERSION = 2;
constexpr int BLOCKS = 29, EXPERTS = 512, LATENT = 768, MAX_TOKENS = 16, JOB_TOKENS = 4;
constexpr int MAX_JOBS = MAX_TOKENS * 10;

struct Job {
  int32_t slot, n;
  int32_t token[JOB_TOKENS];
  float weight[JOB_TOKENS];
};

struct alignas(64) Segment {
  uint64_t magic;
  int32_t version, ready;  // ready: 1 once slot_of and the experts are in place
  uint64_t heartbeat;      // increased by the worker every 10 ms
  int32_t worker_pid, slots;
  int32_t slot_of[BLOCKS][EXPERTS];  // the worker's slot of an expert, -1 if it does not have it
  alignas(64) uint64_t req_number;
  int32_t tokens, jobs;
  Job job[MAX_JOBS];
  alignas(64) float x[MAX_TOKENS][LATENT];
  alignas(64) uint64_t resp_number;
  uint64_t done_ns;  // when the worker had the answer: the CPU server measures the worker's latency with it
  alignas(64) float y[MAX_TOKENS][LATENT];
};

}  // namespace nemo_rvii
