// Shared-memory protocol between vLLM serving Qwen4-35B-A3B on the RTX 3090 (qwen4_rvii.py of qwen4.patch) and the
// Radeon VII expert worker (qwen4_rvii_worker.hip, in a ROCm container). Both containers share the host's /dev/shm
// (ipc: host). See README.md.
//
// The worker keeps the routed experts of some layers in the Radeon VII's VRAM. For those layers, the RTX 3090 computes
// the router, sends the routing (top-8 ids and weights) and x of the layer's tokens, and waits for y, the weighted sum
// of the selected experts' outputs. Both sides of a request are GPU kernels: the RTX 3090 writes the request into the
// segment (host-registered, zero-copy) and polls the response in a kernel, so the round trip can be captured in its
// CUDA graphs; the worker's CPU thread polls the requests and launches its kernels.
//
// Expert math: y = sum_k w_k W_down_e_k (silu(W_gate_e_k x) * (W_up_e_k x)), with the checkpoint's compressed-tensors
// int4 weights (pack-quantized, symmetric, group size 128): weight_packed int32 [N, K/8], nibble j (low nibble first)
// of [n][r] is u = q + 8 of row n, column k = 8 r + j; weight_scale bf16 [N, K/128]; w[n][k] = (u - 8) * s[n][k / 128].
//   gate/up: K = H = 2048 -> N = I = 512; down: K = I = 512 -> N = H = 2048.
#pragma once
#include <stdint.h>

#define Q4R_SHM_NAME "/qwen4-rvii"  // shm_open name, i.e. /dev/shm/qwen4-rvii
#define Q4R_MAGIC 0x4949565234345751ULL  // "QW44RVII" in little endian
#define Q4R_VERSION 2  // 2: two prefill slots

#define Q4R_L 40     // layers
#define Q4R_E 256    // routed experts per layer
#define Q4R_H 2048   // hidden size
#define Q4R_I 512    // intermediate size of an expert
#define Q4R_TOPK 8
#define Q4R_MAXT 8   // tokens of a decode request (1 + the drafted tokens of one sequence)
#define Q4R_JOBN 4   // tokens per job of the decode kernel: an expert with more tokens is computed as two jobs
#define Q4R_MAXJ (Q4R_MAXT * Q4R_TOPK)
#ifndef Q4R_PF_MAXT
#define Q4R_PF_MAXT 2304  // tokens of a prefill request (at least vLLM's max-num-batched-tokens; 2 blocks of 1152)
#endif

// Header at offset 0.
struct Q4rHeader {
  uint64_t magic;       // Q4R_MAGIC, written by the worker when it creates the segment
  uint32_t version;     // Q4R_VERSION
  uint32_t ready;       // 1 after the map and the weights are loaded; 0 while loading and after the worker exits
  uint32_t L, E, H, I, topk, maxt, pf_maxt;
  uint32_t n_experts;   // experts in the Radeon VII's VRAM
  int64_t worker_pid;
  uint64_t heartbeat;   // incremented by the worker every 20 ms while it runs (also while busy)
};

// Map at 4096: int16 map[L][E], the worker's slot of the expert (>= 0) if it is in the Radeon VII's VRAM, else -1.
// Written before ready = 1 and not changed while ready = 1. vLLM sends only layers whose experts are all there.
#define Q4R_MAP 4096

// Decode request at 65536 (T <= Q4R_MAXT tokens): the RTX 3090 writes T, layer, ids, w and x, then seq (release,
// strictly increasing over both kinds of requests).
#define Q4R_REQ 65536
#define Q4R_REQ_IDS (Q4R_REQ + 64)                              // int32 ids[MAXT][TOPK]
#define Q4R_REQ_W (Q4R_REQ_IDS + 4 * Q4R_MAXT * Q4R_TOPK)        // float w[MAXT][TOPK]
#define Q4R_REQ_X (Q4R_REQ + 4096)                              // float x[MAXT][H]
// Decode response: the worker's kernel writes y, then seq = the request's seq (release).
#define Q4R_RESP (Q4R_REQ_X + 4 * Q4R_MAXT * Q4R_H)             // int64 seq
#define Q4R_RESP_Y (Q4R_RESP + 64)                              // float y[MAXT][H]
// Prefill requests (1 <= T <= Q4R_PF_MAXT tokens; T <= Q4R_MAXT only from micro-batches), the same order of writes,
// in Q4R_PF_SLOTS slots: vLLM's two micro-batches of a chunk (dual batch overlap) use one each, so that the RTX 3090
// computes the attention of one while the Radeon VII computes the experts of the other. The worker serves the pending
// slot with the lowest seq first. The offsets below are those of slot 0; slot s is Q4R_PF_SLOT_BYTES * s further.
#define Q4R_PF_SLOTS 2
#define Q4R_PF (Q4R_RESP_Y + 4 * Q4R_MAXT * Q4R_H + 4096)       // int64 seq, int32 T, int32 layer
#define Q4R_PF_IDS (Q4R_PF + 4096)                              // int32 ids[PF_MAXT][TOPK]
#define Q4R_PF_W (Q4R_PF_IDS + 4 * Q4R_PF_MAXT * Q4R_TOPK)       // float w[PF_MAXT][TOPK]
#define Q4R_PF_X (Q4R_PF_W + 4 * Q4R_PF_MAXT * Q4R_TOPK)         // bf16 x[PF_MAXT][H]
#define Q4R_PF_RESP (Q4R_PF_X + 2 * Q4R_PF_MAXT * Q4R_H)         // int64 seq
#define Q4R_PF_Y (Q4R_PF_RESP + 4096)                           // bf16 y[PF_MAXT][H]
#define Q4R_PF_SLOT_BYTES ((Q4R_PF_Y + 2 * Q4R_PF_MAXT * Q4R_H - Q4R_PF + 4095) / 4096 * 4096)
#define Q4R_SHM_BYTES (Q4R_PF + Q4R_PF_SLOTS * Q4R_PF_SLOT_BYTES)

// Offsets within a request: int64 seq at 0, int32 T at 8, int32 layer at 12.
