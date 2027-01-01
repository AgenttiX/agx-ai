// Radeon VII expert worker for Qwen4-35B-A3B served by vLLM on the RTX 3090: keeps the routed experts of some layers
// in the Radeon VII's VRAM and computes them on request of the RTX 3090, over the shared-memory protocol of
// qwen4_rvii_protocol.h. See README.md. The kernels are those of ../../vllm-rtx3090-flash-next/rvii_experts
// (rvii_worker.hip, for Qwen3.8-Flash-Next), for Qwen4's sizes (H 2048, I 512) and its routing (the worker groups the
// tokens' top-8 experts into jobs itself).
//
// Weights: q4r_prepare.py repacks them so that every wavefront reads contiguous 1 KiB per load instruction. Per expert
// (EXPERT_BYTES, all sections multiples of 256 B):
//   gate/up qweight: [cb 8][g 16][s 8][lane 64] x 16 B = {gate r, up r, gate r+1, up r+1} (int32 each) of column
//     c = 64 cb + lane, r = 16 g + 2 s (packed rows of 8 k, low nibble first)
//   gate/up scales:  [cb 8][g 16][lane 64] x {gate, up} fp16
//   down qweight:    [cb 32][g 4][s 4][lane 64] x 16 B = rows r..r+3 of column c = 64 cb + lane, r = 16 g + 4 s
//   down scales:     [cb 32][g 4][lane 64] fp16
// Math: per quantization group g (128 k, zero point 8), y = s_g * sum_k (q_k - 8) x_k. The activations (x, and
// SiLU(gate) * up) are quantized per 64 values to 24-bit integers (as exact as FP32 relative to the block's range,
// see quant64), so that the products with the int4 weights are exact integer dot products (v_dot8_u32_u4: 8 products
// per instruction, without converting the weights); the rest is FP32.
//
// A decode request is one kernel launch (k_req) whose workgroups have three roles, in the order of dispatch:
//   copy:    x (64 k per workgroup, a token per wave) from the shared memory (zero-copy, host-registered) to planes;
//   gate/up: + SiLU, 64 intermediate columns x 4 groups per workgroup (32 per job);
//   down:    64 hidden columns per workgroup, whose waves take (job, group) units (32 S workgroups).
// Each role waits (spinning on flags in VRAM, set to the request's generation number) only for the data that it
// needs, after it has issued the loads of its weights: so the weight loads overlap with the earlier roles' work. The
// waits cannot deadlock, as the workgroups that they wait for have lower indices and are dispatched first. The last
// down workgroups write y straight into the shared memory, and the very last one writes the response seq: the worker
// thread does not wait for the kernel.
#include <hip/hip_runtime.h>
#include <immintrin.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "qwen4_rvii_protocol.h"

#define CK(x)                                                                                    \
  do {                                                                                           \
    hipError_t e_ = (x);                                                                         \
    if (e_ != hipSuccess) {                                                                      \
      fprintf(stderr, "q4rvii: %s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));    \
      exit(1);                                                                                   \
    }                                                                                            \
  } while (0)

namespace {

// MAXT: tokens of a request (rows of x and y, 8 since 2026-11-26); JN: tokens of a job (an expert with more tokens
// comes as two jobs), which the gate/up and down kernels handle with one wave per token.
constexpr int H = Q4R_H, I = Q4R_I, MAXT = Q4R_MAXT, JN = Q4R_JOBN, MAXJ = Q4R_MAXJ, L = Q4R_L, E = Q4R_E;
constexpr int TOPK = Q4R_TOPK;
static_assert(JN == 4, "the kernels use one of the 4 waves per job token");
constexpr int NXB = H / 64;   // 64-k blocks of x (copy workgroups)
constexpr int NGU = H / 128;  // quantization groups of gate/up
constexpr int CBI = I / 64;   // 64-column blocks of gate/up (and 64-k blocks of the activation)
constexpr int CBH = H / 64;   // 64-column blocks of down
constexpr int NGD = I / 128;  // quantization groups of down
constexpr int KA = NGU / 4;   // gate/up workgroups per job and 64 columns (4 groups each)
constexpr int WGU = CBI * KA; // gate/up workgroups per job
static_assert(NGU % 4 == 0 && I % 128 == 0, "sizes");
constexpr size_t GU_W = size_t(CBI) * NGU * 8 * 64 * 16;  // 1048576
constexpr size_t GU_S = size_t(CBI) * NGU * 64 * 4;       // 32768
constexpr size_t DN_W = size_t(CBH) * NGD * 4 * 64 * 16;  // 524288
constexpr size_t DN_S = size_t(CBH) * NGD * 64 * 2;       // 16384
constexpr size_t EXPERT_BYTES = GU_W + GU_S + DN_W + DN_S;  // 1622016
constexpr int MAXS = 64;  // max down workgroups per 64 columns

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));  // a 16-B load

struct Job {
  int slot, n;
  int tok[JN];
  float wt[JN];
};

// Kernel arguments (passed by value, read with scalar loads).
// Data that one workgroup writes and another reads in the same launch (the planes and infos) is in its own 64-B
// lines per flag, so that no (L1 or scalar) cache line can hold it before its flag is set.
struct Args {
  const uint8_t* w;   // expert slot 0
  const float* xh;    // x in the shared memory (device pointer of the host-registered mapping)
  float* yh;          // y in the shared memory
  int64_t* seqh;      // the response seq in the shared memory
  uint32_t* xq;       // [MAXT][NXB][8][8] x in 24-bit planes, per 64 k (see quant64)
  float* xi;          // [MAXT][NXB][16] their infos
  uint32_t* aq;       // [MAXJ][JN][CBI][8][8] SiLU(gate) * up of each job's tokens, in planes
  float* ai;          // [MAXJ][JN][CBI][16]
  float* gpart;       // [MAXJ][CBI][KA][2 JN][64] partial sums of the gate/up workgroups
  float* ypart;       // [MAXS][MAXT][H] partial outputs of the down workgroups
  uint32_t* xflag;    // [NXB] = gen when the planes of x of block hb (64 k) are written
  uint32_t* aflag;    // [MAXJ][CBI] = gen when the planes of act of job j, columns 64 cb.. are written
  int* cnt_gu;        // [MAXJ][CBI] arrival counters of the gate/up workgroups (0 between requests)
  int* cnt_dn;        // [CBH] of the down workgroups
  int* cnt_y;         // [1] of the down workgroups that wrote their part of y
  int64_t seq;        // the request's seq
  uint32_t gen;       // the request's generation number (1, 2, ...)
  unsigned long long* dbg;  // Q4R_TRACE builds: [8 events][min, max] of s_memrealtime (per-phase timing)
  int T, J, S;
  Job jobs[MAXJ];
};
#ifdef Q4R_TRACE
__device__ __forceinline__ void trace(const Args& a, int e) {
  if (threadIdx.x == 0) {
    const unsigned long long t = __builtin_amdgcn_s_memrealtime();
    atomicMin(a.dbg + 2 * e, t);
    atomicMax(a.dbg + 2 * e + 1, t);
  }
}
#define TR(e) trace(a, e)
#else
#define TR(e)
#endif

__device__ __forceinline__ int uniform(int v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ __forceinline__ uint32_t dot8(uint32_t a, uint32_t b, uint32_t c) {
  return __builtin_amdgcn_udot8(a, b, c, false);  // v_dot8_u32_u4: c + the sum of the 8 nibble products
}
constexpr uint32_t ONES = 0x11111111u;

// Each wave stages the planes and infos of its 64-k block pair for all tokens of its job in LDS (st, written with
// vector loads after the flag), and reads them back as uniform ds_read_b128 broadcasts for v_dot8.
constexpr int STW = 136;  // dwords per token: 128 of planes (2 blocks), 2 x 4 of infos
// The 4 waves' partial sums in LDS (gate/up: [4][2 JN][64], down: [4][MAXT][64]), before the staging areas.
constexpr int LDS_RED = 4 * 64 * (2 * JN > MAXT ? 2 * JN : MAXT);
__device__ __forceinline__ void stage(uint32_t* st, const uint32_t* q, const float* info, int lane) {
  if (lane < 32) reinterpret_cast<u32x4*>(st)[lane] = reinterpret_cast<const u32x4*>(q)[lane];
  else if (lane < 34) reinterpret_cast<u32x4*>(st + 128)[lane - 32] = reinterpret_cast<const u32x4*>(info)[4 * (lane - 32)];
}

// The activations as integers, for v_dot8_u32_u4 with the int4 weights: a block of 64 values (one per lane of the
// wave) is quantized to X = round((v - min) / xs) with 24 bits (xs = (max - min) / (2^24 - 1)), which is as exact
// as FP32 relative to the block's range. X is stored in 6 planes of 4 bits: qp[r][p] packs nibble p of X of the 8
// values 8 r .. 8 r + 7, in the weights' nibble order. With the weights q of a column:
//   sum_k q_k v_k = xs sum_p 16^p sum_k q_k X_k^(p) + min sum_k q_k,   info = {xs, min, sum_k v_k}.
// Each sum_k q_k X_k^(p) (<= 64 * 225) is exact in the dot8's int32.
template <int C> __device__ __forceinline__ uint32_t dpp(uint32_t v) {
  return __builtin_amdgcn_mov_dpp(int(v), C, 0xF, 0xF, false);
}
template <int C> __device__ __forceinline__ float dpp(float v) { return __uint_as_float(dpp<C>(__float_as_uint(v))); }
__device__ __forceinline__ float rl(float v, int l) { return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), l)); }
constexpr int QP_1032 = 0xB1, QP_2301 = 0x4E, ROW_HALF_MIRROR = 0x141, ROW_MIRROR = 0x140;
__device__ __forceinline__ void quant64(float v, uint32_t* qp, float* info) {
  const int lane = threadIdx.x & 63;
  // min, max and sum over the wave: within rows of 16 lanes with DPP, then over the 4 rows (uniform values)
  float mn = v, mx = v, sm = v;
#define RED_STEP(C) mn = fminf(mn, dpp<C>(mn)); mx = fmaxf(mx, dpp<C>(mx)); sm += dpp<C>(sm);
  RED_STEP(QP_1032) RED_STEP(QP_2301) RED_STEP(ROW_HALF_MIRROR) RED_STEP(ROW_MIRROR)
#undef RED_STEP
  mn = fminf(fminf(rl(mn, 0), rl(mn, 16)), fminf(rl(mn, 32), rl(mn, 48)));
  mx = fmaxf(fmaxf(rl(mx, 0), rl(mx, 16)), fmaxf(rl(mx, 32), rl(mx, 48)));
  sm = (rl(sm, 0) + rl(sm, 16)) + (rl(sm, 32) + rl(sm, 48));
  const float xs = (mx - mn) * (1.f / 16777215.f), inv = xs > 0.f ? 1.f / xs : 0.f;
  const uint32_t X = min(uint32_t(rintf((v - mn) * inv)), 0xFFFFFFu);
#pragma unroll
  for (int p = 0; p < 6; ++p) {  // OR over each 8 lanes (both quads of a half row)
    uint32_t c = ((X >> (4 * p)) & 15u) << (4 * (lane & 7));
    c |= dpp<QP_1032>(c);
    c |= dpp<QP_2301>(c);
    c |= dpp<ROW_HALF_MIRROR>(c);
    if ((lane & 7) == p) qp[(lane >> 3) * 8 + p] = c;
  }
  if (lane == 0) { info[0] = xs; info[1] = mn; info[2] = sm; }
}
// sum_p 16^p d[p]
__device__ __forceinline__ float planes(const uint32_t* d) {
  float r = float(d[5]);
#pragma unroll
  for (int p = 4; p >= 0; --p) r = fmaf(r, 16.f, float(d[p]));
  return r;
}
// sum_k (q_k - 8) v_k of a 64-k block from the planes' dot products d, the weights' sum qs and the block's info.
__device__ __forceinline__ float block_dot(const uint32_t* d, uint32_t qs, const uint32_t* info) {
  const u32x4 in = *reinterpret_cast<const u32x4*>(info);
  return fmaf(__uint_as_float(in.x), planes(d), fmaf(__uint_as_float(in.y), float(qs), -8.f * __uint_as_float(in.z)));
}

// The last of n workgroups that call this (after writing their partial results) gets true, and then sees the
// others' results (read them with ld_agent). The counter is reset for the next request.
__device__ __forceinline__ bool last_block(int* cnt, int n) {
  __shared__ int old;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    old = atomicAdd(cnt, 1);
    if (old == n - 1) *cnt = 0;
  }
  __syncthreads();
  __threadfence();
  return old == n - 1;
}
__device__ __forceinline__ float ld_agent(const float* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
// Set a flag after the whole workgroup's writes.
__device__ __forceinline__ void set_flag(uint32_t* f, uint32_t gen) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) __hip_atomic_store(f, gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
// Wait (the calling wave) for a flag. The acquire invalidates L1.
__device__ __forceinline__ void wait_flag(const uint32_t* f, uint32_t gen) {
  while (__hip_atomic_load(f, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != gen) __builtin_amdgcn_s_sleep(2);
}

// Copy role: 64-k block hb of x, tokens w, w + 4 (wave w), to planes.
__device__ void copy_x(const Args& a, int hb) {
  const int lane = threadIdx.x & 63;
  for (int t = threadIdx.x >> 6; t < a.T; t += 4)
    quant64(a.xh[t * H + hb * 64 + lane], a.xq + (t * NXB + hb) * 64, a.xi + (t * NXB + hb) * 16);
  set_flag(a.xflag + hb, a.gen);
  TR(1);
}

// Gate/up role: job j, columns c = 64 cb + lane, group g = 4 ks + w for wave w. The 4 waves' sums are added in
// LDS, the KA workgroups' in gpart by the last of them, which applies SiLU.
template <int N>
__device__ __forceinline__ void gate_up(const Args& a, const Job& jb, int cb, int g, float (*red)[2 * JN][64],
                                        uint32_t* st) {
  const int w = threadIdx.x >> 6, lane = threadIdx.x & 63;
  const uint8_t* ew = a.w + size_t(jb.slot) * EXPERT_BYTES;
  const u32x4* qw = reinterpret_cast<const u32x4*>(ew) + ((cb * NGU + g) * 8) * 64 + lane;
  u32x4 q[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) q[s] = __builtin_nontemporal_load(qw + s * 64);
  const uint32_t s2 = reinterpret_cast<const uint32_t*>(ew + GU_W)[(cb * NGU + g) * 64 + lane];
  wait_flag(a.xflag + 2 * g, a.gen);
  wait_flag(a.xflag + 2 * g + 1, a.gen);
  TR(2);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const int b0 = jb.tok[i] * NXB + 2 * g;
    stage(st + i * STW, a.xq + b0 * 64, a.xi + b0 * 16, lane);
  }
  float ag[N], au[N];
#pragma unroll
  for (int i = 0; i < N; ++i) ag[i] = au[i] = 0.f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {  // the two 64-k blocks of the group: steps 4 h .. 4 h + 3
    uint32_t qg = 0, qu = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const u32x4 v = q[4 * h + s];
      qg = dot8(v.z, ONES, dot8(v.x, ONES, qg));
      qu = dot8(v.w, ONES, dot8(v.y, ONES, qu));
    }
#pragma unroll 1  // (unrolled, the compiler hoists all LDS reads and runs out of VGPRs)
    for (int i = 0; i < N; ++i) {
      const uint32_t* xs = st + i * STW + h * 64;
      uint32_t dg[6] = {0, 0, 0, 0, 0, 0}, du[6] = {0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const u32x4 v = q[4 * h + s];  // rows 2 s, 2 s + 1 of the block
        const u32x4* xr = reinterpret_cast<const u32x4*>(xs + 16 * s);
        const u32x4 a0 = xr[0], a1 = xr[1], b0 = xr[2], b1 = xr[3];
        const uint32_t pa[6] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y}, pb[6] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y};
#pragma unroll
        for (int p = 0; p < 6; ++p) {
          dg[p] = dot8(v.z, pb[p], dot8(v.x, pa[p], dg[p]));
          du[p] = dot8(v.w, pb[p], dot8(v.y, pa[p], du[p]));
        }
      }
      ag[i] += block_dot(dg, qg, st + i * STW + 128 + 4 * h);
      au[i] += block_dot(du, qu, st + i * STW + 128 + 4 * h);
    }
  }
  const float sg = float(__builtin_bit_cast(_Float16, uint16_t(s2))),
              su = float(__builtin_bit_cast(_Float16, uint16_t(s2 >> 16)));
#pragma unroll
  for (int i = 0; i < N; ++i) {
    red[w][2 * i][lane] = sg * ag[i];
    red[w][2 * i + 1][lane] = su * au[i];
  }
}

__device__ void gate_up_role(const Args& a, int j, int cb, int ks, uint32_t* lds) {
  float (*red)[2 * JN][64] = reinterpret_cast<float (*)[2 * JN][64]>(lds);
  const int w = uniform(threadIdx.x >> 6), lane = threadIdx.x & 63;
  uint32_t* st = lds + LDS_RED + w * JN * STW;
  const Job& jb = a.jobs[j];
  switch (jb.n) {
    case 1: gate_up<1>(a, jb, cb, ks * 4 + w, red, st); break;
    case 2: gate_up<2>(a, jb, cb, ks * 4 + w, red, st); break;
    case 3: gate_up<3>(a, jb, cb, ks * 4 + w, red, st); break;
    default: gate_up<4>(a, jb, cb, ks * 4 + w, red, st); break;
  }
  TR(3);
  __syncthreads();
  // Wave w: rows r = 2 i + {0: gate, 1: up} of the workgroup's sum to gpart[j][cb][ks][r][lane].
  float* gp = a.gpart + size_t(j * CBI + cb) * KA * 2 * JN * 64;
  for (int r = w; r < 2 * jb.n; r += 4)
    gp[(ks * 2 * JN + r) * 64 + lane] = red[0][r][lane] + red[1][r][lane] + red[2][r][lane] + red[3][r][lane];
  if (!last_block(a.cnt_gu + j * CBI + cb, KA)) return;
  // The last workgroup: wave i < n computes token i's SiLU(gate) * up, to planes.
  const int i = w;
  if (i < jb.n) {
    float gs = 0.f, us = 0.f;
#pragma unroll
    for (int k = 0; k < KA; ++k) {
      gs += ld_agent(gp + (k * 2 * JN + 2 * i) * 64 + lane);
      us += ld_agent(gp + (k * 2 * JN + 2 * i + 1) * 64 + lane);
    }
    const int blk = (j * JN + i) * CBI + cb;
    quant64(gs / (1.f + __expf(-gs)) * us, a.aq + blk * 64, a.ai + blk * 16);
  }
  set_flag(a.aflag + j * CBI + cb, a.gen);
  TR(4);
}

// Down role: columns c = 64 cb + lane; wave w of workgroup sp takes the (job, group) units u = 4 sp + w + 4 S m.
// Each unit adds wt * the expert's output to the job's token rows. The 4 waves' rows are added in LDS, the S
// workgroups' in ypart by the last of them, which writes y into the shared memory.
template <int N>
__device__ __forceinline__ void down_unit(const Args& a, int j, int g, const u32x4* q, float sd, float* y,
                                          uint32_t* st) {
  const Job& jb = a.jobs[j];
  const int lane = threadIdx.x & 63;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const int b0 = (j * JN + i) * CBI + 2 * g;
    stage(st + i * STW, a.aq + b0 * 64, a.ai + b0 * 16, lane);
  }
  float val[N];
#pragma unroll
  for (int i = 0; i < N; ++i) val[i] = 0.f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {  // the two 64-k blocks of the group: steps 2 h, 2 h + 1
    uint32_t qs = 0;
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
      for (int r = 0; r < 4; ++r) qs = dot8(q[2 * h + s][r], ONES, qs);
#pragma unroll 1
    for (int i = 0; i < N; ++i) {
      const uint32_t* as = st + i * STW + h * 64;
      uint32_t d[6] = {0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const u32x4* ar = reinterpret_cast<const u32x4*>(as + 8 * (4 * s + r));
          const u32x4 a0 = ar[0], a1 = ar[1];
          const uint32_t pa[6] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y};
#pragma unroll
          for (int p = 0; p < 6; ++p) d[p] = dot8(q[2 * h + s][r], pa[p], d[p]);
        }
      val[i] += block_dot(d, qs, st + i * STW + 128 + 4 * h);
    }
  }
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float v = jb.wt[i] * sd * val[i];
    // tok is wave-uniform: a uniform branch per row keeps y in registers.
#pragma unroll
    for (int t = 0; t < MAXT; ++t)
      if (jb.tok[i] == t) y[t] += v;
  }
}

__device__ void down_role(const Args& a, int cb, int sp, uint32_t* lds) {
  float (*red)[MAXT][64] = reinterpret_cast<float (*)[MAXT][64]>(lds);
  const int w = uniform(threadIdx.x >> 6), lane = threadIdx.x & 63;
  uint32_t* st = lds + LDS_RED + w * JN * STW;
  const int U = a.J * NGD;
  float y[MAXT];
#pragma unroll
  for (int t = 0; t < MAXT; ++t) y[t] = 0.f;
  // Software pipeline: the next unit's weights are loaded before the current one is computed.
  int u = 4 * sp + w;
  u32x4 q[4], qn[4];
  float sd = 0.f, sdn = 0.f;
  auto load = [&](int uu, u32x4* qq, float& ss) {
    const int j = uu / NGD, g = uu % NGD;
    const uint8_t* ew = a.w + size_t(a.jobs[j].slot) * EXPERT_BYTES;
    const u32x4* p = reinterpret_cast<const u32x4*>(ew + GU_W + GU_S) + ((cb * NGD + g) * 4) * 64 + lane;
#pragma unroll
    for (int s = 0; s < 4; ++s) qq[s] = __builtin_nontemporal_load(p + s * 64);
    ss = float(reinterpret_cast<const _Float16*>(ew + GU_W + GU_S + DN_W)[(cb * NGD + g) * 64 + lane]);
  };
  if (u < U) load(u, q, sd);
  while (u < U) {
    const int un = u + 4 * a.S;
    if (un < U) load(un, qn, sdn);
    const int j = u / NGD, g = u % NGD;
    wait_flag(a.aflag + j * CBI + 2 * g, a.gen);
    wait_flag(a.aflag + j * CBI + 2 * g + 1, a.gen);
    TR(5);
    switch (a.jobs[j].n) {
      case 1: down_unit<1>(a, j, g, q, sd, y, st); break;
      case 2: down_unit<2>(a, j, g, q, sd, y, st); break;
      case 3: down_unit<3>(a, j, g, q, sd, y, st); break;
      default: down_unit<4>(a, j, g, q, sd, y, st); break;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) q[s] = qn[s];
    sd = sdn;
    u = un;
  }
  TR(6);
#pragma unroll
  for (int t = 0; t < MAXT; ++t) red[w][t][lane] = y[t];
  __syncthreads();
  for (int t = w; t < a.T; t += 4)
    a.ypart[(sp * MAXT + t) * H + cb * 64 + lane] = red[0][t][lane] + red[1][t][lane] + red[2][t][lane] + red[3][t][lane];
  if (!last_block(a.cnt_dn + cb, a.S)) return;
  for (int t = w; t < a.T; t += 4) {
    float v = 0.f;
    for (int p = 0; p < a.S; ++p) v += ld_agent(a.ypart + (p * MAXT + t) * H + cb * 64 + lane);
    a.yh[t * H + cb * 64 + lane] = v;
  }
  // The last of the CBH column blocks answers: y is written (over PCIe, in order) before the seq.
  __threadfence_system();
  if (last_block(a.cnt_y, CBH) && threadIdx.x == 0) {
    __threadfence_system();
    __hip_atomic_store(a.seqh, a.seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    TR(7);
  }
}

// 3 waves per SIMD (84 VGPRs, 2 spilled) instead of the compiler's 2 (86): 3 tokens 91 instead of 100 us, 8 tokens
// 206 instead of 234 us. Tried (2026-12-06), none faster: gate/up workgroups looping over 2-4 units with the next
// unit's weights prefetched, or capped at 60-240 workgroups; a 64-k block per wave in gate/up (4 loads instead of
// 8); a workgroup per job and 64 columns over all 16 groups (no cross-workgroup sum). The launch takes ~9 us of the
// round trip (an empty kernel: 10 us, the CPU alone: 1 us), so a persistent kernel would save at most ~1 % of
// generation.
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(3))) k_req(const Args a) {
  // LDS: the 4 waves' partial sums (gate/up: [4][2 JN][64], down: [4][MAXT][64]), then each wave's staging area.
  __shared__ __attribute__((aligned(16))) uint32_t lds[LDS_RED + 4 * JN * STW];
  const int b = blockIdx.x;
  TR(0);
  if (b < NXB) copy_x(a, b);
  else if (b < NXB + WGU * a.J) {
    const int r = b - NXB;
    gate_up_role(a, r / WGU, r % WGU / KA, r % KA, lds);
  } else {
    const int r = b - NXB - WGU * a.J;
    down_role(a, r % CBH, r / CBH, lds);
  }
}

// ---------------------------------------------------------------- prefill (Q4R_PF_* of qwen4_rvii_protocol.h)
// A chunk of up to Q4R_PF_MAXT tokens; the (expert, token) pairs, grouped by expert. Two slots (the two micro-batches
// of vLLM's DBO), pipelined on three streams: the copy of x in (st_in), the kernels (st) and the copy of y out
// (st_out), so that one slot's copies overlap with the other's kernels. Two kernel families:
//  - integer (Q4R_PF_PLANES = 2-4, default 2; see quant64p below): 8-bit activations, 1.5x faster than FP16;
//  - FP16 (Q4R_PF_PLANES = 0), described here. FP16
// activations with FP32 accumulation (v_dot2_f32_f16), the int4 weights converted to FP16 in registers (q - 8 is
// exact in FP16; the group's scale is applied to each group's FP32 sum):
//   x:   x (BF16, copied into y's memory first) to FP16 x16[T][H] in pair order: in each 8 k, the dwords hold the pairs
//        (k, k + 4) for k = 0..3, as the conversion of a packed int32 of weights yields them;
//   gate/up: one launch for all pairs of a batch: a wave per (expert, 64 columns, up to PF_TT tokens); lane = column,
//        with both its gate and up weights; the activations are wave-uniform (scalar loads, SGPR operands). Writes
//        SiLU(gate) * up in FP16 (clamped to its range) to act[pair][I] in pair order;
//   down: one launch per expert (its tokens are distinct, so the adds to y do not race): a wave per (64 hidden
//        columns, up to PF_TT tokens), adds wt * the output to y[tok] (FP32);
//   out: y to BF16 (round to nearest even, as the RTX 3090 rounds each expert's output) into the act buffer, which
//        is copied into the shared memory.
// (Tried: x and y over PCIe by the kernels instead of copies, 2 ms slower; the chunk in 2-4 parts of tokens, so that
// the transfers overlap with the computation, 2-11 ms slower per layer, as the experts' tiles get smaller; the
// overlap now comes from the two slots instead. Integer kernels: PF_TT_GU 4, 12 or 16 slower than 8; PF_TT_DN 4 is
// 0.2 ms faster than 8; 8-bit instead of 12-bit activations of down give no speed.)
#ifndef PF_TT_GU
#define PF_TT_GU 8
#endif
#ifndef PF_TT_DN
#define PF_TT_DN 4
#endif
#ifndef PF_GU_ROWS
#define PF_GU_ROWS 4
#endif
#ifndef PF_DN_ROWS
#define PF_DN_ROWS 8
#endif
constexpr int PF_TT = PF_TT_GU;           // tokens per wave of gate/up
constexpr int PF_TD = PF_TT_DN;           // tokens per wave of down
constexpr int PF_PAIRS = Q4R_PF_MAXT * TOPK;  // pairs per batch (all of a chunk): act[PF_PAIRS][I] FP16
typedef _Float16 half2_t __attribute__((ext_vector_type(2)));

// The 8 int4 weights of a packed int32 (k = 0..7, low nibble first) as FP16 pairs (k, k + 4) of (q - 8).
__device__ __forceinline__ void cvt8(uint32_t q, half2_t* o) {
  const half2_t bias = {_Float16(-1032.f), _Float16(-1032.f)};
#pragma unroll
  for (int p = 0; p < 4; ++p) o[p] = __builtin_bit_cast(half2_t, ((q >> (4 * p)) & 0x000F000Fu) | 0x64006400u) + bias;
}
__device__ __forceinline__ float dot2(half2_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2(a, __builtin_bit_cast(half2_t, b), c, false);
}
__device__ __forceinline__ int pair_pos(int k) { return (k & ~7) + 2 * (k & 3) + ((k >> 2) & 1); }

// xb (BF16 [T][H]) to x16 (FP16, pair order); a thread per 8 values.
__global__ void __launch_bounds__(256) k_pf_x16(const uint16_t* __restrict__ xb, int T, uint32_t* __restrict__ x16) {
  const int t = blockIdx.x * 256 + threadIdx.x;
  if (t >= T * (H / 8)) return;
  const u32x4 v = reinterpret_cast<const u32x4*>(xb)[t];
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  float f[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    f[2 * j] = __uint_as_float(w[j] << 16);
    f[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
  }
  u32x4 o;
  uint32_t* op = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const half2_t h = {_Float16(f[p]), _Float16(f[p + 4])};
    op[p] = __builtin_bit_cast(uint32_t, h);
  }
  reinterpret_cast<u32x4*>(x16)[t] = o;
}

struct PfItem {
  int slot, pair, n, cb, arow;  // expert slot, first pair, pairs (<= PF_TT), 64-column block, its row of act
};

__device__ __forceinline__ _Float16 to_half_clamped(float v, unsigned* clamped) {
  if (!(fabsf(v) <= 65504.f)) {
    atomicAdd(clamped, 1u);
    v = v != v ? 0.f : copysignf(65504.f, v);
  }
  return _Float16(v);
}

// The 8 int4 weights of a packed int32 scaled: FP16 pairs (k, k + 4) of (q - 8) * s (rounded to FP16).
__device__ __forceinline__ void cvt8s(uint32_t q, half2_t s2, half2_t* o) {
  cvt8(q, o);
#pragma unroll
  for (int p = 0; p < 4; ++p) o[p] *= s2;
}

template <int TT>
__global__ void __launch_bounds__(64) k_pf_gu(const uint8_t* __restrict__ w, const uint32_t* __restrict__ x16,
                                              const PfItem* __restrict__ items, const int* __restrict__ tok,
                                              _Float16* __restrict__ act, unsigned* clamped) {
  const PfItem it = items[blockIdx.x];
  const int lane = threadIdx.x;
  const uint8_t* ew = w + size_t(it.slot) * EXPERT_BYTES;
  const int* tk = tok + it.pair;
  float ag[TT], au[TT];
#pragma unroll
  for (int i = 0; i < TT; ++i) ag[i] = au[i] = 0.f;
  for (int g = 0; g < NGU; ++g) {
    const u32x4* qw = reinterpret_cast<const u32x4*>(ew) + ((it.cb * NGU + g) * 8) * 64 + lane;
    const uint32_t sc = reinterpret_cast<const uint32_t*>(ew + GU_W)[(it.cb * NGU + g) * 64 + lane];
    const _Float16 sgh = __builtin_bit_cast(_Float16, uint16_t(sc)), suh = __builtin_bit_cast(_Float16, uint16_t(sc >> 16));
    const half2_t sg = {sgh, sgh}, su = {suh, suh};
#pragma unroll
    for (int h = 0; h < 16 / PF_GU_ROWS; ++h) {  // PF_GU_ROWS packed rows (8 k each) at a time
      half2_t wg[PF_GU_ROWS][4], wu[PF_GU_ROWS][4];
#pragma unroll
      for (int s = 0; s < PF_GU_ROWS / 2; ++s) {
        const u32x4 q = __builtin_nontemporal_load(qw + (PF_GU_ROWS / 2 * h + s) * 64);
        cvt8s(q.x, sg, wg[2 * s]); cvt8s(q.y, su, wu[2 * s]); cvt8s(q.z, sg, wg[2 * s + 1]); cvt8s(q.w, su, wu[2 * s + 1]);
      }
      const int k2 = (g * 128 + h * 8 * PF_GU_ROWS) / 2;  // dword offset of these k in a row of x16
#pragma unroll
      for (int i = 0; i < TT; ++i) {
        if (i < it.n) {
          const uint32_t* xp = x16 + size_t(tk[i]) * (H / 2) + k2;
#pragma unroll
          for (int r = 0; r < PF_GU_ROWS; ++r)
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              const uint32_t xv = xp[4 * r + p];
              ag[i] = dot2(wg[r][p], xv, ag[i]);
              au[i] = dot2(wu[r][p], xv, au[i]);
            }
        }
      }
    }
  }
  const int pos = pair_pos(it.cb * 64 + lane);
#pragma unroll
  for (int i = 0; i < TT; ++i)
    if (i < it.n) act[size_t(it.arow + i) * I + pos] = to_half_clamped(ag[i] / (1.f + __expf(-ag[i])) * au[i], clamped);
}

// Down for all pairs in one launch: a wave per (item, 64 hidden columns), an item being up to TT pairs of an expert;
// writes each pair's output (FP32, without its routing weight) to ypair[pair][H].
template <int TT>
__global__ void __launch_bounds__(64) k_pf_dn(const uint8_t* __restrict__ w, const uint32_t* __restrict__ act,
                                              const PfItem* __restrict__ items, float* __restrict__ ypair) {
  const PfItem it = items[blockIdx.x / CBH];
  const int cb = blockIdx.x % CBH, lane = threadIdx.x, m = it.n;
  const uint8_t* ew = w + size_t(it.slot) * EXPERT_BYTES;
  float acc[TT];
#pragma unroll
  for (int i = 0; i < TT; ++i) acc[i] = 0.f;
  for (int g = 0; g < NGD; ++g) {
    const u32x4* qw = reinterpret_cast<const u32x4*>(ew + GU_W + GU_S) + ((cb * NGD + g) * 4) * 64 + lane;
    const _Float16 sdh = reinterpret_cast<const _Float16*>(ew + GU_W + GU_S + DN_W)[(cb * NGD + g) * 64 + lane];
    const half2_t sd = {sdh, sdh};
#pragma unroll
    for (int h = 0; h < 16 / PF_DN_ROWS; ++h) {  // PF_DN_ROWS packed rows at a time (a multiple of 4)
      half2_t wd[PF_DN_ROWS][4];
#pragma unroll
      for (int s = 0; s < PF_DN_ROWS / 4; ++s) {
        const u32x4 q = __builtin_nontemporal_load(qw + (PF_DN_ROWS / 4 * h + s) * 64);
        cvt8s(q.x, sd, wd[4 * s]); cvt8s(q.y, sd, wd[4 * s + 1]); cvt8s(q.z, sd, wd[4 * s + 2]); cvt8s(q.w, sd, wd[4 * s + 3]);
      }
      const int k2 = (g * 128 + h * 8 * PF_DN_ROWS) / 2;
#pragma unroll
      for (int i = 0; i < TT; ++i) {
        if (i < m) {
          const uint32_t* ap = act + size_t(it.pair + i) * (I / 2) + k2;
#pragma unroll
          for (int r = 0; r < PF_DN_ROWS; ++r)
#pragma unroll
            for (int p = 0; p < 4; ++p) acc[i] = dot2(wd[r][p], ap[4 * r + p], acc[i]);
        }
      }
    }
  }
  const int c = cb * 64 + lane;
#pragma unroll
  for (int i = 0; i < TT; ++i)
    if (i < m) ypair[size_t(it.pair + i) * H + c] = acc[i];
}

// y[t] = sum_k wt * ypair[pos[t][k]] to BF16 (round to nearest even); a thread per 4 values.
__global__ void __launch_bounds__(256) k_pf_out(const float* __restrict__ ypair, const int* __restrict__ pos,
                                                const float* __restrict__ wt, int T, uint2* __restrict__ yb) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= T * (H / 4)) return;
  const int t = idx / (H / 4), c4 = idx % (H / 4);
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    const int p = pos[t * TOPK + k];
    const float wk = wt[p];
    const float4 u = reinterpret_cast<const float4*>(ypair + size_t(p) * H)[c4];
    v.x += wk * u.x; v.y += wk * u.y; v.z += wk * u.z; v.w += wk * u.w;
  }
  auto bf = [](float f) {
    const uint32_t u = __float_as_uint(f);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  };
  yb[idx] = make_uint2(bf(v.x) | (bf(v.y) << 16), bf(v.z) | (bf(v.w) << 16));
}

// Integer prefill kernels (Q4R_PF_PLANES = P > 0): the activations (x, and SiLU(gate) * up) quantized per 64 values
// to 4P-bit integers in P planes of 4 bits (quant64p, as quant64 of the decode kernels with fewer bits), so that
// gate/up and down are v_dot8_u32_u4 products with the int4 weights as they are (no conversion of the weights, and P
// instead of 4 FP16 dot2 instructions per packed int32). A 64-value block's planes are [8 rows][P] dwords (row = 8
// consecutive values in the weights' nibble order), its info {xs, min, sum X, 0}. The zero point of the weights is
// applied to the quantized values (sum X), not to the exact ones: with the exact sum, the rounding errors of the
// values would be weighted by q (0..15) instead of q - 8, ~5 times the error (measured).
template <int P>
__device__ __forceinline__ void quant64p(float v, uint32_t* qp, float* info) {
  const int lane = threadIdx.x & 63;
  float mn = v, mx = v;
#define RED_STEP(C) mn = fminf(mn, dpp<C>(mn)); mx = fmaxf(mx, dpp<C>(mx));
  RED_STEP(QP_1032) RED_STEP(QP_2301) RED_STEP(ROW_HALF_MIRROR) RED_STEP(ROW_MIRROR)
#undef RED_STEP
  mn = fminf(fminf(rl(mn, 0), rl(mn, 16)), fminf(rl(mn, 32), rl(mn, 48)));
  mx = fmaxf(fmaxf(rl(mx, 0), rl(mx, 16)), fmaxf(rl(mx, 32), rl(mx, 48)));
  constexpr uint32_t QMAX = (1u << (4 * P)) - 1;
  const float xs = (mx - mn) * (1.f / float(QMAX)), inv = xs > 0.f ? 1.f / xs : 0.f;
  const uint32_t X = min(uint32_t(rintf((v - mn) * inv)), QMAX);
  float sx = float(X);  // exact: 64 * (2^16 - 1) < 2^24
  sx += dpp<QP_1032>(sx); sx += dpp<QP_2301>(sx); sx += dpp<ROW_HALF_MIRROR>(sx); sx += dpp<ROW_MIRROR>(sx);
  sx = (rl(sx, 0) + rl(sx, 16)) + (rl(sx, 32) + rl(sx, 48));
#pragma unroll
  for (int p = 0; p < P; ++p) {
    uint32_t c = ((X >> (4 * p)) & 15u) << (4 * (lane & 7));
    c |= dpp<QP_1032>(c);
    c |= dpp<QP_2301>(c);
    c |= dpp<ROW_HALF_MIRROR>(c);
    if ((lane & 7) == p) qp[(lane >> 3) * P + p] = c;
  }
  if (lane == 0) { info[0] = xs; info[1] = mn; info[2] = sx; info[3] = 0.f; }
}
// sum_k (q_k - 8) v_k = xs (sum_k q_k X_k - 8 sum X) + min (sum_k q_k - 512) of a 64-k block, from the planes' dot
// products d (combined exactly in 32 bits for P <= 4), the weights' sum qs and the block's info.
template <int P>
__device__ __forceinline__ float block_dot_p(const uint32_t* d, uint32_t qs, const float* info) {
  static_assert(P >= 1 && P <= 4, "64 * 15 * 15 * (16^P - 1) / 15 must fit in 32 bits");
  uint32_t s = d[P - 1];
#pragma unroll
  for (int p = P - 2; p >= 0; --p) s = (s << 4) + d[p];
  const int qx = int(s) - 8 * int(info[2]);
  return fmaf(info[0], float(qx), info[1] * float(int(qs) - 512));
}

// x (BF16 [T][H]) to planes: a wave per (token, 64-k block).
template <int P>
__global__ void __launch_bounds__(256) k_pf_xq(const uint16_t* __restrict__ xb, int T, uint32_t* __restrict__ xq,
                                               float* __restrict__ xi) {
  const int wv = blockIdx.x * 4 + (threadIdx.x >> 6);  // t * NXB + hb
  if (wv >= T * NXB) return;
  const int lane = threadIdx.x & 63;
  const float v = __uint_as_float(uint32_t(xb[size_t(wv) * 64 + lane]) << 16);
  quant64p<P>(v, xq + size_t(wv) * 8 * P, xi + size_t(wv) * 4);
}

// Gate/up of an item (up to TT pairs of an expert, 64 columns of I, a lane per column), then SiLU(gate) * up of each
// pair quantized with PA planes into aq/ai ([pair][CBI][8][PA], [pair][CBI][4]).
template <int TT, int P, int PA>
__global__ void __launch_bounds__(64) k_pf_gu_q(const uint8_t* __restrict__ w, const uint32_t* __restrict__ xq,
                                                const float* __restrict__ xi, const PfItem* __restrict__ items,
                                                const int* __restrict__ tok, uint32_t* __restrict__ aq,
                                                float* __restrict__ ai) {
  const PfItem it = items[blockIdx.x];
  const int lane = threadIdx.x;
  const uint8_t* ew = w + size_t(it.slot) * EXPERT_BYTES;
  int tt[TT];
#pragma unroll
  for (int i = 0; i < TT; ++i) tt[i] = i < it.n ? tok[it.pair + i] : 0;
  float ag[TT], au[TT];
#pragma unroll
  for (int i = 0; i < TT; ++i) ag[i] = au[i] = 0.f;
  for (int g = 0; g < NGU; ++g) {
    // rows 16 g + 2 s, + 1 of the group: {gate, up, gate, up}
    const u32x4* qw = reinterpret_cast<const u32x4*>(ew) + ((it.cb * NGU + g) * 8) * 64 + lane;
    u32x4 q[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) q[s] = __builtin_nontemporal_load(qw + s * 64);
    const uint32_t sc = reinterpret_cast<const uint32_t*>(ew + GU_W)[(it.cb * NGU + g) * 64 + lane];
    const float sg = float(__builtin_bit_cast(_Float16, uint16_t(sc)));
    const float su = float(__builtin_bit_cast(_Float16, uint16_t(sc >> 16)));
#pragma unroll
    for (int b = 0; b < 2; ++b) {  // the group's two 64-k blocks of x: rows 2 s, 2 s + 1 of the block from q[4 b + s]
      uint32_t qsg = 0, qsu = 0;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const u32x4 v = q[4 * b + s];
        qsg = dot8(v.z, ONES, dot8(v.x, ONES, qsg));
        qsu = dot8(v.w, ONES, dot8(v.y, ONES, qsu));
      }
#pragma unroll
      for (int i = 0; i < TT; ++i) {
        if (i < it.n) {
          const size_t blk = size_t(tt[i]) * NXB + 2 * g + b;
          const uint32_t* xp = xq + blk * 8 * P;
          uint32_t dg[P], du[P];
#pragma unroll
          for (int p = 0; p < P; ++p) dg[p] = du[p] = 0;
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const u32x4 v = q[4 * b + s];
#pragma unroll
            for (int p = 0; p < P; ++p) {
              const uint32_t x0 = xp[(2 * s) * P + p], x1 = xp[(2 * s + 1) * P + p];
              dg[p] = dot8(v.z, x1, dot8(v.x, x0, dg[p]));
              du[p] = dot8(v.w, x1, dot8(v.y, x0, du[p]));
            }
          }
          ag[i] = fmaf(sg, block_dot_p<P>(dg, qsg, xi + blk * 4), ag[i]);
          au[i] = fmaf(su, block_dot_p<P>(du, qsu, xi + blk * 4), au[i]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < TT; ++i)
    if (i < it.n) {
      const size_t blk = size_t(it.arow + i) * CBI + it.cb;
      quant64p<PA>(ag[i] / (1.f + __expf(-ag[i])) * au[i], aq + blk * 8 * PA, ai + blk * 4);
    }
}

// Down for all pairs in one launch, from the quantized activations: as k_pf_dn.
template <int TT, int P>
__global__ void __launch_bounds__(64) k_pf_dn_q(const uint8_t* __restrict__ w, const uint32_t* __restrict__ aq,
                                                const float* __restrict__ ai, const PfItem* __restrict__ items,
                                                float* __restrict__ ypair) {
  const PfItem it = items[blockIdx.x / CBH];
  const int cb = blockIdx.x % CBH, lane = threadIdx.x, m = it.n;
  const uint8_t* ew = w + size_t(it.slot) * EXPERT_BYTES;
  float acc[TT];
#pragma unroll
  for (int i = 0; i < TT; ++i) acc[i] = 0.f;
  for (int g = 0; g < NGD; ++g) {
    // rows 16 g + 4 s + j (j = x, y, z, w)
    const u32x4* qw = reinterpret_cast<const u32x4*>(ew + GU_W + GU_S) + ((cb * NGD + g) * 4) * 64 + lane;
    u32x4 q[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) q[s] = __builtin_nontemporal_load(qw + s * 64);
    const float sd = float(reinterpret_cast<const _Float16*>(ew + GU_W + GU_S + DN_W)[(cb * NGD + g) * 64 + lane]);
#pragma unroll
    for (int b = 0; b < 2; ++b) {  // 64-k block 2 g + b of the activations: q[2 b], q[2 b + 1]
      uint32_t qs = 0;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const u32x4 v = q[2 * b + s];
        qs = dot8(v.w, ONES, dot8(v.z, ONES, dot8(v.y, ONES, dot8(v.x, ONES, qs))));
      }
#pragma unroll
      for (int i = 0; i < TT; ++i) {
        if (i < m) {
          const size_t blk = size_t(it.pair + i) * CBI + 2 * g + b;
          const uint32_t* xp = aq + blk * 8 * P;
          uint32_t d[P];
#pragma unroll
          for (int p = 0; p < P; ++p) d[p] = 0;
#pragma unroll
          for (int s = 0; s < 2; ++s) {
            const u32x4 v = q[2 * b + s];
#pragma unroll
            for (int p = 0; p < P; ++p) {
              d[p] = dot8(v.x, xp[(4 * s) * P + p], d[p]);
              d[p] = dot8(v.y, xp[(4 * s + 1) * P + p], d[p]);
              d[p] = dot8(v.z, xp[(4 * s + 2) * P + p], d[p]);
              d[p] = dot8(v.w, xp[(4 * s + 3) * P + p], d[p]);
            }
          }
          acc[i] = fmaf(sd, block_dot_p<P>(d, qs, ai + blk * 4), acc[i]);
        }
      }
    }
  }
  const int c = cb * 64 + lane;
#pragma unroll
  for (int i = 0; i < TT; ++i)
    if (i < m) ypair[size_t(it.pair + i) * H + c] = acc[i];
}

// P planes for x, PA for the activations of down.
template <int P, int PA>
void launch_pf_q(hipStream_t st, int T, int nitems, int ndn, const uint8_t* w, const uint16_t* xb, uint32_t* xq,
                 float* xi, const PfItem* items, const int* tok, uint32_t* aq, float* ai, float* ypair,
                 hipEvent_t x_used, hipEvent_t* ev) {
  k_pf_xq<P><<<(T * NXB + 3) / 4, 256, 0, st>>>(xb, T, xq, xi);
  CK(hipEventRecord(x_used, st));
  if (ev) CK(hipEventRecord(ev[0], st));
  k_pf_gu_q<PF_TT, P, PA><<<nitems, 64, 0, st>>>(w, xq, xi, items, tok, aq, ai);
  if (ev) CK(hipEventRecord(ev[1], st));
  k_pf_dn_q<PF_TD, PA><<<ndn * CBH, 64, 0, st>>>(w, aq, ai, items + nitems, ypair);
  if (ev) CK(hipEventRecord(ev[2], st));
}

std::atomic<bool> g_stop{false};
std::atomic<bool> g_done{false};  // the heartbeat runs until the requests are drained
void on_signal(int) { g_stop.store(true); }

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

long env_long(const char* name, long def) {
  const char* v = getenv(name);
  return v && *v ? strtol(v, nullptr, 10) : def;
}

// Prefill requests (see the prefill kernels above) and their buffers. The requests of the two slots (vLLM's
// micro-batches) overlap: x of a request is copied in (stream in) while the GPU computes the other's (stream st), and
// y is copied out (stream out) while the GPU computes the next one; the response's seq is written when y is out. Each
// slot has its own x and y staging and routing buffers; the kernels' intermediates are shared, as stream st runs one
// request after the other.
struct Prefill {
  uint8_t* shm = nullptr;        // the segment (host-registered)
  const int16_t* map = nullptr;  // the segment's map
  const uint8_t* w = nullptr;    // expert slot 0 in VRAM
  hipStream_t st{}, st_in{}, st_out{};
  uint32_t* x16 = nullptr;       // [MAXT][H] FP16 in pair order (FP16 kernels)
  float* ypair = nullptr;        // [PF_PAIRS][H] each pair's output
  _Float16* act = nullptr;       // [PF_PAIRS][I] (FP16 kernels)
  unsigned* clamped = nullptr;   // [1] in VRAM
  uint32_t* xq = nullptr;        // the integer kernels (planes > 0): x [MAXT][NXB][8][P] in planes, xi their infos
  float* xi = nullptr;
  uint32_t* aq = nullptr;        // SiLU(gate) * up [PF_PAIRS][CBI][8][PA], ai their infos
  float* ai = nullptr;
  int planes = int(env_long("Q4R_PF_PLANES", 2));  // the activations' bits / 4 in the integer kernels; 0: FP16 kernels
  int planes_a = int(env_long("Q4R_PF_PLANES_A", planes));  // those of down's activations
  static constexpr int MAX_ITEMS = CBI * (Q4R_PF_MAXT * TOPK / PF_TT + E) + (Q4R_PF_MAXT * TOPK / PF_TD + E);
  static constexpr int NEV = 7;  // phases (Q4R_PF_STATS): x in, sort and uploads, x conversion, gate/up, down, out, y out
  struct Slot {
    uint16_t* xb = nullptr;      // x (BF16) staging
    uint16_t* yb = nullptr;      // y (BF16) staging
    int* tok = nullptr;          // [MAXT * TOPK] token of each pair, grouped by expert
    float* wt = nullptr;         // their routing weights
    int* pos = nullptr;          // [MAXT][TOPK] the pair of each token's k-th expert
    PfItem* items = nullptr;     // gate/up work items, then the down items
    int* tok_h = nullptr;        // pinned staging of tok, wt, pos and items
    float* wt_h = nullptr;
    int* pos_h = nullptr;
    PfItem* items_h = nullptr;
    hipEvent_t x_in{}, x_used{}, y_ready{}, y_out{};
    hipEvent_t ev[NEV + 1] = {};
    int64_t pending = 0;         // the seq whose y is being copied out (0: none)
    double t0 = 0, t_sort = 0;
    int T = 0, pairs = 0, experts = 0;
  } sl_[Q4R_PF_SLOTS];
  int64_t last[Q4R_PF_SLOTS] = {};  // the last served seq of each slot
  long n_req = 0, n_bad = 0;
  double busy_s = 0, t_stat = 0;
  long stat_pairs = 0, stat_req = 0, stat_experts = 0, stat_tokens = 0;
  int stats_every = int(env_long("Q4R_PF_STATS", 0));  // log the mean time per request every N requests
  double t_phase[NEV] = {}, t_sort = 0;

  // The offset of slot s's field (the Q4R_PF_* offsets are those of slot 0).
  static size_t at(int s, size_t off) { return off + size_t(s) * Q4R_PF_SLOT_BYTES; }
  int64_t* req_seq(int s) const { return reinterpret_cast<int64_t*>(shm + at(s, Q4R_PF)); }
  int64_t* resp_seq(int s) const { return reinterpret_cast<int64_t*>(shm + at(s, Q4R_PF_RESP)); }

  void init(uint8_t* segment, const uint8_t* weights, const int16_t* m) {
    shm = segment;
    w = weights;
    map = m;
    for (int s = 0; s < Q4R_PF_SLOTS; ++s) last[s] = __atomic_load_n(req_seq(s), __ATOMIC_ACQUIRE);
    if (planes < 0 || planes == 1 || planes > 4 || (planes > 0 && (planes_a < 2 || planes_a > 4))) {
      fprintf(stderr, "q4rvii: Q4R_PF_PLANES(_A) must be 0 (FP16) or 2-4, not %d (%d)\n", planes, planes_a);
      exit(1);
    }
    CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    CK(hipStreamCreateWithFlags(&st_in, hipStreamNonBlocking));
    CK(hipStreamCreateWithFlags(&st_out, hipStreamNonBlocking));
    constexpr size_t P = size_t(Q4R_PF_MAXT) * TOPK;
    CK(hipMalloc(&ypair, sizeof(float) * PF_PAIRS * H));
    CK(hipMalloc(&clamped, sizeof(unsigned)));
    CK(hipMemset(clamped, 0, sizeof(unsigned)));
    if (planes > 0) {
      CK(hipMalloc(&xq, sizeof(uint32_t) * Q4R_PF_MAXT * NXB * 8 * planes));
      CK(hipMalloc(&xi, sizeof(float) * Q4R_PF_MAXT * NXB * 4));
      CK(hipMalloc(&aq, sizeof(uint32_t) * PF_PAIRS * CBI * 8 * planes_a));
      CK(hipMalloc(&ai, sizeof(float) * PF_PAIRS * CBI * 4));
    } else {
      CK(hipMalloc(&x16, sizeof(uint16_t) * Q4R_PF_MAXT * H));
      CK(hipMalloc(&act, sizeof(_Float16) * PF_PAIRS * I));
    }
    for (Slot& b : sl_) {
      CK(hipMalloc(&b.xb, sizeof(uint16_t) * Q4R_PF_MAXT * H));
      CK(hipMalloc(&b.yb, sizeof(uint16_t) * Q4R_PF_MAXT * H));
      CK(hipMalloc(&b.tok, sizeof(int) * P));
      CK(hipMalloc(&b.wt, sizeof(float) * P));
      CK(hipMalloc(&b.pos, sizeof(int) * P));
      CK(hipMalloc(&b.items, sizeof(PfItem) * MAX_ITEMS));
      CK(hipHostMalloc(&b.tok_h, sizeof(int) * P));
      CK(hipHostMalloc(&b.wt_h, sizeof(float) * P));
      CK(hipHostMalloc(&b.pos_h, sizeof(int) * P));
      CK(hipHostMalloc(&b.items_h, sizeof(PfItem) * MAX_ITEMS));
      for (hipEvent_t* e : {&b.x_in, &b.x_used, &b.y_ready, &b.y_out}) {
        CK(hipEventCreateWithFlags(e, hipEventDisableTiming));
        CK(hipEventRecord(*e, st));
      }
      if (stats_every > 0)
        for (auto& e : b.ev) CK(hipEventCreate(&e));
    }
    CK(hipStreamSynchronize(st));
  }

  void answer(int s, int64_t seq) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    __atomic_store_n(resp_seq(s), seq, __ATOMIC_RELEASE);
  }

  // Answers the requests whose y is out; returns whether it answered one.
  bool complete() {
    bool any = false;
    for (int s = 0; s < Q4R_PF_SLOTS; ++s) {
      Slot& b = sl_[s];
      if (!b.pending) continue;
      const hipError_t e = hipEventQuery(b.y_out);
      if (e == hipErrorNotReady) continue;
      CK(e);
      answer(s, b.pending);
      b.pending = 0;
      any = true;
      const double dt = now_s() - b.t0;
      busy_s += dt;
      ++n_req;
      stat_req++; stat_pairs += b.pairs; stat_experts += b.experts; stat_tokens += b.T; t_stat += dt;
      if (stats_every > 0) {
        for (int i = 0; i < NEV; ++i) {
          float ms = 0;
          CK(hipEventElapsedTime(&ms, b.ev[i], b.ev[i + 1]));
          t_phase[i] += ms * 1e-3;
        }
        t_sort += b.t_sort;
      }
      if (stats_every > 0 && stat_req >= stats_every) {
        unsigned cl = 0;
        CK(hipMemcpy(&cl, clamped, sizeof(cl), hipMemcpyDeviceToHost));
        fprintf(stderr, "q4rvii prefill: %ld requests, per request %.0f tokens, %.0f experts, %.0f pairs, %.2f ms "
                        "(from the request to the answer); %u values clamped to FP16 (total)\n", stat_req,
                double(stat_tokens) / stat_req, double(stat_experts) / stat_req, double(stat_pairs) / stat_req,
                t_stat / stat_req * 1e3, cl);
        fprintf(stderr, "q4rvii prefill phases (ms): x in %.2f, sort and uploads %.2f (CPU %.2f), x conversion %.2f, "
                        "gate/up %.2f, down %.2f, out %.2f, y out %.2f\n", t_phase[0] / stat_req * 1e3,
                t_phase[1] / stat_req * 1e3, t_sort / stat_req * 1e3, t_phase[2] / stat_req * 1e3,
                t_phase[3] / stat_req * 1e3, t_phase[4] / stat_req * 1e3, t_phase[5] / stat_req * 1e3,
                t_phase[6] / stat_req * 1e3);
        stat_req = stat_pairs = stat_experts = stat_tokens = 0;
        t_stat = t_sort = 0;
        for (double& t : t_phase) t = 0;
      }
    }
    return any;
  }

  // Starts a request if there is one (the pending slot with the lowest seq, whose previous request is answered);
  // returns whether it did.
  bool poll() {
    int s = -1;
    int64_t seq = 0;
    for (int i = 0; i < Q4R_PF_SLOTS; ++i) {
      if (sl_[i].pending) continue;
      const int64_t q = __atomic_load_n(req_seq(i), __ATOMIC_ACQUIRE);
      if (q != last[i] && q != 0 && (s < 0 || q < seq)) s = i, seq = q;
    }
    if (s < 0) return false;
    Slot& b = sl_[s];
    last[s] = seq;
    b.t0 = now_s();
    const int T = *reinterpret_cast<const int32_t*>(shm + at(s, Q4R_PF) + 8);
    const int layer = *reinterpret_cast<const int32_t*>(shm + at(s, Q4R_PF) + 12);
    const int32_t* ids = reinterpret_cast<const int32_t*>(shm + at(s, Q4R_PF_IDS));
    const float* wts = reinterpret_cast<const float*>(shm + at(s, Q4R_PF_W));
    bool bad = T < 1 || T > Q4R_PF_MAXT || layer < 0 || layer >= L;
    const bool prof = stats_every > 0 && !bad;
    // x (BF16) in, while the CPU sorts the pairs (after the conversion of this slot's previous x).
    if (!bad) {
      CK(hipStreamWaitEvent(st_in, b.x_used, 0));
      if (prof) CK(hipEventRecord(b.ev[0], st_in));
      CK(hipMemcpyAsync(b.xb, shm + at(s, Q4R_PF_X), sizeof(uint16_t) * T * H, hipMemcpyHostToDevice, st_in));
      if (prof) CK(hipEventRecord(b.ev[1], st_in));
      CK(hipEventRecord(b.x_in, st_in));
    }
    const double t_s0 = now_s();
    // The pairs grouped by expert (a counting sort).
    int start[E + 1] = {0};
    const int16_t* lmap = bad ? nullptr : map + layer * E;
    const int n = bad ? 0 : T * TOPK;
    for (int i = 0; i < n && !bad; ++i) {
      const int e = ids[i];
      if (e < 0 || e >= E || lmap[e] < 0) bad = true;
      else start[e + 1]++;
    }
    if (bad) {
      CK(hipStreamSynchronize(st_in));
      if (n_bad++ < 10) fprintf(stderr, "q4rvii: invalid prefill request seq %lld (T %d layer %d)\n", (long long)seq, T, layer);
      std::memset(shm + at(s, Q4R_PF_Y), 0, sizeof(uint16_t) * H * (T >= 1 && T <= Q4R_PF_MAXT ? T : 0));
      answer(s, seq);
      return true;
    }
    for (int e = 0; e < E; ++e) start[e + 1] += start[e];
    const int pairs = start[E];
    {
      int pos[E];
      std::memcpy(pos, start, sizeof(pos));
      for (int i = 0; i < n; ++i) {
        const int e = ids[i];
        b.pos_h[i] = pos[e];
        b.tok_h[pos[e]] = i / TOPK;
        b.wt_h[pos[e]++] = wts[i];
      }
    }
    // Items of up to PF_TT pairs of an expert: gate/up for each 64 columns of I; then of up to PF_TD pairs: down (for
    // all of H).
    int experts = 0, nitems = 0;
    for (int e = 0; e < E; ++e) {
      experts += start[e + 1] > start[e];
      for (int p = start[e]; p < start[e + 1]; p += PF_TT)
        for (int cb = 0; cb < CBI; ++cb) b.items_h[nitems++] = PfItem{lmap[e], p, std::min(PF_TT, start[e + 1] - p), cb, p};
    }
    int ndn = 0;
    for (int e = 0; e < E; ++e)
      for (int p = start[e]; p < start[e + 1]; p += PF_TD)
        b.items_h[nitems + ndn++] = PfItem{lmap[e], p, std::min(PF_TD, start[e + 1] - p), 0, p};
    CK(hipMemcpyAsync(b.tok, b.tok_h, sizeof(int) * pairs, hipMemcpyHostToDevice, st));
    CK(hipMemcpyAsync(b.wt, b.wt_h, sizeof(float) * pairs, hipMemcpyHostToDevice, st));
    CK(hipMemcpyAsync(b.pos, b.pos_h, sizeof(int) * n, hipMemcpyHostToDevice, st));
    CK(hipMemcpyAsync(b.items, b.items_h, sizeof(PfItem) * (nitems + ndn), hipMemcpyHostToDevice, st));
    b.t_sort = now_s() - t_s0;
    CK(hipStreamWaitEvent(st, b.x_in, 0));
    if (prof) CK(hipEventRecord(b.ev[2], st));
    if (planes == 0) {
      k_pf_x16<<<(T * (H / 8) + 255) / 256, 256, 0, st>>>(b.xb, T, x16);
      CK(hipEventRecord(b.x_used, st));
      if (prof) CK(hipEventRecord(b.ev[3], st));
      k_pf_gu<PF_TT><<<nitems, 64, 0, st>>>(w, x16, b.items, b.tok, act, clamped);
      if (prof) CK(hipEventRecord(b.ev[4], st));
      k_pf_dn<PF_TD><<<ndn * CBH, 64, 0, st>>>(w, reinterpret_cast<const uint32_t*>(act), b.items + nitems, ypair);
      if (prof) CK(hipEventRecord(b.ev[5], st));
    } else {
#define PFQ(P, PA) launch_pf_q<P, PA>(st, T, nitems, ndn, w, b.xb, xq, xi, b.items, b.tok, aq, ai, ypair, b.x_used, prof ? b.ev + 3 : nullptr)
      switch (planes) {
        case 2: if (planes_a == 2) PFQ(2, 2); else if (planes_a == 3) PFQ(2, 3); else PFQ(2, 4); break;
        case 3: if (planes_a == 2) PFQ(3, 2); else if (planes_a == 3) PFQ(3, 3); else PFQ(3, 4); break;
        default: if (planes_a == 2) PFQ(4, 2); else if (planes_a == 3) PFQ(4, 3); else PFQ(4, 4); break;
      }
#undef PFQ
    }
    // y (BF16) into this slot's staging (after its previous y is out), then out.
    CK(hipStreamWaitEvent(st, b.y_out, 0));
    k_pf_out<<<(T * H / 4 + 255) / 256, 256, 0, st>>>(ypair, b.pos, b.wt, T, reinterpret_cast<uint2*>(b.yb));
    if (prof) CK(hipEventRecord(b.ev[6], st));
    CK(hipEventRecord(b.y_ready, st));
    CK(hipStreamWaitEvent(st_out, b.y_ready, 0));
    CK(hipMemcpyAsync(shm + at(s, Q4R_PF_Y), b.yb, sizeof(uint16_t) * T * H, hipMemcpyDeviceToHost, st_out));
    if (prof) CK(hipEventRecord(b.ev[7], st_out));
    CK(hipEventRecord(b.y_out, st_out));
    b.pending = seq;
    b.T = T;
    b.pairs = pairs;
    b.experts = experts;
    return true;
  }

  // Waits for the requests in flight and answers them.
  void drain() {
    CK(hipStreamSynchronize(st));
    CK(hipStreamSynchronize(st_out));
    complete();
  }
};

}  // namespace

int main(int argc, char** argv) {
  // --max-layers: print the number of whole layers of experts that fit in VRAM (Q4R_RESERVE_MIB stays free for the
  // HIP runtime and the buffers).
  if (argc >= 2 && !strcmp(argv[1], "--max-layers")) {
    CK(hipFree(nullptr));
    size_t fr = 0, tot = 0;
    CK(hipMemGetInfo(&fr, &tot));
    const size_t reserve = size_t(env_long("Q4R_RESERVE_MIB", 256)) << 20;
    const size_t n = fr > reserve ? (fr - reserve) / (size_t(E) * EXPERT_BYTES) : 0;
    printf("%zu\n", std::min(n, size_t(L)));
    return 0;
  }
  if (argc < 2) {
    fprintf(stderr, "usage: qwen4_rvii_worker CACHE_DIR (with experts.bin and slots.bin from q4r_prepare.py)\n"
                    "       qwen4_rvii_worker --max-layers\n");
    return 2;
  }
  const std::string dir = argv[1];
  // slots.bin: int32 (layer, expert) per slot, in the order of experts.bin.
  std::vector<int32_t> slots;
  {
    FILE* f = fopen((dir + "/slots.bin").c_str(), "rb");
    if (!f) { perror("q4rvii: slots.bin"); return 1; }
    int32_t le[2];
    while (fread(le, sizeof(le), 1, f) == 1) slots.push_back(le[0]), slots.push_back(le[1]);
    fclose(f);
  }
  const int nexp = int(slots.size() / 2);
  for (int s = 0; s < nexp; ++s)
    if (slots[2 * s] < 0 || slots[2 * s] >= L || slots[2 * s + 1] < 0 || slots[2 * s + 1] >= E) {
      fprintf(stderr, "q4rvii: slots.bin: invalid slot %d\n", s);
      return 1;
    }
  signal(SIGTERM, on_signal);
  signal(SIGINT, on_signal);

  // The shared memory: header and map first (ready = 0), the weights next, then ready = 1. A segment left by a
  // crashed worker is reused, keeping its request seqs (vLLM's counters continue from them).
  const int fd = shm_open(Q4R_SHM_NAME, O_CREAT | O_RDWR, 0666);
  if (fd < 0) { perror("q4rvii: shm_open"); return 1; }
  fchmod(fd, 0666);
  if (ftruncate(fd, Q4R_SHM_BYTES) != 0) { perror("q4rvii: ftruncate"); return 1; }
  uint8_t* shm = static_cast<uint8_t*>(mmap(nullptr, Q4R_SHM_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  if (shm == MAP_FAILED) { perror("q4rvii: mmap"); return 1; }
  close(fd);
  auto* hd = reinterpret_cast<Q4rHeader*>(shm);
  auto* ready = reinterpret_cast<std::atomic<uint32_t>*>(&hd->ready);
  auto* heartbeat = reinterpret_cast<std::atomic<uint64_t>*>(&hd->heartbeat);
  ready->store(0, std::memory_order_release);
  hd->version = Q4R_VERSION;
  hd->L = L; hd->E = E; hd->H = H; hd->I = I; hd->topk = TOPK; hd->maxt = MAXT; hd->pf_maxt = Q4R_PF_MAXT;
  hd->worker_pid = getpid();
  hd->n_experts = nexp;
  auto* map = reinterpret_cast<int16_t*>(shm + Q4R_MAP);
  for (int i = 0; i < L * E; ++i) map[i] = -1;
  auto* req_seq = reinterpret_cast<std::atomic<int64_t>*>(shm + Q4R_REQ);
  auto* resp_seq = reinterpret_cast<std::atomic<int64_t>*>(shm + Q4R_RESP);
  const int32_t* rids = reinterpret_cast<const int32_t*>(shm + Q4R_REQ_IDS);
  const float* rw = reinterpret_cast<const float*>(shm + Q4R_REQ_W);
  float* yshm = reinterpret_cast<float*>(shm + Q4R_RESP_Y);
  std::atomic_thread_fence(std::memory_order_release);
  reinterpret_cast<std::atomic<uint64_t>*>(&hd->magic)->store(Q4R_MAGIC, std::memory_order_release);
  std::thread hb([&] {
    while (!g_done.load()) {
      heartbeat->fetch_add(1, std::memory_order_relaxed);
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  });

  // The weights: experts.bin to VRAM through two pinned staging buffers.
  const double t0 = now_s();
  uint8_t* dw = nullptr;
  CK(hipMalloc(&dw, size_t(nexp) * EXPERT_BYTES));
  {
    const std::string path = dir + "/experts.bin";
    const int wf = open(path.c_str(), O_RDONLY);
    if (wf < 0) { perror("q4rvii: experts.bin"); return 1; }
    struct stat st;
    fstat(wf, &st);
    if (size_t(st.st_size) != size_t(nexp) * EXPERT_BYTES) {
      fprintf(stderr, "q4rvii: experts.bin has %lld bytes, expected %zu\n", (long long)st.st_size,
              size_t(nexp) * EXPERT_BYTES);
      return 1;
    }
    constexpr size_t CH = size_t(64) << 20;
    uint8_t* stage[2];
    hipEvent_t ev[2];
    hipStream_t cs;
    CK(hipStreamCreateWithFlags(&cs, hipStreamNonBlocking));
    for (int b = 0; b < 2; ++b) { CK(hipHostMalloc(&stage[b], CH)); CK(hipEventCreate(&ev[b])); }
    const size_t total = size_t(st.st_size);
    int b = 0;
    for (size_t off = 0; off < total && !g_stop.load(); off += CH, b ^= 1) {
      const size_t n = std::min(CH, total - off);
      CK(hipEventSynchronize(ev[b]));  // the previous copy from this buffer is done
      for (size_t got = 0; got < n;) {
        const ssize_t r = pread(wf, stage[b] + got, n - got, off + got);
        if (r <= 0) { perror("q4rvii: read experts.bin"); return 1; }
        got += size_t(r);
      }
      CK(hipMemcpyAsync(dw + off, stage[b], n, hipMemcpyHostToDevice, cs));
      CK(hipEventRecord(ev[b], cs));
    }
    CK(hipStreamSynchronize(cs));
    for (int i = 0; i < 2; ++i) { CK(hipHostFree(stage[i])); CK(hipEventDestroy(ev[i])); }
    CK(hipStreamDestroy(cs));
    close(wf);
  }
  if (g_stop.load()) { g_done.store(true); hb.join(); munmap(shm, Q4R_SHM_BYTES); return 0; }

  // Buffers, and the shared memory mapped into the GPU's address space (x is read and y written over PCIe).
  Args a{};
  a.w = dw;
  CK(hipMalloc(&a.xq, sizeof(uint32_t) * MAXT * NXB * 64));
  CK(hipMalloc(&a.xi, sizeof(float) * MAXT * NXB * 16));
  CK(hipMalloc(&a.aq, sizeof(uint32_t) * MAXJ * JN * CBI * 64));
  CK(hipMalloc(&a.ai, sizeof(float) * MAXJ * JN * CBI * 16));
  CK(hipMalloc(&a.gpart, sizeof(float) * MAXJ * CBI * KA * 2 * JN * 64));
  CK(hipMalloc(&a.ypart, sizeof(float) * MAXS * MAXT * H));
  constexpr size_t NFLAG = NXB + MAXJ * CBI + MAXJ * CBI + CBH + 1;  // xflag, aflag, cnt_gu, cnt_dn, cnt_y
  uint32_t* flags = nullptr;
  CK(hipMalloc(&flags, sizeof(uint32_t) * NFLAG));
  CK(hipMemset(flags, 0, sizeof(uint32_t) * NFLAG));
  a.xflag = flags;
  a.aflag = flags + NXB;
  a.cnt_gu = reinterpret_cast<int*>(flags + NXB + MAXJ * CBI);
  a.cnt_dn = a.cnt_gu + MAXJ * CBI;
  a.cnt_y = a.cnt_dn + CBH;
#ifdef Q4R_TRACE
  {
    unsigned long long h[16];
    for (int e = 0; e < 8; ++e) h[2 * e] = ~0ull, h[2 * e + 1] = 0;
    CK(hipMalloc(&a.dbg, sizeof(h)));
    CK(hipMemcpy(a.dbg, h, sizeof(h), hipMemcpyHostToDevice));
  }
#endif
  // (job, group) units per wave of the down role: fewer = more workgroups
  const int upw = std::max(1, int(env_long("Q4R_DOWN_UNITS_PER_WAVE", 2)));
  const bool sync = env_long("Q4R_SYNC", 0) != 0;  // wait for each kernel (debugging)
  CK(hipHostRegister(shm, Q4R_SHM_BYTES, hipHostRegisterMapped));
  uint8_t* dshm = nullptr;
  CK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dshm), shm, 0));
  a.xh = reinterpret_cast<const float*>(dshm + Q4R_REQ_X);
  a.yh = reinterpret_cast<float*>(dshm + Q4R_RESP_Y);
  a.seqh = reinterpret_cast<int64_t*>(dshm + Q4R_RESP);
  hipStream_t st;
  CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));

  for (int s = 0; s < nexp; ++s) map[slots[2 * s] * E + slots[2 * s + 1]] = int16_t(s);
  Prefill pf;
  pf.init(shm, dw, map);
  int64_t last = req_seq->load(std::memory_order_acquire);  // the last answered seq (a request left in a reused segment is stale)
  std::atomic_thread_fence(std::memory_order_release);
  ready->store(1, std::memory_order_release);
  fprintf(stderr, "q4rvii: ready, %d experts (%.2f GiB) loaded in %.1f s\n", nexp,
          double(nexp) * EXPERT_BYTES / (1 << 30), now_s() - t0);

  double t_last = now_s();
  long n_req = 0, n_bad = 0;
  int16_t job_of[E];  // the request's expert -> its index in ex (-1: none)
  for (int e = 0; e < E; ++e) job_of[e] = -1;
  // On SIGTERM: ready = 0 at once (vLLM stops sending at its next check), but requests are served until none has
  // come for a second.
  bool draining = false;
  for (;;) {
    if (g_stop.load(std::memory_order_relaxed)) {
      if (!draining) {
        draining = true;
        ready->store(0, std::memory_order_release);
        t_last = now_s();
      }
      if (now_s() - t_last > 1.0) break;
    }
    if (pf.complete()) t_last = now_s();
    if (pf.poll()) { t_last = now_s(); continue; }
    const int64_t seq = req_seq->load(std::memory_order_acquire);
    if (seq == last || seq == 0) {
      // Spin while active; when idle for more than 100 ms, poll every 100 us so as not to burn a core, and after 2 s,
      // every 1 ms (~1000 instead of ~10000 wake-ups per second while the model is not used).
      for (int i = 0; i < 8; ++i) _mm_pause();
      const double idle = now_s() - t_last;
      if (idle > 0.1) {
        usleep(idle > 2.0 ? 1000 : 100);
        const hipError_t e = hipStreamQuery(st);  // report a failed kernel
        if (e != hipSuccess && e != hipErrorNotReady) CK(e);
      }
      continue;
    }
    a.T = *reinterpret_cast<const int32_t*>(shm + Q4R_REQ + 8);
    const int layer = *reinterpret_cast<const int32_t*>(shm + Q4R_REQ + 12);
    bool bad = a.T < 1 || a.T > MAXT || layer < 0 || layer >= L;
    // The tokens' top-k experts grouped by expert, in jobs of up to JN tokens.
    int nex = 0, ex_e[MAXJ], ex_n[MAXJ], ex_tok[MAXJ][MAXT];
    float ex_wt[MAXJ][MAXT];
    for (int t = 0; t < a.T && !bad; ++t)
      for (int k = 0; k < TOPK; ++k) {
        const int e = rids[t * TOPK + k];
        if (e < 0 || e >= E || map[layer * E + e] < 0) { bad = true; break; }
        int x = job_of[e];
        if (x < 0) { x = job_of[e] = int16_t(nex++); ex_e[x] = e; ex_n[x] = 0; }
        if (ex_n[x] >= MAXT) { bad = true; break; }  // the same expert twice in a token's top-k
        ex_tok[x][ex_n[x]] = t;
        ex_wt[x][ex_n[x]++] = rw[t * TOPK + k];
      }
    a.J = 0;
    for (int x = 0; x < nex; ++x) {
      job_of[ex_e[x]] = -1;
      if (bad) continue;
      for (int o = 0; o < ex_n[x]; o += JN) {
        Job& jb = a.jobs[a.J++];
        jb.slot = map[layer * E + ex_e[x]];
        jb.n = std::min(JN, ex_n[x] - o);
        for (int i = 0; i < JN; ++i) {
          jb.tok[i] = i < jb.n ? ex_tok[x][o + i] : 0;
          jb.wt[i] = i < jb.n ? ex_wt[x][o + i] : 0.f;
        }
      }
    }
    if (bad || a.J == 0) {
      // Zeros for a request that is not valid in the protocol (vLLM sends only layers that are in the map).
      if (bad && n_bad++ < 10)
        fprintf(stderr, "q4rvii: invalid request seq %lld (T %d layer %d)\n", (long long)seq, a.T, layer);
      CK(hipStreamSynchronize(st));  // the previous request's kernel has finished
      std::memset(yshm, 0, sizeof(float) * MAXT * H);
      std::atomic_thread_fence(std::memory_order_seq_cst);
      resp_seq->store(seq, std::memory_order_release);
    } else {
      // The kernel writes y and the response seq itself.
      a.S = std::min(MAXS, (a.J * NGD + 4 * upw - 1) / (4 * upw));
      a.seq = seq;
      if (++a.gen == 0) ++a.gen;  // 0 = the flags' initial value
      k_req<<<NXB + WGU * a.J + CBH * a.S, 256, 0, st>>>(a);
      if (sync) CK(hipStreamSynchronize(st));
    }
    last = seq;
    t_last = now_s();
    ++n_req;
  }
  ready->store(0, std::memory_order_release);
  (void)hipStreamSynchronize(st);
  pf.drain();
  g_done.store(true);
  hb.join();
  fprintf(stderr, "q4rvii: exiting after %ld requests (%ld invalid) and %ld prefill requests (%.1f s, %ld invalid)\n",
          n_req, n_bad, pf.n_req, pf.busy_s, pf.n_bad);
  (void)hipHostUnregister(shm);
  munmap(shm, Q4R_SHM_BYTES);
  return 0;
}
