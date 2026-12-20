// The Radeon VII's kernel for the experts of a decode step (README.md), built as a code object of its own, which the worker
// launches from its own HSA queue (worker.hip).
//
//   y[token] += weight * w2 relu(16 tanh(w1 x[token] / 16))^2        for each (token, expert) pair of the request
//
// One launch per request. A workgroup computes C of the 4096 neurons of one pair: its rows of w1, the activation, and its
// nonzero neurons' rows of w2, so that nothing waits for the other workgroups. It adds its part of y to fixed-point sums in
// the VRAM, and the last one to finish writes y and the flag to the host's memory.
//
// 192 threads = 3 waves. A thread computes one block of 32 inputs (16 bytes of w1, one scale) of one row at a time, and 8
// outputs (a word of w2) of the neurons. The products are FP16 dot products (v_dot2_f32_f16) with FP32 sums.
#include <hip/hip_runtime.h>

#include <cstring>

#include "request.h"

using namespace nemo_request;

namespace {

constexpr int THREADS = 192, BLOCKS = LATENT / 32, WORDS = LATENT / 8;

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2(uint32_t w, uint32_t x, float sum) {
  half2_t a, b;
  __builtin_memcpy(&a, &w, 4);
  __builtin_memcpy(&b, &x, 4);
  return __builtin_amdgcn_fdot2(a, b, sum, false);
}

__device__ __forceinline__ float dot8(uint4 w, uint4 x, float sum) {
  return dot2(w.w, x.w, dot2(w.z, x.z, dot2(w.y, x.y, dot2(w.x, x.x, sum))));
}

__device__ __forceinline__ float scale_of(uint32_t e) { return __uint_as_float(e << 23); }  // E8M0

__device__ __forceinline__ uint16_t half(float v) {
  const _Float16 h = static_cast<_Float16>(v);
  uint16_t u;
  __builtin_memcpy(&u, &h, 2);
  return u;
}

// The 8 weights of a word as FP16 pairs: by the table in LDS (the two nibbles of each byte) ...
__device__ __forceinline__ uint4 look_up(const uint32_t* table, uint32_t w) {
  return make_uint4(table[w & 255], table[(w >> 8) & 255], table[(w >> 16) & 255], table[w >> 24]);
}

// ... or times 2^-14 with bit operations (the nibbles k and k + 4): an E2M1 value has the bits of an FP16 number with the
// exponents 0-3. More instructions, but the table's reads collide in the LDS's 32 banks, so both together are the fastest.
__device__ __forceinline__ uint32_t select(uint32_t mask, uint32_t a, uint32_t b) { return (mask & a) | (~mask & b); }
__device__ __forceinline__ uint4 from_bits(uint32_t w) {
  constexpr uint32_t S = 0x80008000u, M = 0x0e000e00u;
  return make_uint4(select(S, w << 12, (w << 9) & M), select(S, w << 8, (w << 5) & M), select(S, w << 4, (w << 1) & M),
                    select(S, w, (w >> 3) & M));
}

// The sum over 8 neighbouring lanes, for all of them, with data-parallel moves instead of shuffles through the LDS unit
template <int CONTROL>
__device__ __forceinline__ float moved(float v) {
  return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), CONTROL, 0xf, 0xf, true));
}
__device__ __forceinline__ float sum8(float v) {
  v += moved<0x141>(v);         // row_half_mirror
  v += moved<0x1b>(v);          // quad_perm [3, 2, 1, 0]
  return v + moved<0xb1>(v);    // quad_perm [1, 0, 3, 2]
}

// C: neurons per workgroup; ROWS: rows of w1 per thread with loads in flight together; AHEAD: whether the next ones are
// loaded before the arithmetic of the present ones
template <int C, int ROWS, bool AHEAD>
__device__ __forceinline__ void experts(const uint8_t* __restrict__ arena, const Request* __restrict__ rq,
                                        long long* __restrict__ sums, int* __restrict__ finished, float* __restrict__ y, uint64_t* __restrict__ flag) {
  __shared__ uint32_t table[256];
  __shared__ float part[3][C];      // w1 x, by thirds of the inputs
  __shared__ uint32_t nonzero[C / 32];
  __shared__ uint16_t neuron[C / 2][2], act[C / 2][2];  // the nonzero neurons by twos of the same block of 32, FP16
  __shared__ float other[LATENT];
  __shared__ int last;
  constexpr int CHUNKS = NEURONS / C;
  const int t = threadIdx.x, third = t / 8 % 3, row8 = t / BLOCKS, block = t % BLOCKS;
  const int c = blockIdx.x % CHUNKS;
  const Pair& pair = rq->pair[blockIdx.x / CHUNKS];
  const uint8_t* expert = arena + static_cast<size_t>(pair.slot) * EXPERT_BYTES;

  // w1: 8 rows at a time, a wave has 1 KiB of them in a row
  struct Rows {
    uint4 w[ROWS];
    uint32_t s[ROWS];
  };
  const size_t first = static_cast<size_t>(c) * C + row8;
  const uint4* w1 = reinterpret_cast<const uint4*>(expert + first * (LATENT / 2)) + block;
  const uint8_t* s1 = expert + W1 + first * BLOCKS + block;
  const auto load = [&](Rows& rows, int from) {
    for (int r = 0; r < ROWS; ++r) {
      rows.w[r] = w1[(from + r) * 8 * BLOCKS];
      rows.s[r] = s1[(from + r) * 8 * BLOCKS];
    }
  };
  Rows now;
  load(now, 0);
  uint4 x[4];
  for (int i = 0; i < 4; ++i) x[i] = reinterpret_cast<const uint4*>(rq->x[pair.token])[4 * block + i];
  const uint32_t t0 = rq->table[t], t1 = rq->table[THREADS + t % 64];
  table[t] = t0;
  if (t < 256 - THREADS) table[THREADS + t] = t1;
  if (t < C / 32) nonzero[t] = 0;
  __syncthreads();
  for (int from = 0; from < C / 8; from += ROWS) {
    const bool more = from + ROWS < C / 8;
    Rows next;
    if (AHEAD && more) load(next, from + ROWS);
    float sum[ROWS];
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t w[4] = {now.w[r].x, now.w[r].y, now.w[r].z, now.w[r].w};
      uint4 d[4];
      for (int i = 0; i < 4; ++i) d[i] = i < BIT_WORDS ? from_bits(w[i]) : look_up(table, w[i]);
      float a = 0.f, b = 0.f;
      for (int i = BIT_WORDS; i < 4; ++i) a = dot8(d[i], x[i], a);
      for (int i = 0; i < BIT_WORDS; ++i) b = dot8(d[i], x[i], b);
      sum[r] = sum8(fmaf(b, 0x1p14f, a) * scale_of(now.s[r]));
    }
    if (t % 8 == 0)
      for (int r = 0; r < ROWS; ++r) part[third][8 * (from + r) + row8] = sum[r];
    if (more) {
      if (AHEAD) now = next;
      else load(now, from + ROWS);
    }
  }
  __syncthreads();

  // The activation: thread t has the neurons t and t + 192
  constexpr int MINE = (C + THREADS - 1) / THREADS;
  float h[MINE];
  for (int m = 0; m < MINE; ++m) {
    const int i = t + m * THREADS;
    h[m] = 0.f;
    if (i >= C) break;
    const float d = part[0][i] + part[1][i] + part[2][i];
    if (d > 0.f) {
      const float a = 16.f * tanhf(d * (1.f / 16.f));
      h[m] = a * a;
    }
    if (h[m] > 0.f) atomicOr(&nonzero[i / 32], 1u << (i % 32));
  }
  __syncthreads();

  // The list of the nonzero neurons (6-44 % of them): those of a block of 32 by twos, the last one alone if their number is
  // odd (then twice, with the activation 0). A neuron's place follows from the bits before it.
  int count = 0, start[MINE];
  uint32_t mask[MINE];
  for (int m = 0; m < MINE; ++m) start[m] = mask[m] = 0;
  for (int b = 0; b < C / 32; ++b) {
    const uint32_t bits = nonzero[b];
    for (int m = 0; m < MINE; ++m)
      if ((t + m * THREADS) / 32 == b) {
        start[m] = count;
        mask[m] = bits;
      }
    count += (__builtin_popcount(bits) + 1) / 2;
  }
  for (int m = 0; m < MINE; ++m)
    if (h[m] > 0.f) {
      const int i = t + m * THREADS, rank = __builtin_popcount(mask[m] & ((1u << (i % 32)) - 1)), at = start[m] + rank / 2;
      neuron[at][rank % 2] = i;
      act[at][rank % 2] = half(h[m]);
      if (rank % 2 == 0 && rank + 1 == __builtin_popcount(mask[m])) {
        neuron[at][1] = i;
        act[at][1] = 0;
      }
    }
  __syncthreads();

  // w2 (a row of outputs per neuron): two groups of 96 threads take every second entry of the list, 4 with loads in flight
  constexpr int ENTRIES = 4;
  const int word = t % WORDS, group = t / WORDS;
  const uint8_t* e2 = expert + W1 + S1;
  const uint32_t* w2 = reinterpret_cast<const uint32_t*>(e2 + static_cast<size_t>(c) * C * (LATENT / 2)) + word;
  const uint2* s2 = reinterpret_cast<const uint2*>(e2 + W1 + static_cast<size_t>(c) * (C / 32) * LATENT) + word;
  float out[8] = {};
  for (int from = group; from < count; from += 2 * ENTRIES) {
    uint32_t a[ENTRIES], b[ENTRIES], hh[ENTRIES];
    uint2 s[ENTRIES];
    for (int k = 0; k < ENTRIES; ++k) {
      const int at = from + 2 * k;
      a[k] = b[k] = hh[k] = 0;
      s[k] = make_uint2(0, 0);
      if (at < count) {
        const int i = neuron[at][0], j = neuron[at][1];
        hh[k] = act[at][0] | static_cast<uint32_t>(act[at][1]) << 16;
        a[k] = w2[i * WORDS];
        b[k] = w2[j * WORDS];
        s[k] = s2[i / 32 * WORDS];
      }
    }
    for (int k = 0; k < ENTRIES; ++k)
      if (from + 2 * k < count) {
        // The weights of both neurons for an output into one byte
        const uint4 even = look_up(table, (a[k] & 0x0f0f0f0fu) | (b[k] & 0x0f0f0f0fu) << 4);
        const uint4 odd = look_up(table, ((a[k] >> 4) & 0x0f0f0f0fu) | (b[k] & 0xf0f0f0f0u));
        const uint32_t d[8] = {even.x, odd.x, even.y, odd.y, even.z, odd.z, even.w, odd.w};
        for (int o = 0; o < 8; ++o)
          out[o] = fmaf(dot2(d[o], hh[k], 0.f), scale_of(((o & 4 ? s[k].y : s[k].x) >> (8 * (o & 3))) & 255), out[o]);
      }
  }
  if (group == 1)
    for (int o = 0; o < 8; ++o) other[8 * word + o] = out[o];
  __syncthreads();
  if (group == 0)
    for (int o = 0; o < 8; ++o)
      __hip_atomic_fetch_add(&sums[pair.token * LATENT + 8 * word + o],
                             static_cast<long long>((out[o] + other[8 * word + o]) * pair.weight * FIXED),
                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

  // The last workgroup: y to the host, the sums back to 0 (an exchange is done in the L2 cache, where the sums are)
  __atomic_thread_fence(__ATOMIC_RELEASE);
  __syncthreads();
  if (t == 0)
    last = __hip_atomic_fetch_add(finished, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == rq->groups - 1;
  __syncthreads();
  if (!last) return;
  constexpr int FLIGHT = 12;
  const int total = rq->tokens * LATENT;
  for (int i = t; i < total; i += THREADS * FLIGHT) {
    long long s[FLIGHT];
    for (int k = 0; k < FLIGHT; ++k)
      s[k] = i + THREADS * k < total ? __hip_atomic_exchange(&sums[i + THREADS * k], 0ll, __ATOMIC_RELAXED,
                                                             __HIP_MEMORY_SCOPE_AGENT) : 0;
    for (int k = 0; k < FLIGHT; ++k)
      if (i + THREADS * k < total) y[i + THREADS * k] = static_cast<float>(s[k]) * (1.f / FIXED);
  }
  if (t == 0) *finished = 0;
  __atomic_thread_fence(__ATOMIC_RELEASE);
  __syncthreads();
  if (t == 0) __hip_atomic_store(flag, rq->number, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

}  // namespace

// Small workgroups for a few pairs (more compute units work on each), large ones otherwise (less work per neuron around
// w1 and w2): worker.hip chooses.
extern "C" __global__ void __launch_bounds__(THREADS)
    experts128(const uint8_t* arena, const Request* rq, long long* sums, int* finished, float* y, uint64_t* flag) {
  experts<128, 2, true>(arena, rq, sums, finished, y, flag);
}

extern "C" __global__ void __launch_bounds__(THREADS)
    experts256(const uint8_t* arena, const Request* rq, long long* sums, int* finished, float* y, uint64_t* flag) {
  experts<256, 4, false>(arena, rq, sums, finished, y, flag);
}
