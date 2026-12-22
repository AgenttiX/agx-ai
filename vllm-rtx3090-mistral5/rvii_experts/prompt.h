// The Radeon VII's kernels for prompt chunks (README.md, "Prompt chunks"): one expert for a batch of 16 tokens at a time.
//
//   y[token] += weight * w2 relu(16 tanh(w1 x[token] / 16))^2        for each (token, expert) pair
//
// Hundreds of tokens of a chunk share an expert, so its weights are decoded once per batch, and the decoded ones stay in
// the vector registers while the 16 tokens' inputs, the same for all threads of a wave, come from scalar registers. A
// wave needs neither LDS nor barriers. The neurons are nearly all nonzero for one of 16 tokens, so none is skipped.
#pragma once
#include <hip/hip_runtime.h>

#include "request.h"
#include "rvii_prompt.h"

namespace nemo_prompt {

using nemo_request::EXPERT_BYTES, nemo_request::FIXED, nemo_request::NEURONS, nemo_request::S1, nemo_request::W1;

typedef uint32_t Words __attribute__((ext_vector_type(16)));
typedef _Float16 Half2 __attribute__((ext_vector_type(2)));
// Constant memory: the compiler loads uniform values from it into scalar registers
typedef const Words __attribute__((address_space(4))) * Uniform;

#define UNROLL _Pragma("unroll")
#define INLINE __device__ __forceinline__

constexpr int STEPS = LATENT / 8;    // 8 inputs each
constexpr int ROWS = 4;              // neurons per thread of the first kernel
constexpr int FIRST = NEURONS / (64 * ROWS), PARTS = 4, SECOND = 3 * PARTS;  // workgroups per batch
// The smallest exponent of a scale in the checkpoint (blocks of zeros): the sums stay in range
constexpr int MIN_EXPONENT = 64;

INLINE float dot2(uint32_t w, uint32_t x, float sum) {
  Half2 a, b;
  __builtin_memcpy(&a, &w, 4);
  __builtin_memcpy(&b, &x, 4);
  return __builtin_amdgcn_fdot2(a, b, sum, false);
}
INLINE uint32_t pick(uint32_t mask, uint32_t a, uint32_t b) { return (mask & a) | (~mask & b); }
// The 8 E2M1 values of a word times 2^-14 as FP16 pairs: the nibbles k and k + 4 (kernels.hip)
INLINE uint4 decode(uint32_t w) {
  constexpr uint32_t S = 0x80008000u, M = 0x0e000e00u;
  return make_uint4(pick(S, w << 12, (w << 9) & M), pick(S, w << 8, (w << 5) & M), pick(S, w << 4, (w << 1) & M),
                    pick(S, w, (w >> 3) & M));
}
INLINE float power(int e) { return __uint_as_float(static_cast<uint32_t>(e + 127) << 23); }
INLINE uint32_t half(float v) {
  const _Float16 h = static_cast<_Float16>(v);
  uint16_t u;
  __builtin_memcpy(&u, &h, 2);
  return u;
}

// The sums of BATCH tokens for one row of weights. Each block of 32 weights has a scale: the sums are kept in units of the
// latest one, which takes no second set of registers.
struct Sums {
  float at[BATCH];
  int exponent;
  INLINE void clear() {
    exponent = 127;
    UNROLL for (int t = 0; t < BATCH; ++t) at[t] = 0.f;
  }
  INLINE void rescale(int to) {
    to = to < MIN_EXPONENT ? MIN_EXPONENT : to;
    const float f = power(exponent - to);
    exponent = to;
    UNROLL for (int t = 0; t < BATCH; ++t) at[t] *= f;
  }
  INLINE float value(int t) const { return at[t] * power(exponent - 127 + 14); }
};

// The inputs of the batches' tokens next to each other, [batch][STEPS][BATCH][4], in pairs (k, k + 4) as decode() gives the
// weights. Two workgroups per batch.
__global__ void __launch_bounds__(192) pack(const uint16_t* __restrict__ x, const int32_t* __restrict__ token,
                                            uint32_t* __restrict__ packed) {
  const int batch = blockIdx.x / 2, first = blockIdx.x % 2 * (BATCH / 2);
  for (int i = threadIdx.x; i < BATCH / 2 * STEPS * 4; i += 192) {
    const int t = first + i / (STEPS * 4), step = i / 4 % STEPS, k = i % 4;
    const uint16_t* from = x + static_cast<size_t>(token[batch * BATCH + t]) * LATENT + 8 * step + k;
    packed[((static_cast<size_t>(batch) * STEPS + step) * BATCH + t) * 4 + k] = from[0] | static_cast<uint32_t>(from[4]) << 16;
  }
}

// The activations of the neurons as FP16, [batch][NEURONS / 2][BATCH][2]
__global__ void __launch_bounds__(64) first(const uint8_t* __restrict__ arena, const int32_t* __restrict__ slot,
                                            const uint32_t* __restrict__ packed, uint32_t* __restrict__ activations) {
  constexpr int BLOCKS = LATENT / 32;
  const int batch = blockIdx.x / FIRST, row = (blockIdx.x % FIRST * 64 + threadIdx.x) * ROWS;
  const uint8_t* expert = arena + static_cast<size_t>(slot[batch]) * EXPERT_BYTES;
  const uint4* w = reinterpret_cast<const uint4*>(expert) + row * BLOCKS;
  const uint8_t* s = expert + W1 + row * BLOCKS;
  const Uniform x = (Uniform)(reinterpret_cast<const Words*>(packed) + static_cast<size_t>(batch) * STEPS * 4);
  Sums sums[ROWS];
  uint4 now[ROWS];
  UNROLL for (int r = 0; r < ROWS; ++r) {
    sums[r].clear();
    now[r] = w[r * BLOCKS];
  }
  for (int b = 0; b < BLOCKS; ++b) {
    uint4 next[ROWS];
    if (b + 1 < BLOCKS)
      UNROLL for (int r = 0; r < ROWS; ++r) next[r] = w[r * BLOCKS + b + 1];
    UNROLL for (int r = 0; r < ROWS; ++r) sums[r].rescale(s[r * BLOCKS + b]);
    UNROLL for (int i = 0; i < 4; ++i) {
      const int at = 16 * b + 4 * i;
      const Words q[4] = {x[at], x[at + 1], x[at + 2], x[at + 3]};
      UNROLL for (int r = 0; r < ROWS; ++r) {
        const uint4 d = decode(i == 0 ? now[r].x : i == 1 ? now[r].y : i == 2 ? now[r].z : now[r].w);
        UNROLL for (int t = 0; t < BATCH; ++t) {
          const Words& v = q[t / 4];
          const int o = t % 4 * 4;
          sums[r].at[t] = dot2(d.w, v[o + 3], dot2(d.z, v[o + 2], dot2(d.y, v[o + 1], dot2(d.x, v[o], sums[r].at[t]))));
        }
      }
    }
    UNROLL for (int r = 0; r < ROWS; ++r) now[r] = next[r];
  }
  uint32_t* out = activations + (static_cast<size_t>(batch) * (NEURONS / 2) + row / 2) * BATCH;
  const auto act = [](float v) {
    const float a = 16.f * tanhf(fmaxf(v, 0.f) * (1.f / 16.f));
    return half(a * a);
  };
  UNROLL for (int r = 0; r < ROWS; r += 2)
    UNROLL for (int t = 0; t < BATCH; ++t)
      out[r / 2 * BATCH + t] = act(sums[r].value(t)) | act(sums[r + 1].value(t)) << 16;
}

// The outputs, added to the sums of the tokens in fixed point. A thread has 4 of the 768 outputs, a workgroup a third of
// them for 1 / PARTS of the neurons.
__global__ void __launch_bounds__(64) second(const uint8_t* __restrict__ arena, const int32_t* __restrict__ slot,
                                             const int32_t* __restrict__ token, const float* __restrict__ weight,
                                             const uint32_t* __restrict__ activations, long long* __restrict__ total) {
  constexpr int AHEAD = 16, GROUP = 4, WIDTH = LATENT / 4, PAIRS = NEURONS / PARTS / 2;  // pairs of neurons
  const int batch = blockIdx.x / SECOND, at = blockIdx.x % 3 * 64 + threadIdx.x;
  const int neuron = blockIdx.x / 3 % PARTS * (NEURONS / PARTS);
  const uint8_t* expert = arena + static_cast<size_t>(slot[batch]) * EXPERT_BYTES + W1 + S1;
  const uint16_t* w = reinterpret_cast<const uint16_t*>(expert) + neuron * WIDTH + at;
  const uint32_t* s = reinterpret_cast<const uint32_t*>(expert + W1) + neuron / 32 * WIDTH + at;
  const Uniform h = (Uniform)(reinterpret_cast<const Words*>(activations) + static_cast<size_t>(batch) * (NEURONS / 2) +
                              neuron / 2);
  Sums sums[4];
  UNROLL for (int o = 0; o < 4; ++o) sums[o].clear();
  uint32_t now[AHEAD];
  const auto load = [&](uint32_t* to, int pair) {
    UNROLL for (int j = 0; j < AHEAD; ++j)
      to[j] = w[2 * (pair + j) * WIDTH] | static_cast<uint32_t>(w[(2 * (pair + j) + 1) * WIDTH]) << 16;
  };
  load(now, 0);
  for (int pair = 0; pair < PAIRS; pair += AHEAD) {  // a block of 32 neurons, which has one scale per output
    uint32_t next[AHEAD];
    if (pair + AHEAD < PAIRS) load(next, pair + AHEAD);
    const uint32_t scales = s[pair / 16 * WIDTH];
    UNROLL for (int o = 0; o < 4; ++o) sums[o].rescale(scales >> (8 * o) & 255);
    UNROLL for (int g = 0; g < AHEAD; g += GROUP) {
      Words q[GROUP];
      UNROLL for (int j = 0; j < GROUP; ++j) q[j] = h[pair + g + j];
      UNROLL for (int j = 0; j < GROUP; ++j) {
        const uint4 d = decode(now[g + j]);
        UNROLL for (int t = 0; t < BATCH; ++t) {
          sums[0].at[t] = dot2(d.x, q[j][t], sums[0].at[t]);
          sums[1].at[t] = dot2(d.y, q[j][t], sums[1].at[t]);
          sums[2].at[t] = dot2(d.z, q[j][t], sums[2].at[t]);
          sums[3].at[t] = dot2(d.w, q[j][t], sums[3].at[t]);
        }
      }
    }
    UNROLL for (int j = 0; j < AHEAD; ++j) now[j] = next[j];
  }
  UNROLL for (int t = 0; t < BATCH; ++t) {
    const float f = weight[batch * BATCH + t] * FIXED;
    long long* to = total + static_cast<size_t>(token[batch * BATCH + t]) * LATENT + at * 4;
    UNROLL for (int o = 0; o < 4; ++o)
      __hip_atomic_fetch_add(to + o, static_cast<long long>(sums[o].value(t) * f), __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
  }
}

// y to the host's memory, and the sums back to 0. 3 workgroups per token.
__global__ void __launch_bounds__(LATENT / 3) finish(long long* __restrict__ total, float* __restrict__ y) {
  const size_t i = static_cast<size_t>(blockIdx.x) * (LATENT / 3) + threadIdx.x;
  y[i] = static_cast<float>(total[i]) * (1.f / FIXED);
  total[i] = 0;
}

#undef UNROLL
#undef INLINE

}  // namespace nemo_prompt
