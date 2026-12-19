// The second half of the hot experts of a decode step on the RTX 3090 (agx_offload.py), after Humming's GEMM with w1:
//
//   y = w2 @ relu(16 * tanh(h / 16))^2      h = w1 @ x
//
// Humming's kernel reads w2 completely. Here it is stored with one row per neuron (as in the RAM, expert_kernel.h), so
// that the rows of the neurons that the squared ReLU zeroes (83 % of them) are not read.
//
// Both kernels have grids that do not depend on the data, so they can be captured in CUDA graphs.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "bridge.h"

using namespace nemo;

namespace {

constexpr int I = 4096, H = LATENT, ROW = H / 2, THREADS = 256;
constexpr int SLICE = THREADS, SLICES = I / SLICE;  // neurons per block of threads: one per thread
constexpr int JOB = 4;                              // the most tokens of an expert that a block computes together
constexpr size_t W_BYTES = static_cast<size_t>(I) * ROW, S_BYTES = static_cast<size_t>(I) * (H / 32);
constexpr int WORDS = H / 8;  // 32-bit words of 8 weights per row
#ifndef AHEAD
#define AHEAD 4  // rows of w2 whose loads are in flight together
#endif

// An E2M1 value (nibble k of v: sign, 2 bits of exponent, 1 of mantissa) times 2^-126: its bits are those of an FP32
// number with the exponents 0-3, where 0 means a subnormal number in both formats. UNSCALE undoes the factor: the
// activations are multiplied by UNSCALE_H, so that the products are normal numbers, and the sums by the rest.
template <int K>
__device__ __forceinline__ float weight(unsigned v) {
  const unsigned magnitude = K <= 5 ? v << (22 - 4 * (K <= 5 ? K : 0)) : v >> (4 * (K > 5 ? K : 6) - 22);
  return __uint_as_float((magnitude & 0x01c00000u) | ((v << (28 - 4 * K)) & 0x80000000u));
}
constexpr float UNSCALE_H = 0x1p63f, UNSCALE = 0x1p63f;

__device__ __forceinline__ float scale_of(unsigned e) { return __uint_as_float(e << 23) * UNSCALE; }

// acc[j][0..7] += h[j] * the 8 weights of a word of w2
template <int N, int K = 0>
__device__ __forceinline__ void axpy(unsigned v, const float* h, float (*acc)[8]) {
  if constexpr (K < 8) {
    const float w = weight<K>(v);
    for (int j = 0; j < N; ++j) acc[j][K] = fmaf(w, h[j], acc[j][K]);
    axpy<N, K + 1>(v, h, acc);
  }
}

struct Local {
  float h[JOB][SLICE];
  float out[JOB][H];
  unsigned mask[SLICE / 32];  // the neurons of 32 that are nonzero for any of the tokens
};

template <int N>
__device__ __forceinline__ void expert(const unsigned char* e, int slice, const __nv_bfloat16* h, const int* pair,
                                       float* part, Local& l) {
  const int t = threadIdx.x;
  bool any = false;
  for (int j = 0; j < N; ++j) {
    const float v = __bfloat162float(h[static_cast<size_t>(pair[j]) * I + slice * SLICE + t]);
    const float c = v > 0.f ? __bfloat162float(__float2bfloat16(16.f * tanhf(v * (1.f / 16.f)))) : 0.f;
    // Squared and rounded to BF16, as by the fork's activation
    const float a = __bfloat162float(__float2bfloat16(c * c));
    l.h[j][t] = a * UNSCALE_H;
    any |= a != 0.f;
  }
  const unsigned m = __ballot_sync(0xffffffffu, any);
  if (t % 32 == 0) l.mask[t / 32] = m;
  __syncthreads();
  // Two groups of WORDS threads, each with every second block of 32 neurons; a thread has 8 outputs
  const int word = t % WORDS, group = t / WORDS;
  float out[N][8] = {};
  if (group < 2) {
    for (int b = group; b < SLICE / 32; b += 2) {
      unsigned mask = l.mask[b];
      if (!mask) continue;
      const int block = slice * (SLICE / 32) + b;
      const uint2 q = reinterpret_cast<const uint2*>(e + W_BYTES + static_cast<size_t>(block) * H)[word];
      const unsigned* w2 = reinterpret_cast<const unsigned*>(e + static_cast<size_t>(block) * 32 * ROW) + word;
      float acc[N][8] = {};
      while (mask) {
        // The rows' loads of a round are in flight together
        int at[AHEAD];
        unsigned w[AHEAD];
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
          at[i] = mask ? __ffs(mask) - 1 : -1;
          mask &= mask - 1;
          w[i] = at[i] >= 0 ? w2[at[i] * WORDS] : 0u;
        }
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
          if (at[i] < 0) break;
          float a[N];
          for (int j = 0; j < N; ++j) a[j] = l.h[j][b * 32 + at[i]];
          axpy<N>(w[i], a, acc);
        }
      }
      for (int k = 0; k < 8; ++k) {
        const float f = scale_of(((k & 4 ? q.y : q.x) >> (8 * (k & 3))) & 255);
        for (int j = 0; j < N; ++j) out[j][k] = fmaf(acc[j][k], f, out[j][k]);
      }
    }
    if (group == 1)
      for (int j = 0; j < N; ++j)
        for (int k = 0; k < 8; ++k) l.out[j][8 * word + k] = out[j][k];
  }
  __syncthreads();
  if (group == 0)
    for (int j = 0; j < N; ++j)
      for (int k = 0; k < 8; k += 4) {
        const float* o = &l.out[j][8 * word + k];
        reinterpret_cast<float4*>(part + (static_cast<size_t>(pair[j]) * SLICES + slice) * H)[2 * word + k / 4] =
            make_float4(out[j][k] + o[0], out[j][k + 1] + o[1], out[j][k + 2] + o[2], out[j][k + 3] + o[3]);
      }
}

// Block (slice, pair): the slice's neurons of the expert in slot ids[pair], for this pair's token and those of the next
// pairs with the same expert (up to JOB), if this is the first of them. h [pair][I]: w1 @ x in BF16. part
// [pair][slice][H]: the sums of the slices.
__global__ void __launch_bounds__(THREADS, 3) hot_kernel(const unsigned char* __restrict__ experts,
                                                        const __nv_bfloat16* __restrict__ h, const int* __restrict__ ids,
                                                        float* __restrict__ part, int pairs) {
  __shared__ Local l;
  const int first = blockIdx.y, slot = ids[first];
  if (slot < 0) return;
  int before = 0, n = 0, pair[JOB];
  for (int i = 0; i < first; ++i) before += ids[i] == slot;
  if (before % JOB) return;
  for (int i = first; i < pairs && n < JOB; ++i)
    if (ids[i] == slot) pair[n++] = i;
  const unsigned char* e = experts + static_cast<size_t>(slot) * (W_BYTES + S_BYTES);
  switch (n) {
    case 1: expert<1>(e, blockIdx.x, h, pair, part, l); break;
    case 2: expert<2>(e, blockIdx.x, h, pair, part, l); break;
    case 3: expert<3>(e, blockIdx.x, h, pair, part, l); break;
    default: expert<4>(e, blockIdx.x, h, pair, part, l);
  }
}

// out = the weighted sum of the hot experts' parts and, if r is given, of the cold experts' answer, which it waits for
// (bridge.h), and of the cold experts that this GPU has computed from the RAM (direct, or null). One thread per 4 outputs
// of a token.
__global__ void finish_kernel(const float* __restrict__ part, const int* __restrict__ ids, const float* __restrict__ w,
                              __nv_bfloat16* __restrict__ out, const Response* r, const unsigned long long* counter,
                              const Direct* __restrict__ direct) {
  const int token = blockIdx.x, t = threadIdx.x;
  float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
  if (t < H / 4)
    for (int k = 0; k < TOP_K; ++k) {
      const int pair = token * TOP_K + k;
      if (ids[pair] < 0) continue;
      const float4* p = reinterpret_cast<const float4*>(part + static_cast<size_t>(pair) * SLICES * H) + t;
      float4 v[SLICES];
#pragma unroll
      for (int s = 0; s < SLICES; ++s) v[s] = p[s * (H / 4)];
#pragma unroll
      for (int s = 1; s < SLICES; ++s) { v[0].x += v[s].x; v[0].y += v[s].y; v[0].z += v[s].z; v[0].w += v[s].w; }
      y.x += w[pair] * v[0].x; y.y += w[pair] * v[0].y; y.z += w[pair] * v[0].z; y.w += w[pair] * v[0].w;
    }
  if (r) {
    if (t == 0) {
      const unsigned long long expected = *reinterpret_cast<const volatile unsigned long long*>(counter);
      unsigned long long v;
      for (;;) {
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(&r->number) : "memory");
        if (v == expected) break;
        __nanosleep(128);
      }
    }
    __syncthreads();
  }
  if (t >= H / 4) return;
  if (r) {  // uncached: a replayed graph reads the same address again
    const float4 c = __ldcv(reinterpret_cast<const float4*>(r->y) + token * (H / 4) + t);
    y.x += c.x; y.y += c.y; y.z += c.z; y.w += c.w;
  }
  if (direct) {
    const float* d = direct->sum + token * H + 4 * t;
    y.x += d[0]; y.y += d[1]; y.z += d[2]; y.w += d[3];
  }
  __nv_bfloat16* o = out + token * H + 4 * t;
  o[0] = __float2bfloat16(y.x);
  o[1] = __float2bfloat16(y.y);
  o[2] = __float2bfloat16(y.z);
  o[3] = __float2bfloat16(y.w);
}

}  // namespace

extern "C" {

// Bytes of the workspace of nemo_hot
size_t nemo_hot_bytes(int tokens) { return static_cast<size_t>(tokens) * TOP_K * SLICES * H * sizeof(float); }

// The activation and w2 of the hot experts of a decode step: w2 and s2 in the layout of expert_kernel.h (slot by slot),
// BF16 h [tokens * 10][4096] = w1 @ x, ids [tokens][10] (slots, -1 for the others).
int nemo_hot(const void* experts, const void* h, const int* ids, void* part, int tokens, void* stream) {
  hot_kernel<<<dim3(SLICES, tokens * TOP_K), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const unsigned char*>(experts), static_cast<const __nv_bfloat16*>(h), ids, static_cast<float*>(part),
      tokens * TOP_K);
  return cudaGetLastError();
}

// BF16 out [tokens][768]: the weighted sum of the hot experts' parts, plus the answer of the CPU server to the block's
// request (shared = null: without it) and the sum of nemo_direct (null: without it)
int nemo_finish(const void* part, const int* ids, const float* weights, void* out, int tokens, int block, void* shared,
                const void* counter, const void* direct, void* stream) {
  if (tokens > DIRECT_TOKENS) direct = nullptr;
  finish_kernel<<<tokens, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(part), ids, weights, static_cast<__nv_bfloat16*>(out),
      shared ? &static_cast<Shared*>(shared)->responses[block] : nullptr, static_cast<const unsigned long long*>(counter),
      static_cast<const Direct*>(direct));
  return cudaGetLastError();
}
}
