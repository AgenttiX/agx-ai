// Linear layers for a few tokens (1-5) on gfx906: int4 weights in exllama's layout (gemv4_kernel), symmetric int8
// weights in GPTQ's layout (gemv8_kernel), and small FP16 matrices such as Gemma 4's router (gemvh_kernel). For more
// tokens, dequant8_kernel turns the int8 weights into an FP16 matrix for a GEMM with FP32 sums. The time of a decode step is the reading of the weights: ~500 waves
// read segments of K at the same time, in one launch, whose last segment of each column block adds up the partial sums.
// The int4 weights become exact FP16 values for v_dot2_f32_f16 with x broadcast from scalar registers (2e-4 relative
// error, exllama's kernel 6e-4).
#include <hip/hip_runtime.h>
#include <cstdint>
#define CONST_AS __attribute__((address_space(4)))
#define FI __device__ __forceinline__
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4), aligned(4)));
template <class T> FI const CONST_AS T* cptr(const void* p) { return (const CONST_AS T*)(uintptr_t)p; }
FI float dot2(h2 a, h2 b, float c) { return __builtin_amdgcn_fdot2(a, b, c, false); }
#ifndef UNROLL
#define UNROLL 4
#endif
#ifndef UNROLL8
#define UNROLL8 1
#endif
struct GArgs {
  const _Float16* x; int64_t x_st;
  const uint32_t* w;       // [K / 8][N], nibbles in the order k0 k2 k4 k6 k1 k3 k5 k7
  const _Float16* s;       // [K / 32][N]
  _Float16* out; int64_t o_st;
  float* part; int* cnt;   // [N / 64][S][M][64], [N / 64] (0 between launches)
  int K, N, M, S;
  int GS;                  // the group size of the scales (gemv8_kernel, dequant8_kernel), a multiple of 32
};
// One wave: 64 columns and the K segment blockIdx.y. The last segment of a column block to arrive adds the partial
// sums of all in a fixed order (deterministic) and resets the counter, so that graphs replay it.
template <int M> FI void finish(const GArgs& a, const float* acc, int cb, int seg, int lane) {
  float o[M];
#pragma unroll
  for (int m = 0; m < M; m++) o[m] = acc[m];
  if (a.S > 1) {
    float* p = a.part + (int64_t)cb * a.S * M * 64;
#pragma unroll
    for (int m = 0; m < M; m++) p[(seg * M + m) * 64 + lane] = acc[m];
    int c = 0;
    if (lane == 0) c = __hip_atomic_fetch_add(a.cnt + cb, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    c = __builtin_amdgcn_readfirstlane(c);
    if (c != a.S - 1) return;
#pragma unroll
    for (int m = 0; m < M; m++) o[m] = 0;
    for (int s = 0; s < a.S; s++)
#pragma unroll
      for (int m = 0; m < M; m++) o[m] += p[(s * M + m) * 64 + lane];
    if (lane == 0) a.cnt[cb] = 0;
  }
#pragma unroll
  for (int m = 0; m < M; m++) a.out[m * a.o_st + cb * 64 + lane] = (_Float16)o[m];
}
template <int M> __global__ __attribute__((amdgpu_flat_work_group_size(64, 64))) void gemv4_kernel(GArgs a) {
  const int lane = threadIdx.x, cb = blockIdx.x, seg = blockIdx.y;
  const int G = a.K / 32, per = (G + a.S - 1) / a.S, g0 = seg * per, g1 = min(G, g0 + per);
  const uint32_t* w = a.w + cb * 64 + lane;
  const _Float16* sp = a.s + cb * 64 + lane;
  const CONST_AS uint32_t* x[M];
#pragma unroll
  for (int m = 0; m < M; m++) x[m] = cptr<uint32_t>(a.x + m * a.x_st);
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; m++) acc[m] = 0;
  constexpr int U = UNROLL;
  for (int g = g0; g < g1; g += U) {
    uint32_t q[U][4];
    float sc[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const bool ok = g + u < g1;  // uniform
#pragma unroll
      for (int i = 0; i < 4; i++) q[u][i] = ok ? w[(int64_t)(4 * (g + u) + i) * a.N] : 0x88888888u;
      sc[u] = ok ? float(sp[(int64_t)(g + u) * a.N]) : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      if (g + u >= g1) break;
      float t[M], sx[M];
#pragma unroll
      for (int m = 0; m < M; m++) t[m] = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        h2 v[4];
        // 1024 + q as FP16: the nibble as the low mantissa bits of 2^10
#pragma unroll
        for (int n = 0; n < 4; n++) v[n] = __builtin_bit_cast(h2, ((q[u][i] >> (4 * n)) & 0x000F000Fu) | 0x64006400u) - (_Float16)1032.0f;
#pragma unroll
        for (int m = 0; m < M; m++) {
          const CONST_AS u32x4* xp = (const CONST_AS u32x4*)(x[m] + 16 * (g + u) + 4 * i);
          const u32x4 xx = *xp;
#pragma unroll
          for (int n = 0; n < 4; n++) { const uint32_t e = xx[n]; t[m] = dot2(v[n], __builtin_bit_cast(h2, e), t[m]); }  // (a bit cast of xx[n] itself takes element 0)
        }
      }
#pragma unroll
      for (int m = 0; m < M; m++) acc[m] += t[m] * sc[u];
    }
  }
  finish<M>(a, acc, cb, seg, lane);
}
// Symmetric int8 weights in GPTQ's layout: w [K / 4][N], the 4 values of K in the bytes of a word (the first in the
// lowest byte), value = (byte - 128) * s[k / GS][n]. A word becomes two exact FP16 pairs: v_perm puts each byte under
// the exponent byte 0x64 (1024 + byte), minus 1152. The sums are in FP32 (v_dot2_f32_f16), in chunks of 32 K per scale
// multiplication; exllama's 8-bit kernel sums in FP16 and overflows with large activations.
template <int M> __global__ __attribute__((amdgpu_flat_work_group_size(64, 64))) void gemv8_kernel(GArgs a) {
  const int lane = threadIdx.x, cb = blockIdx.x, seg = blockIdx.y;
  const int C = a.K / 32, per = (C + a.S - 1) / a.S, c0 = seg * per, c1 = min(C, c0 + per), cpg = a.GS / 32;
  const uint32_t* w = a.w + cb * 64 + lane;
  const _Float16* sp = a.s + cb * 64 + lane;
  const CONST_AS uint32_t* x[M];
#pragma unroll
  for (int m = 0; m < M; m++) x[m] = cptr<uint32_t>(a.x + m * a.x_st);
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; m++) acc[m] = 0;
  constexpr int U = UNROLL8;
  for (int c = c0; c < c1; c += U) {
    uint32_t q[U][8];
    float sc[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const bool ok = c + u < c1;  // uniform
#pragma unroll
      for (int i = 0; i < 8; i++) q[u][i] = ok ? w[(int64_t)(8 * (c + u) + i) * a.N] : 0x80808080u;
      sc[u] = ok ? float(sp[(int64_t)((c + u) / cpg) * a.N]) : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      if (c + u >= c1) break;
      float t[M];
#pragma unroll
      for (int m = 0; m < M; m++) t[m] = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {  // 8 K per j: words 2j and 2j + 1
        h2 v[4];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          v[2 * h] = __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, q[u][2 * j + h], 0x04010400u)) - (_Float16)1152.0f;
          v[2 * h + 1] = __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, q[u][2 * j + h], 0x04030402u)) - (_Float16)1152.0f;
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
          const u32x4 xx = *(const CONST_AS u32x4*)(x[m] + 16 * (c + u) + 4 * j);
#pragma unroll
          for (int n = 0; n < 4; n++) { const uint32_t e = xx[n]; t[m] = dot2(v[n], __builtin_bit_cast(h2, e), t[m]); }
        }
      }
#pragma unroll
      for (int m = 0; m < M; m++) acc[m] += t[m] * sc[u];
    }
  }
  finish<M>(a, acc, cb, seg, lane);
}
// The int8 weights of gemv8_kernel as an FP16 matrix out [K][N] (exact before the scale): one word per thread, the
// 4 rows of its bytes written with coalesced stores.
__global__ __launch_bounds__(256) void dequant8_kernel(GArgs a) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= (int64_t)(a.K / 4) * a.N) return;
  const int64_t r = i / a.N, n = i % a.N;
  const uint32_t q = a.w[i];
  const _Float16 s = a.s[(4 * r / a.GS) * a.N + n];
#pragma unroll
  for (int j = 0; j < 4; j++) a.out[(4 * r + j) * a.N + n] = (_Float16)((int)((q >> (8 * j)) & 0xFF) - 128) * s;
}
// FP16 weights [N][K] (a linear layer's own layout), N a multiple of 4 and small (the router: 128): the lanes are
// consecutive K of one row, summed at the end.
template <int M> __global__ __attribute__((amdgpu_flat_work_group_size(64, 64))) void gemvh_kernel(GArgs a) {
  const int lane = threadIdx.x, n = blockIdx.x;
  const uint32_t* w = reinterpret_cast<const uint32_t*>(a.w) + (int64_t)n * (a.K / 2) + lane;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; m++) acc[m] = 0;
  for (int k = 0; k < a.K / 2; k += 64) {
    if (k + lane >= a.K / 2) break;
    const h2 q = __builtin_bit_cast(h2, w[k]);
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = dot2(q, __builtin_bit_cast(h2, reinterpret_cast<const uint32_t*>(a.x + m * a.x_st)[k + lane]), acc[m]);
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    int v = __float_as_int(acc[m]);
#define ADD(y) v = __float_as_int(__int_as_float(v) + __int_as_float(y));
    ADD(__builtin_amdgcn_mov_dpp(v, 0x140, 0xF, 0xF, false)) ADD(__builtin_amdgcn_mov_dpp(v, 0x141, 0xF, 0xF, false))
    ADD(__builtin_amdgcn_mov_dpp(v, 0x1B, 0xF, 0xF, false)) ADD(__builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, false))
    float o = 0;
    o += __int_as_float(__builtin_amdgcn_readlane(v, 0)); o += __int_as_float(__builtin_amdgcn_readlane(v, 16));
    o += __int_as_float(__builtin_amdgcn_readlane(v, 32)); o += __int_as_float(__builtin_amdgcn_readlane(v, 48));
    if (lane == 0) a.out[m * a.o_st + n] = (_Float16)o;
  }
}
#define SWITCH(F, ...) switch (a.M) { case 1: F<1>__VA_ARGS__; break; case 2: F<2>__VA_ARGS__; break; case 3: F<3>__VA_ARGS__; break; \
  case 4: F<4>__VA_ARGS__; break; case 5: F<5>__VA_ARGS__; break; default: return -1; }
extern "C" int agx_gemv4(const GArgs* p, hipStream_t st) {
  GArgs a = *p;
  SWITCH(gemv4_kernel, <<<dim3(a.N / 64, a.S), 64, 0, st>>>(a))
  return hipGetLastError();
}
extern "C" int agx_gemv8(const GArgs* p, hipStream_t st) {
  GArgs a = *p;
  SWITCH(gemv8_kernel, <<<dim3(a.N / 64, a.S), 64, 0, st>>>(a))
  return hipGetLastError();
}
extern "C" int agx_dequant8(const GArgs* p, hipStream_t st) {
  GArgs a = *p;
  const int64_t words = (int64_t)(a.K / 4) * a.N;
  dequant8_kernel<<<(unsigned)((words + 255) / 256), 256, 0, st>>>(a);
  return hipGetLastError();
}
extern "C" int agx_gemvh(const GArgs* p, hipStream_t st) {
  GArgs a = *p;
  SWITCH(gemvh_kernel, <<<a.N, 64, 0, st>>>(a))
  return hipGetLastError();
}
