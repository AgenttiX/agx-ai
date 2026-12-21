// agx-ai patch: an FP16 GEMM and the attention of the vision and audio towers on the CUDA cores, for GPUs whose cuBLAS
// FP16/FP32 GEMMs and SDPA kernels are slow (e.g. the T550, TU117: cuBLAS 0.37 TFLOPS in FP16 and 0.48 in FP32,
// PyTorch's FP32 SDPA ~0.9 TFLOPS, while its CUDA cores sustain 3.2 TFLOPS of FP32 FMAs and 6.7 of half2 FMAs).
//
// cc_gemm: y[M, N] = x[M, K] w[N, K]^T (+ bias[N]), FP16 inputs and output. Both operands are K-contiguous
// (activations and nn.Linear weights). Tiles of 128 x 128 outputs per block of 256 threads, 16 values of K per step:
// each thread loads 8 consecutive FP16 values of x and of w per step (one 16-byte load each), stores them transposed
// into shared memory, and computes 8 x 8 outputs (rows ty * 4 + {0..3} and 64 + ty * 4 + {0..3}, columns likewise),
// so that its shared-memory reads are vectors without bank conflicts. The next step's loads are issued before the
// current step's FMAs (two shared-memory buffers, one barrier per step). K must be a multiple of 8. Two variants:
// - FP32 (the default): FP32 products and sums, 1.6-2.0 TFLOPS on the T550 for the towers' shapes.
// - half2 (sm_70+, VLLM_CC_GEMM_HALF2=1): the products and their sums over each 32 values of K in FP16 with half2
//   FMAs (twice the FP32 rate), added to FP32 accumulators. x is stored in shared memory as duplicated half2 (x, x),
//   so that each FMA takes one x and two columns of w. 2.4-2.9 TFLOPS (1.45-1.65 times FP32), error per GEMM against
//   FP32 0.0006-0.0008 instead of 0.0002 (the FP16 output's rounding); Gemma 4 26B-A4B's vision tower 18 % faster,
//   but its error against an FP32 reference 0.066-0.068 instead of 0.045-0.063 (README of vllm-t550).
//
// cc_gemm_bf16w: the FP32 variant for a tower computed in FP32 whose weights are BF16 in the checkpoint: FP32 x, bias
// and output, BF16 w (converted exactly while loading, half the bytes of FP32 weights). On the MX150 (GP108, Pascal)
// 850-970 GFLOPS for the shapes of Qwen4's vision tower against 400-520 of cuBLAS's SGEMM, with the same error.
//
// cc_gemv: the same product for few rows of x (decode, M <= 4): a warp per row of w, 16-byte loads, FP32 sums. For
// Qwen4-35B-A3B's router (256 x 2048) and Gated DeltaNet a/b projections on the T550, where cuBLAS's GEMV reached only
// 25-40 GB/s of the VRAM's ~90 for these narrow shapes.
//
// cc_attn: the towers' attention (bidirectional, an optional boolean mask), see attn_fp32_kernel: 1.4-1.6 times
// PyTorch's FP32 SDPA for head size 72 (Gemma 4 26B-A4B's vision tower), 1.1 for 64, with the same error.
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#ifndef FLUSH
#define FLUSH 2
#endif

namespace {

constexpr int BM = 128, BN = 128, BK = 16, THREADS = 256;

__device__ __forceinline__ int4 load16(const half* __restrict__ p, bool ok) {
  return ok ? __ldg(reinterpret_cast<const int4*>(p)) : make_int4(0, 0, 0, 0);
}

__device__ __forceinline__ void to_float8(const int4& raw, float (&v)[8]) {
  const half2* h = reinterpret_cast<const half2*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 f = __half22float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

// The output tile: acc[i][j] for rows (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4) and columns likewise.
__device__ __forceinline__ void store_tile(const float (&acc)[8][8], const half* __restrict__ bias, half* __restrict__ y,
                                           int M, int N, int m0, int n0, int tx, int ty) {
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int m = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
    if (m >= M) continue;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int n = n0 + h * 64 + tx * 4;
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = acc[i][4 * h + j] + (bias != nullptr && n + j < N ? __half2float(bias[n + j]) : 0.0f);
      half* yp = y + (int64_t)m * N + n;
      if (n + 3 < N && N % 4 == 0) {
        const half2 lo = __floats2half2_rn(v[0], v[1]), hi = __floats2half2_rn(v[2], v[3]);
        *reinterpret_cast<half2*>(yp) = lo;
        *reinterpret_cast<half2*>(yp + 2) = hi;
      } else {
#pragma unroll
        for (int j = 0; j < 4; j++)
          if (n + j < N) yp[j] = __float2half_rn(v[j]);
      }
    }
  }
}

__global__ void __launch_bounds__(THREADS, 1)
    gemm_fp32_kernel(const half* __restrict__ x, const half* __restrict__ w, const half* __restrict__ bias,
                     half* __restrict__ y, int M, int N, int K) {
  __shared__ __align__(16) float As[2][BK][BM];
  __shared__ __align__(16) float Bs[2][BK][BN];
  const int tid = threadIdx.x;
  const int tx = tid % 16, ty = tid / 16;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

  // This thread's loads: row lr of the tile, values lk..lk+7 of the step.
  const int lr = tid / 2, lk = (tid % 2) * 8;
  const int am = m0 + lr, bn = n0 + lr;
  const half* ap = x + (int64_t)min(am, M - 1) * K + lk;
  const half* bp = w + (int64_t)min(bn, N - 1) * K + lk;

  float acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;

  float ra[8], rb[8];
  const int steps = (K + BK - 1) / BK;
  to_float8(load16(ap, am < M && lk < K), ra);
  to_float8(load16(bp, bn < N && lk < K), rb);
#pragma unroll
  for (int i = 0; i < 8; i++) {
    As[0][lk + i][lr] = ra[i];
    Bs[0][lk + i][lr] = rb[i];
  }
  __syncthreads();

  for (int s = 0; s < steps; s++) {
    const int cur = s & 1;
    const int kn = (s + 1) * BK + lk;
    const bool more = s + 1 < steps;
    if (more) {
      to_float8(load16(ap + (s + 1) * BK, am < M && kn < K), ra);
      to_float8(load16(bp + (s + 1) * BK, bn < N && kn < K), rb);
    }
#pragma unroll
    for (int k = 0; k < BK; k++) {
      float a[8], b[8];
      *reinterpret_cast<float4*>(a) = *reinterpret_cast<const float4*>(&As[cur][k][ty * 4]);
      *reinterpret_cast<float4*>(a + 4) = *reinterpret_cast<const float4*>(&As[cur][k][64 + ty * 4]);
      *reinterpret_cast<float4*>(b) = *reinterpret_cast<const float4*>(&Bs[cur][k][tx * 4]);
      *reinterpret_cast<float4*>(b + 4) = *reinterpret_cast<const float4*>(&Bs[cur][k][64 + tx * 4]);
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    if (more) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        As[cur ^ 1][lk + i][lr] = ra[i];
        Bs[cur ^ 1][lk + i][lr] = rb[i];
      }
    }
    __syncthreads();
  }
  store_tile(acc, bias, y, M, N, m0, n0, tx, ty);
}

__device__ __forceinline__ void load_fp32x8(const float* __restrict__ p, bool ok, float (&v)[8]) {
  const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  *reinterpret_cast<float4*>(v) = ok ? __ldg(reinterpret_cast<const float4*>(p)) : zero;
  *reinterpret_cast<float4*>(v + 4) = ok ? __ldg(reinterpret_cast<const float4*>(p + 4)) : zero;
}

__device__ __forceinline__ void load_bf16x8(const uint16_t* __restrict__ p, bool ok, float (&v)[8]) {
  const uint4 a = ok ? __ldg(reinterpret_cast<const uint4*>(p)) : make_uint4(0, 0, 0, 0);
  const uint32_t r[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    v[2 * i] = __uint_as_float(r[i] << 16);
    v[2 * i + 1] = __uint_as_float(r[i] & 0xffff0000u);
  }
}

// gemm_fp32_kernel with FP32 x, bias and y and BF16 w (cc_gemm_bf16w).
__global__ void __launch_bounds__(THREADS, 1)
    gemm_bf16w_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, const float* __restrict__ bias,
                      float* __restrict__ y, int M, int N, int K) {
  __shared__ __align__(16) float As[2][BK][BM];
  __shared__ __align__(16) float Bs[2][BK][BN];
  const int tid = threadIdx.x;
  const int tx = tid % 16, ty = tid / 16;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

  const int lr = tid / 2, lk = (tid % 2) * 8;
  const int am = m0 + lr, bn = n0 + lr;
  const float* ap = x + (int64_t)min(am, M - 1) * K + lk;
  const uint16_t* bp = w + (int64_t)min(bn, N - 1) * K + lk;

  float acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;

  __align__(16) float ra[8], rb[8];
  const int steps = (K + BK - 1) / BK;
  load_fp32x8(ap, am < M && lk < K, ra);
  load_bf16x8(bp, bn < N && lk < K, rb);
#pragma unroll
  for (int i = 0; i < 8; i++) {
    As[0][lk + i][lr] = ra[i];
    Bs[0][lk + i][lr] = rb[i];
  }
  __syncthreads();

  for (int s = 0; s < steps; s++) {
    const int cur = s & 1;
    const int kn = (s + 1) * BK + lk;
    const bool more = s + 1 < steps;
    if (more) {
      load_fp32x8(ap + (s + 1) * BK, am < M && kn < K, ra);
      load_bf16x8(bp + (s + 1) * BK, bn < N && kn < K, rb);
    }
#pragma unroll
    for (int k = 0; k < BK; k++) {
      __align__(16) float a[8], b[8];
      *reinterpret_cast<float4*>(a) = *reinterpret_cast<const float4*>(&As[cur][k][ty * 4]);
      *reinterpret_cast<float4*>(a + 4) = *reinterpret_cast<const float4*>(&As[cur][k][64 + ty * 4]);
      *reinterpret_cast<float4*>(b) = *reinterpret_cast<const float4*>(&Bs[cur][k][tx * 4]);
      *reinterpret_cast<float4*>(b + 4) = *reinterpret_cast<const float4*>(&Bs[cur][k][64 + tx * 4]);
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    if (more) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        As[cur ^ 1][lk + i][lr] = ra[i];
        Bs[cur ^ 1][lk + i][lr] = rb[i];
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int m = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
      if (n < N) y[(int64_t)m * N + n] = acc[i][j] + (bias != nullptr ? bias[n] : 0.0f);
    }
  }
}

__global__ void __launch_bounds__(THREADS, 1)
    gemm_half2_kernel(const half* __restrict__ x, const half* __restrict__ w, const half* __restrict__ bias,
                      half* __restrict__ y, int M, int N, int K) {
  __shared__ __align__(16) half2 As[2][BK][BM];  // x duplicated: (x, x)
  __shared__ __align__(16) half Bs[2][BK][BN];
  const int tid = threadIdx.x;
  const int tx = tid % 16, ty = tid / 16;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

  const int lr = tid / 2, lk = (tid % 2) * 8;
  const int am = m0 + lr, bn = n0 + lr;
  const half* ap = x + (int64_t)min(am, M - 1) * K + lk;
  const half* bp = w + (int64_t)min(bn, N - 1) * K + lk;

  float acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;
  half2 acch[8][4];
  const half2 zero = __float2half2_rn(0.0f);
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) acch[i][j] = zero;

  auto stash = [&](int buf, const int4& ra, const int4& rb) {
    const half* ha = reinterpret_cast<const half*>(&ra);
    const half* hb = reinterpret_cast<const half*>(&rb);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      As[buf][lk + i][lr] = __half2half2(ha[i]);
      Bs[buf][lk + i][lr] = hb[i];
    }
  };
  const int steps = (K + BK - 1) / BK;
  int4 ra = load16(ap, am < M && lk < K), rb = load16(bp, bn < N && lk < K);
  stash(0, ra, rb);
  __syncthreads();

  for (int s = 0; s < steps; s++) {
    const int cur = s & 1;
    const int kn = (s + 1) * BK + lk;
    const bool more = s + 1 < steps;
    if (more) {
      ra = load16(ap + (s + 1) * BK, am < M && kn < K);
      rb = load16(bp + (s + 1) * BK, bn < N && kn < K);
    }
#pragma unroll
    for (int k = 0; k < BK; k++) {
      half2 a[8], b[4];
      *reinterpret_cast<int4*>(a) = *reinterpret_cast<const int4*>(&As[cur][k][ty * 4]);
      *reinterpret_cast<int4*>(a + 4) = *reinterpret_cast<const int4*>(&As[cur][k][64 + ty * 4]);
      *reinterpret_cast<int2*>(b) = *reinterpret_cast<const int2*>(&Bs[cur][k][tx * 4]);
      *reinterpret_cast<int2*>(b + 2) = *reinterpret_cast<const int2*>(&Bs[cur][k][64 + tx * 4]);
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acch[i][j] = __hfma2(a[i], b[j], acch[i][j]);
    }
    if ((s + 1) % FLUSH == 0 || !more) {
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float2 f = __half22float2(acch[i][j]);
          acc[i][2 * j] += f.x;
          acc[i][2 * j + 1] += f.y;
          acch[i][j] = zero;
        }
    }
    if (more) stash(cur ^ 1, ra, rb);
    __syncthreads();
  }
  store_tile(acc, bias, y, M, N, m0, n0, tx, ty);
}

// Attention of the towers (bidirectional, an optional boolean mask): FP16 inputs and output, FP32 products, sums and
// softmax (online, flash attention). A block computes 64 query rows of one head over tiles of 32 keys, 256 threads:
// for S = Q K^T each thread takes 4 rows x 2 keys (rows ty * 4 + i, keys tx * 2 + j; Q and K transposed in shared
// memory, so that its reads are a float4 of Q and a float2 of K per value of d), the softmax of a row is reduced over
// the 16 threads of its row group with shuffles, and for P V each thread takes the same 4 rows x the columns
// tx + 16 c. The scale (and log2(e) for exp2) is folded into Q. Q is kept in FP32 in shared memory, K, V and P in
// FP16 (all values of K and V are FP16 anyway; P in [0, 1] loses nothing measurable), so that 31.3 KiB per block let
// two blocks share an SM (1.2 times as fast as one block with all in FP32). The next tile of K and V is loaded into
// registers while the current one is computed. Head sizes 64 and 72.
constexpr int AQ = 64, AK = 32, APAD = 4;

struct AttnParams {
  const half *q, *k, *v;
  int64_t qs_b, qs_h, qs_n, ks_b, ks_h, ks_n, vs_b, vs_h, vs_n;
  const bool* mask;
  int64_t ms_b, ms_h, ms_q, ms_k;
  half* out;  // [B, N, H, D]
  int H, Hk, N, Nk;
  float scale_log2;
};

template <int D>
__global__ void __launch_bounds__(THREADS, 2) attn_fp32_kernel(const AttnParams p) {
  constexpr int NC = (D + 15) / 16, D8 = D / 8;
  __shared__ __align__(16) float Qt[D][AQ];
  __shared__ __align__(16) half Kt[D][AK];
  __shared__ __align__(16) half Vs[AK][D + 2];
  __shared__ __align__(16) half Ps[AK][AQ + APAD];
  const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
  const int q0 = blockIdx.x * AQ, h = blockIdx.y, b = blockIdx.z, hk = h / (p.H / p.Hk);
  const half* qp = p.q + b * p.qs_b + h * p.qs_h;
  const half* kp = p.k + b * p.ks_b + hk * p.ks_h;
  const half* vp = p.v + b * p.vs_b + hk * p.vs_h;

  for (int u = tid; u < AQ * D8; u += THREADS) {
    const int r = u % AQ, c = (u / AQ) * 8;
    float f[8];
    to_float8(load16(qp + (int64_t)(q0 + r) * p.qs_n + c, q0 + r < p.N), f);
#pragma unroll
    for (int e = 0; e < 8; e++) Qt[c + e][r] = f[e] * p.scale_log2;
  }
  float m[4], l[4], acc[4][NC];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    m[i] = -INFINITY;
    l[i] = 0.0f;
#pragma unroll
    for (int c = 0; c < NC; c++) acc[i][c] = 0.0f;
  }
  const bool* mrow[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int qr = min(q0 + ty * 4 + i, p.N - 1);
    mrow[i] = p.mask != nullptr ? p.mask + b * p.ms_b + h * p.ms_h + qr * p.ms_q : nullptr;
  }

  // The K and V tiles: unit u of a tile is row u % AK, values 8 (u / AK)..+7 (consecutive threads in consecutive rows,
  // so that the transposed stores of K have no bank conflicts). The next tile is loaded into registers while the
  // current one is computed.
  constexpr int LU = (AK * D8 + THREADS - 1) / THREADS;
  int4 kr[LU], vr[LU];
  auto load_kv = [&](int t0) {
#pragma unroll
    for (int l = 0; l < LU; l++) {
      const int u = tid + l * THREADS, r = u % AK, c = (u / AK) * 8;
      const bool ok = u < AK * D8 && t0 + r < p.Nk;
      kr[l] = load16(kp + (int64_t)(t0 + r) * p.ks_n + c, ok);
      vr[l] = load16(vp + (int64_t)(t0 + r) * p.vs_n + c, ok);
    }
  };
  load_kv(0);
  for (int t0 = 0; t0 < p.Nk; t0 += AK) {
    __syncthreads();  // the previous tile's K, V and P are no longer used
#pragma unroll
    for (int l = 0; l < LU; l++) {
      const int u = tid + l * THREADS, r = u % AK, c = (u / AK) * 8;
      if (u < AK * D8) {
        const half* hk = reinterpret_cast<const half*>(&kr[l]);
        const half2* hv = reinterpret_cast<const half2*>(&vr[l]);
#pragma unroll
        for (int e = 0; e < 8; e++) Kt[c + e][r] = hk[e];
#pragma unroll
        for (int e = 0; e < 4; e++) *reinterpret_cast<half2*>(&Vs[r][c + 2 * e]) = hv[e];
      }
    }
    __syncthreads();
    if (t0 + AK < p.Nk) load_kv(t0 + AK);
    float s[4][2];
#pragma unroll
    for (int i = 0; i < 4; i++) s[i][0] = s[i][1] = 0.0f;
#pragma unroll 8
    for (int d = 0; d < D; d++) {
      const float4 a = *reinterpret_cast<const float4*>(&Qt[d][ty * 4]);
      const float2 k2 = __half22float2(*reinterpret_cast<const half2*>(&Kt[d][tx * 2]));
      const float av[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
      for (int i = 0; i < 4; i++) {
        s[i][0] = fmaf(av[i], k2.x, s[i][0]);
        s[i][1] = fmaf(av[i], k2.y, s[i][1]);
      }
    }
    float alpha[4], pr[4][2];
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const int kj = t0 + tx * 2 + j;
        const bool ok = kj < p.Nk && (mrow[i] == nullptr || mrow[i][kj * p.ms_k]);
        if (!ok) s[i][j] = -INFINITY;
      }
      float mx = fmaxf(s[i][0], s[i][1]);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
      const float m_new = fmaxf(m[i], mx);
      const bool none = m_new == -INFINITY;
      alpha[i] = none ? 1.0f : exp2f(m[i] - m_new);
      pr[i][0] = none ? 0.0f : exp2f(s[i][0] - m_new);
      pr[i][1] = none ? 0.0f : exp2f(s[i][1] - m_new);
      float sum = pr[i][0] + pr[i][1];
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
      l[i] = l[i] * alpha[i] + sum;
      m[i] = m_new;
    }
#pragma unroll
    for (int j = 0; j < 2; j++)
    {
      const half2 lo = __floats2half2_rn(pr[0][j], pr[1][j]), hi = __floats2half2_rn(pr[2][j], pr[3][j]);
      uint2 w;
      w.x = *reinterpret_cast<const unsigned*>(&lo);
      w.y = *reinterpret_cast<const unsigned*>(&hi);
      *reinterpret_cast<uint2*>(&Ps[tx * 2 + j][ty * 4]) = w;
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int c = 0; c < NC; c++) acc[i][c] *= alpha[i];
    __syncthreads();
#pragma unroll 4
    for (int n = 0; n < AK; n++) {
      const uint2 pw = *reinterpret_cast<const uint2*>(&Ps[n][ty * 4]);
      const float2 p01 = __half22float2(*reinterpret_cast<const half2*>(&pw.x));
      const float2 p23 = __half22float2(*reinterpret_cast<const half2*>(&pw.y));
      const float pv[4] = {p01.x, p01.y, p23.x, p23.y};
#pragma unroll
      for (int c = 0; c < NC; c++) {
        const int col = tx + 16 * c;
        if (D % 16 == 0 || col < D) {
          const float v = __half2float(Vs[n][col]);
#pragma unroll
          for (int i = 0; i < 4; i++) acc[i][c] = fmaf(pv[i], v, acc[i][c]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int r = q0 + ty * 4 + i;
    if (r >= p.N) break;
    const float inv = l[i] > 0.0f ? 1.0f / l[i] : 0.0f;
    half* op = p.out + (((int64_t)b * p.N + r) * p.H + h) * D;
#pragma unroll
    for (int c = 0; c < NC; c++) {
      const int col = tx + 16 * c;
      if (D % 16 == 0 || col < D) op[col] = __float2half_rn(acc[i][c] * inv);
    }
  }
}

}  // namespace

// q [B, H, N, D], k and v [B, Hk, Nk, D] FP16 (the last dimension contiguous), mask: None or a boolean tensor that
// broadcasts to [B, H, N, Nk] (True: attend). Returns [B, N, H, D] FP16 (transformers' layout after attention).
torch::Tensor cc_attn(torch::Tensor q, torch::Tensor k, torch::Tensor v, c10::optional<torch::Tensor> mask,
                      double scale) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kHalf && k.scalar_type() == torch::kHalf &&
              v.scalar_type() == torch::kHalf, "FP16 CUDA tensors");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1);
  const int B = q.size(0), H = q.size(1), N = q.size(2), D = q.size(3), Hk = k.size(1), Nk = k.size(2);
  TORCH_CHECK(H % Hk == 0 && k.size(3) == D && v.size(3) == D && v.size(2) == Nk && k.size(0) == B);
  TORCH_CHECK(q.stride(2) % 8 == 0 && k.stride(2) % 8 == 0 && v.stride(2) % 8 == 0 &&
              (reinterpret_cast<uintptr_t>(q.data_ptr()) | reinterpret_cast<uintptr_t>(k.data_ptr()) |
               reinterpret_cast<uintptr_t>(v.data_ptr())) % 16 == 0, "16-byte aligned rows");
  AttnParams p;
  p.q = reinterpret_cast<const half*>(q.data_ptr());
  p.k = reinterpret_cast<const half*>(k.data_ptr());
  p.v = reinterpret_cast<const half*>(v.data_ptr());
  p.qs_b = q.stride(0); p.qs_h = q.stride(1); p.qs_n = q.stride(2);
  p.ks_b = k.stride(0); p.ks_h = k.stride(1); p.ks_n = k.stride(2);
  p.vs_b = v.stride(0); p.vs_h = v.stride(1); p.vs_n = v.stride(2);
  p.mask = nullptr;
  torch::Tensor mk;
  if (mask.has_value()) {
    TORCH_CHECK(mask->scalar_type() == torch::kBool && mask->dim() == 4, "a 4D boolean mask");
    mk = mask->expand({B, H, N, Nk});
    p.mask = mk.data_ptr<bool>();
    p.ms_b = mk.stride(0); p.ms_h = mk.stride(1); p.ms_q = mk.stride(2); p.ms_k = mk.stride(3);
  }
  auto out = torch::empty({B, N, H, D}, q.options());
  p.out = reinterpret_cast<half*>(out.data_ptr());
  p.H = H; p.Hk = Hk; p.N = N; p.Nk = Nk;
  p.scale_log2 = (float)(scale * 1.4426950408889634);
  const dim3 grid((N + AQ - 1) / AQ, H, B);
  const auto st = c10::cuda::getCurrentCUDAStream();
  switch (D) {
    case 64: attn_fp32_kernel<64><<<grid, THREADS, 0, st>>>(p); break;
    case 72: attn_fp32_kernel<72><<<grid, THREADS, 0, st>>>(p); break;
    default: TORCH_CHECK(false, "head size 64 or 72");
  }
  return out;
}

namespace {

constexpr int GEMV_MAX_M = 4, GEMV_WARPS = 4;

// A warp per row n of w: each lane sums 8 values of K per 16-byte load over its share of K, for all M rows of x.
template <int M>
__global__ void __launch_bounds__(GEMV_WARPS * 32) gemv_kernel(const half* __restrict__ x, const half* __restrict__ w,
                                                               const half* __restrict__ bias, half* __restrict__ y,
                                                               int N, int K) {
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * GEMV_WARPS + (threadIdx.x >> 5);
  if (n >= N) return;
  const half* wr = w + (int64_t)n * K;
  float acc[M] = {};
#pragma unroll 4
  for (int k = lane * 8; k < K; k += 32 * 8) {
    float wv[8];
    to_float8(__ldg(reinterpret_cast<const int4*>(wr + k)), wv);
#pragma unroll
    for (int m = 0; m < M; m++) {
      float xv[8];
      to_float8(__ldg(reinterpret_cast<const int4*>(x + (int64_t)m * K + k)), xv);
#pragma unroll
      for (int i = 0; i < 8; i++) acc[m] = fmaf(wv[i], xv[i], acc[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], o);
  }
  if (lane == 0) {
    const float b = bias != nullptr ? __half2float(bias[n]) : 0.0f;
#pragma unroll
    for (int m = 0; m < M; m++) y[(int64_t)m * N + n] = __float2half_rn(acc[m] + b);
  }
}

// Attention of a tower computed in FP32 (cc_attn_fp32; bidirectional, no mask, head size 72): FP32 inputs, sums and
// output. attn_fp32_kernel's 4 x 2 products per thread and value of d are bound by the shared-memory reads (a float4
// and a float2 per 8 FMAs), so a block of 128 threads computes 64 query rows over tiles of 64 keys: 8 x 4 scores per
// thread, and 4 rows x 9 columns of P V. All 48 KiB of shared memory are used: Q and, one after the other, K
// (transposed) and V in FP32, and P in 24-bit fixed point (16 + 8 bits; FP16 was 6-10 % faster, but its rounding gave
// 25 times the error). The next K or V is loaded into registers during the computation before it. On the MX150 540
// GFLOPS for 4096 tokens against PyTorch's 390-400, 530 against 440 for 768, with the same error; for head size 64
// PyTorch's kernel was faster.
constexpr int FQ = 64, FK = 64, FT = 128, FD = 72;

struct AttnFp32Params {
  const float *q, *k, *v;
  float* out;
  int64_t qn, qh, kn, kh, vn, vh, on, oh;  // the strides of [N, H, D]
  int N, Nk;
  float scale_log2;
};

__global__ void __launch_bounds__(FT, 1) attn_fp32in_kernel(const AttnFp32Params p) {
  constexpr int D = FD, D4 = D / 4, UNITS = FK * D4 / FT, NC = 9;  // float4 units and output columns per thread
  __shared__ __align__(16) float Qt[D][FQ];
  __shared__ __align__(16) float KV[FK * D];  // K transposed [D][FK], then V [FK][D]
  __shared__ __align__(16) uint16_t Ph[FK][FQ];  // P in 24-bit fixed point: the high 16 bits
  __shared__ __align__(16) uint8_t Pl[FK][FQ];   // and the low 8
  const int tid = threadIdx.x;
  const int gx = tid % 16, gy = tid / 16;   // S and P: rows gy * 8 + i, keys gx * 4 + j
  const int cx = tid % 8, ry = tid / 8;     // P V: rows ry * 4 + i, columns cx * 8 + c (and 64 + cx)
  const int half_rows = (ry & 1) * 4;       // a thread's rows of P V are the first or second half of its rows of S
  const int q0 = blockIdx.x * FQ, h = blockIdx.y;
  const float* qp = p.q + h * p.qh;
  const float* kp = p.k + h * p.kh;
  const float* vp = p.v + h * p.vh;

  for (int u = tid; u < FQ * D4; u += FT) {
    const int r = u % FQ, c = (u / FQ) * 4;
    float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (q0 + r < p.N) f = __ldg(reinterpret_cast<const float4*>(qp + (int64_t)(q0 + r) * p.qn + c));
    Qt[c][r] = f.x * p.scale_log2;
    Qt[c + 1][r] = f.y * p.scale_log2;
    Qt[c + 2][r] = f.z * p.scale_log2;
    Qt[c + 3][r] = f.w * p.scale_log2;
  }
  float mx[8], acc[4][NC], den[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    mx[i] = -INFINITY;
    den[i] = 0.0f;
  }
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int c = 0; c < NC; c++) acc[i][c] = 0.0f;

  // Unit u of a tile: values 4 (u / FK)..+3 of key u % FK
  float4 regs[UNITS];
  auto load = [&](const float* base, int64_t stride, int t0) {
#pragma unroll
    for (int l = 0; l < UNITS; l++) {
      const int u = tid + l * FT, r = t0 + u % FK, c = (u / FK) * 4;
      regs[l] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (r < p.Nk) regs[l] = __ldg(reinterpret_cast<const float4*>(base + (int64_t)r * stride + c));
    }
  };
  load(kp, p.kn, 0);
  for (int t0 = 0; t0 < p.Nk; t0 += FK) {
    __syncthreads();  // the previous tile's V and P are no longer used
#pragma unroll
    for (int l = 0; l < UNITS; l++) {
      const int u = tid + l * FT, r = u % FK, c = (u / FK) * 4;
      KV[c * FK + r] = regs[l].x;
      KV[(c + 1) * FK + r] = regs[l].y;
      KV[(c + 2) * FK + r] = regs[l].z;
      KV[(c + 3) * FK + r] = regs[l].w;
    }
    load(vp, p.vn, t0);
    __syncthreads();
    float s[8][4], al[8];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) s[i][j] = 0.0f;
#pragma unroll 4
    for (int d = 0; d < D; d++) {
      __align__(16) float a[8], b[4];
      *reinterpret_cast<float4*>(a) = *reinterpret_cast<const float4*>(&Qt[d][gy * 8]);
      *reinterpret_cast<float4*>(a + 4) = *reinterpret_cast<const float4*>(&Qt[d][gy * 8 + 4]);
      *reinterpret_cast<float4*>(b) = *reinterpret_cast<const float4*>(&KV[d * FK + gx * 4]);
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) s[i][j] = fmaf(a[i], b[j], s[i][j]);
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
      if (t0 + gx * 4 + j >= p.Nk)
#pragma unroll
        for (int i = 0; i < 8; i++) s[i][j] = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float m = fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3]));
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      const float mn = fmaxf(m, mx[i]);
      const float alpha = exp2f(mx[i] - mn);
      mx[i] = mn;
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        s[i][j] = exp2f(s[i][j] - mn);
        sum += s[i][j];
      }
      den[i] = den[i] * alpha + sum;  // this thread's keys; summed over the 16 threads at the end
      al[i] = alpha;
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int i = 0; i < 8; i += 4) {
        uint32_t u[4];
#pragma unroll
        for (int e = 0; e < 4; e++) u[e] = min(__float2uint_rn(s[i + e][j] * 16777216.0f), 16777215u);
        uint2 hi;
        hi.x = (u[0] >> 8) | ((u[1] >> 8) << 16);
        hi.y = (u[2] >> 8) | ((u[3] >> 8) << 16);
        *reinterpret_cast<uint2*>(&Ph[gx * 4 + j][gy * 8 + i]) = hi;
        *reinterpret_cast<uint32_t*>(&Pl[gx * 4 + j][gy * 8 + i]) =
            (u[0] & 0xff) | ((u[1] & 0xff) << 8) | ((u[2] & 0xff) << 16) | (u[3] << 24);
      }
    __syncthreads();
#pragma unroll
    for (int l = 0; l < UNITS; l++) {
      const int u = tid + l * FT, r = u % FK, c = (u / FK) * 4;
      *reinterpret_cast<float4*>(&KV[r * D + c]) = regs[l];
    }
    if (t0 + FK < p.Nk) load(kp, p.kn, t0 + FK);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int c = 0; c < NC; c++) acc[i][c] *= al[half_rows + i];
#pragma unroll 4
    for (int k = 0; k < FK; k++) {
      const uint2 hi = *reinterpret_cast<const uint2*>(&Ph[k][ry * 4]);
      const uint32_t lo = *reinterpret_cast<const uint32_t*>(&Pl[k][ry * 4]);
      const float pv[4] = {
          fmaf((float)(lo & 0xff), 0.00390625f, (float)(hi.x & 0xffff)),
          fmaf((float)((lo >> 8) & 0xff), 0.00390625f, (float)(hi.x >> 16)),
          fmaf((float)((lo >> 16) & 0xff), 0.00390625f, (float)(hi.y & 0xffff)),
          fmaf((float)(lo >> 24), 0.00390625f, (float)(hi.y >> 16))};
      __align__(16) float vv[12];
      *reinterpret_cast<float4*>(vv) = *reinterpret_cast<const float4*>(&KV[k * D + cx * 8]);
      *reinterpret_cast<float4*>(vv + 4) = *reinterpret_cast<const float4*>(&KV[k * D + cx * 8 + 4]);
      vv[8] = KV[k * D + 64 + cx];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int c = 0; c < NC; c++) acc[i][c] = fmaf(pv[i], vv[c], acc[i][c]);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float sum = den[i];
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    den[i] = sum;
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int r = ry * 4 + i;
    if (q0 + r >= p.N) continue;
    const float inv = 1.52587890625e-05f / den[half_rows + i];  // P was scaled by 2^16
    float* o = p.out + h * p.oh + (int64_t)(q0 + r) * p.on;
#pragma unroll
    for (int c = 0; c < 8; c++) o[cx * 8 + c] = acc[i][c] * inv;
    o[64 + cx] = acc[i][NC - 1] * inv;
  }
}

}  // namespace

torch::Tensor cc_gemv(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.scalar_type() == torch::kHalf && w.scalar_type() == torch::kHalf);
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1) && x.is_contiguous() && w.is_contiguous());
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(M <= GEMV_MAX_M && K % 8 == 0, "cc_gemv: at most 4 rows, K a multiple of 8");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0);
  const half* bp = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->scalar_type() == torch::kHalf && bias->is_contiguous() && bias->numel() == N, "bias [N] FP16");
    bp = reinterpret_cast<const half*>(bias->data_ptr());
  }
  auto y = torch::empty({M, N}, x.options());
  if (M == 0) return y;
  const auto xp = reinterpret_cast<const half*>(x.data_ptr()), wp = reinterpret_cast<const half*>(w.data_ptr());
  const auto yp = reinterpret_cast<half*>(y.data_ptr());
  const int grid = (N + GEMV_WARPS - 1) / GEMV_WARPS;
  const auto st = c10::cuda::getCurrentCUDAStream();
  switch (M) {
    case 1: gemv_kernel<1><<<grid, GEMV_WARPS * 32, 0, st>>>(xp, wp, bp, yp, N, K); break;
    case 2: gemv_kernel<2><<<grid, GEMV_WARPS * 32, 0, st>>>(xp, wp, bp, yp, N, K); break;
    case 3: gemv_kernel<3><<<grid, GEMV_WARPS * 32, 0, st>>>(xp, wp, bp, yp, N, K); break;
    default: gemv_kernel<4><<<grid, GEMV_WARPS * 32, 0, st>>>(xp, wp, bp, yp, N, K); break;
  }
  return y;
}

torch::Tensor cc_gemm(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias, bool fp32) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kHalf && w.scalar_type() == torch::kHalf, "FP16 tensors");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "x [M, K], w [N, K]");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "contiguous tensors");
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(K % 8 == 0, "K must be a multiple of 8");
  const half* bp = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->scalar_type() == torch::kHalf && bias->is_contiguous() && bias->numel() == N, "bias [N] FP16");
    bp = reinterpret_cast<const half*>(bias->data_ptr());
  }
  auto y = torch::empty({M, N}, x.options());
  if (M == 0) return y;
  const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  const auto xp = reinterpret_cast<const half*>(x.data_ptr()), wp = reinterpret_cast<const half*>(w.data_ptr());
  const auto yp = reinterpret_cast<half*>(y.data_ptr());
  const auto st = c10::cuda::getCurrentCUDAStream();
  if (fp32) gemm_fp32_kernel<<<grid, THREADS, 0, st>>>(xp, wp, bp, yp, M, N, K);
  else gemm_half2_kernel<<<grid, THREADS, 0, st>>>(xp, wp, bp, yp, M, N, K);
  return y;
}

void cc_attn_fp32(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out, double scale) {
  for (const auto& t : {q, k, v, out}) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat && t.dim() == 3 && t.size(2) == FD && t.stride(2) == 1,
                "FP32 tensors [N, H, 72]");
    TORCH_CHECK(t.stride(0) % 4 == 0 && t.stride(1) % 4 == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "16-byte aligned rows");
    TORCH_CHECK(t.size(1) == q.size(1), "the same number of heads");
  }
  TORCH_CHECK(k.size(0) == v.size(0) && out.size(0) == q.size(0), "q, out [N, H, 72], k, v [Nk, H, 72]");
  if (q.numel() == 0 || k.numel() == 0) return;
  const AttnFp32Params p{q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(),
                         q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
                         out.stride(0), out.stride(1), static_cast<int>(q.size(0)), static_cast<int>(k.size(0)),
                         static_cast<float>(scale * 1.4426950408889634)};
  const dim3 grid((p.N + FQ - 1) / FQ, q.size(1));
  attn_fp32in_kernel<<<grid, FT, 0, c10::cuda::getCurrentCUDAStream()>>>(p);
}

torch::Tensor cc_gemm_bf16w(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.scalar_type() == torch::kFloat && w.scalar_type() == torch::kBFloat16,
              "x FP32, w BF16");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1) && x.is_contiguous() && w.is_contiguous(),
              "x [M, K], w [N, K], contiguous");
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(K % 8 == 0, "K must be a multiple of 8");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "16-byte aligned x and w");
  const float* bp = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->scalar_type() == torch::kFloat && bias->is_contiguous() && bias->numel() == N,
                "bias [N] FP32");
    bp = bias->data_ptr<float>();
  }
  auto y = torch::empty({M, N}, x.options());
  if (M == 0 || N == 0) return y;
  const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  gemm_bf16w_kernel<<<grid, THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(), reinterpret_cast<const uint16_t*>(w.data_ptr()), bp, y.data_ptr<float>(), M, N, K);
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("cc_attn_fp32", &cc_attn_fp32, "FP32 attention for head size 72 on the CUDA cores");
  m.def("cc_gemm_bf16w", &cc_gemm_bf16w, "FP32 GEMM with BF16 weights on the CUDA cores");
  m.def("cc_gemm", &cc_gemm, "FP16 GEMM on the CUDA cores (half2 sums per step of K, or FP32 sums)");
  m.def("cc_gemv", &cc_gemv, "FP16 GEMV for at most 4 rows of x on the CUDA cores (FP32 sums)");
  m.def("cc_attn", &cc_attn, "attention of the towers on the CUDA cores (FP32 sums and softmax)");
}
