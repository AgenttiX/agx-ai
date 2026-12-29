// W4A8 linear layers with dp4a for GPUs without (usable) tensor cores, e.g. the NVIDIA T550 (TU117, sm_75).
//
// Weights: symmetric int4 with a scale per 32 inputs (group size 32, e.g. Google's Gemma 4 QAT checkpoints), repacked
// once into blocks of 32 values like llama.cpp's q4_0: 16 bytes per block, byte j holding value j in its low nibble
// and value j + 16 in its high nibble, stored as value + 8. Activations are quantized per row and block of 32 to int8
// with a scale d and the sum s = d * sum(q) (like llama.cpp's q8_1), so that
//   sum_i w_i * x_i = dw * (da * sum_i (qw_i + 8 - 8) * qa_i) = dw * (da * dot(qw + 8, qa) - 8 * s).
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

constexpr int QK = 32;  // values per block

__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
  return __dp4a(a, b, c);
#else
  const int8_t* va = reinterpret_cast<const int8_t*>(&a);
  const int8_t* vb = reinterpret_cast<const int8_t*>(&b);
  return c + va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
#endif
}

// One warp per (row, 4 blocks): x [M, K] fp16 -> qa [M, K] int8, ds [M, K / 32] half2 (d, d * sum(q)).
__global__ void quantize_q8_kernel(const half* __restrict__ x, int8_t* __restrict__ qa, half2* __restrict__ ds,
                                   int K) {
  const int m = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;  // value index
  if (i >= K) return;
  const float v = __half2float(x[(size_t)m * K + i]);
  float amax = fabsf(v);
  float sum = v;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    sum += __shfl_xor_sync(0xffffffff, sum, o);
  }
  const float d = amax / 127.0f;
  const int q = amax == 0.0f ? 0 : __float2int_rn(v / d);
  qa[(size_t)m * K + i] = (int8_t)q;
  int qs = q;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffff, qs, o);
  if ((threadIdx.x & 31) == 0) ds[(size_t)m * (K / QK) + i / QK] = __floats2half2_rn(d, d * (float)qs);
}

// The same with 8 values per thread (one 16-byte load, 4 threads per block of 32): 2 shuffle rounds per reduction
// instead of 5 and an 8-byte store, for x, qa and ds contiguous [M, K] (K a multiple of 32) and x 16-byte aligned. The
// same results as quantize_q8_kernel (the same arithmetic per value; the maximum and the integer sum do not depend on
// the order). On the T550, 0.275 -> 0.158 ms for 2176 x 2048 values (~86 GB/s, near its memory bandwidth).
__global__ void __launch_bounds__(256) quantize_q8_v8_kernel(const half* __restrict__ x, int8_t* __restrict__ qa,
                                                              half2* __restrict__ ds, long n8) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;  // index of 8 values
  const bool ok = t < n8;
  float v[8];
  float amax = 0.f;
  if (ok) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x) + t);
    const half2* h = reinterpret_cast<const half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h[i]);
      v[2 * i] = f.x;
      v[2 * i + 1] = f.y;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
  const float d = amax / 127.0f;
  int qs = 0;
  uint32_t packed[2] = {0, 0};
  if (ok) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = amax == 0.0f ? 0 : __float2int_rn(v[i] / d);
      qs += q;
      packed[i / 4] |= (uint32_t)(q & 0xFF) << (8 * (i % 4));
    }
    reinterpret_cast<uint2*>(qa)[t] = make_uint2(packed[0], packed[1]);
  }
  qs += __shfl_xor_sync(0xffffffff, qs, 1);
  qs += __shfl_xor_sync(0xffffffff, qs, 2);
  if (ok && (t & 3) == 0) ds[t >> 2] = __floats2half2_rn(d, d * (float)qs);
}

// x [M, K] fp16 -> qa [M, K] int8, ds [M, K / 32] half2 (all contiguous).
void quantize_q8(const half* x, int8_t* qa, half2* ds, long M, int K, cudaStream_t st) {
  if (M == 0) return;
  if (reinterpret_cast<uintptr_t>(x) % 16 == 0) {
    const long n8 = M * K / 8;
    quantize_q8_v8_kernel<<<(unsigned)((n8 + 255) / 256), 256, 0, st>>>(x, qa, ds, n8);
  } else {
    quantize_q8_kernel<<<dim3(K / 32, M), 32, 0, st>>>(x, qa, ds, K);
  }
}

// Dot product of one weight block (4 words) with one activation block (8 words).
__device__ __forceinline__ int block_dot(const int4 w, const int* a) {
  int s = 0;
  s = dp4a(w.x & 0x0F0F0F0F, a[0], s);
  s = dp4a(w.y & 0x0F0F0F0F, a[1], s);
  s = dp4a(w.z & 0x0F0F0F0F, a[2], s);
  s = dp4a(w.w & 0x0F0F0F0F, a[3], s);
  s = dp4a((w.x >> 4) & 0x0F0F0F0F, a[4], s);
  s = dp4a((w.y >> 4) & 0x0F0F0F0F, a[5], s);
  s = dp4a((w.z >> 4) & 0x0F0F0F0F, a[6], s);
  s = dp4a((w.w >> 4) & 0x0F0F0F0F, a[7], s);
  return s;
}

// GEMV for few rows: each warp computes R outputs for all M rows; lanes split the blocks of K, U blocks per lane at a
// time (their weights loaded before any is used, for more loads in flight). The blocks of each lane are summed in the
// same order for any R and U.
template <int M, int R, int U>
__global__ void gemv_kernel(const int4* __restrict__ wq, const half* __restrict__ wd, const int8_t* __restrict__ qa,
                            const half2* __restrict__ ds, half* __restrict__ y, int N, int K) {
  const int G = K / QK;
  const int lane = threadIdx.x & 31;
  const int n0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
  if (n0 >= N) return;
  float acc[M][R];
#pragma unroll
  for (int m = 0; m < M; m++)
#pragma unroll
    for (int r = 0; r < R; r++) acc[m][r] = 0.0f;

  for (int g0 = lane; g0 < G; g0 += 32 * U) {
    int4 w[U][R];
    float dw[U][R];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int g = g0 + u * 32;
#pragma unroll
      for (int r = 0; r < R; r++) {
        const int n = min(n0 + r, N - 1);  // rows past N are computed but not stored
        if (g < G) {
          w[u][r] = __ldg(wq + (size_t)n * G + g);
          dw[u][r] = __half2float(wd[(size_t)n * G + g]);
        }
      }
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int g = g0 + u * 32;
      if (g >= G) break;
#pragma unroll
      for (int m = 0; m < M; m++) {
        const int4* ap = reinterpret_cast<const int4*>(qa + (size_t)m * K + (size_t)g * QK);
        const int4 a0 = __ldg(ap), a1 = __ldg(ap + 1);
        const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float2 dsf = __half22float2(ds[(size_t)m * G + g]);
#pragma unroll
        for (int r = 0; r < R; r++) {
          const int s = block_dot(w[u][r], a);
          acc[m][r] += dw[u][r] * (dsf.x * (float)s - 8.0f * dsf.y);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; m++)
#pragma unroll
    for (int r = 0; r < R; r++) {
      float v = acc[m][r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
      if (lane == 0 && n0 + r < N) y[(size_t)m * N + n0 + r] = __float2half(v);
    }
}

// GEMV for rows of fewer than 32 blocks (K = 64 LG <= 512, e.g. Qwen4's hyper-connection up projection with K = 256):
// gemv_kernel gives each warp's 32 lanes the blocks of R rows, so that 32 - G lanes stay idle (24 for K = 256, which
// ran at half the memory bandwidth). Here lane l takes block l % LG of row l / LG, for P rows of each group, so a warp
// computes 32 / LG x P rows. The results are bit-identical to gemv_kernel's: each lane's block is its only term, and
// the sum over the LG lanes of a row takes the last rounds of gemv_kernel's butterfly (whose earlier rounds only added
// the zeros of the idle lanes).
template <int M, int LG, int P>
__global__ void gemv_smallk_kernel(const int4* __restrict__ wq, const half* __restrict__ wd,
                                   const int8_t* __restrict__ qa, const half2* __restrict__ ds, half* __restrict__ y,
                                   int N, int K) {
  constexpr int RPP = 32 / LG;  // rows per warp and pass
  const int G = K / QK;         // == LG
  const int lane = threadIdx.x & 31;
  const int g = lane % LG, j = lane / LG;
  const int n0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * RPP * P;
  if (n0 >= N) return;
  int4 w[P];
  float dw[P];
#pragma unroll
  for (int p = 0; p < P; p++) {
    const int n = min(n0 + p * RPP + j, N - 1);  // rows past N are computed but not stored
    w[p] = __ldg(wq + (size_t)n * G + g);
    dw[p] = __half2float(wd[(size_t)n * G + g]);
  }
  float acc[M][P];
#pragma unroll
  for (int m = 0; m < M; m++) {
    const int4* ap = reinterpret_cast<const int4*>(qa + (size_t)m * K + (size_t)g * QK);
    const int4 a0 = __ldg(ap), a1 = __ldg(ap + 1);
    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const float2 dsf = __half22float2(ds[(size_t)m * G + g]);
#pragma unroll
    for (int p = 0; p < P; p++) {
      float v = 0.0f;
      v += dw[p] * (dsf.x * (float)block_dot(w[p], a) - 8.0f * dsf.y);
#pragma unroll
      for (int o = LG / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
      acc[m][p] = v;
    }
  }
  if (g == 0) {
#pragma unroll
    for (int m = 0; m < M; m++)
#pragma unroll
      for (int p = 0; p < P; p++) {
        const int n = n0 + p * RPP + j;
        if (n < N) y[(size_t)m * N + n] = __float2half(acc[m][p]);
      }
  }
}

// GEMM: a 64 x 64 output tile per block of 256 threads, 4 x 4 outputs per thread, BG blocks of K per stage (4 x 32 =
// 128, or 2 x 32 if K / 32 is not a multiple of 4, e.g. 2112 = 66 x 32).
constexpr int BM = 64, BN = 64;

template <int BG>
__global__ void __launch_bounds__(256) gemm_kernel(const int4* __restrict__ wq, const half* __restrict__ wd,
                                                   const int8_t* __restrict__ qa, const half2* __restrict__ ds,
                                                   half* __restrict__ y, int M, int N, int K) {
  constexpr int AW = BG * 8;  // activation words per row and stage
  constexpr int WW = BG * 4;  // weight words per row and stage
  __shared__ int As[BM][AW + 4];
  __shared__ float2 Ads[BM][BG];
  __shared__ int Ws[BN][WW + 4];
  __shared__ float Wds[BN][BG];
  const int G = K / QK;
  const int tid = threadIdx.x;
  const int tx = tid % 16, ty = tid / 16;
  const int m_base = blockIdx.y * BM, n_base = blockIdx.x * BN;

  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

  for (int g0 = 0; g0 < G; g0 += BG) {
    // Activations: 64 rows x BG blocks of 8 words; each thread loads 2 x int4 (one block of one row).
    if (tid < BM * BG) {
      const int row = tid / BG, b = tid % BG;
      const int m = m_base + row;
      int4 v0 = make_int4(0, 0, 0, 0), v1 = v0;
      float2 d = make_float2(0.0f, 0.0f);
      if (m < M) {
        const int4* p = reinterpret_cast<const int4*>(qa + (size_t)m * K + (size_t)(g0 + b) * QK);
        v0 = __ldg(p);
        v1 = __ldg(p + 1);
        d = __half22float2(ds[(size_t)m * G + g0 + b]);
      }
      int* s = &As[row][b * 8];
      s[0] = v0.x; s[1] = v0.y; s[2] = v0.z; s[3] = v0.w;
      s[4] = v1.x; s[5] = v1.y; s[6] = v1.z; s[7] = v1.w;
      Ads[row][b] = d;
    }
    // Weights: 64 rows x BG blocks; each thread loads one int4 (one block of one row).
    if (tid < BN * BG) {
      const int row = tid / BG, b = tid % BG;
      const int n = n_base + row;
      const int4 v = __ldg(wq + (size_t)n * G + g0 + b);
      int* s = &Ws[row][b * 4];
      s[0] = v.x; s[1] = v.y; s[2] = v.z; s[3] = v.w;
      Wds[row][b] = __half2float(wd[(size_t)n * G + g0 + b]);
    }
    __syncthreads();
#pragma unroll
    for (int b = 0; b < BG; b++) {
      int a[4][8];
      float2 dsa[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int r = ty + 16 * i;
        const int4 a0 = *reinterpret_cast<const int4*>(&As[r][b * 8]);
        const int4 a1 = *reinterpret_cast<const int4*>(&As[r][b * 8 + 4]);
        a[i][0] = a0.x; a[i][1] = a0.y; a[i][2] = a0.z; a[i][3] = a0.w;
        a[i][4] = a1.x; a[i][5] = a1.y; a[i][6] = a1.z; a[i][7] = a1.w;
        dsa[i] = Ads[r][b];
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int c = tx + 16 * j;
        const int4 w = *reinterpret_cast<const int4*>(&Ws[c][b * 4]);
        const float dw = Wds[c][b];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int s = block_dot(w, a[i]);
          acc[i][j] += dw * (dsa[i].x * (float)s - 8.0f * dsa[i].y);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int m = m_base + ty + 16 * i;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < 4; j++) y[(size_t)m * N + n_base + tx + 16 * j] = __float2half(acc[i][j]);
  }
}

// The tile of one-row GEMVs (R outputs per warp, U blocks per lane at a time, W warps per block): R = 2, U = 2 by
// default (tuned on the T550), R = 4, U = 1 on Pascal (the MX150: 5 % faster for Qwen4-35B-A3B's large projections,
// e.g. 12288 x 2048: 351 -> 333 us, 40 -> 42.5 GB/s of 48). AGX_GEMV_RUW=R,U,W overrides it (experiments), among the
// instantiated ones below.
const int* gemv_ruw() {
  static int v[3] = {0, 0, 0};
  static bool init = false;
  if (!init) {
    init = true;
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major == 6) {
      v[0] = 4, v[1] = 1, v[2] = 4;
    }
    if (const char* e = std::getenv("AGX_GEMV_RUW")) std::sscanf(e, "%d,%d,%d", &v[0], &v[1], &v[2]);
  }
  return v;
}

template <int M, int R, int U>
void launch_gemv_ru(const int4* wq, const half* wd, const int8_t* qa, const half2* ds, half* y, int N, int K,
                    int warps, cudaStream_t st) {
  const int blocks = (N + warps * R - 1) / (warps * R);
  gemv_kernel<M, R, U><<<blocks, warps * 32, 0, st>>>(wq, wd, qa, ds, y, N, K);
}

// Rows per lane of gemv_smallk_kernel (AGX_GEMV_SMALLK_P, default 2; 0 turns it off). On the MX150 in CUDA graphs of 40
// distinct weights, with the activation's quantization: 8192 x 256 52.9 -> 31.7 us (4 rows per lane 32.3, 8 31.3),
// 2048 x 512 21.0 -> 17.4 us, 1000 x 128 9.6 -> 4.7 us; bit-identical outputs for 1, 2 and 4 rows.
int gemv_smallk_p() {
  static int p = -1;
  if (p < 0) {
    p = 2;
    if (const char* e = std::getenv("AGX_GEMV_SMALLK_P")) p = std::atoi(e);
  }
  return p;
}

template <int M, int LG, int P>
void launch_gemv_smallk(const int4* wq, const half* wd, const int8_t* qa, const half2* ds, half* y, int N, int K,
                        cudaStream_t st) {
  constexpr int warps = 4, rows = warps * (32 / LG) * P;
  gemv_smallk_kernel<M, LG, P><<<(N + rows - 1) / rows, warps * 32, 0, st>>>(wq, wd, qa, ds, y, N, K);
}

template <int M, int LG>
bool launch_gemv_smallk_p(const int4* wq, const half* wd, const int8_t* qa, const half2* ds, half* y, int N, int K,
                          cudaStream_t st) {
  switch (gemv_smallk_p()) {
    case 1: launch_gemv_smallk<M, LG, 1>(wq, wd, qa, ds, y, N, K, st); return true;
    case 2: launch_gemv_smallk<M, LG, 2>(wq, wd, qa, ds, y, N, K, st); return true;
    case 4: launch_gemv_smallk<M, LG, 4>(wq, wd, qa, ds, y, N, K, st); return true;
    case 8: launch_gemv_smallk<M, LG, 8>(wq, wd, qa, ds, y, N, K, st); return true;
    default: return false;
  }
}

template <int M>
void launch_gemv(const int4* wq, const half* wd, const int8_t* qa, const half2* ds, half* y, int N, int K,
                 cudaStream_t st) {
  // K of 2-16 blocks (K = 64-512): one (row, block) per lane.
  if (K == 512 && launch_gemv_smallk_p<M, 16>(wq, wd, qa, ds, y, N, K, st)) return;
  if (K == 256 && launch_gemv_smallk_p<M, 8>(wq, wd, qa, ds, y, N, K, st)) return;
  if (K == 128 && launch_gemv_smallk_p<M, 4>(wq, wd, qa, ds, y, N, K, st)) return;
  if (K == 64 && launch_gemv_smallk_p<M, 2>(wq, wd, qa, ds, y, N, K, st)) return;
  if constexpr (M == 1) {
    const int* v = gemv_ruw();
    if (v[0]) {
      const int w = v[2] > 0 ? v[2] : 4;
#define AGX_RU(r, u) if (v[0] == r && v[1] == u) return launch_gemv_ru<1, r, u>(wq, wd, qa, ds, y, N, K, w, st);
      AGX_RU(1, 1) AGX_RU(1, 2) AGX_RU(1, 4) AGX_RU(2, 1) AGX_RU(2, 2) AGX_RU(2, 4) AGX_RU(4, 1) AGX_RU(4, 2)
#undef AGX_RU
    }
  }
  // One row (decoding) by default: 2 outputs per warp and 2 blocks per lane at a time, 3-10 % faster on the T550 than 4
  // and 1 (e.g. Gemma 4 26B-A4B's lm_head 4.87 -> 4.66 ms, qkv 155 -> 150 us).
  constexpr int R = M == 1 ? 2 : M <= 2 ? 4 : 2;
  constexpr int U = M == 1 ? 2 : 1;
  launch_gemv_ru<M, R, U>(wq, wd, qa, ds, y, N, K, 4, st);
}


// ---------------------------------------------------------------------------------------------------------------------
// Fused MoE: the same products for the experts, with the rows of each expert gathered by vLLM's moe_align_block_size()
// (sorted_ids: the (token, k) slots grouped by expert and padded to a multiple of the block size with ids >= numel,
// expert_ids: the expert of each block, num_post: the padded length). Each block of rows reads the weights of its
// expert once, which matters when the experts are in host memory (UVA): every weight byte is then a PCIe read.
// Activation row of slot id: id / a_div (a_div = top_k for the first GEMM, whose input is per token, 1 for the second).
// Output row: id, scaled by tw[id] if tw is given (the router weights in the second GEMM).

// Output value v of slot id and column n: y[id, n] in fp16, or with out_div > 0 added atomically to the fp32 row
// id / out_div of y (out_div = top_k: the sum over a token's experts, without the [numel, N] buffer of moe_sum).
__device__ __forceinline__ void moe_store(half* y, int out_div, int id, int N, int n, float v) {
  if (out_div)
    atomicAdd(reinterpret_cast<float*>(y) + (size_t)(id / out_div) * N + n, v);
  else
    y[(size_t)id * N + n] = __float2half(v);
}

// Few rows per expert (decode): each warp computes R outputs for the up to MR rows of its block.
template <int MR, int R>
__global__ void moe_gemv_kernel(const int4* __restrict__ wq, const half* __restrict__ wd, const int8_t* __restrict__ qa,
                                const half2* __restrict__ ds, half* __restrict__ y, const int* __restrict__ sorted_ids,
                                const int* __restrict__ expert_ids, const int* __restrict__ num_post,
                                const float* __restrict__ tw, int numel, int a_div, int out_div, int N, int K,
                                bool slots) {
  const int mb = blockIdx.y;
  if (mb * MR >= *num_post) return;
  const int e = expert_ids[mb];
  if (e < 0) return;
  const int src = slots ? mb : e;  // gathered weights: one slot per block
  const int G = K / QK;
  const int lane = threadIdx.x & 31;
  const int n0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
  if (n0 >= N) return;
  int ids[MR];
  int nv = 0;  // valid rows (a prefix of the block)
#pragma unroll
  for (int m = 0; m < MR; m++) {
    ids[m] = sorted_ids[mb * MR + m];
    nv += ids[m] < numel;
  }
  wq += (size_t)src * N * G;
  wd += (size_t)src * N * G;
  float acc[MR][R];
#pragma unroll
  for (int m = 0; m < MR; m++)
#pragma unroll
    for (int r = 0; r < R; r++) acc[m][r] = 0.0f;

  for (int g = lane; g < G; g += 32) {
    int4 w[R];
    float dw[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const int n = min(n0 + r, N - 1);
      w[r] = __ldg(wq + (size_t)n * G + g);
      dw[r] = __half2float(wd[(size_t)n * G + g]);
    }
#pragma unroll
    for (int m = 0; m < MR; m++) {
      if (m >= nv) break;
      const size_t arow = ids[m] / a_div;
      const int4* ap = reinterpret_cast<const int4*>(qa + arow * K + (size_t)g * QK);
      const int4 a0 = __ldg(ap), a1 = __ldg(ap + 1);
      const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float2 d = __half22float2(ds[arow * G + g]);
#pragma unroll
      for (int r = 0; r < R; r++) acc[m][r] += dw[r] * (d.x * (float)block_dot(w[r], a) - 8.0f * d.y);
    }
  }
#pragma unroll
  for (int m = 0; m < MR; m++) {
    if (m >= nv) break;
    const float scale = tw ? tw[ids[m]] : 1.0f;
#pragma unroll
    for (int r = 0; r < R; r++) {
      float v = acc[m][r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
      if (lane == 0 && n0 + r < N) moe_store(y, out_div, ids[m], N, n0 + r, v * scale);
    }
  }
}

// Many rows per expert (prefill): a (16 * TM) x 64 output tile per block of 256 threads, TM x 4 outputs per thread,
// BGT blocks of 32 inputs per stage (4, or 2 if K / 32 is not a multiple of 4, e.g. 704 = 22 x 32).
template <int TM, int BGT>
__global__ void __launch_bounds__(256) moe_gemm_kernel(const int4* __restrict__ wq, const half* __restrict__ wd,
                                                       const int8_t* __restrict__ qa, const half2* __restrict__ ds,
                                                       half* __restrict__ y, const int* __restrict__ sorted_ids,
                                                       const int* __restrict__ expert_ids,
                                                       const int* __restrict__ num_post, const float* __restrict__ tw,
                                                       int numel, int a_div, int out_div, int N, int K, int e_lo,
                                                       int e_hi, bool silu_mul) {
  // silu_mul: w is [gate; up] (N = 2 I) and y [numel, I] gets silu(gate) * up, rounded like vLLM's silu_and_mul of the
  // FP16 GEMM output: each block's 64 weight rows are 32 gate rows and the 32 up rows of the same columns, so that each
  // thread holds both values of its 2 columns (no [numel, 2 I] buffer and no separate activation kernel).
  constexpr int BMT = 16 * TM;
  constexpr int AWT = BGT * 8, WWT = BGT * 4;
  __shared__ int As[BMT][AWT + 4];
  __shared__ float2 Ads[BMT][BGT];
  __shared__ int Ws[BN][WWT + 4];
  __shared__ float Wds[BN][BGT];
  __shared__ int rows[BMT];
  const int mb = blockIdx.y;
  if (mb * BMT >= *num_post) return;
  const int e = expert_ids[mb];
  if (e < e_lo || e >= e_hi) return;  // also e < 0 (expert parallelism)
  const int G = K / QK;
  const int tid = threadIdx.x;
  const int tx = tid % 16, ty = tid / 16;
  const int n_base = blockIdx.x * BN;
  const int c_base = blockIdx.x * (BN / 2), half_n = N / 2;  // silu_mul: the block's first column
  wq += (size_t)(e - e_lo) * N * G;
  wd += (size_t)(e - e_lo) * N * G;
  for (int i = tid; i < BMT; i += 256) {
    const int id = sorted_ids[mb * BMT + i];
    rows[i] = id < numel ? id : -1;
  }
  __syncthreads();

  float acc[TM][4];
#pragma unroll
  for (int i = 0; i < TM; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

  for (int g0 = 0; g0 < G; g0 += BGT) {
    // Activations: BMT rows x BGT blocks of 8 words, one block (2 x int4) per thread and step.
    for (int c = tid; c < BMT * BGT; c += 256) {
      const int row = c / BGT, b = c % BGT;
      const int id = rows[row];
      int4 v0 = make_int4(0, 0, 0, 0), v1 = v0;
      float2 d = make_float2(0.0f, 0.0f);
      if (id >= 0) {
        const size_t arow = id / a_div;
        const int4* p = reinterpret_cast<const int4*>(qa + arow * K + (size_t)(g0 + b) * QK);
        v0 = __ldg(p);
        v1 = __ldg(p + 1);
        d = __half22float2(ds[arow * G + g0 + b]);
      }
      int* s = &As[row][b * 8];
      s[0] = v0.x; s[1] = v0.y; s[2] = v0.z; s[3] = v0.w;
      s[4] = v1.x; s[5] = v1.y; s[6] = v1.z; s[7] = v1.w;
      Ads[row][b] = d;
    }
    // Weights: 64 rows x BGT blocks, one int4 per thread.
    for (int c = tid; c < BN * BGT; c += 256) {
      const int row = c / BGT, b = c % BGT;
      const int n = !silu_mul ? n_base + row : row < BN / 2 ? c_base + row : half_n + c_base + row - BN / 2;
      const int4 v = __ldg(wq + (size_t)n * G + g0 + b);
      int* s = &Ws[row][b * 4];
      s[0] = v.x; s[1] = v.y; s[2] = v.z; s[3] = v.w;
      Wds[row][b] = __half2float(wd[(size_t)n * G + g0 + b]);
    }
    __syncthreads();
#pragma unroll
    for (int b = 0; b < BGT; b++) {
      int4 w[4];
      float dw[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        w[j] = *reinterpret_cast<const int4*>(&Ws[tx + 16 * j][b * 4]);
        dw[j] = Wds[tx + 16 * j][b];
      }
#pragma unroll
      for (int i = 0; i < TM; i++) {
        const int r = ty + 16 * i;
        const int4 a0 = *reinterpret_cast<const int4*>(&As[r][b * 8]);
        const int4 a1 = *reinterpret_cast<const int4*>(&As[r][b * 8 + 4]);
        const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float2 d = Ads[r][b];
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] += dw[j] * (d.x * (float)block_dot(w[j], a) - 8.0f * d.y);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; i++) {
    const int id = rows[ty + 16 * i];
    if (id < 0) continue;
    if (silu_mul) {
#pragma unroll
      for (int j = 0; j < 2; j++) {
        // As the FP16 GEMM output and vLLM's silu_and_mul: (half)silu(g) * (half)u, rounded to half.
        const float g = __half2float(__float2half(acc[i][j])), u = __half2float(__float2half(acc[i][j + 2]));
        const float sg = __half2float(__float2half(g / (1.0f + expf(-g))));
        y[(size_t)id * half_n + c_base + tx + 16 * j] = __float2half(sg * u);
      }
      continue;
    }
    const float scale = tw ? tw[id] : 1.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) moe_store(y, out_div, id, N, n_base + tx + 16 * j, acc[i][j] * scale);
  }
}

template <int MR>
void launch_moe_gemv(const int4* wq, const half* wd, const int8_t* qa, const half2* ds, half* y, const int* sorted,
                     const int* eids, const int* npost, const float* tw, int numel, int a_div, int out_div, int N, int K,
                     int nblocks, cudaStream_t st, bool slots = false) {
  // Zero-copy reads from pinned host memory: 5.9-6.0 GB/s over PCIe 4.0 x4 on the T550, the link rate, with up to
  // ~8 GiB pinned (2 or 4 times as many rows per warp, or 8 warps per block, were 5-15 % slower); see w4a8_moe_dma
  // for more.
  constexpr int R = MR <= 2 ? 4 : 2;
  constexpr int warps = 4;
  const dim3 grid((N + warps * R - 1) / (warps * R), nblocks);
  moe_gemv_kernel<MR, R><<<grid, warps * 32, 0, st>>>(wq, wd, qa, ds, y, sorted, eids, npost, tw, numel, a_div, out_div, N, K,
                                                               slots);
}

template <int TM>
void launch_moe_gemm(const int4* wq, const half* wd, const int8_t* qa, const half2* ds, half* y, const int* sorted,
                     const int* eids, const int* npost, const float* tw, int numel, int a_div, int out_div, int N, int K,
                     int nblocks, cudaStream_t st, int e_lo = 0, int e_hi = 1 << 30, bool silu_mul = false) {
  const dim3 grid(N / BN, nblocks);
  if ((K / QK) % 4 == 0)
    moe_gemm_kernel<TM, 4><<<grid, 256, 0, st>>>(wq, wd, qa, ds, y, sorted, eids, npost, tw, numel, a_div, out_div, N, K,
                                                 e_lo, e_hi, silu_mul);
  else
    moe_gemm_kernel<TM, 2><<<grid, 256, 0, st>>>(wq, wd, qa, ds, y, sorted, eids, npost, tw, numel, a_div, out_div, N, K,
                                                 e_lo, e_hi, silu_mul);
}

bool is_host_memory(const void* p) {
  cudaPointerAttributes attr;
  if (cudaPointerGetAttributes(&attr, p) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return attr.type == cudaMemoryTypeHost;
}

// The GEMM of experts in host memory (UVA): its zero-copy reads reach only 1.2-2.5 GB/s (the loads are scattered over
// the tiles of many blocks), the copy engines 6.1 GB/s. The experts are therefore copied in groups of kStageExperts
// into one of two VRAM buffers on a side stream, while the GEMM runs on the previous group.
constexpr int kStageExperts = 8;

template <int TM>
void moe_gemm_staged(const int4* wq, const half* wd, const int8_t* qa, const half2* ds, half* y, const int* sorted,
                     const int* eids, const int* npost, const float* tw, int numel, int a_div, int out_div, int N, int K,
                     int nblocks, int E, const torch::Tensor& like, cudaStream_t st, bool silu_mul) {
  // E: only the experts below it (the rest are computed on the CPU at the same time, see dp4a_w4a8_cpu.cpp)
  const size_t wbytes = (size_t)N * (K / QK) * 16, dbytes = (size_t)N * (K / QK) * 2;
  const size_t stage_bytes = kStageExperts * (wbytes + dbytes);
  auto stage = torch::empty({(int64_t)(2 * stage_bytes)}, like.options().dtype(at::kByte));
  uint8_t* base = stage.data_ptr<uint8_t>();
  const c10::cuda::CUDAStream copy = c10::cuda::getStreamFromPool(false, like.device().index());
  cudaEvent_t start, ready[2], done[2];
  cudaEventCreateWithFlags(&start, cudaEventDisableTiming);
  for (int b = 0; b < 2; b++) {
    cudaEventCreateWithFlags(&ready[b], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&done[b], cudaEventDisableTiming);
  }
  // The buffer may have been used by earlier work on this stream (caching allocator).
  cudaEventRecord(start, st);
  cudaStreamWaitEvent(copy.stream(), start, 0);
  for (int g = 0, e0 = 0; e0 < E; g++, e0 += kStageExperts) {
    const int b = g & 1, ne = std::min(kStageExperts, E - e0);
    uint8_t* sw = base + b * stage_bytes;
    uint8_t* sd = sw + kStageExperts * wbytes;
    if (g >= 2) cudaStreamWaitEvent(copy.stream(), done[b], 0);
    cudaMemcpyAsync(sw, reinterpret_cast<const uint8_t*>(wq) + e0 * wbytes, ne * wbytes, cudaMemcpyDefault,
                    copy.stream());
    cudaMemcpyAsync(sd, reinterpret_cast<const uint8_t*>(wd) + e0 * dbytes, ne * dbytes, cudaMemcpyDefault,
                    copy.stream());
    cudaEventRecord(ready[b], copy.stream());
    cudaStreamWaitEvent(st, ready[b], 0);
    launch_moe_gemm<TM>(reinterpret_cast<const int4*>(sw), reinterpret_cast<const half*>(sd), qa, ds, y, sorted, eids,
                        npost, tw, numel, a_div, out_div, N, K, nblocks, st, e0, e0 + ne, silu_mul);
    cudaEventRecord(done[b], st);
  }
  // Destroying recorded events is allowed: their resources are released once they complete.
  cudaEventDestroy(start);
  for (int b = 0; b < 2; b++) {
    cudaEventDestroy(ready[b]);
    cudaEventDestroy(done[b]);
  }
}

}  // namespace

// x [M, K] fp16, wq [N, K / 32, 4] int32, wd [N, K / 32] fp16 -> [M, N] fp16
torch::Tensor w4a8_linear(torch::Tensor x, torch::Tensor wq, torch::Tensor wd) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2);
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  x = x.contiguous();
  const int M = x.size(0), K = x.size(1), N = wq.size(0);
  TORCH_CHECK(K % 64 == 0 && wq.size(1) == K / QK && wd.size(0) == N && wd.size(1) == K / QK);
  auto y = torch::empty({M, N}, x.options());
  if (M == 0) return y;
  auto qa = torch::empty({M, K}, x.options().dtype(at::kChar));
  auto ds = torch::empty({M, K / QK, 2}, x.options());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
  quantize_q8(reinterpret_cast<const half*>(x.data_ptr()), qa.data_ptr<int8_t>(),
              reinterpret_cast<half2*>(ds.data_ptr()), M, K, st);
  const int4* w = reinterpret_cast<const int4*>(wq.data_ptr());
  const half* d = reinterpret_cast<const half*>(wd.data_ptr());
  const int8_t* a = qa.data_ptr<int8_t>();
  const half2* s = reinterpret_cast<const half2*>(ds.data_ptr());
  half* o = reinterpret_cast<half*>(y.data_ptr());
  switch (M) {
    case 1: launch_gemv<1>(w, d, a, s, o, N, K, st); break;
    case 2: launch_gemv<2>(w, d, a, s, o, N, K, st); break;
    case 3: launch_gemv<3>(w, d, a, s, o, N, K, st); break;
    case 4: launch_gemv<4>(w, d, a, s, o, N, K, st); break;
    case 5: launch_gemv<5>(w, d, a, s, o, N, K, st); break;
    case 6: launch_gemv<6>(w, d, a, s, o, N, K, st); break;
    case 7: launch_gemv<7>(w, d, a, s, o, N, K, st); break;
    case 8: launch_gemv<8>(w, d, a, s, o, N, K, st); break;
    default:
      TORCH_CHECK(N % BN == 0, "N must be a multiple of 64");
      if ((K / QK) % 4 == 0)
        gemm_kernel<4><<<dim3(N / BN, (M + BM - 1) / BM), 256, 0, st>>>(w, d, a, s, o, M, N, K);
      else
        gemm_kernel<2><<<dim3(N / BN, (M + BM - 1) / BM), 256, 0, st>>>(w, d, a, s, o, M, N, K);
  }
  return y;
}

// Fused MoE GEMM: x [Mx, K] fp16, wq [E, N, K / 8] int32 (q4_0 blocks), wd [E, N, K / 32] fp16, y [numel, N] fp16
// (written for the valid slots only), sorted_ids / expert_ids / num_post from moe_align_block_size(block_size),
// tw: optional float [numel] router weights. block_size: 1-8 = GEMV with that many rows per block, 64 or 128 = GEMM.
// out_div > 0: y is float [numel / out_div, N] instead, to which each slot's row is added (atomically, y must be
// zeroed first): the sum over the top_k = out_div experts of each token. e_hi >= 0 (GEMM only): only the experts below
// e_hi, the slots of the others are left as they are.
void w4a8_moe(torch::Tensor x, torch::Tensor wq, torch::Tensor wd, torch::Tensor y, torch::Tensor sorted_ids,
              torch::Tensor expert_ids, torch::Tensor num_post, c10::optional<torch::Tensor> tw, int64_t a_div,
              int64_t block_size, int64_t out_div, int64_t e_hi, bool silu_mul) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2);
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  x = x.contiguous();
  const int Mx = x.size(0), K = x.size(1), N = wq.size(1), od = (int)out_div;
  const int numel = od > 0 ? y.size(0) * od : y.size(0);
  TORCH_CHECK(K % 64 == 0 && wq.dim() == 3 && wq.size(2) == K / 8 && wd.size(1) == N && wd.size(2) == K / QK);
  TORCH_CHECK(y.scalar_type() == (od > 0 ? at::kFloat : at::kHalf), "y must be float32 with out_div, else float16");
  TORCH_CHECK(y.size(1) == (silu_mul ? N / 2 : N) && y.is_contiguous() && sorted_ids.scalar_type() == at::kInt &&
              expert_ids.scalar_type() == at::kInt);
  TORCH_CHECK(!silu_mul || (od == 0 && !tw.has_value() && (block_size == 64 || block_size == 128) && N % (2 * BN) == 0),
              "silu_mul needs the GEMM (block_size 64 or 128), no out_div or tw, and N a multiple of 128");
  if (Mx == 0) return;
  const int nblocks = sorted_ids.size(0) / block_size;
  auto qa = torch::empty({Mx, K}, x.options().dtype(at::kChar));
  auto ds = torch::empty({Mx, K / QK, 2}, x.options());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
  quantize_q8(reinterpret_cast<const half*>(x.data_ptr()), qa.data_ptr<int8_t>(),
              reinterpret_cast<half2*>(ds.data_ptr()), Mx, K, st);
  const int4* w = reinterpret_cast<const int4*>(wq.data_ptr());
  const half* d = reinterpret_cast<const half*>(wd.data_ptr());
  const int8_t* a = qa.data_ptr<int8_t>();
  const half2* s = reinterpret_cast<const half2*>(ds.data_ptr());
  half* o = reinterpret_cast<half*>(y.data_ptr());
  const int* si = sorted_ids.data_ptr<int>();
  const int* ei = expert_ids.data_ptr<int>();
  const int* np = num_post.data_ptr<int>();
  const float* t = nullptr;
  if (tw.has_value()) {
    TORCH_CHECK(tw->scalar_type() == at::kFloat && tw->is_contiguous() && tw->numel() == numel);
    t = tw->data_ptr<float>();
  }
  const int ad = (int)a_div;
  const int eh = e_hi < 0 ? (int)wq.size(0) : (int)std::min<int64_t>(e_hi, wq.size(0));
  TORCH_CHECK(e_hi < 0 || block_size >= 64, "e_hi needs the GEMM (block_size 64 or 128)");
#define AGX_MOE_ARGS w, d, a, s, o, si, ei, np, t, numel, ad, od, N, K, nblocks, st
#define AGX_MOE_ARGS_STAGED w, d, a, s, o, si, ei, np, t, numel, ad, od, N, K, nblocks, eh, x, st, silu_mul
  switch (block_size) {
    case 1: launch_moe_gemv<1>(AGX_MOE_ARGS); break;
    case 2: launch_moe_gemv<2>(AGX_MOE_ARGS); break;
    case 4: launch_moe_gemv<4>(AGX_MOE_ARGS); break;
    case 8: launch_moe_gemv<8>(AGX_MOE_ARGS); break;
    case 64:
    case 128: {
      TORCH_CHECK(N % BN == 0);
      // Not while a CUDA graph is captured (side stream and events): decode graphs use the GEMV anyway.
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      cudaStreamIsCapturing(st, &capture);
      const bool staged = capture == cudaStreamCaptureStatusNone && is_host_memory(w);
      if (block_size == 64)
        staged ? moe_gemm_staged<4>(AGX_MOE_ARGS_STAGED) : launch_moe_gemm<4>(AGX_MOE_ARGS, 0, eh, silu_mul);
      else
        staged ? moe_gemm_staged<8>(AGX_MOE_ARGS_STAGED) : launch_moe_gemm<8>(AGX_MOE_ARGS, 0, eh, silu_mul);
      break;
    }
    default: TORCH_CHECK(false, "block_size must be 1, 2, 4, 8, 64 or 128");
  }
#undef AGX_MOE_ARGS
#undef AGX_MOE_ARGS_STAGED
}

// ---------------------------------------------------------------------------------------------------------------------
// Qwen4Exp's hyper-connection mix of a decode step in one kernel: hc_silu of the low-rank down projection, its int8
// quantization, the int4 up projection (K = 256 -> N = 4 x hidden) and hc_gate_mix, which were four launches and a
// [N] gate in VRAM. The roundings are those of the separate kernels: the SiLU's output and the GEMV's output in FP16,
// Triton's sigmoid (1 / (1 + exp(-x)) with ex2.approx and div.full), and the mix's FMA accumulation over the streams.
// A block of 8 warps first quantizes the activation into shared memory (warp w its block w of 32 values); then lane l
// of a warp takes block l % 8 and the row of stream l / 8 of the warp's column j (so 32 / 8 = 4 streams), P columns
// per warp.

__device__ __forceinline__ float tri_sigmoid(float x) {
  float e, r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(-x * 1.4426950408889634f));
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(1.0f), "f"(1.0f + e));
  return r;
}

template <int P>
__global__ void __launch_bounds__(256) hc_up_mix_kernel(const half* __restrict__ lo, const half* __restrict__ xn,
                                                        const int4* __restrict__ wq, const half* __restrict__ wd,
                                                        half* __restrict__ out, int nh) {
  constexpr int HC = 4, LG = 8, G = 8;
  __shared__ __align__(16) int8_t qa_s[G * QK];
  __shared__ float2 ds_s[G];
  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;  // 8 warps
  // hc_silu and quantize_q8 of the activation once per block: warp w quantizes block w of 32 values, as
  // quantize_q8_kernel does (the maximum and the integer sum do not depend on the order).
  {
    const float x = __half2float(lo[warp * QK + lane]) / HC;
    const float v = __half2float(__float2half(x * tri_sigmoid(x)));
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    const float d = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : __float2int_rn(v / d);
    qa_s[warp * QK + lane] = (int8_t)q;
    int qs = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffff, qs, o);
    if (lane == 0) ds_s[warp] = __half22float2(__floats2half2_rn(d, d * (float)qs));
  }
  __syncthreads();
  const int g = lane % LG, s = lane / LG;
  const int j0 = (blockIdx.x * 8 + warp) * P;
  if (j0 >= nh) return;
  int a[8];
  {
    const int4* ap = reinterpret_cast<const int4*>(qa_s + g * QK);
    const int4 a0 = ap[0], a1 = ap[1];
    a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w; a[4] = a1.x; a[5] = a1.y; a[6] = a1.z; a[7] = a1.w;
  }
  const float2 dsf = ds_s[g];
  int4 w[P];
  float dw[P];
#pragma unroll
  for (int p = 0; p < P; p++) {
    const int n = s * nh + min(j0 + p, nh - 1);
    w[p] = __ldg(wq + (size_t)n * G + g);
    dw[p] = __half2float(wd[(size_t)n * G + g]);
  }
#pragma unroll
  for (int p = 0; p < P; p++) {
    const int j = j0 + p;
    float acc = 0.0f;
    acc += dw[p] * (dsf.x * (float)block_dot(w[p], a) - 8.0f * dsf.y);
#pragma unroll
    for (int o = LG / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    // hc_gate_mix: sum over the streams in order, as FMAs, then / HC.
    const float gate = __half2float(__float2half(acc));
    const float term_g = tri_sigmoid(gate), term_x = __half2float(xn[(size_t)s * nh + min(j, nh - 1)]);
    float mix = 0.0f;
#pragma unroll
    for (int t = 0; t < HC; t++) {
      const float sg = __shfl_sync(0xffffffff, term_g, t * LG), sx = __shfl_sync(0xffffffff, term_x, t * LG);
      mix = fmaf(sg, sx, mix);
    }
    if (lane == 0 && j < nh) out[j] = __float2half(mix / HC);
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Decode with the experts in host memory, copied by the copy engines: zero-copy reads of randomly selected experts
// drop from 5.9 GB/s to 3.5 GB/s once ~12 GiB are pinned (WSL 2, Gemma 4 26B-A4B; the translations of the cold pages,
// it seems), while cudaMemcpy keeps 6.2 GB/s. The expert ids are read back to the host (one synchronization per MoE
// layer, so this path cannot be captured in a CUDA graph), the selected experts of both GEMMs are copied into VRAM
// slots on a side stream, and the second copy overlaps the first GEMV. The whole MoE (both GEMMs and the gated
// activation) is one call, so that the ids are read once.

namespace {

__device__ __forceinline__ float act_fn(float g, int act) {
  if (act == 0) return g / (1.0f + __expf(-g));                                                 // silu
  if (act == 1) return 0.5f * g * (1.0f + erff(g * 0.70710678f));                               // gelu
  return 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)));                // gelu_tanh
}

// y1 [rows, 2 n] (gate | up) -> a [rows, n] = act(gate) * up, for the valid slots only (rows of unused slots are
// never read).
__global__ void act_and_mul_kernel(const half* __restrict__ y1, half* __restrict__ a, int rows, int n, int act) {
  const size_t total = (size_t)rows * n;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / n, c = i % n;
    const float g = __half2float(y1[r * 2 * n + c]), u = __half2float(y1[r * 2 * n + n + c]);
    a[i] = __float2half(act_fn(g, act) * u);
  }
}

struct DmaState {
  int* host_ids = nullptr;  // pinned: [num_post, expert_ids...]
  int capacity = 0;
  cudaEvent_t start = nullptr, ready13 = nullptr, ready2 = nullptr;
};

DmaState& dma_state(int needed) {
  static DmaState s;
  if (s.start == nullptr) {
    cudaEventCreateWithFlags(&s.start, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&s.ready13, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&s.ready2, cudaEventDisableTiming);
  }
  if (needed > s.capacity) {
    if (s.host_ids) cudaFreeHost(s.host_ids);
    cudaHostAlloc(reinterpret_cast<void**>(&s.host_ids), needed * sizeof(int), cudaHostAllocDefault);
    s.capacity = needed;
  }
  return s;
}

}  // namespace

// x [M, K] fp16; w13q [E, 2 I, K / 8], w13d [E, 2 I, K / 32]; w2q [E, K, I / 8], w2d [E, K, I / 32] (host memory);
// out [M * top_k, K] fp16 (valid slots written, scaled by tw); act: 0 silu, 1 gelu, 2 gelu_tanh.
void w4a8_moe_dma(torch::Tensor x, torch::Tensor w13q, torch::Tensor w13d, torch::Tensor w2q, torch::Tensor w2d,
                  torch::Tensor out, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor num_post,
                  torch::Tensor tw, int64_t top_k, int64_t block_size, int64_t act) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 && block_size <= 4);
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  x = x.contiguous();
  const int Mx = x.size(0), K = x.size(1), N13 = w13q.size(1), I = N13 / 2, numel = out.size(0);
  TORCH_CHECK(w13q.size(2) == K / 8 && w2q.size(1) == K && w2q.size(2) == I / 8 && I % 64 == 0 && K % 64 == 0);
  TORCH_CHECK(tw.scalar_type() == at::kFloat && tw.is_contiguous() && tw.numel() == numel);
  if (Mx == 0) return;
  cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
  const int nblocks = sorted_ids.size(0) / block_size;
  DmaState& s = dma_state(nblocks + 1);
  cudaMemcpyAsync(s.host_ids, num_post.data_ptr<int>(), sizeof(int), cudaMemcpyDeviceToHost, st);
  cudaMemcpyAsync(s.host_ids + 1, expert_ids.data_ptr<int>(), nblocks * sizeof(int), cudaMemcpyDeviceToHost, st);
  cudaStreamSynchronize(st);
  const int nslots = s.host_ids[0] / block_size;
  const int* ids = s.host_ids + 1;

  const int G13 = K / QK, G2 = I / QK;
  const size_t w13b = (size_t)N13 * G13 * 16, d13b = (size_t)N13 * G13 * 2;
  const size_t w2b = (size_t)K * G2 * 16, d2b = (size_t)K * G2 * 2;
  const int slots = std::max(nslots, 1);
  auto stage = torch::empty({(int64_t)(slots * (w13b + d13b + w2b + d2b))}, x.options().dtype(at::kByte));
  uint8_t* sw13 = stage.data_ptr<uint8_t>();
  uint8_t* sd13 = sw13 + slots * w13b;
  uint8_t* sw2 = sd13 + slots * d13b;
  uint8_t* sd2 = sw2 + slots * w2b;
  const c10::cuda::CUDAStream copy = c10::cuda::getStreamFromPool(false, x.device().index());
  cudaEventRecord(s.start, st);  // the staging memory may have been used by earlier work on this stream
  cudaStreamWaitEvent(copy.stream(), s.start, 0);
  const uint8_t* h13 = reinterpret_cast<const uint8_t*>(w13q.data_ptr());
  const uint8_t* h13d = reinterpret_cast<const uint8_t*>(w13d.data_ptr());
  const uint8_t* h2 = reinterpret_cast<const uint8_t*>(w2q.data_ptr());
  const uint8_t* h2d = reinterpret_cast<const uint8_t*>(w2d.data_ptr());
  for (int i = 0; i < nslots; i++) {
    if (ids[i] < 0) continue;
    cudaMemcpyAsync(sw13 + i * w13b, h13 + ids[i] * w13b, w13b, cudaMemcpyDefault, copy.stream());
    cudaMemcpyAsync(sd13 + i * d13b, h13d + ids[i] * d13b, d13b, cudaMemcpyDefault, copy.stream());
  }
  cudaEventRecord(s.ready13, copy.stream());
  for (int i = 0; i < nslots; i++) {
    if (ids[i] < 0) continue;
    cudaMemcpyAsync(sw2 + i * w2b, h2 + ids[i] * w2b, w2b, cudaMemcpyDefault, copy.stream());
    cudaMemcpyAsync(sd2 + i * d2b, h2d + ids[i] * d2b, d2b, cudaMemcpyDefault, copy.stream());
  }
  cudaEventRecord(s.ready2, copy.stream());

  // First GEMM (input rows per token) while the second GEMM's experts are copied.
  auto qa = torch::empty({std::max(Mx, numel), std::max(K, I)}, x.options().dtype(at::kChar));
  auto ds = torch::empty({std::max(Mx, numel), std::max(K, I) / QK, 2}, x.options());
  auto y1 = torch::empty({numel, N13}, x.options());
  auto a = torch::empty({numel, I}, x.options());
  int8_t* qp = qa.data_ptr<int8_t>();
  half2* dp = reinterpret_cast<half2*>(ds.data_ptr());
  quantize_q8(reinterpret_cast<const half*>(x.data_ptr()), qp, dp, Mx, K, st);
  cudaStreamWaitEvent(st, s.ready13, 0);
  const int* si = sorted_ids.data_ptr<int>();
  const int* ei = expert_ids.data_ptr<int>();
  const int* np = num_post.data_ptr<int>();
  half* y1p = reinterpret_cast<half*>(y1.data_ptr());
#define AGX_GEMV(MR, W, D, Y, T, AD, NN, KK) \
  launch_moe_gemv<MR>(reinterpret_cast<const int4*>(W), reinterpret_cast<const half*>(D), qp, dp, Y, si, ei, np, T, \
                      numel, AD, 0, NN, KK, nblocks, st, true)
  switch (block_size) {
    case 1: AGX_GEMV(1, sw13, sd13, y1p, nullptr, (int)top_k, N13, K); break;
    case 2: AGX_GEMV(2, sw13, sd13, y1p, nullptr, (int)top_k, N13, K); break;
    default: AGX_GEMV(4, sw13, sd13, y1p, nullptr, (int)top_k, N13, K); break;
  }
  half* ap = reinterpret_cast<half*>(a.data_ptr());
  act_and_mul_kernel<<<std::min<int>((numel * I + 255) / 256, 256), 256, 0, st>>>(y1p, ap, numel, I, (int)act);
  quantize_q8(ap, qp, dp, numel, I, st);
  cudaStreamWaitEvent(st, s.ready2, 0);
  half* op = reinterpret_cast<half*>(out.data_ptr());
  const float* t = tw.data_ptr<float>();
  switch (block_size) {
    case 1: AGX_GEMV(1, sw2, sd2, op, t, 1, K, I); break;
    case 2: AGX_GEMV(2, sw2, sd2, op, t, 1, K, I); break;
    default: AGX_GEMV(4, sw2, sd2, op, t, 1, K, I); break;
  }
#undef AGX_GEMV
}

bool w4a8_is_host_memory(torch::Tensor t) { return is_host_memory(t.data_ptr()); }

// Hand-off of a decode step's MoE inputs to the CPU threads of dp4a_w4a8_cpu.cpp and of the result back, through a
// mailbox in mapped pinned memory: the post kernel writes the inputs into it and raises `posted`, a CPU thread
// spinning on it computes the experts and raises `done`, and the wait kernel spins until then and reads the result.
// Plain kernels, so they can be captured in CUDA graphs, and a few microseconds of latency (cudaLaunchHostFunc
// takes ~0.5 ms per call under WSL 2).
// With `report` (the GPU/CPU split of prefills), the wait kernel also raises `gpu_ready` when it starts (the GPU's
// share is done) and then `gpu_fin` with the time it waited for the CPU in `spin_ns`, for balancing the split.
struct CpuMoeMailbox {
  unsigned int posted;
  unsigned int done;
  unsigned long long call;
  unsigned int gpu_ready;
  unsigned int gpu_fin;
  unsigned long long spin_ns;
};

namespace {

__global__ void cpu_moe_post_kernel(const int4* __restrict__ x, const int* __restrict__ ids,
                                    const float* __restrict__ tw, int4* hx, int* hids, float* htw, int nx16, int nids,
                                    unsigned long long call, CpuMoeMailbox* mb, unsigned int* seq) {
  for (int i = threadIdx.x; i < nx16; i += blockDim.x) hx[i] = x[i];
  for (int i = threadIdx.x; i < nids; i += blockDim.x) hids[i] = ids[i], htw[i] = tw[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    const unsigned int s = *seq + 1;
    *seq = s;
    *reinterpret_cast<volatile unsigned long long*>(&mb->call) = call;
    __threadfence_system();
    *reinterpret_cast<volatile unsigned int*>(&mb->posted) = s;
  }
}

// The routing and the post of one decode token in one launch (cpu_moe_route, VLLM_DP4A_CPU_MOE_ROUTE): the router's
// GEMV (logits = w x with FP32 sums, rounded to FP16 as cuBLAS's output), softmax, top-k and its renormalized
// probabilities as vLLM's topk_softmax (equal probabilities: the lower expert first), and the hand-off to the CPU as
// cpu_moe_post_kernel. It replaces three launches in a chain (cuBLAS's GEMV, topkGating, the post), whose small second
// and third ones mostly waited on their own latencies. A warp computes a row of w; the first blocks copy x to the host;
// the last block to finish (count, reset by it) does the rest in one warp, 8 logits per lane.
constexpr int kRouteWarps = 4;
constexpr int kRouteMaxExperts = 256;
__global__ void __launch_bounds__(kRouteWarps * 32)
    cpu_moe_route_kernel(const half* __restrict__ x, const half* __restrict__ w, half* logits, unsigned int* count,
                         int4* hx, int* hids, float* htw, int N, int K, int top_k, int renorm, unsigned long long call,
                         CpuMoeMailbox* mb, unsigned int* seq) {
  __shared__ int last;
  constexpr int XB = 4;  // blocks that copy x
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int4* x16 = reinterpret_cast<const int4*>(x);
  const int nx16 = K / 8;
  if (blockIdx.x < XB)
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nx16; i += XB * blockDim.x) hx[i] = x16[i];
  const int n = blockIdx.x * kRouteWarps + warp;
  if (n < N) {
    const half* wr = w + (int64_t)n * K;
    float acc = 0.0f;
#pragma unroll 4
    for (int i = lane * 8; i < K; i += 256) {
      const int4 a = __ldg(reinterpret_cast<const int4*>(wr + i)), b = __ldg(reinterpret_cast<const int4*>(x + i));
      const half2 *ha = reinterpret_cast<const half2*>(&a), *hb = reinterpret_cast<const half2*>(&b);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float2 fa = __half22float2(ha[j]), fb = __half22float2(hb[j]);
        acc = fmaf(fa.x, fb.x, acc);
        acc = fmaf(fa.y, fb.y, acc);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) logits[n] = __float2half_rn(acc);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (blockIdx.x < XB) __threadfence_system();
    else __threadfence();
    last = atomicAdd(count, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last || warp != 0) return;
  __threadfence();
  if (lane == 0) *count = 0;
  constexpr int PL = kRouteMaxExperts / 32;
  const volatile unsigned short* lp = reinterpret_cast<const volatile unsigned short*>(logits);
  float v[PL], mx = -INFINITY, sum = 0.0f;
#pragma unroll
  for (int i = 0; i < PL; i++) {
    const int e = i * 32 + lane;
    v[i] = -INFINITY;
    if (e < N) v[i] = __half2float(__ushort_as_half(lp[e]));
    mx = fmaxf(mx, v[i]);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
#pragma unroll
  for (int i = 0; i < PL; i++) {
    v[i] = expf(v[i] - mx);
    sum += v[i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  const float inv = 1.0f / sum;
#pragma unroll
  for (int i = 0; i < PL; i++) v[i] *= inv;
  // The k-th expert is kept by lane k (top_k <= 32)
  float total = 0.0f, my_p = 0.0f;
  int my_id = 0;
  for (int k = 0; k < top_k; k++) {
    float bv = -1.0f;
    int be = N;
#pragma unroll
    for (int i = 0; i < PL; i++)
      if (v[i] > bv) bv = v[i], be = i * 32 + lane;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (ov > bv || (ov == bv && oe < be)) bv = ov, be = oe;
    }
    if ((be & 31) == lane) v[be >> 5] = -2.0f;
    if (lane == k) my_p = bv, my_id = be;
    total += bv;
  }
  if (lane < top_k) {
    hids[lane] = my_id;
    htw[lane] = renorm ? my_p / total : my_p;
  }
  __threadfence_system();
  // (A barrier within the warp: the lanes' fences are done before the post.)
  const unsigned int all = __ballot_sync(0xffffffffu, true);
  if (lane == 0 && all) {
    const unsigned int s = *seq + 1;
    *seq = s;
    *reinterpret_cast<volatile unsigned long long*>(&mb->call) = call;
    __threadfence_system();
    *reinterpret_cast<volatile unsigned int*>(&mb->posted) = s;
  }
}

__device__ inline unsigned long long globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void cpu_moe_wait_kernel(int4* __restrict__ out, const int4* hout, int nx16, CpuMoeMailbox* mb,
                                    const unsigned int* seq, int report) {
  if (threadIdx.x == 0) {
    const unsigned int s = *seq;
    unsigned long long t0 = 0;
    if (report) {
      t0 = globaltimer();
      *reinterpret_cast<volatile unsigned int*>(&mb->gpu_ready) = s;
      __threadfence_system();
    }
    while (*reinterpret_cast<volatile unsigned int*>(&mb->done) != s) {
#if __CUDA_ARCH__ >= 700
      __nanosleep(500);
#endif
    }
    __threadfence_system();
    if (report) {
      *reinterpret_cast<volatile unsigned long long*>(&mb->spin_ns) = globaltimer() - t0;
      __threadfence_system();
      *reinterpret_cast<volatile unsigned int*>(&mb->gpu_fin) = s;
    }
  }
  __syncthreads();
  const volatile int4* src = hout;
  for (int i = threadIdx.x; i < nx16; i += blockDim.x) {
    int4 v;
    v.x = src[i].x, v.y = src[i].y, v.z = src[i].z, v.w = src[i].w;
    out[i] = v;
  }
}

// A generic post (the QSA decode attention on the CPU, dp4a_w4a8_cpu.cpp): up to kPostSegs segments of 4-byte words
// copied to pinned host memory, then the call posted as by cpu_moe_post_kernel.
constexpr int kPostSegs = 8;
struct PostSegs {
  const int* src[kPostSegs];
  int* dst[kPostSegs];
  int words[kPostSegs];
  int n;
};

__global__ void cpu_call_post_kernel(PostSegs segs, unsigned long long call, CpuMoeMailbox* mb, unsigned int* seq) {
  for (int k = 0; k < segs.n; ++k) {
    const int* src = segs.src[k];
    int* dst = segs.dst[k];
    for (int i = threadIdx.x; i < segs.words[k]; i += blockDim.x) dst[i] = src[i];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    const unsigned int s = *seq + 1;
    *seq = s;
    *reinterpret_cast<volatile unsigned long long*>(&mb->call) = call;
    __threadfence_system();
    *reinterpret_cast<volatile unsigned int*>(&mb->posted) = s;
  }
}

}  // namespace

void cpu_call_post(const void* const* src, void* const* dst, const int* bytes, int n, unsigned long long call, void* mb,
                   unsigned int* seq, cudaStream_t st) {
  TORCH_CHECK(n >= 0 && n <= kPostSegs);
  PostSegs segs{};
  for (int k = 0; k < n; ++k) {
    TORCH_CHECK(bytes[k] % 4 == 0 && reinterpret_cast<uintptr_t>(src[k]) % 4 == 0 &&
                reinterpret_cast<uintptr_t>(dst[k]) % 4 == 0);
    segs.src[k] = static_cast<const int*>(src[k]);
    segs.dst[k] = static_cast<int*>(dst[k]);
    segs.words[k] = bytes[k] / 4;
  }
  segs.n = n;
  cpu_call_post_kernel<<<1, 256, 0, st>>>(segs, call, reinterpret_cast<CpuMoeMailbox*>(mb), seq);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The launches are checked, as an unchecked error would be reported by the next copy of dp4a_w4a8_cpu.cpp instead.
void cpu_moe_post(const void* x, const void* ids, const void* tw, void* hx, void* hids, void* htw, int nx_bytes,
                  int nids, unsigned long long call, void* mb, unsigned int* seq, cudaStream_t st) {
  cpu_moe_post_kernel<<<1, 256, 0, st>>>(reinterpret_cast<const int4*>(x), reinterpret_cast<const int*>(ids),
                                         reinterpret_cast<const float*>(tw), reinterpret_cast<int4*>(hx),
                                         reinterpret_cast<int*>(hids), reinterpret_cast<float*>(htw), nx_bytes / 16,
                                         nids, call, reinterpret_cast<CpuMoeMailbox*>(mb), seq);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// One decode token routed and posted (dp4a_w4a8_cpu.cpp: w4a8_moe_cpu_routed): x [K], w [N, K] fp16; scratch: a counter
// (0 between calls) and the logits.
void cpu_moe_route(const void* x, const void* w, int N, int K, int top_k, bool renorm, void* hx, void* hids, void* htw,
                   unsigned long long call, void* mb, unsigned int* seq, unsigned int* count, void* logits,
                   cudaStream_t st) {
  TORCH_CHECK(N <= kRouteMaxExperts && top_k <= 32 && top_k <= N && K % 256 == 0);
  cpu_moe_route_kernel<<<(N + kRouteWarps - 1) / kRouteWarps, kRouteWarps * 32, 0, st>>>(
      reinterpret_cast<const half*>(x), reinterpret_cast<const half*>(w), reinterpret_cast<half*>(logits), count,
      reinterpret_cast<int4*>(hx), reinterpret_cast<int*>(hids), reinterpret_cast<float*>(htw), N, K, top_k, renorm,
      call, reinterpret_cast<CpuMoeMailbox*>(mb), seq);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cpu_moe_wait(void* out, const void* hout, int nx_bytes, void* mb, const unsigned int* seq, cudaStream_t st,
                  int report) {
  cpu_moe_wait_kernel<<<1, 256, 0, st>>>(reinterpret_cast<int4*>(out), reinterpret_cast<const int4*>(hout),
                                         nx_bytes / 16, reinterpret_cast<CpuMoeMailbox*>(mb), seq, report);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// dp4a_w4a8_cpu.cpp
void w4a8_moe_cpu(torch::Tensor x, torch::Tensor w13q, torch::Tensor w13d, torch::Tensor w2q, torch::Tensor w2d,
                  torch::Tensor topk_ids, torch::Tensor topk_weights, torch::Tensor out, int64_t act);
void w4a8_moe_cpu_split_post(torch::Tensor x, torch::Tensor w13q, torch::Tensor w13d, torch::Tensor w2q,
                             torch::Tensor w2d, torch::Tensor topk_ids, torch::Tensor topk_weights, int64_t act,
                             int64_t e_lo);
void w4a8_moe_cpu_split_wait(torch::Tensor out);
void w4a8_moe_cpu_post(torch::Tensor x, torch::Tensor w13q, torch::Tensor w13d, torch::Tensor w2q, torch::Tensor w2d,
                       torch::Tensor topk_ids, torch::Tensor topk_weights, int64_t act, int64_t slot_lo);
void w4a8_moe_cpu_wait(torch::Tensor out);
void w4a8_moe_cpu_routed(torch::Tensor x, torch::Tensor router, torch::Tensor w13q, torch::Tensor w13d,
                         torch::Tensor w2q, torch::Tensor w2d, torch::Tensor out, int64_t top_k, bool renorm,
                         int64_t act);
int64_t w4a8_cpu_moe_split(int64_t M, int64_t E, int64_t layer);
int64_t w4a8_cpu_moe_threads();
int64_t w4a8_cpu_moe_max_tokens();
void qsa_decode_cpu(torch::Tensor qi, torch::Tensor ckc, torch::Tensor ctab, torch::Tensor visible, torch::Tensor pos,
                    torch::Tensor q, torch::Tensor gate, torch::Tensor kc, torch::Tensor vc, torch::Tensor mtab,
                    torch::Tensor out, double score_scale, double output_scale, int64_t topk_blocks, int64_t ratio);

// lo [1, >= 256] fp16 (the low-rank part of the down projection, before hc_silu), xn [1, N] fp16, wq [N, 8, 4] int32,
// wd [N, 8] fp16 -> [1, N / 4] fp16 (see hc_up_mix_kernel). AGX_HC_UP_MIX_P columns per warp (default 4). On the
// MX150 for N = 8192 in CUDA graphs of 80 weight sets: 32.0 us instead of 35.1-35.8 for the four kernels (2 columns
// 38.2, 8 32.8, 16 33.3; with the quantization in every lane instead of once per block, 54.7), bit-identical.
torch::Tensor w4a8_hc_up_mix(torch::Tensor lo, torch::Tensor xn, torch::Tensor wq, torch::Tensor wd) {
  TORCH_CHECK(lo.is_cuda() && lo.scalar_type() == at::kHalf && lo.dim() == 2 && lo.size(0) == 1 && lo.size(1) >= 256 &&
              lo.stride(1) == 1 && reinterpret_cast<uintptr_t>(lo.data_ptr()) % 16 == 0);
  const int N = wq.size(0);
  TORCH_CHECK(N % 4 == 0 && wq.size(1) == 8 && wd.size(0) == N && wd.size(1) == 8);
  TORCH_CHECK(xn.scalar_type() == at::kHalf && xn.numel() == N && xn.is_contiguous());
  const c10::cuda::OptionalCUDAGuard guard(lo.device());
  auto out = torch::empty({1, N / 4}, lo.options());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
  static int P = [] {
    const char* e = std::getenv("AGX_HC_UP_MIX_P");
    return e ? std::atoi(e) : 4;
  }();
  const int nh = N / 4, warps = 8;
  const auto* w = reinterpret_cast<const int4*>(wq.data_ptr());
  const auto* d = reinterpret_cast<const half*>(wd.data_ptr());
  const auto* l = reinterpret_cast<const half*>(lo.data_ptr());
  const auto* x = reinterpret_cast<const half*>(xn.data_ptr());
  auto* o = reinterpret_cast<half*>(out.data_ptr());
  switch (P) {
    case 1: hc_up_mix_kernel<1><<<(nh + warps - 1) / warps, warps * 32, 0, st>>>(l, x, w, d, o, nh); break;
    case 4: hc_up_mix_kernel<4><<<(nh + 4 * warps - 1) / (4 * warps), warps * 32, 0, st>>>(l, x, w, d, o, nh); break;
    case 8: hc_up_mix_kernel<8><<<(nh + 8 * warps - 1) / (8 * warps), warps * 32, 0, st>>>(l, x, w, d, o, nh); break;
    case 16: hc_up_mix_kernel<16><<<(nh + 16 * warps - 1) / (16 * warps), warps * 32, 0, st>>>(l, x, w, d, o, nh); break;
    case 2: hc_up_mix_kernel<2><<<(nh + 2 * warps - 1) / (2 * warps), warps * 32, 0, st>>>(l, x, w, d, o, nh); break;
    default: TORCH_CHECK(false, "AGX_HC_UP_MIX_P must be 1, 2, 4, 8 or 16");
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("w4a8_linear", &w4a8_linear);
  mod.def("w4a8_hc_up_mix", &w4a8_hc_up_mix);
  mod.def("w4a8_moe", &w4a8_moe);
  mod.def("w4a8_moe_dma", &w4a8_moe_dma);
  mod.def("is_host_memory", &w4a8_is_host_memory);
  mod.def("w4a8_moe_cpu", &w4a8_moe_cpu);
  mod.def("w4a8_moe_cpu_split_post", &w4a8_moe_cpu_split_post);
  mod.def("w4a8_moe_cpu_split_wait", &w4a8_moe_cpu_split_wait);
  mod.def("w4a8_moe_cpu_post", &w4a8_moe_cpu_post);
  mod.def("w4a8_moe_cpu_wait", &w4a8_moe_cpu_wait);
  mod.def("w4a8_moe_cpu_routed", &w4a8_moe_cpu_routed);
  mod.def("cpu_moe_split", &w4a8_cpu_moe_split);
  mod.def("cpu_moe_threads", &w4a8_cpu_moe_threads);
  mod.def("cpu_moe_max_tokens", &w4a8_cpu_moe_max_tokens);
  mod.def("qsa_decode_cpu", &qsa_decode_cpu);
}
