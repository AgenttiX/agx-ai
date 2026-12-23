// The global attention layers of Muse Glimmer 1.5 with the 4-bit KV cache that the model was trained with, for Ampere.
//
// Cache: per token and KV head, K and V in 4 groups of 32 values each, x = (q + offset) * scale with 4-bit codes q (the low
// nibble is the even value) and an fp16 scale and offset per group (qat_quantization_spec.json of the checkpoint):
//   160 bytes: 4 x 16 bytes of K, 4 x 16 bytes of V, 4 x (scale, offset) of K, 4 x (scale, offset) of V.
// A page of the cache has the tokens of the first KV head, then those of the second one.
//
// Attention: 32 heads, 2 KV heads, head size 128, no positions, causal. The 16 heads of a KV head are the rows of one
// 16 x 128 matrix per token, so a warp computes one token for one KV head. The tensor cores of GeForce GPUs multiply in
// fp16 or bf16 at half rate when they add in fp32, so:
// - Q K^T in int8: Q is quantized per row, and K from its 4 bits to 8 with one scale per key. The error of that is ~0.03 per
//   score (before the softmax), a tenth of what the 4 bits cost.
// - P V in fp16 per tile of keys, with P relative to the largest score of the row in the tile, and the tiles added in fp32.
// - No running maximum: Q and K are normalized (RMS 1, Q times 3.87), so |q k| / sqrt(128) <= 43.8, and exp(s - 45) stays
//   within the range of fp32. The parts of a row over different keys can therefore simply be added.
// - Steps of few tokens split the keys into S segments, one block each, whose sums a second kernel adds and normalizes.
//   S does not depend on the length of the context, so the launches can be captured in a CUDA graph.
// K and V are converted once per block into shared memory for its T tokens (T warps).
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int HEADS = 16;  // per KV head
constexpr int KV_HEADS = 2;
constexpr int DIM = 128;
constexpr int GS = 32;       // values per scale
constexpr int CELL = 160;    // bytes per token and KV head
constexpr int PAGE = 256;    // tokens per page
constexpr float LOG2E = 1.4426950408889634f;
constexpr float SHIFT = 45.0f;
// Tiles of keys are skipped if their largest score, as a power of 2, is this much below the largest one of each row.
#ifndef MUSE_NEGLIGIBLE
#define MUSE_NEGLIGIBLE 28.0f
#endif
constexpr float NEGLIGIBLE = MUSE_NEGLIGIBLE;

__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// c [16, 8] += a [16, 32] b [32, 8]
__device__ __forceinline__ void mma_i8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// c [16, 8] += a [16, 16] b [16, 8]
__device__ __forceinline__ void mma_f16(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t shared_address(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}

__device__ __forceinline__ void ldmatrix4_trans(uint32_t (&r)[4], uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}

__device__ __forceinline__ float exp2_fast(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

struct Args {
  const uint32_t* q;          // [tokens, 32, 128] bf16
  const uint8_t* cache;       // the pages of the layer
  int64_t page_stride;        // bytes from a page to the next one
  const int* block_table;     // [sequences, table_stride]
  int table_stride;
  const int* query_start;     // [sequences + 1]
  const int* seq_lens;        // [sequences], with the tokens of this step
  float scale;                // of q k
  int segments;               // S
  float* part;                // [S, tokens, 32, 128] sums of p v
  float* part_sum;            // [S, tokens, 32] sums of p
  uint16_t* out;              // [tokens, 32, 128] bf16
  int tokens;
};

// A group of 32 values of K as int8: round((q + offset) * scale / key_scale) = round(q * a + b), two values at a time in
// fixed point with 8 bits after the point. x + 128 is computed, which fits in 16 bits, and the top bit then flipped.
__device__ __forceinline__ uint4 to_int8_low(uint4 codes, uint32_t a, uint32_t b) {
  // Values 0-15: codes.x and codes.y
  auto four = [&](uint32_t v) {  // 4 nibbles in the low half of v -> 4 bytes
    const uint32_t even = (v & 0xFu) | ((v & 0xF00u) << 8);           // values 0 and 2
    const uint32_t odd = ((v >> 4) & 0xFu) | ((v & 0xF000u) << 4);    // values 1 and 3
    const uint32_t e = even * a + b, o = odd * a + b;
    return (((e >> 8) & 0x00FF00FFu) | (o & 0xFF00FF00u)) ^ 0x80808080u;
  };
  return make_uint4(four(codes.x), four(codes.x >> 16), four(codes.y), four(codes.y >> 16));
}

// A group of 32 values of V in fp16: 0x4C00 | q << 6 is 16 + q in fp16.
__device__ __forceinline__ uint4 to_fp16(uint32_t v, half2 scale, half2 shift) {
  uint32_t r[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t bits = ((v & 0xFu) << 6) | ((v & 0xF0u) << 18) | 0x4C004C00u;
    half2 x;
    *reinterpret_cast<uint32_t*>(&x) = bits;
    x = __hfma2(x, scale, shift);
    r[i] = *reinterpret_cast<uint32_t*>(&x);
    v >>= 8;
  }
  return make_uint4(r[0], r[1], r[2], r[3]);
}

// One block: up to T tokens of one sequence and one KV head, over one segment of the keys, in tiles of BK keys.
template <int T, int BK>
__global__ void attention_kernel(const Args a) {
  constexpr int THREADS = 32 * T;
  constexpr int ITEMS = BK * 8 / THREADS;  // groups per thread and tile
  static_assert(ITEMS * THREADS == BK * 8 && BK % 16 == 0 && PAGE % BK == 0);
  const int seq = blockIdx.z;
  const int kv_head = blockIdx.y % KV_HEADS;
  const int first = a.query_start[seq] + (blockIdx.y / KV_HEADS) * T;
  const int end = a.query_start[seq + 1];
  if (first >= end) return;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int g = lane / 4, t = lane % 4;
  const int token = first + warp;
  const bool active = token < end;
  const int len = a.seq_lens[seq];
  // The keys of a token: those up to itself. The last token of the step is the last one of the sequence.
  const int keys = len - (end - 1 - token);
  const int block_keys = len - (end - min(first + T, end));
  const int seg = (len + a.segments * BK - 1) / (a.segments * BK) * BK;
  const int k_begin = blockIdx.x * seg;
  const int k_end = min(k_begin + seg, block_keys);

  // The columns of a row are swizzled: 16 bytes i are stored at i ^ (row % 8). Otherwise, the 8 rows that an ldmatrix loads
  // are in the same memory banks (4 times slower overall).
  __shared__ __align__(16) uint8_t sk[BK][DIM];
  __shared__ __align__(16) uint32_t sv[BK][DIM / 2];
  __shared__ float key_scale[BK];

  // Q in int8 as the A operand: the rows are the heads
  uint32_t qa[DIM / 32][4];
  float mul0 = 0.0f, mul1 = 0.0f;  // the scales of the rows g and g + 8, times that of the scores and log2(e)
  if (active) {
    const uint32_t* q = a.q + (int64_t)token * (2 * HEADS * DIM / 2) + kv_head * (HEADS * DIM / 2);
    float x[2][DIM / 4];
    float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
    for (int k = 0; k < DIM / 16; ++k) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t v0 = q[g * (DIM / 2) + 8 * k + 2 * t + i], v1 = q[(g + 8) * (DIM / 2) + 8 * k + 2 * t + i];
        x[0][4 * k + 2 * i] = __uint_as_float(v0 << 16);
        x[0][4 * k + 2 * i + 1] = __uint_as_float(v0 & 0xFFFF0000u);
        x[1][4 * k + 2 * i] = __uint_as_float(v1 << 16);
        x[1][4 * k + 2 * i + 1] = __uint_as_float(v1 & 0xFFFF0000u);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        m0 = fmaxf(m0, fabsf(x[0][4 * k + i]));
        m1 = fmaxf(m1, fabsf(x[1][4 * k + i]));
      }
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
    const float inv0 = 127.0f / fmaxf(m0, 1e-20f), inv1 = 127.0f / fmaxf(m1, 1e-20f);
    mul0 = a.scale * LOG2E / inv0;
    mul1 = a.scale * LOG2E / inv1;
#pragma unroll
    for (int k = 0; k < DIM / 16; ++k) {
      uint32_t w0 = 0, w1 = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w0 |= ((uint32_t)(int)rintf(x[0][4 * k + i] * inv0) & 0xFFu) << (8 * i);
        w1 |= ((uint32_t)(int)rintf(x[1][4 * k + i] * inv1) & 0xFFu) << (8 * i);
      }
      qa[k / 2][2 * (k % 2)] = w0;
      qa[k / 2][2 * (k % 2) + 1] = w1;
    }
  }
  float o[DIM / 8][4];
#pragma unroll
  for (int n = 0; n < DIM / 8; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
  float sum0 = 0.0f, sum1 = 0.0f;

  // The groups of a tile: item % 8 is the group of the key item / 8, the first four of K and the others of V.
  uint4 codes[ITEMS];
  float4 all[ITEMS];  // the scales and offsets of all groups of K, for the scale of the key
  const int* table = a.block_table + (int64_t)seq * a.table_stride;
  auto fetch = [&](int k0) {
    const uint8_t* cell0 = a.cache + table[k0 / PAGE] * a.page_stride + (int64_t)(kv_head * PAGE + k0 % PAGE) * CELL;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      const int item = threadIdx.x + i * THREADS;
      const uint8_t* cell = cell0 + (item / 8) * CELL;
      codes[i] = *reinterpret_cast<const uint4*>(cell + 16 * (item % 8));
      all[i] = *reinterpret_cast<const float4*>(cell + 128 + 16 * ((item % 8) / 4));
    }
  };
  // The first tile (the start of the text, which many heads look at), and then from the latest keys to the oldest ones, so
  // that the largest scores tend to come early and the tiles that do not matter can be skipped.
  const int tiles = k_begin < k_end ? (k_end - k_begin + BK - 1) / BK : 0;
  auto tile_start = [&](int i) { return k_begin + (i == 0 ? 0 : tiles - i) * BK; };
  float most0 = -1e30f, most1 = -1e30f;  // the largest scores so far
  if (tiles > 0) fetch(tile_start(0));
  for (int tile = 0; tile < tiles; ++tile) {
    const int k0 = tile_start(tile);
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      const int item = threadIdx.x + i * THREADS;
      const int key = item / 8, group = item % 4;
      const uint32_t m[4] = {__float_as_uint(all[i].x), __float_as_uint(all[i].y), __float_as_uint(all[i].z),
                             __float_as_uint(all[i].w)};
      const uint32_t own = group < 2 ? (group == 0 ? m[0] : m[1]) : (group == 2 ? m[2] : m[3]);
      half2 so;
      *reinterpret_cast<uint32_t*>(&so) = own;
      const float scale = __half2float(so.x), offset = __half2float(so.y);
      if (item % 8 < 4) {
        float top = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          half2 h;
          *reinterpret_cast<uint32_t*>(&h) = m[j];
          const float s = __half2float(h.x), f = __half2float(h.y);
          top = fmaxf(top, s * fmaxf(fabsf(f), fabsf(f + 15.0f)));
        }
        const float per = top * (1.0f / 127.0f);
        const float inv = 1.0f / fmaxf(per, 1e-20f);
        const uint32_t fa = (uint32_t)rintf(scale * inv * 256.0f);
        const uint32_t fb = (uint32_t)(int)rintf(offset * scale * inv * 256.0f + 128.0f * 256.0f + 128.0f);
        const uint32_t fb2 = fb | (fb << 16);
        uint4* dst = reinterpret_cast<uint4*>(sk[key]);
        dst[(2 * group) ^ (key % 8)] = to_int8_low(codes[i], fa, fb2);
        dst[(2 * group + 1) ^ (key % 8)] = to_int8_low(make_uint4(codes[i].z, codes[i].w, 0, 0), fa, fb2);
        if (group == 0) key_scale[key] = per;
      } else {
        const half2 s2 = __float2half2_rn(scale), f2 = __float2half2_rn((offset - 16.0f) * scale);
        uint4* dst = reinterpret_cast<uint4*>(sv[key]);
        dst[(4 * group) ^ (key % 8)] = to_fp16(codes[i].x, s2, f2);
        dst[(4 * group + 1) ^ (key % 8)] = to_fp16(codes[i].y, s2, f2);
        dst[(4 * group + 2) ^ (key % 8)] = to_fp16(codes[i].z, s2, f2);
        dst[(4 * group + 3) ^ (key % 8)] = to_fp16(codes[i].w, s2, f2);
      }
    }
    __syncthreads();
    // The next tile arrives while this one is computed.
    if (tile + 1 < tiles) fetch(tile_start(tile + 1));
    if (active) {
      int d[BK / 8][4];
#pragma unroll
      for (int n = 0; n < BK / 8; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) d[n][i] = 0;
      // ldmatrix: lanes 0-7 and 8-15 give the rows of the two halves of 32 columns for 8 keys, 16-31 for the next 8.
      const int row = lane % 8, half_ = (lane / 8) % 2, pair = lane / 16;
#pragma unroll
      for (int n = 0; n < BK / 8; n += 2) {
        const uint32_t base = shared_address(sk[8 * (n + pair) + row]);
#pragma unroll
        for (int k = 0; k < DIM / 32; ++k) {
          uint32_t b[4];
          ldmatrix4(b, base + 16 * ((2 * k + half_) ^ row));
          mma_i8(d[n], qa[k], b[0], b[1]);
          mma_i8(d[n + 1], qa[k], b[2], b[3]);
        }
      }
      // The scores times log2(e), and their maxima per row
      const bool masked = k0 + BK > keys;
      float s[BK / 8][4];
      float top0 = -1e30f, top1 = -1e30f;
#pragma unroll
      for (int n = 0; n < BK / 8; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          s[n][i] = (float)d[n][i] * ((i < 2 ? mul0 : mul1) * key_scale[8 * n + 2 * t + i % 2]);
          if (masked && k0 + 8 * n + 2 * t + i % 2 >= keys) s[n][i] = -1e30f;
        }
        top0 = fmaxf(top0, fmaxf(s[n][0], s[n][1]));
        top1 = fmaxf(top1, fmaxf(s[n][2], s[n][3]));
      }
      top0 = fmaxf(top0, __shfl_xor_sync(0xffffffff, top0, 1));
      top0 = fmaxf(top0, __shfl_xor_sync(0xffffffff, top0, 2));
      top1 = fmaxf(top1, __shfl_xor_sync(0xffffffff, top1, 1));
      top1 = fmaxf(top1, __shfl_xor_sync(0xffffffff, top1, 2));
      // All 16 rows of the warp: the tile adds less than 64 * 2^-NEGLIGIBLE of what the row has already.
      const bool skip = __all_sync(0xffffffff, top0 < most0 - NEGLIGIBLE && top1 < most1 - NEGLIGIBLE);
      most0 = fmaxf(most0, top0);
      most1 = fmaxf(most1, top1);
      if (!skip) {
        const float weight0 = exp2_fast(top0 - SHIFT * LOG2E), weight1 = exp2_fast(top1 - SHIFT * LOG2E);
        float part0 = 0.0f, part1 = 0.0f;
        uint32_t p[BK / 16][4];
#pragma unroll
        for (int n = 0; n < BK / 8; ++n) {
          const float e0 = exp2_fast(s[n][0] - top0), e1 = exp2_fast(s[n][1] - top0);
          const float e2 = exp2_fast(s[n][2] - top1), e3 = exp2_fast(s[n][3] - top1);
          part0 += e0 + e1;
          part1 += e2 + e3;
          half2 h = __floats2half2_rn(e0, e1);
          p[n / 2][2 * (n % 2)] = *reinterpret_cast<uint32_t*>(&h);
          h = __floats2half2_rn(e2, e3);
          p[n / 2][2 * (n % 2) + 1] = *reinterpret_cast<uint32_t*>(&h);
        }
        sum0 += part0 * weight0;
        sum1 += part1 * weight1;
        // V transposed: the lanes give the rows (keys) of 8 columns; two groups of 8 keys, for two groups of 8 columns.
        const uint32_t base = shared_address(sv[8 * half_ + row]);
#pragma unroll
        for (int n = 0; n < DIM / 8; n += 2) {
          uint32_t c0[2] = {0, 0}, c1[2] = {0, 0};
#pragma unroll
          for (int k = 0; k < BK / 16; ++k) {
            uint32_t b[4];
            ldmatrix4_trans(b, base + 16 * ((n + pair) ^ row) + 16 * k * (DIM * 2));
            mma_f16(c0, p[k], b[0], b[1]);
            mma_f16(c1, p[k], b[2], b[3]);
          }
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const float w = i == 0 ? weight0 : weight1;
            half2 h;
            *reinterpret_cast<uint32_t*>(&h) = c0[i];
            o[n][2 * i] = fmaf(__half2float(h.x), w, o[n][2 * i]);
            o[n][2 * i + 1] = fmaf(__half2float(h.y), w, o[n][2 * i + 1]);
            *reinterpret_cast<uint32_t*>(&h) = c1[i];
            o[n + 1][2 * i] = fmaf(__half2float(h.x), w, o[n + 1][2 * i]);
            o[n + 1][2 * i + 1] = fmaf(__half2float(h.y), w, o[n + 1][2 * i + 1]);
          }
        }
      }
    }
    __syncthreads();
  }
  if (!active) return;
  // The sums of a row are spread over the 4 lanes of its group.
  const float sums = __shfl_xor_sync(0xffffffff, sum0, 1) + sum0;
  const float total0 = __shfl_xor_sync(0xffffffff, sums, 2) + sums;
  const float sums1 = __shfl_xor_sync(0xffffffff, sum1, 1) + sum1;
  const float total1 = __shfl_xor_sync(0xffffffff, sums1, 2) + sums1;
  const int64_t row0 = (int64_t)token * (KV_HEADS * HEADS) + kv_head * HEADS + g;
  if (a.segments == 1) {
    const float inv0 = 1.0f / total0, inv1 = 1.0f / total1;
    uint32_t* out = reinterpret_cast<uint32_t*>(a.out);
#pragma unroll
    for (int n = 0; n < DIM / 8; ++n) {
      out[row0 * (DIM / 2) + 4 * n + t] = bf16x2(o[n][0] * inv0, o[n][1] * inv0);
      out[(row0 + 8) * (DIM / 2) + 4 * n + t] = bf16x2(o[n][2] * inv1, o[n][3] * inv1);
    }
    return;
  }
  const int64_t rows = (int64_t)blockIdx.x * a.tokens * (KV_HEADS * HEADS);
  float2* part = reinterpret_cast<float2*>(a.part + (rows + row0) * DIM);
#pragma unroll
  for (int n = 0; n < DIM / 8; ++n) {
    part[4 * n + t] = make_float2(o[n][0], o[n][1]);
    part[8 * (DIM / 2) + 4 * n + t] = make_float2(o[n][2], o[n][3]);
  }
  if (t == 0) {
    a.part_sum[rows + row0] = total0;
    a.part_sum[rows + row0 + 8] = total1;
  }
}

// One block per token and head: add the segments and normalize.
__global__ void combine_kernel(const Args a) {
  const int64_t row = (int64_t)blockIdx.x * (KV_HEADS * HEADS) + blockIdx.y;
  const int64_t rows = (int64_t)a.tokens * (KV_HEADS * HEADS);
  float x = 0.0f, y = 0.0f, total = 0.0f;
  for (int s = 0; s < a.segments; ++s) {
    const float2 v = reinterpret_cast<const float2*>(a.part + (s * rows + row) * DIM)[threadIdx.x];
    x += v.x;
    y += v.y;
    total += a.part_sum[s * rows + row];
  }
  const float inv = 1.0f / total;
  reinterpret_cast<uint32_t*>(a.out)[row * (DIM / 2) + threadIdx.x] = bf16x2(x * inv, y * inv);
}

// One thread per token, KV head, K or V, and group of 32 values: quantize as in the training
// (span = high - low, or |high| if they are equal; scale = fp16(max(span / 15, 2^-24)); offset = fp16(low / scale);
// q = round(x / scale - offset), ties to even).
__global__ void store_kernel(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, uint8_t* __restrict__ cache,
                             int64_t page_stride, const int64_t* __restrict__ slots, int tokens) {
  const int64_t id = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int token = id / 16;
  if (token >= tokens) return;
  const int64_t slot = slots[token];
  if (slot < 0) return;
  const int kv_head = (id / 8) % 2, group = id % 8;
  const uint16_t* src = (group < 4 ? k : v) + ((int64_t)token * KV_HEADS + kv_head) * DIM + (group % 4) * GS;
  float x[GS];
  float low = INFINITY, high = -INFINITY;
  const uint32_t* pairs = reinterpret_cast<const uint32_t*>(src);
#pragma unroll
  for (int i = 0; i < GS / 2; ++i) {
    const uint32_t two = pairs[i];
    x[2 * i] = __uint_as_float(two << 16);
    x[2 * i + 1] = __uint_as_float(two & 0xFFFF0000u);
    low = fminf(low, fminf(x[2 * i], x[2 * i + 1]));
    high = fmaxf(high, fmaxf(x[2 * i], x[2 * i + 1]));
  }
  const float span = high - low > 0.0f ? high - low : fabsf(high);
  const half scale_h = __float2half_rn(fmaxf(span / 15.0f, 5.9604644775390625e-08f));
  const float scale = __half2float(scale_h);
  const half offset_h = __float2half_rn(low / scale);
  const float offset = __half2float(offset_h);
  uint32_t words[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < GS; ++i) {
    const float code = fminf(fmaxf(rintf(x[i] / scale - offset), 0.0f), 15.0f);
    words[i / 8] |= (uint32_t)code << (4 * (i % 8));
  }
  const int64_t page = slot / PAGE;
  uint8_t* cell = cache + page * page_stride + (kv_head * PAGE + slot % PAGE) * CELL;
  *reinterpret_cast<uint4*>(cell + 16 * group) = make_uint4(words[0], words[1], words[2], words[3]);
  half2 meta;
  meta.x = scale_h;
  meta.y = offset_h;
  *reinterpret_cast<half2*>(cell + 128 + 4 * group) = meta;
}

int report(cudaError_t error, const char* what) {
  if (error == cudaSuccess) return 0;
  std::fprintf(stderr, "attn_q4: %s: %s\n", what, cudaGetErrorString(error));
  return (int)error;
}

template <int T, int BK>
void launch(const Args& a, int sequences, int max_query, cudaStream_t stream) {
  attention_kernel<T, BK><<<dim3(a.segments, KV_HEADS * ((max_query + T - 1) / T), sequences), 32 * T, 0, stream>>>(a);
}

}  // namespace

extern "C" {

// The tokens per block for steps of max_query tokens per sequence
int muse_attn_block_tokens(int max_query) { return max_query >= 5 ? 8 : max_query >= 3 ? 4 : max_query; }

int muse_attn(const void* q, const void* cache, int64_t page_stride, const int* block_table, int table_stride,
              const int* query_start, const int* seq_lens, float scale, int segments, void* part,
              void* part_sum, void* out, int tokens, int sequences, int max_query, void* stream_) {
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_);
  const Args a{static_cast<const uint32_t*>(q), static_cast<const uint8_t*>(cache), page_stride, block_table, table_stride, query_start, seq_lens, scale, segments, static_cast<float*>(part),
               static_cast<float*>(part_sum), static_cast<uint16_t*>(out), tokens};
  switch (muse_attn_block_tokens(max_query)) {
    case 1: launch<1, 16>(a, sequences, max_query, stream); break;
    case 2: launch<2, 16>(a, sequences, max_query, stream); break;
    case 4: launch<4, 32>(a, sequences, max_query, stream); break;
    default: launch<8, 64>(a, sequences, max_query, stream); break;
  }
  if (segments > 1) combine_kernel<<<dim3(tokens, KV_HEADS * HEADS), DIM / 2, 0, stream>>>(a);
  return report(cudaGetLastError(), "attention");
}

int muse_store(const void* k, const void* v, void* cache, int64_t page_stride, const int64_t* slots, int tokens,
               void* stream) {
  store_kernel<<<(tokens * 16 + 127) / 128, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(k), static_cast<const uint16_t*>(v), static_cast<uint8_t*>(cache), page_stride,
      slots, tokens);
  return report(cudaGetLastError(), "store");
}

}  // extern "C"
