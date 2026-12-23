// The int4 weights of Muse Glimmer 1.5 (fractional_q4: W = (q + offset) * scale, one fp16 scale and offset per row and 256
// columns) times int8 activations (one scale per token), as the model was trained, on Ampere's int8 tensor cores. With the
// centered codes c = q - 8, and the sums over the groups g of 256 columns:
//   y = sa * (sum_g s_g * sum_k a_k c_k + sum_g s_g (offset_g + 8) * sum_k a_k)
// The sums over k are exact integers. The second term is a product of small matrices (26 to 130 groups), which the tensor
// cores compute in fp16 at the end: it is small, as the offsets are around -8.
//
// Layout of the weights, in tiles of 16 outputs, which is the order in which a warp reads them: per group of 256 columns 4
// chunks of 64 columns, each with 16 bytes per lane: the fragments of the operand B of 4 matrix products (2 x 32 columns,
// 2 x 8 outputs) with 8 codes each. The low nibbles are the first register of the fragment and the high ones the second. A
// code is in two's complement, so that a nibble in the upper half of a byte is 16 c, and a mask (and a shift) unpacks it.
// Layout of the activations: per 16 tokens and 32 columns, 16 bytes per lane: the fragment of the operand A.
//
// - Decode steps (gemm_small): limited by the bandwidth of the memory. A warp computes 16 outputs for up to 16 R tokens over
//   a part of the columns, and the warps of a block that share outputs add their parts in shared memory.
// - Prompts (gemm_large): a block of W warps computes 16 W tokens and 16 NT outputs, and its warps read the same weights from
//   the L1 cache.
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int GROUP = 256;     // columns per scale
constexpr int OUT = 16;        // outputs per tile of weights
constexpr int CHUNKS = 4;      // chunks of 64 columns per group
constexpr int AHEAD = 2;       // chunks that gemm_small reads ahead (1 to 4: the same speed within 3 %)
static_assert(CHUNKS % AHEAD == 0);  // a chunk has the same place in the ring in every group
constexpr int FAR = 2;         // chunks that gemm_large prefetches ahead

__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// d [16 tokens, 8 outputs] += 16 a [16, 32] c [32, 8]
__device__ __forceinline__ void mma(int (&d)[4], const uint4& a, uint32_t codes) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"((codes << 4) & 0xF0F0F0F0u), "r"(codes & 0xF0F0F0F0u));
}

// c [16, 8] += a [16, 16] b [16, 8]
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Exact for |v| < 2^22 (at most 256 * 127 * 128)
__device__ __forceinline__ float to_float(int v) { return __int_as_float(v + 0x4B400000) - 12582912.0f; }

__device__ __forceinline__ void prefetch(const void* p) { asm volatile("prefetch.global.L1 [%0];" :: "l"(p)); }

struct Args {
  const uint4* a;        // [token blocks, K / 32, 32]
  const float* sa;       // [tokens] the scales of the activations
  const float* asum;     // [token blocks, groups, 16] the sums of the activations
  const uint4* w;        // [N / 16, groups, 4, 32]
  const uint2* scale;    // [N / 16, groups, 4] fp16 for the outputs 2 t, 2 t + 1, 8 + 2 t, 8 + 2 t + 1
  const uint32_t* shift; // [N, groups rounded up to 16] fp16: 16 * 256 * scale * (offset + 8)
  uint32_t* out;         // [tokens, N] bf16
  int tokens, outputs, groups;
};

__device__ __forceinline__ void add_group(float (&acc)[4], const int (&d)[4], uint32_t scales) {
  half2 h;
  *reinterpret_cast<uint32_t*>(&h) = scales;
  const float s0 = __half2float(h.x), s1 = __half2float(h.y);
  acc[0] = fmaf(s0, to_float(d[0]), acc[0]);
  acc[1] = fmaf(s1, to_float(d[1]), acc[1]);
  acc[2] = fmaf(s0, to_float(d[2]), acc[2]);
  acc[3] = fmaf(s1, to_float(d[3]), acc[3]);
}

// Add the term of the offsets for 16 tokens and the 8 outputs from first on. The sums of the activations are divided by 256.
__device__ __forceinline__ void add_shift(float (&acc)[4], const float* asum, const Args& a, int first, int g, int t) {
  const int width = (a.groups + 15) / 16 * 16;
  const uint32_t* shift = a.shift + ((int64_t)(first + g) * width) / 2 + t;
  auto pair = [&](int row, int group) {
    const float x = group < a.groups ? asum[group * 16 + row] * (1.0f / 256.0f) : 0.0f;
    const float y = group + 1 < a.groups ? asum[(group + 1) * 16 + row] * (1.0f / 256.0f) : 0.0f;
    half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<uint32_t*>(&h);
  };
  for (int k = 0; k < width; k += 16) {
    const uint32_t x[4] = {pair(g, k + 2 * t), pair(g + 8, k + 2 * t), pair(g, k + 8 + 2 * t), pair(g + 8, k + 8 + 2 * t)};
    mma_f16(acc, x, shift[k / 2], shift[k / 2 + 4]);
  }
}

// KW warps share the columns, NW tiles of 16 outputs per block, R blocks of 16 tokens.
template <int KW, int NW, int R>
__global__ void gemm_small(const Args a) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int g = lane / 4, t = lane % 4;
  const int part = warp % KW, nw = warp / KW;
  const int tile = blockIdx.x * NW + nw;
  __shared__ float shared[KW > 1 ? KW * NW : 1][32 * 8 * R];
  float acc[R][2][4];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[r][i / 4][i % 4] = 0.0f;
  const bool exists = tile * OUT < a.outputs;
  if (exists) {
    const int begin = a.groups * part / KW, end = a.groups * (part + 1) / KW;
    const uint4* w = a.w + ((int64_t)tile * a.groups + begin) * (CHUNKS * 32) + lane;
    const uint2* scale = a.scale + ((int64_t)tile * a.groups + begin) * 4 + t;
    const int columns = a.groups * (GROUP / 32);
    // The weights are read AHEAD chunks before they are needed, in a ring of registers.
    uint4 ring[AHEAD];
    uint2 next_scale;
    if (begin < end) {
#pragma unroll
      for (int c = 0; c < AHEAD; ++c) ring[c] = w[32 * c];
      next_scale = scale[0];
    }
    for (int i = begin; i < end; ++i) {
      const uint2 m = next_scale;
      const bool more = i + 1 < end;
      if (more) next_scale = scale[4 * (i + 1 - begin)];
      int d[R][2][4];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) d[r][j / 4][j % 4] = 0;
      const uint4* x = a.a + (int64_t)i * (GROUP / 32) * 32 + lane;
#pragma unroll
      for (int c = 0; c < CHUNKS; ++c) {
        const uint4 v = ring[c % AHEAD];
        if (c + AHEAD < CHUNKS || more) ring[c % AHEAD] = w[32 * (c + AHEAD)];
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const uint4 x0 = x[(int64_t)r * columns * 32 + 64 * c], x1 = x[(int64_t)r * columns * 32 + 64 * c + 32];
          mma(d[r][0], x0, v.x);
          mma(d[r][1], x0, v.y);
          mma(d[r][0], x1, v.z);
          mma(d[r][1], x1, v.w);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        add_group(acc[r][0], d[r][0], m.x);
        add_group(acc[r][1], d[r][1], m.y);
      }
      w += CHUNKS * 32;
    }
  }
  if (KW > 1) {
#pragma unroll
    for (int i = 0; i < 8 * R; ++i) shared[warp][32 * i + lane] = acc[i / 8][(i / 4) % 2][i % 4];
    __syncthreads();
    if (part != 0) return;
#pragma unroll
    for (int p = 1; p < KW; ++p)
#pragma unroll
      for (int i = 0; i < 8 * R; ++i) acc[i / 8][(i / 4) % 2][i % 4] += shared[warp + p][32 * i + lane];
  }
  if (!exists) return;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    add_shift(acc[r][0], a.asum + r * a.groups * 16, a, tile * OUT, g, t);
    add_shift(acc[r][1], a.asum + r * a.groups * 16, a, tile * OUT + 8, g, t);
#pragma unroll
    for (int half_ = 0; half_ < 2; ++half_) {
      const int token = 16 * r + g + 8 * half_;
      if (token < a.tokens) {
        const float sa = a.sa[token] * (1.0f / 16.0f);
        uint32_t* out = a.out + ((int64_t)token * a.outputs + tile * OUT) / 2 + t;
        out[0] = bf16x2(acc[r][0][2 * half_] * sa, acc[r][0][2 * half_ + 1] * sa);
        out[4] = bf16x2(acc[r][1][2 * half_] * sa, acc[r][1][2 * half_ + 1] * sa);
      }
    }
  }
}

// W warps with 16 tokens each, NT tiles of 16 outputs per block
template <int W, int NT>
__global__ void gemm_large(const Args a) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int g = lane / 4, t = lane % 4;
  const int row = blockIdx.x * W + warp;
  if (row * 16 >= a.tokens) return;
  const int first = blockIdx.y * NT;
  const int tiles = min(NT, a.outputs / OUT - first);
  float acc[NT][2][4];
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[n][i / 4][i % 4] = 0.0f;
  const uint4* x = a.a + (int64_t)row * a.groups * (GROUP / 32) * 32 + lane;
  const uint4* w = a.w + (int64_t)first * a.groups * (CHUNKS * 32) + lane;
  const uint2* scale = a.scale + (int64_t)first * a.groups * 4 + t;
  const int64_t w_stride = (int64_t)a.groups * (CHUNKS * 32), s_stride = (int64_t)a.groups * 4;
  for (int i = 0; i < a.groups; ++i) {
    int d[NT][2][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int j = 0; j < 8; ++j) d[n][j / 4][j % 4] = 0;
    // The lanes of a warp prefetch the scales of the next group, 512 bytes of the activations, and together with the other
    // warps those of the weights.
#pragma unroll
    for (int n = warp; n < NT; n += W) {
      if (n < tiles) prefetch(scale + n * s_stride + 4);
    }
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
      prefetch(x + 64 * (c + FAR));
      prefetch(x + 64 * (c + FAR) + 32);
#pragma unroll
      for (int n = 0; n < NT; n += W) {
        if (n + warp < tiles) prefetch(w + (n + warp) * w_stride + 32 * (c + FAR));
      }
      const uint4 x0 = x[64 * c], x1 = x[64 * c + 32];
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if (n < tiles) {
          const uint4 v = w[n * w_stride + 32 * c];
          mma(d[n][0], x0, v.x);
          mma(d[n][1], x0, v.y);
          mma(d[n][0], x1, v.z);
          mma(d[n][1], x1, v.w);
        }
      }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      if (n < tiles) {
        const uint2 m = scale[n * s_stride];
        add_group(acc[n][0], d[n][0], m.x);
        add_group(acc[n][1], d[n][1], m.y);
      }
    }
    x += (GROUP / 32) * 32;
    w += CHUNKS * 32;
    scale += 4;
  }
  const float* asum = a.asum + (int64_t)row * a.groups * 16;
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    if (n < tiles) {
      add_shift(acc[n][0], asum, a, (first + n) * OUT, g, t);
      add_shift(acc[n][1], asum, a, (first + n) * OUT + 8, g, t);
    }
  }
#pragma unroll
  for (int half_ = 0; half_ < 2; ++half_) {
    const int token = 16 * row + g + 8 * half_;
    if (token < a.tokens) {
      const float sa = a.sa[token] * (1.0f / 16.0f);
      uint32_t* out = a.out + ((int64_t)token * a.outputs + first * OUT) / 2 + t;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if (n < tiles) {
          out[8 * n] = bf16x2(acc[n][0][2 * half_] * sa, acc[n][0][2 * half_ + 1] * sa);
          out[8 * n + 4] = bf16x2(acc[n][1][2 * half_] * sa, acc[n][1][2 * half_ + 1] * sa);
        }
      }
    }
  }
}

// One block per token: scale = fp16(max(amax / 127, 2^-24)), q = round(x / scale), ties to even. For steps of few tokens, the
// latency of this small kernel counts (210 launches per step), so it has many threads and only two barriers.
template <int THREADS>
__global__ void quantize_kernel(const uint2* __restrict__ x, uint32_t* __restrict__ q, float* __restrict__ sa,
                                float* __restrict__ asum, int groups) {
  constexpr int MOST = 9216 / THREADS;  // iterations over the columns, up to 4 x 9216 = 36864 (the drafter's widest layer: 33280)
  const int token = blockIdx.x, id = threadIdx.x, warp = id / 32;
  const int columns = groups * GROUP;
  const uint2* row = x + (int64_t)token * (columns / 4);
  uint2 values[MOST];
  float top = 0.0f;
#pragma unroll
  for (int n = 0; n < MOST; ++n) {
    if (id + n * THREADS < columns / 4) values[n] = row[id + n * THREADS];
  }
#pragma unroll
  for (int n = 0; n < MOST; ++n) {
    if (id + n * THREADS < columns / 4) {
      const uint2 v = values[n];
      top = fmaxf(top, fmaxf(fmaxf(fabsf(__uint_as_float(v.x << 16)), fabsf(__uint_as_float(v.x & 0xFFFF0000u))),
                             fmaxf(fabsf(__uint_as_float(v.y << 16)), fabsf(__uint_as_float(v.y & 0xFFFF0000u)))));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, o));
  __shared__ float tops[THREADS / 32];
  if (id % 32 == 0) tops[warp] = top;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < THREADS / 32; ++i) top = fmaxf(top, tops[i]);
  const float scale = __half2float(__float2half_rn(fmaxf(top / 127.0f, 5.9604644775390625e-08f)));
  const float inv = 1.0f / scale;
  if (id == 0) sa[token] = scale;
  // A thread has 4 columns per iteration, so a group of 256 columns is in the 64 threads of 2 warps.
  __shared__ int halves[MOST][THREADS / 32];
  const int g = token % 8, hi = (token / 8) % 2;
  uint32_t* block = q + (int64_t)(token / 16) * columns * 4;
#pragma unroll
  for (int n = 0; n < MOST; ++n) {
    const int i = id + n * THREADS;
    if (i < columns / 4) {
      const uint2 v = values[n];
      const float f[4] = {__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xFFFF0000u), __uint_as_float(v.y << 16),
                          __uint_as_float(v.y & 0xFFFF0000u)};
      uint32_t word = 0;
      int sum = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int code = (int)rintf(fminf(fmaxf(f[j] * inv, -127.0f), 127.0f));
        word |= ((uint32_t)code & 0xFFu) << (8 * j);
        sum += code;
      }
      // Columns 4 i to 4 i + 3: the step i / 8, the half (i / 4) % 2 of its 32 columns, and the lane's t = i % 4
      block[(i / 8) * 128 + (4 * g + i % 4) * 4 + 2 * ((i / 4) % 2) + hi] = word;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
      if (id % 32 == 0) halves[n][warp] = sum;
    }
  }
  __syncthreads();
  if (id % 64 == 0) {
#pragma unroll
    for (int n = 0; n < MOST; ++n) {
      const int group = (id + n * THREADS) / 64;
      if (group < groups) {
        asum[((int64_t)(token / 16) * groups + group) * 16 + token % 16] = (float)(halves[n][warp] + halves[n][warp + 1]);
      }
    }
  }
}

template <int R>
void launch_small(const Args& a, cudaStream_t stream) {
  // All blocks of a layer have to fit on the GPU at once (64 registers or less per thread for 4 blocks of 256 threads per
  // SM), as the few blocks of a second round would not use the bandwidth. With few outputs, warps share the columns.
  const int tiles = a.outputs / OUT;
  if (tiles >= 2000) {
    gemm_small<1, 8, R><<<(tiles + 7) / 8, 256, 0, stream>>>(a);
  } else {
    gemm_small<4, 2, R><<<(tiles + 1) / 2, 256, 0, stream>>>(a);
  }
}

}  // namespace

extern "C" {

// x [tokens, 256 groups] bf16 -> q [(tokens + 15) / 16 * 16, 256 groups] int8, sa [tokens], asum [(tokens + 15) / 16 * 16, groups]
int muse_quantize(const void* x, void* q, void* sa, void* asum, int tokens, int groups, void* stream) {
  const auto kernel = tokens <= 32 ? quantize_kernel<1024> : quantize_kernel<512>;
  kernel<<<tokens, tokens <= 32 ? 1024 : 512, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint2*>(x), static_cast<uint32_t*>(q), static_cast<float*>(sa), static_cast<float*>(asum), groups);
  return (int)cudaGetLastError();
}

int muse_gemm(const void* q, const void* sa, const void* asum, const void* w, const void* scale, const void* shift,
              void* out, int tokens, int outputs, int groups, void* stream_) {
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_);
  const Args a{static_cast<const uint4*>(q), static_cast<const float*>(sa), static_cast<const float*>(asum),
               static_cast<const uint4*>(w), static_cast<const uint2*>(scale), static_cast<const uint32_t*>(shift),
               static_cast<uint32_t*>(out), tokens, outputs, groups};
  if (tokens <= 16) {
    launch_small<1>(a, stream);
  } else if (tokens <= 32) {
    launch_small<2>(a, stream);
  } else {
    // Larger blocks need the registers of two, which costs more than their lower traffic to the L2 cache saves. Under this
    // load, the RTX 3090 is at its power limit and runs at ~1470 instead of ~1900 MHz.
    gemm_large<4, 8><<<dim3((tokens + 63) / 64, (outputs / OUT + 7) / 8), 128, 0, stream>>>(a);
  }
  const cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess) std::fprintf(stderr, "gemm_q4: %s\n", cudaGetErrorString(error));
  return (int)error;
}

}  // extern "C"
