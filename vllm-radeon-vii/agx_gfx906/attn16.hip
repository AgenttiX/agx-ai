// Causal attention of prompt chunks over vLLM's paged FP16 KV cache for gfx906 (Radeon VII, MI50, MI60), for heads of
// 128 (Qwen3-Embedding-4B: 32 query heads for 8 KV heads), any number of sequences per launch. Triton's unified kernel
// ran it at ~4 TFLOPS (~15 % of v_dot2_f32_f16's peak); this is attn.hip's prefill kernel for FP16 values:
//
// A wave holds 64 query rows, one per lane (64 / G tokens of the G query heads of a KV head), and the keys are broadcast
// from scalar registers (s_load), so that no product is summed over the lanes. A workgroup of W
// waves computes these 64 rows over tiles of TK keys: Q K^T with TK / W keys per wave (v_dot2_f32_f16, FP32 sums), the
// softmax online in FP32 (exp2), and P V with D / W columns per wave. As in Triton's kernel, P is rounded to FP16 for
// P V and summed in FP32 for the denominator. P V needs the values of two keys per word: vt_kernel first writes the V of
// the step's blocks as [block][KV head][column][key pairs] into a mirror of the cache's blocks (one per GPU, shared by
// all layers: each layer writes the blocks that it reads, right before it reads them). It also copies K into a mirror
// with the keys of a head side by side, [block][KV head][key][column]: in vLLM's cache, the keys of a head are 4 KiB
// apart (K and V of 8 heads per token), and Q K^T straight from it took 25 instead of 19 ms for 2048 tokens after 6000
// (the same with K and V in separate tensors of these strides; with 4 KiB + 512 bytes, 19 ms).
#include <hip/hip_runtime.h>
#include <cstdint>
typedef uint32_t u32x4 __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8), aligned(4)));
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 h4 __attribute__((ext_vector_type(4), aligned(8)));
#define CONST_AS __attribute__((address_space(4)))
#define FI __device__ __forceinline__
template <class T> FI const CONST_AS T* cptr(const void* p) { return (const CONST_AS T*)(uintptr_t)p; }
FI int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }
FI float dot2(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), c, false);
}
#define KEEP_ORDER(v) asm volatile("" : "+v"(v))

struct Args {
  const _Float16* q; int64_t q_t, q_h;
  const _Float16* kc; const _Float16* vc; int64_t st_b, st_s, st_h;  // strides of the cache in elements
  const int* bt; int64_t bt_s;  // block table [seqs][bt_s]
  const int* seqk; const int* cuq;  // [seqs] key lengths, [seqs + 1] query offsets
  _Float16* out; int64_t o_t, o_h;
  uint32_t* vt;  // [blocks][Hk][D][bs / 2]: V in words of two keys
  _Float16* kt;  // [blocks][Hk][bs][D]: K, the keys of a head side by side
  int seqs, Hq, Hk, G, bs, blocks_per_seq;
  float scale_log2;
};
constexpr int D = 128, DW = D / 2;  // head size, words per row
#ifndef W_
#define W_ 8
#endif
#ifndef TK_
#define TK_ 32
#endif
#ifndef WPE_
#define WPE_ 4
#endif
#ifndef KB_
#define KB_ 4
#endif
constexpr int W = W_, TK = TK_, KB = KB_;  // waves, keys per tile, keys per batch of Q K^T
constexpr int KW = TK / W, CW = D / W;     // keys and columns per wave
static_assert(KW % KB == 0 && TK % 32 == 0, "tiles");

// Block bi of sequence blockIdx.y (all KV heads): the values in words of two keys (keys past the end: 0), and the keys
// with those of a head side by side.
__global__ __launch_bounds__(256) void vt_kernel(Args a) {
  const int s = blockIdx.y, bi = blockIdx.x;
  const int ctx = cptr<int>(a.seqk)[s];
  const int n = min(a.bs, ctx - bi * a.bs);  // keys of this block
  if (n <= 0) return;
  const int blk = cptr<int>(a.bt + s * a.bt_s)[bi], hb = a.bs / 2;
  const _Float16* v = a.vc + (int64_t)blk * a.st_b;
  uint32_t* o = a.vt + (int64_t)blk * a.Hk * D * hb;
  // K: 16 bytes per thread and step, kt[((blk * Hk + kvh) * bs + j) * D + 8 * c]
  for (int e = threadIdx.x; e < a.Hk * n * (D / 8); e += 256) {  // in the cache's order: a token's heads together
    const int c = e % (D / 8), kvh = (e / (D / 8)) % a.Hk, j = e / ((D / 8) * a.Hk);
    *reinterpret_cast<u32x4*>(a.kt + (((int64_t)blk * a.Hk + kvh) * a.bs + j) * D + 8 * c) =
        *reinterpret_cast<const u32x4*>(a.kc + (int64_t)blk * a.st_b + j * a.st_s + kvh * a.st_h + 8 * c);
  }
  // thread: one column pair of a KV head and a key pair; o[(kvh * D + c) * hb + i]
  for (int e = threadIdx.x; e < a.Hk * (D / 2) * hb; e += 256) {
    const int i = e % hb, cp = (e / hb) % (D / 2), kvh = e / (hb * (D / 2));
    const int j0 = 2 * i, j1 = 2 * i + 1;
    const h2 zero = {0, 0};
    const h2 x0 = j0 < n ? *reinterpret_cast<const h2*>(v + j0 * a.st_s + kvh * a.st_h + 2 * cp) : zero;
    const h2 x1 = j1 < n ? *reinterpret_cast<const h2*>(v + j1 * a.st_s + kvh * a.st_h + 2 * cp) : zero;
    const h2 c0 = {x0.x, x1.x}, c1 = {x0.y, x1.y};
    o[(kvh * D + 2 * cp) * hb + i] = __builtin_bit_cast(uint32_t, c0);
    o[(kvh * D + 2 * cp + 1) * hb + i] = __builtin_bit_cast(uint32_t, c1);
  }
}

template <int BS> __global__ __attribute__((amdgpu_flat_work_group_size(64 * W, 64 * W), amdgpu_waves_per_eu(WPE_, WPE_)))
void attn16_kernel(Args a) {
  __shared__ uint32_t Qs[DW][64];
  __shared__ uint32_t Ps[TK / 2][64];
  __shared__ float red[2][W][64];
  const int r = threadIdx.x & 63, w = uni(threadIdx.x >> 6), kvh = blockIdx.y, G = a.G, BQ = 64 / G;
  // The sequence of this query block: the largest s with cuq[s] / BQ + s <= blockIdx.x (as Triton's find_seq_idx)
  const CONST_AS int* cuq = cptr<int>(a.cuq);
  int lo = 0, hi = a.seqs;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (cuq[mid] / BQ + mid <= (int)blockIdx.x) lo = mid; else hi = mid - 1;
  }
  const int s = lo, q0 = cuq[s], qlen = cuq[s + 1] - q0;
  const int tok0 = ((int)blockIdx.x - (q0 / BQ + s)) * BQ;
  if (tok0 >= qlen) return;
  const int ctx = cptr<int>(a.seqk)[s];
  const int tok = tok0 + r / G, hq = kvh * G + r % G;
  const bool valid = tok < qlen;
  const int pos0 = ctx - qlen + tok0, posr = pos0 + r / G;
  const int pos_last = pos0 + min(BQ, qlen - tok0) - 1;
  // Q: each wave copies 1/W of the words of every row
  {
    const _Float16* qp = a.q + (int64_t)(q0 + tok) * a.q_t + hq * a.q_h + w * (2 * DW / W);
#pragma unroll
    for (int i = 0; i < DW / W; i += 2) {
      const h4 x = valid ? *reinterpret_cast<const h4*>(qp + 2 * i) : h4{0, 0, 0, 0};
      const h2 x0 = {x[0], x[1]}, x1 = {x[2], x[3]};
      Qs[w * (DW / W) + i][r] = __builtin_bit_cast(uint32_t, x0);
      Qs[w * (DW / W) + i + 1][r] = __builtin_bit_cast(uint32_t, x1);
    }
  }
  __syncthreads();
  float acc[CW];
#pragma unroll
  for (int i = 0; i < CW; i++) acc[i] = 0;
  float m = -INFINITY, L = 0;
  const CONST_AS int* bt = cptr<int>(a.bt + s * a.bt_s);
  for (int t = 0; t <= pos_last / TK; t++) {
    const int kb = t * TK + w * KW;
    float sv[KW], mt = -INFINITY;
    for (int b = 0; b < KW; b += KB) {
      const int j0 = kb + b;  // KB keys in one block (KB divides BS)
      const _Float16* k0 = a.kt + (((int64_t)(j0 < ctx ? bt[j0 / BS] : 0) * a.Hk + kvh) * BS + j0 % BS) * D;
      const CONST_AS u32x4* kp[KB];
#pragma unroll
      for (int n = 0; n < KB; n++) kp[n] = cptr<u32x4>(k0 + n * D);
      float si[KB];
#pragma unroll
      for (int n = 0; n < KB; n++) si[n] = 0;
      for (int d = 0; d < DW / 4; d++) {
        uint32_t qw[4];
#pragma unroll
        for (int i = 0; i < 4; i++) qw[i] = Qs[4 * d + i][r];
#pragma unroll
        for (int n = 0; n < KB; n++) {
          const u32x4 k = kp[n][d];
#pragma unroll
          for (int i = 0; i < 4; i++) si[n] = dot2(qw[i], k[i], si[n]);
        }
      }
#pragma unroll
      for (int n = 0; n < KB; n++) {
        const int j = j0 + n;
        const float v = j > posr ? -INFINITY : si[n] * a.scale_log2;
        sv[b + n] = v; mt = fmaxf(mt, v);
        KEEP_ORDER(mt);
      }
    }
    red[0][w][r] = mt;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < W; i++) mt = fmaxf(mt, red[0][i][r]);
    const bool any = mt > -INFINITY;
    const float mtf = any ? mt : 0.0f;
    float l = 0;
#pragma unroll
    for (int g = 0; g < KW / 2; g++) {
      const float p0 = __builtin_amdgcn_exp2f(sv[2 * g] - mtf), p1 = __builtin_amdgcn_exp2f(sv[2 * g + 1] - mtf);
      l += p0 + p1;
      const h2 x = {(_Float16)p0, (_Float16)p1};
      Ps[w * (KW / 2) + g][r] = __builtin_bit_cast(uint32_t, x);
    }
    red[1][w][r] = l;
    __syncthreads();
    l = 0;
#pragma unroll
    for (int i = 0; i < W; i++) l += red[1][i][r];
    const float mn = fmaxf(m, mt);
    const float al = any ? __builtin_amdgcn_exp2f(m - mn) : 1.0f, be = any ? __builtin_amdgcn_exp2f(mtf - mn) : 0.0f;
    L = L * al + l * be;
    m = mn;
#pragma unroll
    for (int c = 0; c < CW; c++) acc[c] *= al;
    // P V: the blocks of the tile, the wave's columns
#pragma unroll
    for (int bi = 0; bi < TK / BS; bi++) {
      const int j0 = t * TK + bi * BS;
      if (j0 > pos_last) break;
      const int blk = j0 < ctx ? bt[j0 / BS] : 0;
      uint32_t pw[BS / 2];
#pragma unroll
      for (int i = 0; i < BS / 2; i++) pw[i] = Ps[bi * (BS / 2) + i][r];
      const CONST_AS u32x8* vp = cptr<u32x8>(a.vt + ((int64_t)(blk * a.Hk + kvh) * D + w * CW) * (BS / 2));
#pragma unroll
      for (int c = 0; c < CW; c++) {
        float o = 0;
#pragma unroll
        for (int h = 0; h < BS / 16; h++) {
          const u32x8 v = vp[c * (BS / 16) + h];
#pragma unroll
          for (int i = 0; i < 8; i++) o = dot2(pw[8 * h + i], v[i], o);
        }
        acc[c] += o * be;
        KEEP_ORDER(acc[c]);
      }
    }
    __syncthreads();
  }
  if (!valid) return;
  const float inv = L > 0 ? 1.0f / L : 0.0f;
  _Float16* op = a.out + (int64_t)(q0 + tok) * a.o_t + hq * a.o_h + w * CW;
#pragma unroll
  for (int c = 0; c < CW; c += 4)
    *reinterpret_cast<h4*>(op + c) = h4{(_Float16)(acc[c] * inv), (_Float16)(acc[c + 1] * inv),
                                        (_Float16)(acc[c + 2] * inv), (_Float16)(acc[c + 3] * inv)};
}

// num_q_blocks: an upper bound of the query blocks (tokens / (64 / G) + sequences); the kernels read the lengths from
// the device.
extern "C" int agx_attn16_prefill(const Args* p, int num_q_blocks, hipStream_t st) {
  const Args a = *p;
  if (a.G < 1 || 64 % a.G || a.Hq != a.Hk * a.G) return -1;
  vt_kernel<<<dim3(a.blocks_per_seq, a.seqs), 256, 0, st>>>(a);
  switch (a.bs) {
    case 16: attn16_kernel<16><<<dim3(num_q_blocks, a.Hk), 64 * W, 0, st>>>(a); break;
    case 32: attn16_kernel<32><<<dim3(num_q_blocks, a.Hk), 64 * W, 0, st>>>(a); break;
    default: return -1;
  }
  return hipGetLastError();
}
