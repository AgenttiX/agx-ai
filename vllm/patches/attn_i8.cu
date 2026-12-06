// Paged attention over vLLM's int8 per-token-head KV cache on CUDA cores, for GPUs whose tensor cores are missing or
// slow (e.g. the NVIDIA T550, TU117, sm_75), where Triton's tl.dot (mma.sync) runs at a fraction of the FP16 rate.
//
// Q is quantized per row to int8, so that Q K^T are int8 dot products (dp4a) with the int8 K cache; the softmax is
// online (flash attention), and P V is accumulated in FP32 from the dequantized int8 V cache (in the general variant,
// in FP16 per tile of keys, see below). Each block computes
// ROWS query rows (BQ tokens x the G query heads of one KV head) over a range of keys. For decoding (few query tokens),
// the keys are split into NSEG segments whose partial results are combined by a second kernel (flash decoding), so
// that a single sequence still fills the GPU; the segment count depends only on the shapes (doubled for the few
// blocks of single-token steps with full attention, see attn_i8()), so the launch works with CUDA graphs.
//
// Two variants: the general one (32 or 64 rows, tiles of 32 keys, one block per SM) and one for decoding single tokens
// (8 rows: one token's query heads, tiles of 16 keys), used when a tile of 8 rows holds all query rows of a sequence.
// The latter fits twice on an SM, so that one block's loads overlap the other's computation (with one block per SM,
// the time was the sum of both), and its P V splits the keys instead of the rows between the threads, so that each V
// value is dequantized once, not once per row group: 1.3-1.8 times as fast for Gemma 4 26B-A4B's full-attention
// layers (2k-64k tokens) and 2.5 times for its sliding-window layers on the T550. The K and V rows are loaded past L1
// (__ldcg), as each is read once.
//
// The general variant (prefill) holds each thread's K words in registers for all of its query rows, so that each K
// word is read from shared memory once per tile, computes P V with half2 FMAs (twice the FP32 rate on Turing) on V as
// exact FP16 integers with the V scale folded into P, summed in FP16 within a tile of 32 keys and in FP32 across
// tiles, and loads K and V with 8-byte loads in vLLM's row layout: 1.4 times as fast for a 2048-token prefill chunk
// of Gemma 4 26B-A4B's full-attention layers on the T550, with the same error against an FP32 reference (~1 %, from
// the int8 Q).
//
// On Turing (2026-12-03), P V of the general variant uses dp4a instead (4 multiply-adds per instruction instead of 2):
// P per row and tile of 32 keys as uint8 (with the V scale folded in, scaled to the row's maximum in the tile), each
// thread's V columns transposed in registers to words of 4 keys (byte permutes), and int32 sums per tile; the
// threads hold two groups of 4 columns (c0 and D / 2 + c0), so that a warp reads consecutive words of a V row. With the
// dot products of Q K^T converted to float without I2F (quarter rate): 1.26-1.37 times as fast for the prefill of
// Gemma 4 E2B, E4B and 26B-A4B (head sizes 512 and 256, 2k-64k tokens), with the same error against an FP32 reference
// (0.0113 vs. 0.0112 relative). Loading, the softmax and the barriers still take ~40 % of the time (one block per SM,
// whose phases do not overlap), Q K^T ~35 % and P V ~25 %.
//
// Since 2026-12-05: a decoding variant of 16 rows (4 columns per thread) for multi-token decoding steps with head size
// 256, such as verifying 2 drafted tokens (MTP) in Gemma 4 E4B's sliding-window layers (12 rows): 1.6-1.9 times as fast
// as the general variant, which computed Q K^T for all 32 or 64 rows. The general variant now skips Q K^T for the
// rows past the valid ones (the last tile of a prompt, multi-token decoding steps): 1.09-1.13 times as fast for that
// verification in E4B's global layers (head size 512, 16k-64k tokens). Tried and dropped: the online softmax in the
// warps that computed Q K^T (each holds whole rows of a tile, one key per lane), without the round trip of S through
// shared memory and one barrier per tile: prefill 5-18 % slower.
//
// Also since 2026-12-05: the K/V tile loads of the general variant with two block-table lookups per tile (a tile of 32
// keys spans at most two blocks of 16 tokens or more) and 32-bit row offsets, instead of a lookup, a division and
// 64-bit products per load: 1.17-1.22 times as fast for the prefill of the full-attention layers (E2B, E4B, 26B-A4B,
// 4k-64k tokens) and 1.17-1.19 times for E4B's and E2B's multi-token decoding steps at 64k tokens. Timing the kernel
// with parts disabled had shown the loads, Q K^T and P V adding up without overlap (one block per SM), the loads the
// largest part. Not faster: a table of the next tile's row offsets in shared memory (1.08-1.10 times), Q K^T of
// partial tiles split over the columns between the warps (with float atomics on shared memory: 0.84-0.89 times), the
// general variant at two blocks per SM for decoding steps (0.5-1.0 times), and a one-block fast path for the decode
// variant's loads (0.8-1.2 times).
//
// Since 2026-12-06: Q K^T of the general variant with two keys per thread on sm_70+, so that each Q word read from
// shared memory serves both: 1.02-1.06 times as fast for the full-attention layers' prefill, 1.10 times for the
// sliding-window layers'. Loading Q K^T's operands was therefore not its limit; unrolling it further did not help.
//
// On Pascal (48 KiB of shared memory per block, 96 KiB per SM), the general variant is compiled for two blocks per SM
// (at most 128 registers per thread, no spills): with one block of 8 warps per SM, the three barriers per tile left
// the SM idle. 1.3 times as fast on the MX150 for Gemma 4 E2B's prefill chunks of 512 tokens, at 4k-32k tokens of
// context (head size 512) and for the sliding-window layers (head size 256). P V with dp4a on uint8 P (with the V
// scale folded in, a scale per row and tile) was not faster: the kernel is limited by the shared-memory loads of Q K^T
// and the K/V tile loads (each block of 4 tokens reads all keys), not by the FP32 FMAs of P V.
#include <cuda_fp16.h>
#include <type_traits>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

constexpr int THREADS = 256;

// Pascal (sm_6x) runs FP16 arithmetic at a fraction of the FP32 rate (1/64 on the GeForce GP10x GPUs, e.g. the MX150),
// so the general variant computes P V in FP32 there instead of with half2 FMAs.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
constexpr bool HALF2_PV = false;
#else
constexpr bool HALF2_PV = true;
#endif
// P V of the general variant with dp4a on Turing (see the top of the file); -DPV_DP4A=0 for the half2 FMAs.
#ifndef PV_DP4A
#define PV_DP4A 1
#endif
constexpr bool PVD = HALF2_PV && PV_DP4A;

__device__ __forceinline__ int dp4a(int a, int b, int c) { return __dp4a(a, b, c); }
// d as a float without I2F (quarter rate on Turing and Pascal): 2^23 + 2^22 + d as a float, exact for |d| < 2^22
// (8 dp4a of int8 values: at most 8 * 4 * 127 * 128 = 520192).
__device__ __forceinline__ float i2f(int d) { return __int_as_float(d + 0x4B400000) - 12582912.0f; }
// unsigned bytes of a times signed bytes of b, plus c
__device__ __forceinline__ int dp4a_us(unsigned a, int b, int c) {
  int d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

struct Params {
  const half* q; int64_t q_st_t, q_st_h;
  const int8_t* kc; const int8_t* vc; int64_t kc_st_b, kc_st_s, kc_st_h, vc_st_b, vc_st_s, vc_st_h;
  const float* ksc; const float* vsc; int64_t ks_st_b, ks_st_s, ks_st_h, vs_st_b, vs_st_s, vs_st_h;
  const int* block_table; int64_t bt_st;
  const int* cu_q; const int* seqused_k; int num_seqs;
  half* out; int64_t o_st_t, o_st_h;
  float* part_o; float* part_ml; int nseg; int num_q_heads;
  float scale_log2; int window_left; int G; int block_size;
};

__host__ __device__ constexpr int cmin(int a, int b) { return a < b ? a : b; }

// KS (key split, the decode variant): each thread accumulates all ROWS rows for its 8 columns over every RSTEP-th key
// of a tile, and the RSTEP partial sums are added at the end. Otherwise each thread takes every RSTEP-th row.
template <int D, int ROWS, int BN, bool KS, bool WIDE, int MINB, int CPT>
__global__ void __launch_bounds__(THREADS, MINB) attn_kernel(const Params p) {
  constexpr int DW = D / 4;                     // int32 words per row
  constexpr int CG = D / CPT;                   // column groups of CPT
  constexpr int RSTEP = THREADS / CG;           // key groups (KS) or row groups
  constexpr int NR = KS ? ROWS : ROWS / RSTEP;  // accumulator rows per thread (CPT columns each)
  static_assert(NR * CPT == 64 && (CPT == 8 || (KS && CPT == 4)), "64 accumulators per thread");
  // KS: the key groups' partial sums are added through the K/V tile buffers, RED_ROWS rows at a time.
  constexpr int RED_ROWS = cmin(ROWS, (BN * (DW + 4) * 4 + BN * D) / (D * 4));
  static_assert(!KS || ROWS % RED_ROWS == 0, "whole rounds of the key-split sums");
  extern __shared__ __align__(16) unsigned char smem[];
  int* Qs = reinterpret_cast<int*>(smem);                       // [ROWS][DW + 4]
  int* Ks = Qs + ROWS * (DW + 4);                                // [BN][DW + 4]
  int8_t* Vs = reinterpret_cast<int8_t*>(Ks + BN * (DW + 4));    // [BN][D]
  float* S = reinterpret_cast<float*>(Vs + BN * D);              // [ROWS][BN + 1]
  float* qsc = S + ROWS * (BN + 1);                              // [ROWS][D / 32]
  float* ksc = qsc + ROWS * (D / 32);                            // [BN]
  float* vsc = ksc + BN;                                         // [BN]
  float* row_m = vsc + BN;                                       // [ROWS]
  float* row_l = row_m + ROWS;                                   // [ROWS]
  float* row_a = row_l + ROWS;                                   // [ROWS]
  float* row_p = row_a + ROWS;                                   // [ROWS] scale of the uint8 P (PVD)

  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  const int G = p.G, BQ = ROWS / G;
  const int kvh = blockIdx.y, seg = blockIdx.z;

  // The sequence of this block: the first query tile of sequence s is cu_q[s] / BQ + s (an upper bound).
  int lo_s = 0, hi_s = p.num_seqs - 1;
  while (lo_s < hi_s) {
    const int mid = (lo_s + hi_s + 1) / 2;
    if (p.cu_q[mid] / BQ + mid <= (int)blockIdx.x) lo_s = mid; else hi_s = mid - 1;
  }
  const int s = lo_s;
  const int q0 = p.cu_q[s], qlen = p.cu_q[s + 1] - q0;
  const int q_local = ((int)blockIdx.x - (q0 / BQ + s)) * BQ;
  if (q_local >= qlen) return;
  const int ctx = p.seqused_k[s];
  const int pos0 = ctx - qlen + q_local;                 // position of the first query token of the tile
  const int ntok = min(BQ, qlen - q_local);
  const int valid_rows = ntok * G;
  const int pos_last = pos0 + ntok - 1;
  int k_lo = p.window_left >= 0 ? max(0, pos0 - p.window_left) : 0;
  int k_hi = pos_last + 1;
  // This segment's keys, in whole tiles.
  const int span = k_hi - k_lo;
  const int seg_len = ((span + p.nseg - 1) / p.nseg + BN - 1) / BN * BN;
  const int s_lo = k_lo + seg * seg_len, s_hi = min(k_hi, s_lo + seg_len);

  // Q rows -> int8 with a scale per row (one warp per row).
  for (int r = warp; r < ROWS; r += THREADS / 32) {
    const int ti = r / G, hq = kvh * G + r % G;
    // Block i of 32 values is element lane + 32 * i of each lane: one int8 scale per block (like llama.cpp's q8_1).
    const half* qp = p.q + (int64_t)(q0 + q_local + ti) * p.q_st_t + (int64_t)hq * p.q_st_h;
    int8_t* qrow = reinterpret_cast<int8_t*>(Qs + r * (DW + 4));
#pragma unroll
    for (int i = 0; i < D / 32; i++) {
      const float v = r < valid_rows ? __half2float(qp[lane + 32 * i]) : 0.0f;
      float amax = fabsf(v);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
      qrow[lane + 32 * i] = (int8_t)__float2int_rn(amax > 0.0f ? v * (127.0f / amax) : 0.0f);
      if (lane == 0) qsc[r * (D / 32) + i] = amax / 127.0f * p.scale_log2;
    }
    if (lane == 0) {
      row_m[r] = -INFINITY;
      row_l[r] = 0.0f;
    }
  }

  float acc[NR][CPT];
#pragma unroll
  for (int i = 0; i < NR; i++)
#pragma unroll
    for (int c = 0; c < CPT; c++) acc[i][c] = 0.0f;
  const int dcol = (tid % CG) * CPT;
  const int rgrp = tid / CG;
  constexpr bool PVG = PVD && !KS && BN % 32 == 0;
  const int c0 = (tid % CG) * 4;
  auto col_of = [&](int c) { return PVG ? (c < 4 ? c0 + c : D / 2 + c0 + c - 4) : dcol + c; };
  // Accumulator row i of this thread.
  auto row_of = [&](int i) { return KS ? i : rgrp + RSTEP * i; };
  const int* bt = p.block_table + (int64_t)s * p.bt_st;

  // K and V tiles: BN rows of D bytes each. vLLM stores each head's scale right after its D values (rows of D + 4
  // bytes, K and V interleaved), so rows are only 4-byte aligned: 4-byte loads, consecutive threads in one row. The
  // next tile is loaded into registers while the current one is computed (software pipelining).
  constexpr int LPT = BN * DW / THREADS;  // words per thread and tile
  static_assert(LPT * THREADS == BN * DW, "whole words per thread");
  int kreg[LPT], vreg[LPT];
  // WIDE: 8-byte loads, in vLLM's layout of a head's row (K values, K scale, V values, V scale, each 4-byte aligned)
  // with 8-byte aligned K rows: K as int2 pairs, V as the int2 pairs from one word before it (the K scale) to its
  // scale, so that every load is aligned and stays within the row (checked on the host).
  constexpr int PK = DW / 2, PVR = DW / 2 + 1;
  constexpr int LK = WIDE ? BN * PK / THREADS : 1, LV = WIDE ? (BN * PVR + THREADS - 1) / THREADS : 1;
  static_assert(!WIDE || LK * THREADS == BN * PK, "whole K pairs per thread");
  int2 kw[LK], vw[LV];
  float ksreg = 0.0f, vsreg = 0.0f;
  auto load_tile = [&](int t0) {
    const int tb = t0 / p.block_size, toff = t0 - tb * p.block_size;
    const bool two_blk = toff + BN <= 2 * p.block_size && t0 + BN <= s_hi;
    if constexpr (WIDE) {
      if (two_blk) {
        // A whole tile of valid keys within at most two blocks of the cache (the usual case, with blocks of 16 tokens
        // or more): two block-table lookups per tile and 32-bit row offsets, instead of a lookup, a division and 64-bit
        // products per load. Rows below nb are in the first block. 1.2 times as fast for the prefill of the
        // full-attention layers and their multi-token decoding steps.
        const int nb = p.block_size - toff;
        const int64_t blk0 = bt[tb], blk1 = nb < BN ? bt[tb + 1] : blk0;
        const int64_t hoff = kvh * p.kc_st_h;
        const int2* kb0 = reinterpret_cast<const int2*>(p.kc + blk0 * p.kc_st_b + toff * p.kc_st_s + hoff);
        const int2* kb1 = reinterpret_cast<const int2*>(p.kc + blk1 * p.kc_st_b + hoff) - nb * (int)(p.kc_st_s / 8);
        const int2* vb0 = reinterpret_cast<const int2*>(p.vc + blk0 * p.vc_st_b + toff * p.vc_st_s + hoff - 4);
        const int2* vb1 = reinterpret_cast<const int2*>(p.vc + blk1 * p.vc_st_b + hoff - 4) - nb * (int)(p.vc_st_s / 8);
        const int kst = (int)(p.kc_st_s / 8), vst = (int)(p.vc_st_s / 8);
#pragma unroll
        for (int l = 0; l < LK; l++) {
          const int i = tid + l * THREADS, n = i / PK, pw = i % PK;
          kw[l] = __ldcg((n < nb ? kb0 : kb1) + n * kst + pw);
        }
#pragma unroll
        for (int l = 0; l < LV; l++) {
          const int i = tid + l * THREADS, n = i / PVR, pv = i % PVR;
          vw[l] = n < BN ? __ldcg((n < nb ? vb0 : vb1) + n * vst + pv) : make_int2(0, 0);
        }
      } else {
#pragma unroll
      for (int l = 0; l < LK; l++) {
        const int i = tid + l * THREADS, n = i / PK, pw = i % PK, j = t0 + n;
        kw[l] = make_int2(0, 0);
        if (j < s_hi) {
          const int64_t blk = bt[j / p.block_size], off = j % p.block_size;
          kw[l] = __ldcg(reinterpret_cast<const int2*>(p.kc + blk * p.kc_st_b + off * p.kc_st_s + kvh * p.kc_st_h) + pw);
        }
      }
#pragma unroll
      for (int l = 0; l < LV; l++) {
        const int i = tid + l * THREADS, n = i / PVR, pv = i % PVR, j = t0 + n;
        vw[l] = make_int2(0, 0);
        if (n < BN && j < s_hi) {
          const int64_t blk = bt[j / p.block_size], off = j % p.block_size;
          vw[l] = __ldcg(reinterpret_cast<const int2*>(p.vc + blk * p.vc_st_b + off * p.vc_st_s + kvh * p.vc_st_h - 4) + pv);
        }
      }
      }
    } else {
#pragma unroll
    for (int l = 0; l < LPT; l++) {
      const int i = tid + l * THREADS;
      const int n = i / DW, w = i % DW;
      const int j = t0 + n;
      kreg[l] = 0;
      vreg[l] = 0;
      if (j < s_hi) {
        const int64_t blk = bt[j / p.block_size], off = j % p.block_size;
        kreg[l] = __ldcg(reinterpret_cast<const int*>(p.kc + blk * p.kc_st_b + off * p.kc_st_s + kvh * p.kc_st_h) + w);
        vreg[l] = __ldcg(reinterpret_cast<const int*>(p.vc + blk * p.vc_st_b + off * p.vc_st_s + kvh * p.vc_st_h) + w);
      }
    }
    }
    if (tid < BN) {
      const int j = t0 + tid;
      ksreg = 0.0f;
      vsreg = 0.0f;
      if (j < s_hi) {
        const int64_t blk = bt[j / p.block_size], off = j % p.block_size;
        ksreg = __ldg(p.ksc + blk * p.ks_st_b + off * p.ks_st_s + kvh * p.ks_st_h);
        vsreg = __ldg(p.vsc + blk * p.vs_st_b + off * p.vs_st_s + kvh * p.vs_st_h);
      }
    }
  };
  // V row n of the tile, columns dcol..dcol + 7, dequantized. int8 -> float without I2F (quarter rate on Turing): the
  // byte, offset by 128, as the low mantissa bits of 2^23 (0x4B0000xx = 8388608 + xx), minus 8388608 + 128.
  auto load_v = [&](int n, float* v) {
    const float vs = vsc[n];
    if constexpr (CPT == 8) {
      const int2 raw = *reinterpret_cast<const int2*>(Vs + n * D + dcol);
      const unsigned lo = (unsigned)raw.x ^ 0x80808080u, hi = (unsigned)raw.y ^ 0x80808080u;
#pragma unroll
      for (int c = 0; c < 4; c++) {
        v[c] = (__uint_as_float(__byte_perm(lo, 0x4B000000u, c | 0x7650)) - 8388736.0f) * vs;
        v[c + 4] = (__uint_as_float(__byte_perm(hi, 0x4B000000u, c | 0x7650)) - 8388736.0f) * vs;
      }
    } else {
      const unsigned lo = *reinterpret_cast<const unsigned*>(Vs + n * D + dcol) ^ 0x80808080u;
#pragma unroll
      for (int c = 0; c < 4; c++) v[c] = (__uint_as_float(__byte_perm(lo, 0x4B000000u, c | 0x7650)) - 8388736.0f) * vs;
    }
  };
  if (s_lo < s_hi) load_tile(s_lo);

  for (int t0 = s_lo; t0 < s_hi; t0 += BN) {
    __syncthreads();  // the previous tile's K, V and P are no longer used
    if constexpr (WIDE) {
#pragma unroll
      for (int l = 0; l < LK; l++) {
        const int i = tid + l * THREADS, n = i / PK, pw = i % PK;
        *reinterpret_cast<int2*>(Ks + n * (DW + 4) + 2 * pw) = kw[l];
      }
#pragma unroll
      for (int l = 0; l < LV; l++) {
        const int i = tid + l * THREADS, n = i / PVR, pv = i % PVR;
        int* vrow = reinterpret_cast<int*>(Vs) + n * DW;
        if (n < BN) {
          if (pv > 0) vrow[2 * pv - 1] = vw[l].x;
          if (pv < PVR - 1) vrow[2 * pv] = vw[l].y;
        }
      }
    } else {
#pragma unroll
      for (int l = 0; l < LPT; l++) {
        const int i = tid + l * THREADS;
        const int n = i / DW, w = i % DW;
        Ks[n * (DW + 4) + w] = kreg[l];
        reinterpret_cast<int*>(Vs)[n * DW + w] = vreg[l];
      }
    }
    if (tid < BN) {
      ksc[tid] = ksreg;
      vsc[tid] = vsreg;
    }
    __syncthreads();
    if (t0 + BN < s_hi) load_tile(t0 + BN);  // in flight during this tile's computation
    // S = Q K^T (log2 domain), masked. General variant: each thread holds the K row chunks of NK keys in registers for
    // all RPT of its rows (the Q rows are broadcast within a warp), so each K word is read from shared memory once, not
    // RPT times, and each Q word serves NK keys. NK = 2 on sm_70+ (keys n and n + BN / 2): the global layers' prefill
    // 1.02-1.06 times and the sliding-window layers' 1.10 times as fast on the T550; Pascal keeps NK = 1 (its 128
    // registers per thread for two blocks per SM).
    if constexpr (!KS) {
      constexpr int NK = HALF2_PV ? 2 : 1, KB = BN / NK, RG = THREADS / KB, RPT = ROWS / RG;
      const int n = tid % KB, r0 = tid / KB;
      float dot[NK][RPT];
#pragma unroll
      for (int h = 0; h < NK; h++)
#pragma unroll
        for (int i = 0; i < RPT; i++) dot[h][i] = 0.0f;
      // Rows past the valid ones (the last tile of a prompt, multi-token decoding steps such as verifying 2 drafted
      // tokens: 12 of 32 rows) are skipped; the check is outside the loop when all rows are valid.
      auto qk = [&](auto partial) {
#pragma unroll 2
        for (int w = 0; w < DW; w += 8) {
          int4 b0[NK], b1[NK];
#pragma unroll
          for (int h = 0; h < NK; h++) {
            const int* krow = Ks + (n + h * KB) * (DW + 4) + w;
            b0[h] = *reinterpret_cast<const int4*>(krow);
            b1[h] = *reinterpret_cast<const int4*>(krow + 4);
          }
#pragma unroll
          for (int i = 0; i < RPT; i++) {
            const int r = r0 + RG * i;
            if constexpr (decltype(partial)::value) {
              if (r >= valid_rows) break;
            }
            const int* qrow = Qs + r * (DW + 4);
            const int4 a0 = *reinterpret_cast<const int4*>(qrow + w), a1 = *reinterpret_cast<const int4*>(qrow + w + 4);
            const float qs = qsc[r * (D / 32) + w / 8];
#pragma unroll
            for (int h = 0; h < NK; h++) {
              int d = dp4a(a0.x, b0[h].x, 0);
              d = dp4a(a0.y, b0[h].y, d); d = dp4a(a0.z, b0[h].z, d); d = dp4a(a0.w, b0[h].w, d);
              d = dp4a(a1.x, b1[h].x, d); d = dp4a(a1.y, b1[h].y, d); d = dp4a(a1.z, b1[h].z, d);
              d = dp4a(a1.w, b1[h].w, d);
              dot[h][i] = fmaf(i2f(d), qs, dot[h][i]);
            }
          }
        }
      };
      if (valid_rows >= ROWS) qk(std::false_type{});
      else qk(std::true_type{});
#pragma unroll
      for (int i = 0; i < RPT; i++) {
        const int r = r0 + RG * i;
        if (r >= valid_rows) break;
        const int pos = pos0 + r / G;
#pragma unroll
        for (int h = 0; h < NK; h++) {
          const int nn = n + h * KB, j = t0 + nn;
          const bool ok = j < s_hi && j <= pos && (p.window_left < 0 || j >= pos - p.window_left);
          S[r * (BN + 1) + nn] = ok ? dot[h][i] * ksc[nn] : -INFINITY;
        }
      }
    } else {
      const int n = tid % BN;
      const int j = t0 + n;
      const int* krow = Ks + n * (DW + 4);
      for (int r = tid / BN; r < valid_rows; r += THREADS / BN) {
        const int* qrow = Qs + r * (DW + 4);
        const float* qs = qsc + r * (D / 32);
        float dot = 0.0f;
#pragma unroll 4
        for (int w = 0; w < DW; w += 8) {
          const int4 a0 = *reinterpret_cast<const int4*>(qrow + w), a1 = *reinterpret_cast<const int4*>(qrow + w + 4);
          const int4 b0 = *reinterpret_cast<const int4*>(krow + w), b1 = *reinterpret_cast<const int4*>(krow + w + 4);
          int d = dp4a(a0.x, b0.x, 0);
          d = dp4a(a0.y, b0.y, d); d = dp4a(a0.z, b0.z, d); d = dp4a(a0.w, b0.w, d);
          d = dp4a(a1.x, b1.x, d); d = dp4a(a1.y, b1.y, d); d = dp4a(a1.z, b1.z, d); d = dp4a(a1.w, b1.w, d);
          dot = fmaf(i2f(d), qs[w / 8], dot);
        }
        const int pos = pos0 + r / G;
        const bool ok = j < s_hi && j <= pos && (p.window_left < 0 || j >= pos - p.window_left);
        S[r * (BN + 1) + n] = ok ? dot * ksc[n] : -INFINITY;
      }
    }
    __syncthreads();
    // Online softmax: TPR threads per row (a power of two of at most BN); with more threads than rows x TPR, the
    // surplus ones only take part in the shuffles.
    {
      constexpr int TPR = cmin(cmin(THREADS / ROWS, BN), 32), KPT = BN / TPR;
      const int r_raw = tid / TPR, sub = tid % TPR;
      const bool active = r_raw < ROWS;
      const int r = active ? r_raw : 0;
      float* srow = S + r * (BN + 1);
      float mx = -INFINITY;
#pragma unroll
      for (int k = 0; k < KPT; k++) mx = fmaxf(mx, srow[sub * KPT + k]);
#pragma unroll
      for (int o = TPR / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
      const float m_old = row_m[r];
      const float m_new = fmaxf(m_old, mx);
      float sum = 0.0f;
      float e[KPT];
#pragma unroll
      for (int k = 0; k < KPT; k++) {
        e[k] = m_new == -INFINITY ? 0.0f : exp2f(srow[sub * KPT + k] - m_new);
        sum += e[k];
      }
#pragma unroll
      for (int o = TPR / 2; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
      // PVD: P with the V scale folded in, and its maximum over the row (all threads take part in the shuffles).
      float pv[KPT], pmax = 0.0f;
      if constexpr (PVG) {
        static_assert(KPT % 4 == 0, "whole words of P per thread");
#pragma unroll
        for (int k = 0; k < KPT; k++) {
          pv[k] = e[k] * vsc[sub * KPT + k];
          pmax = fmaxf(pmax, pv[k]);
        }
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffff, pmax, o));
      }
      __syncwarp();
      if (active) {
#pragma unroll
        for (int k = 0; k < KPT; k++) {
          if constexpr (KS) {
            srow[sub * KPT + k] = e[k];
          } else if constexpr (PVG) {
            // written below, packed
          } else if constexpr (!HALF2_PV) {
            srow[sub * KPT + k] = e[k] * vsc[sub * KPT + k];  // P with the V scale folded in, for the FP32 P V
          } else {
            // P with the V scale folded in, as a broadcast half2 for the FP16 P V below.
            const half2 h = __float2half2_rn(e[k] * vsc[sub * KPT + k]);
            srow[sub * KPT + k] = *reinterpret_cast<const float*>(&h);
          }
        }
        if constexpr (PVG) {
          const float inv = pmax > 0.0f ? 255.0f / pmax : 0.0f;
          unsigned* prow = reinterpret_cast<unsigned*>(srow);
#pragma unroll
          for (int w = 0; w < KPT / 4; w++) {
            unsigned word = 0;
#pragma unroll
            for (int b = 0; b < 4; b++) word |= (unsigned)__float2uint_rn(pv[4 * w + b] * inv) << (8 * b);
            prow[sub * (KPT / 4) + w] = word;
          }
          if (sub == 0) row_p[r] = pmax / 255.0f;
        }
        if (sub == 0 && r < valid_rows) {
          const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
          row_a[r] = a;
          row_l[r] = row_l[r] * a + sum;
          row_m[r] = m_new;
        }
      }
    }
    __syncthreads();
    // O = O * alpha + P V
#pragma unroll
    for (int i = 0; i < NR; i++) {
      const int r = row_of(i);
      if (r >= valid_rows) break;
      const float a = row_a[r];
#pragma unroll
      for (int c = 0; c < CPT; c++) acc[i][c] *= a;
    }
    if constexpr (PVG) {
      // P V with dp4a: per group of 4 keys, this thread's 8 V columns (two words of 4 columns per key) transposed to
      // 4 keys per word, times each row's word of uint8 P.
      int isum[NR][8];
#pragma unroll
      for (int i = 0; i < NR; i++)
#pragma unroll
        for (int c = 0; c < 8; c++) isum[i][c] = 0;
#pragma unroll 2
      for (int g = 0; g < BN / 4; g++) {
        int vt[8];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int col = h == 0 ? c0 : D / 2 + c0;
          const unsigned a = *reinterpret_cast<const unsigned*>(Vs + (4 * g) * D + col);
          const unsigned b = *reinterpret_cast<const unsigned*>(Vs + (4 * g + 1) * D + col);
          const unsigned c = *reinterpret_cast<const unsigned*>(Vs + (4 * g + 2) * D + col);
          const unsigned d = *reinterpret_cast<const unsigned*>(Vs + (4 * g + 3) * D + col);
          const unsigned t0 = __byte_perm(a, b, 0x5140), t1 = __byte_perm(c, d, 0x5140);
          const unsigned t2 = __byte_perm(a, b, 0x7362), t3 = __byte_perm(c, d, 0x7362);
          vt[4 * h + 0] = (int)__byte_perm(t0, t1, 0x5410);
          vt[4 * h + 1] = (int)__byte_perm(t0, t1, 0x7632);
          vt[4 * h + 2] = (int)__byte_perm(t2, t3, 0x5410);
          vt[4 * h + 3] = (int)__byte_perm(t2, t3, 0x7632);
        }
#pragma unroll
        for (int i = 0; i < NR; i++) {
          const int r = row_of(i);
          if (r >= valid_rows) break;
          const unsigned pw = reinterpret_cast<const unsigned*>(S)[r * (BN + 1) + g];
#pragma unroll
          for (int c = 0; c < 8; c++) isum[i][c] = dp4a_us(pw, vt[c], isum[i][c]);
        }
      }
#pragma unroll
      for (int i = 0; i < NR; i++) {
        const int r = row_of(i);
        if (r >= valid_rows) break;
        const float ps = row_p[r];
#pragma unroll
        for (int c = 0; c < 8; c++) acc[i][c] = fmaf(ps, (float)isum[i][c], acc[i][c]);
      }
    } else if constexpr (!KS && HALF2_PV) {
      // P V with half2 FMAs (twice the FP32 rate on Turing), from V as exact FP16 integers (the scale is in P),
      // summed per tile in FP16 and added to the FP32 accumulators after the tile.
      half2 acch[NR][4];
#pragma unroll
      for (int i = 0; i < NR; i++)
#pragma unroll
        for (int c = 0; c < 4; c++) acch[i][c] = __float2half2_rn(0.0f);
      const half2 off = __float2half2_rn(1152.0f);  // 1024 + 128
#pragma unroll 4
      for (int n = 0; n < BN; n++) {
        // int8 -> FP16: the byte, offset by 128, as the mantissa of 1024 (0x64xx = 1024 + xx), minus 1152.
        const int2 raw = *reinterpret_cast<const int2*>(Vs + n * D + dcol);
        const unsigned lo = (unsigned)raw.x ^ 0x80808080u, hi = (unsigned)raw.y ^ 0x80808080u;
        unsigned u[4] = {__byte_perm(lo, 0x64646464u, 0x4140), __byte_perm(lo, 0x64646464u, 0x4342),
                         __byte_perm(hi, 0x64646464u, 0x4140), __byte_perm(hi, 0x64646464u, 0x4342)};
        half2 v2[4];
#pragma unroll
        for (int c = 0; c < 4; c++) v2[c] = __hsub2(*reinterpret_cast<const half2*>(&u[c]), off);
#pragma unroll
        for (int i = 0; i < NR; i++) {
          const int r = row_of(i);
          if (r >= valid_rows) break;
          const half2 p2 = *reinterpret_cast<const half2*>(&S[r * (BN + 1) + n]);
#pragma unroll
          for (int c = 0; c < 4; c++) acch[i][c] = __hfma2(p2, v2[c], acch[i][c]);
        }
      }
#pragma unroll
      for (int i = 0; i < NR; i++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
          const float2 f = __half22float2(acch[i][c]);
          acc[i][2 * c] += f.x;
          acc[i][2 * c + 1] += f.y;
        }
      }
    } else if constexpr (!KS) {
      // Pascal: P V in FP32, from V as exact integers (the scale is in P), as in load_v.
#pragma unroll 4
      for (int n = 0; n < BN; n++) {
        const int2 raw = *reinterpret_cast<const int2*>(Vs + n * D + dcol);
        const unsigned lo = (unsigned)raw.x ^ 0x80808080u, hi = (unsigned)raw.y ^ 0x80808080u;
        float v[8];
#pragma unroll
        for (int c = 0; c < 4; c++) {
          v[c] = __uint_as_float(__byte_perm(lo, 0x4B000000u, c | 0x7650)) - 8388736.0f;
          v[c + 4] = __uint_as_float(__byte_perm(hi, 0x4B000000u, c | 0x7650)) - 8388736.0f;
        }
#pragma unroll
        for (int i = 0; i < NR; i++) {
          const int r = row_of(i);
          if (r >= valid_rows) break;
          const float pr = S[r * (BN + 1) + n];
#pragma unroll
          for (int c = 0; c < 8; c++) acc[i][c] = fmaf(pr, v[c], acc[i][c]);
        }
      }
    } else {
#pragma unroll 2
      for (int n = rgrp; n < BN; n += RSTEP) {
        float v[CPT];
        load_v(n, v);
#pragma unroll
        for (int i = 0; i < NR; i++) {
          const int r = row_of(i);
          if (r >= valid_rows) break;
          const float pr = S[r * (BN + 1) + n];
#pragma unroll
          for (int c = 0; c < CPT; c++) acc[i][c] = fmaf(pr, v[c], acc[i][c]);
        }
      }
    }
  }
  if (KS) {
    // Add the key groups' partial sums into the threads of group 0, in rounds through the K/V tile buffers.
    float* red = reinterpret_cast<float*>(Ks);
    if constexpr (RED_ROWS == ROWS) {
    for (int g = 1; g < RSTEP; g++) {
      __syncthreads();
      if (rgrp == g) {
#pragma unroll
        for (int i = 0; i < NR; i++) {
          if (i >= valid_rows) break;
#pragma unroll
          for (int c = 0; c < CPT; c++) red[i * D + dcol + c] = acc[i][c];
        }
      }
      __syncthreads();
      if (rgrp == 0) {
#pragma unroll
        for (int i = 0; i < NR; i++) {
          if (i >= valid_rows) break;
#pragma unroll
          for (int c = 0; c < CPT; c++) acc[i][c] += red[i * D + dcol + c];
        }
      }
    }
    } else {
#pragma unroll
    for (int i0 = 0; i0 < NR; i0 += RED_ROWS) {
      if (i0 >= valid_rows) break;
      for (int g = 1; g < RSTEP; g++) {
        __syncthreads();
        if (rgrp == g) {
#pragma unroll
          for (int i = i0; i < i0 + RED_ROWS; i++) {
            if (i >= valid_rows) break;
#pragma unroll
            for (int c = 0; c < CPT; c++) red[(i - i0) * D + dcol + c] = acc[i][c];
          }
        }
        __syncthreads();
        if (rgrp == 0) {
#pragma unroll
          for (int i = i0; i < i0 + RED_ROWS; i++) {
            if (i >= valid_rows) break;
#pragma unroll
            for (int c = 0; c < CPT; c++) acc[i][c] += red[(i - i0) * D + dcol + c];
          }
        }
      }
    }
    }
  }
  __syncthreads();
  if (KS && rgrp != 0) return;
#pragma unroll
  for (int i = 0; i < NR; i++) {
    const int r = row_of(i);
    if (r >= valid_rows) break;
    const int tok = q0 + q_local + r / G, hq = kvh * G + r % G;
    if (p.nseg == 1) {
      const float l = row_l[r];
      const float inv = l > 0.0f ? 1.0f / l : 0.0f;
      half* op = p.out + (int64_t)tok * p.o_st_t + (int64_t)hq * p.o_st_h;
      half2 h[CPT / 2];
#pragma unroll
      for (int c = 0; c < CPT / 2; c++) h[c] = __floats2half2_rn(acc[i][2 * c] * inv, acc[i][2 * c + 1] * inv);
      if constexpr (PVG) {
        *reinterpret_cast<int2*>(op + col_of(0)) = *reinterpret_cast<int2*>(h);
        *reinterpret_cast<int2*>(op + col_of(4)) = *reinterpret_cast<int2*>(h + 2);
      } else if constexpr (CPT == 8) {
        *reinterpret_cast<int4*>(op + dcol) = *reinterpret_cast<int4*>(h);
      } else {
        *reinterpret_cast<int2*>(op + dcol) = *reinterpret_cast<int2*>(h);
      }
    } else {
      const int64_t base = (int64_t)tok * p.num_q_heads + hq;  // [T, Hq, nseg, ...]
      float* dst = p.part_o + (base * p.nseg + seg) * D;
#pragma unroll
      for (int c = 0; c < CPT; c++) dst[col_of(c)] = acc[i][c];
      if (dcol == 0) {
        p.part_ml[(base * p.nseg + seg) * 2] = row_m[r];
        p.part_ml[(base * p.nseg + seg) * 2 + 1] = row_l[r];
      }
    }
  }
}

// Combines the segments: one block of D / 4 threads per (token, query head).
template <int D>
__global__ void reduce_kernel(const float* __restrict__ part_o, const float* __restrict__ part_ml, half* out,
                              int64_t o_st_t, int64_t o_st_h, int num_q_heads, int nseg) {
  const int tok = blockIdx.x / num_q_heads, hq = blockIdx.x % num_q_heads;
  const int64_t base = (int64_t)blockIdx.x * nseg;
  float M = -INFINITY;
  for (int sgi = 0; sgi < nseg; sgi++) M = fmaxf(M, part_ml[(base + sgi) * 2]);
  const int d = threadIdx.x * 4;
  float o[4] = {0.0f, 0.0f, 0.0f, 0.0f}, L = 0.0f;
  for (int sgi = 0; sgi < nseg; sgi++) {
    const float m = part_ml[(base + sgi) * 2];
    if (m == -INFINITY) continue;
    const float w = exp2f(m - M);
    L += w * part_ml[(base + sgi) * 2 + 1];
    const float4 v = *reinterpret_cast<const float4*>(part_o + (base + sgi) * D + d);
    o[0] += w * v.x; o[1] += w * v.y; o[2] += w * v.z; o[3] += w * v.w;
  }
  const float inv = L > 0.0f ? 1.0f / L : 0.0f;
  half* op = out + (int64_t)tok * o_st_t + (int64_t)hq * o_st_h + d;
  op[0] = __float2half(o[0] * inv); op[1] = __float2half(o[1] * inv);
  op[2] = __float2half(o[2] * inv); op[3] = __float2half(o[3] * inv);
}

template <int D, int ROWS, int BN>
size_t smem_bytes() {
  return ROWS * (D / 4 + 4) * 4 + BN * (D / 4 + 4) * 4 + BN * D + ROWS * (BN + 1) * 4 + ROWS * (D / 32) * 4 + 2 * BN * 4 +
         4 * ROWS * 4;
}

// MINB: blocks per SM for the register allocation (2 for the decode variant, and for the general one on GPUs with 48
// KiB of shared memory per block, e.g. Pascal, whose 96 KiB per SM hold two of its blocks).
template <int D, int ROWS, int BN, bool KS, bool WIDE = false, int MINB = KS ? 2 : 1, int CPT = 8>
void launch(const Params& p, int num_tokens, int num_kv_heads, cudaStream_t st) {
  const size_t sm = smem_bytes<D, ROWS, BN>();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_kernel<D, ROWS, BN, KS, WIDE, MINB, CPT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)sm);
    attr = true;
  }
  const int BQ = ROWS / p.G;
  const int tiles = num_tokens / BQ + p.num_seqs;
  attn_kernel<D, ROWS, BN, KS, WIDE, MINB, CPT><<<dim3(tiles, num_kv_heads, p.nseg), THREADS, sm, st>>>(p);
}

}  // namespace

// q [T, Hq, D] fp16, k/v caches [blocks, block_size, Hk, D] int8, scales [blocks, block_size, Hk] fp32.
void attn_i8(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
             torch::Tensor v_scale, torch::Tensor out, torch::Tensor cu_seqlens_q, torch::Tensor seqused_k,
             torch::Tensor block_table, double softmax_scale, int64_t window_left, int64_t nseg, int64_t max_q) {
  const c10::cuda::OptionalCUDAGuard guard(q.device());
  const int T = q.size(0), Hq = q.size(1), D = q.size(2), Hk = k_cache.size(2);  // the cache rows may be longer than D
  TORCH_CHECK(q.scalar_type() == at::kHalf && k_cache.scalar_type() == at::kChar && q.stride(2) == 1);
  TORCH_CHECK(k_cache.stride(3) == 1 && v_cache.stride(3) == 1 && out.stride(2) == 1);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(k_cache.data_ptr()) | reinterpret_cast<uintptr_t>(v_cache.data_ptr()) | k_cache.stride(0) | k_cache.stride(1) | k_cache.stride(2) | v_cache.stride(0) | v_cache.stride(1) | v_cache.stride(2)) % 4 == 0, "the KV cache rows must be 4-byte aligned");
  TORCH_CHECK(D == 256 || D == 512, "head size 256 or 512");
  Params p;
  p.q = reinterpret_cast<const half*>(q.data_ptr()); p.q_st_t = q.stride(0); p.q_st_h = q.stride(1);
  p.kc = k_cache.data_ptr<int8_t>(); p.vc = v_cache.data_ptr<int8_t>();
  p.kc_st_b = k_cache.stride(0); p.kc_st_s = k_cache.stride(1); p.kc_st_h = k_cache.stride(2);
  p.vc_st_b = v_cache.stride(0); p.vc_st_s = v_cache.stride(1); p.vc_st_h = v_cache.stride(2);
  p.ksc = k_scale.data_ptr<float>(); p.vsc = v_scale.data_ptr<float>();
  p.ks_st_b = k_scale.stride(0); p.ks_st_s = k_scale.stride(1); p.ks_st_h = k_scale.stride(2);
  p.vs_st_b = v_scale.stride(0); p.vs_st_s = v_scale.stride(1); p.vs_st_h = v_scale.stride(2);
  p.block_table = block_table.data_ptr<int>(); p.bt_st = block_table.stride(0);
  p.cu_q = cu_seqlens_q.data_ptr<int>(); p.seqused_k = seqused_k.data_ptr<int>(); p.num_seqs = seqused_k.size(0);
  p.out = reinterpret_cast<half*>(out.data_ptr()); p.o_st_t = out.stride(0); p.o_st_h = out.stride(1);
  // Single-token decoding steps of a model with one KV head (e.g. Gemma 4 E2B) launch only Hk x nseg blocks of the
  // 8-row variant, half of the two per SM it fits: twice the segments then, for full attention (E2B's global layers:
  // 1.3-1.9 times as fast at 2k-64k tokens; a sliding window of 512 keys does not gain).
  if (nseg > 1 && window_left < 0 && 8 % (Hq / Hk) == 0 && max_q * (Hq / Hk) <= 8) {
    static const int sms = [] {
      int dev = 0, n = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
      return n;
    }();
    while (nseg < 64 && (int64_t)T * Hk * nseg < 2 * sms) nseg *= 2;
  }
  p.num_q_heads = Hq; p.nseg = (int)nseg;
  p.scale_log2 = (float)(softmax_scale * 1.4426950408889634);
  p.window_left = (int)window_left; p.G = Hq / Hk; p.block_size = k_cache.size(1);
  TORCH_CHECK((D == 512 ? 32 : 64) % p.G == 0, "the query heads per KV head must divide the rows per block");
  torch::Tensor part_o, part_ml;
  if (nseg > 1) {
    part_o = torch::empty({T, Hq, nseg, D}, q.options().dtype(at::kFloat));
    part_ml = torch::empty({T, Hq, nseg, 2}, q.options().dtype(at::kFloat));
    p.part_o = part_o.data_ptr<float>(); p.part_ml = part_ml.data_ptr<float>();
  }
  cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
  // 8-byte loads (see attn_kernel) when the K rows are 8-byte aligned and each head's row holds K, 4 bytes (its
  // scale in vLLM's layout), V and 4 more bytes.
  const int64_t ks[3] = {k_cache.stride(0), k_cache.stride(1), k_cache.stride(2)};
  const bool wide = reinterpret_cast<uintptr_t>(p.kc) % 8 == 0 && (ks[0] | ks[1] | ks[2]) % 8 == 0 &&
                    p.vc == p.kc + D + 4 && v_cache.stride(0) == ks[0] && v_cache.stride(1) == ks[1] &&
                    v_cache.stride(2) == ks[2] && (Hk == 1 ? ks[1] : ks[2]) >= 2 * D + 8;
  // Decoding (split into segments) with all query rows of a sequence (max_q tokens x G heads) in 8 rows.
  const bool decode = nseg > 1 && 8 % p.G == 0 && max_q * p.G <= 8;
  // Multi-token decoding steps (e.g. verifying 2 drafted tokens with 4 query heads per KV head: 12 rows) in 16 rows,
  // with 4 columns per thread: 1.6-1.9 times as fast as the general variant for head size 256 (Gemma 4 E4B's
  // sliding-window layers, 16k-64k tokens); for head size 512, not faster than the general variant (0.95-0.99 times).
  const bool decode16 = !decode && nseg > 1 && 16 % p.G == 0 && max_q * p.G <= 16;
  // GPUs with less shared memory per block than the general variant needs for D = 512 (55.75 KiB), e.g. Pascal
  // (48 KiB): tiles of 16 keys (37.4 KiB).
  static const bool small_smem = [] {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    return optin < (int)smem_bytes<512, 32, 32>();
  }();
  if (D == 512) {
    if (decode) launch<512, 8, 16, true>(p, T, Hk, st);
    else if (small_smem && wide) launch<512, 32, 16, false, true, 2>(p, T, Hk, st);
    else if (small_smem) launch<512, 32, 16, false, false, 2>(p, T, Hk, st);
    else if (wide) launch<512, 32, 32, false, true>(p, T, Hk, st);
    else launch<512, 32, 32, false>(p, T, Hk, st);
  } else {
    if (decode) launch<256, 8, 16, true>(p, T, Hk, st);
    else if (decode16) launch<256, 16, 16, true, false, 2, 4>(p, T, Hk, st);
    else if (small_smem && wide) launch<256, 64, 32, false, true, 2>(p, T, Hk, st);
    else if (small_smem) launch<256, 64, 32, false, false, 2>(p, T, Hk, st);
    else if (wide) launch<256, 64, 32, false, true>(p, T, Hk, st);
    else launch<256, 64, 32, false>(p, T, Hk, st);
  }
  if (nseg > 1) {
    if (D == 512)
      reduce_kernel<512><<<T * Hq, 128, 0, st>>>(p.part_o, p.part_ml, p.out, p.o_st_t, p.o_st_h, Hq, (int)nseg);
    else
      reduce_kernel<256><<<T * Hq, 64, 0, st>>>(p.part_o, p.part_ml, p.out, p.o_st_t, p.o_st_h, Hq, (int)nseg);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) { mod.def("attn_i8", &attn_i8); }
