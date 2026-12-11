// W4A8 MoE experts with DP4A for Intel GPUs without XMX (agx-ai, ../README.md), the OpenCL C counterpart of the MoE
// kernels of ../../vllm/patches/dp4a_w4a8.cu (see ../../agx_ai/vllm/intel/xpu_moe.py).
//
// Weights: the compressed-tensors int4 experts as loaded, without a repack: w13 [E, 2I, K / 8] and w2 [E, K, I / 8]
// int32, each word holding 8 consecutive values (value + 8) from its lowest nibble up, with a half scale per 32
// values (s13 [E, 2I, K / 32], s2 [E, K, I / 32]). A block of 32 values is 4 words (a uint4): the low nibbles of word
// j (w & 0x0F0F0F0F) are values 8j + 0, 2, 4, 6 and its high nibbles 8j + 1, 3, 5, 7. The activations are quantized
// to int8 per block of 32 in the matching order instead (the "permuted" q8 blocks): byte l of the block is value 2l
// and byte 16 + l value 2l + 1 (l < 16), so that int j of the block pairs with the low nibbles of word j and int
// 4 + j with its high nibbles, and block_dot is the one of w4a8.cl. With a scale d and s = d * sum(q) per block:
//   sum_i w_i * x_i = dw * (d * dot(qw + 8, qa) - 8 * s).
//
// Decode (few tokens): moe_quantize (the tokens), moe_gate_up_gemv (gate and up of the selected experts, the
// activation, and the quantization of its output), moe_down_gemv (down, weighted by the routing weights and summed
// over the top-k experts of each token). Prefill: moe_quantize, moe_sort (the token slots grouped by expert, padded
// to tiles of BM rows), moe_gemm1 (gate, up, activation and quantization per tile), moe_gemm2 (down, weighted, per
// slot), moe_sum (the top-k slots of each token).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define SG 16

// Blocks of 32 per scale: 1 for a group size of 32, 4 for 128. A block index i of the weights is its scale's
// index times GR plus a remainder (the blocks of a row are a multiple of GR).
#ifndef GR
#define GR 1
#endif

// The activations (input x and output y): half, or bfloat16 with -DBF16 (stored as ushort, rounded to nearest even).
#ifdef BF16
typedef ushort xt;
inline float2 load_x2(const __global ushort* p) {
  const uint v = *(const __global uint*)p;
  return (float2)(as_float(v << 16), as_float(v & 0xFFFF0000u));
}
inline ushort to_bf16(const float f) {
  const uint u = as_uint(f);
  return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline void store_x(const float v, __global ushort* p) { *p = to_bf16(v); }
inline void store_x2(const float2 v, __global ushort* p) {
  *(__global uint*)p = (uint)to_bf16(v.x) | ((uint)to_bf16(v.y) << 16);
}
#else
typedef half xt;
#define load_x2(p) vload_half2(0, p)
#define store_x(v, p) vstore_half_rte(v, 0, p)
#define store_x2(v, p) vstore_half2_rte(v, 0, p)
#endif

// The activation: 0 SiLU, 1 GELU (erf), 2 GELU (tanh) (the numbering of xpu_moe.py and dp4a_moe.py).
#ifndef ACT
#define ACT 0
#endif

inline float act_fn(const float g) {
#if ACT == 0
  return g / (1.0f + exp(-g));
#elif ACT == 1
  return 0.5f * g * (1.0f + erf(g * 0.70710678f));
#else
  return 0.5f * g * (1.0f + tanh(0.79788456f * (g + 0.044715f * g * g * g)));
#endif
}

inline int block_dot(const uint4 w, const int8 a) {
  int s = 0;
  s = dot_acc_sat_4x8packed_us_int(w.x & 0x0F0F0F0Fu, a.s0, s);
  s = dot_acc_sat_4x8packed_us_int(w.y & 0x0F0F0F0Fu, a.s1, s);
  s = dot_acc_sat_4x8packed_us_int(w.z & 0x0F0F0F0Fu, a.s2, s);
  s = dot_acc_sat_4x8packed_us_int(w.w & 0x0F0F0F0Fu, a.s3, s);
  s = dot_acc_sat_4x8packed_us_int((w.x >> 4) & 0x0F0F0F0Fu, a.s4, s);
  s = dot_acc_sat_4x8packed_us_int((w.y >> 4) & 0x0F0F0F0Fu, a.s5, s);
  s = dot_acc_sat_4x8packed_us_int((w.z >> 4) & 0x0F0F0F0Fu, a.s6, s);
  s = dot_acc_sat_4x8packed_us_int((w.w >> 4) & 0x0F0F0F0Fu, a.s7, s);
  return s;
}

// Quantizes values 2 * lane and 2 * lane + 1 of a block of 32 held by the lanes of a subgroup into the permuted
// q8 block at q (32 bytes) and its (d, d * sum) at ds.
inline void quantize_pair(const float v0, const float v1, __global char* q, __global float2* ds) {
  const int lane = get_sub_group_local_id();
  const float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
  const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
  const int q0 = convert_int_rte(v0 * id), q1 = convert_int_rte(v1 * id);
  q[lane] = (char)q0;
  q[16 + lane] = (char)q1;
  const int qs = sub_group_reduce_add(q0 + q1);
  if (lane == 0) *ds = (float2)(amax / 127.0f, amax / 127.0f * (float)qs);
}

// x [M, K] half (row stride x_st) -> qa [M, K] permuted q8 blocks, ds [M, K / 32]. One subgroup per block.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_quantize(const __global xt* x, int x_st, __global char* qa, __global float2* ds, int K) {
  const int m = get_global_id(1);
  const int b = get_global_id(0) / SG;
  const float2 v = load_x2(x + (size_t)m * x_st + b * 32 + get_sub_group_local_id() * 2);
  quantize_pair(v.x, v.y, qa + (size_t)m * K + b * 32, ds + (size_t)m * (K / 32) + b);
}

// Decode, gate and up: for each slot (token m = row / topk, expert ids[row]) and intermediate index n,
// h = act(gate_n . x_m) * (up_n . x_m), quantized into the permuted q8 blocks hq [rows, I] and hds [rows, I / 32].
// A work-group of 32 / NPS subgroups computes one block of 32 values of h of one slot: each subgroup NPS values
// (NPS gate rows and NPS up rows, its lanes taking every 16th block of K), which the first subgroup quantizes from
// local memory.
#ifndef NPS
#define NPS 2
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate_up_gemv(const __global uint4* w13, const __global half* s13, const __global int8* qa,
                               const __global float2* ds, const __global int* ids, __global char* hq,
                               __global float2* hds, int I, int K, int topk) {
  __local float hs[32];
  const int G = K / 32;
  const int row = get_global_id(1);
  const int b = get_group_id(0);
  const int sg = get_sub_group_id();
  const int lane = get_sub_group_local_id();
  const int m = row / topk;
  const size_t e_rows = (size_t)ids[row] * 2 * I;
  const int n0 = b * 32 + sg * NPS;
  float acc_g[NPS], acc_u[NPS];
  #pragma unroll
  for (int r = 0; r < NPS; r++) acc_g[r] = acc_u[r] = 0.0f;
  for (int g = lane; g < G; g += SG) {
    const int8 a = qa[(size_t)m * G + g];
    const float2 d = ds[(size_t)m * G + g];
    #pragma unroll
    for (int r = 0; r < NPS; r++) {
      const size_t ig = (e_rows + n0 + r) * G + g, iu = (e_rows + I + n0 + r) * G + g;
      acc_g[r] += vload_half(ig / GR, s13) * (d.x * (float)block_dot(w13[ig], a) - 8.0f * d.y);
      acc_u[r] += vload_half(iu / GR, s13) * (d.x * (float)block_dot(w13[iu], a) - 8.0f * d.y);
    }
  }
  #pragma unroll
  for (int r = 0; r < NPS; r++) {
    const float gs = sub_group_reduce_add(acc_g[r]);
    const float us = sub_group_reduce_add(acc_u[r]);
    if (lane == 0) hs[sg * NPS + r] = act_fn(gs) * us;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    quantize_pair(hs[2 * lane], hs[2 * lane + 1], hq + (size_t)row * I + b * 32, hds + (size_t)row * (I / 32) + b);
  }
}

// Decode, down: y [M, K] half (row stride y_st), y_mn = sum over the topk slots of token m of tw[slot] * (down_n . h).
// Each subgroup computes R output values of one token; its lanes take every 16th (slot, block of I) pair.
#ifndef R
#define R 2
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down_gemv(const __global uint4* w2, const __global half* s2, const __global int8* hq,
                            const __global float2* hds, const __global int* ids, const __global float* tw,
                            __global xt* y, int y_st, int I, int K, int topk) {
  const int G = I / 32;
  const int m = get_global_id(1);
  const int n0 = (get_global_id(0) / SG) * R;
  const int lane = get_sub_group_local_id();
  float acc[R];
  #pragma unroll
  for (int r = 0; r < R; r++) acc[r] = 0.0f;
  for (int p = lane; p < topk * G; p += SG) {
    const int s = p / G;
    const int g = p - s * G;
    const int row = m * topk + s;
    const int8 a = hq[(size_t)row * G + g];
    const float2 d = hds[(size_t)row * G + g];
    const float t = tw[row];
    const size_t e_rows = (size_t)ids[row] * K;
    #pragma unroll
    for (int r = 0; r < R; r++) {
      const size_t i = (e_rows + n0 + r) * G + g;
      acc[r] += t * vload_half(i / GR, s2) * (d.x * (float)block_dot(w2[i], a) - 8.0f * d.y);
    }
  }
  #pragma unroll
  for (int r = 0; r < R; r++) {
    const float v = sub_group_reduce_add(acc[r]);
    if (lane == 0) store_x(v, y + (size_t)m * y_st + n0 + r);
  }
}

// Prefill: groups the slots (rows = M * topk, ids [rows]) by expert. One work-group. sorted_rows [rows]: the slots
// of expert 0, then of expert 1, ... (in no particular order within an expert); cum_rows [E + 1]: where the slots of
// each expert start; cum_tiles [E + 1]: the first tile of BM rows of each expert (each expert's rows padded to BM).
#ifndef MAX_E
#define MAX_E 512
#endif
__kernel void moe_sort(const __global int* ids, int rows, int E, int BM, __global int* sorted_rows,
                       __global int* cum_rows, __global int* cum_tiles) {
  __local int cnt[MAX_E];
  const int lid = get_local_id(0), L = get_local_size(0);
  for (int e = lid; e < E; e += L) cnt[e] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = lid; i < rows; i += L) atomic_inc(&cnt[ids[i]]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid == 0) {
    int r = 0, t = 0;
    for (int e = 0; e < E; e++) {
      const int c = cnt[e];
      cum_rows[e] = r;
      cum_tiles[e] = t;
      cnt[e] = r;  // the next free position of the expert
      r += c;
      t += (c + BM - 1) / BM;
    }
    cum_rows[E] = r;
    cum_tiles[E] = t;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = lid; i < rows; i += L) sorted_rows[atomic_inc(&cnt[ids[i]])] = i;
}

// The expert of tile t (cum_tiles[e] <= t < cum_tiles[e + 1]), or -1 past the last tile.
inline int tile_expert(const __global int* cum_tiles, const int E, const int t) {
  if (t >= cum_tiles[E]) return -1;
  int lo = 0, hi = E;
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (cum_tiles[mid] <= t) lo = mid; else hi = mid;
  }
  return lo;
}

// Prefill, gate and up: for the sorted slots, hq [rows, I] (sorted order) and hds [rows, I / 32] as in
// moe_gate_up_gemv. Work-group (block b of 32 values of I, tile t): its subgroups TM rows each (the same for all
// lanes, so the activation loads are uniform), each lane the values 2 * lane and 2 * lane + 1 of the block (2 gate
// and 2 up rows), which the subgroup then quantizes. BM = TM * the number of subgroups.
#ifndef TM
#define TM 8
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gemm1(const __global uint4* w13, const __global half* s13, const __global int8* qa,
                        const __global float2* ds, const __global int* sorted_rows, const __global int* cum_rows,
                        const __global int* cum_tiles, __global char* hq, __global float2* hds, int I, int K,
                        int topk, int E) {
  const int t = get_group_id(1);
  const int e = tile_expert(cum_tiles, E, t);
  if (e < 0) return;
  const int G = K / 32;
  const int b = get_group_id(0);
  const int lane = get_sub_group_local_id();
  const int BM = get_num_sub_groups() * TM;
  const int p0 = cum_rows[e] + (t - cum_tiles[e]) * BM + get_sub_group_id() * TM;
  const int end = cum_rows[e + 1];
  if (p0 >= end) return;
  int tok[TM];
  #pragma unroll
  for (int i = 0; i < TM; i++) tok[i] = sorted_rows[min(p0 + i, end - 1)] / topk;
  const size_t rg = (size_t)e * 2 * I + b * 32 + 2 * lane;  // gate rows rg, rg + 1; up rows rg + I, rg + I + 1
  const size_t ru = rg + I;
  float acc[TM][4];
  #pragma unroll
  for (int i = 0; i < TM; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
  for (int g = 0; g < G; g++) {
    const size_t i0 = rg * G + g, i1 = (rg + 1) * G + g, i2 = ru * G + g, i3 = (ru + 1) * G + g;
    const uint4 w0 = w13[i0], w1 = w13[i1], w2 = w13[i2], w3 = w13[i3];
    const float d0 = vload_half(i0 / GR, s13), d1 = vload_half(i1 / GR, s13), d2 = vload_half(i2 / GR, s13),
                d3 = vload_half(i3 / GR, s13);
    #pragma unroll
    for (int i = 0; i < TM; i++) {
      const int8 a = qa[(size_t)tok[i] * G + g];
      const float2 d = ds[(size_t)tok[i] * G + g];
      const float o = 8.0f * d.y;
      acc[i][0] += d0 * (d.x * (float)block_dot(w0, a) - o);
      acc[i][1] += d1 * (d.x * (float)block_dot(w1, a) - o);
      acc[i][2] += d2 * (d.x * (float)block_dot(w2, a) - o);
      acc[i][3] += d3 * (d.x * (float)block_dot(w3, a) - o);
    }
  }
  #pragma unroll
  for (int i = 0; i < TM; i++) {
    const int p = p0 + i;
    if (p >= end) break;
    quantize_pair(act_fn(acc[i][0]) * acc[i][2], act_fn(acc[i][1]) * acc[i][3], hq + (size_t)p * I + b * 32,
                  hds + (size_t)p * (I / 32) + b);
  }
}

// Prefill, down: y2 [rows, K] half (slot order, not sorted) = tw[slot] * (W2 h) for the sorted h of moe_gemm1. Work-
// group (16 * TN columns, tile t): its subgroups TM rows each, each lane TN columns (lane + 16 * j).
#ifndef TN
#define TN 2
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gemm2(const __global uint4* w2, const __global half* s2, const __global int8* hq,
                        const __global float2* hds, const __global int* sorted_rows, const __global int* cum_rows,
                        const __global int* cum_tiles, const __global float* tw, __global half* y2, int I, int K,
                        int E) {
  const int t = get_group_id(1);
  const int e = tile_expert(cum_tiles, E, t);
  if (e < 0) return;
  const int G = I / 32;
  const int lane = get_sub_group_local_id();
  const int BM = get_num_sub_groups() * TM;
  const int p0 = cum_rows[e] + (t - cum_tiles[e]) * BM + get_sub_group_id() * TM;
  const int end = cum_rows[e + 1];
  if (p0 >= end) return;
  const int nb = get_group_id(0) * (16 * TN) + lane;
  int pr[TM];
  #pragma unroll
  for (int i = 0; i < TM; i++) pr[i] = min(p0 + i, end - 1);
  size_t rows[TN];
  #pragma unroll
  for (int j = 0; j < TN; j++) rows[j] = (size_t)e * K + min(nb + 16 * j, K - 1);
  float acc[TM][TN];
  #pragma unroll
  for (int i = 0; i < TM; i++)
    #pragma unroll
    for (int j = 0; j < TN; j++) acc[i][j] = 0.0f;
  for (int g = 0; g < G; g++) {
    uint4 w[TN];
    float dw[TN];
    #pragma unroll
    for (int j = 0; j < TN; j++) {
      const size_t i = rows[j] * G + g;
      w[j] = w2[i];
      dw[j] = vload_half(i / GR, s2);
    }
    #pragma unroll
    for (int i = 0; i < TM; i++) {
      const int8 a = hq[(size_t)pr[i] * G + g];
      const float2 d = hds[(size_t)pr[i] * G + g];
      #pragma unroll
      for (int j = 0; j < TN; j++) acc[i][j] += dw[j] * (d.x * (float)block_dot(w[j], a) - 8.0f * d.y);
    }
  }
  #pragma unroll
  for (int i = 0; i < TM; i++) {
    const int p = p0 + i;
    if (p >= end) break;
    const int slot = sorted_rows[p];
    const float s = tw[slot];
    #pragma unroll
    for (int j = 0; j < TN; j++) {
      const int n = nb + 16 * j;
      if (n < K) vstore_half_rte(s * acc[i][j], 0, y2 + (size_t)slot * K + n);
    }
  }
}

// y [M, K] half (row stride y_st) = the sum of the topk slots of each token in y2 [M * topk, K]. Two values per
// work-item.
__kernel void moe_sum(const __global half* y2, __global xt* y, int y_st, int K, int topk) {
  const int m = get_global_id(1);
  const int n = get_global_id(0) * 2;
  if (n >= K) return;
  float2 s = (float2)(0.0f, 0.0f);
  for (int k = 0; k < topk; k++) s += vload_half2(0, y2 + ((size_t)m * topk + k) * K + n);
  store_x2(s, y + (size_t)m * y_st + n);
}

// The routing for the cache of experts on the SSD (expert_cache.cpp): ids [n], then ahead [n_ahead] -> out, which the
// CPU reads.
__kernel void moe_routing(const __global int* ids, int n, const __global int* ahead, __global int* out) {
  const int i = get_global_id(0);
  out[i] = i < n ? ids[i] : ahead[i - n];
}
