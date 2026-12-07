// W4A8 linear layers with DP4A for Intel GPUs without XMX (agx-ai, ../README.md), the OpenCL C counterpart of
// ../../vllm/patches/dp4a_w4a8.cu.
//
// Weights: symmetric int4 with a scale per 32 inputs, repacked into llama.cpp's q4_0 blocks: 16 bytes per block,
// byte j holding value j in its low nibble and value j + 16 in its high nibble, stored as value + 8; the scales as
// half. Activations: int8 per row and block of 32 with a scale d and s = d * sum(q) (llama.cpp's q8_1), so that
//   sum_i w_i * x_i = dw * (d * dot(qw + 8, qa) - 8 * s).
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

// x [M, K] half (row stride x_st) -> qa [M, K] int8, ds [M, K / 32] float2 (d, d * sum(q)). One subgroup per block
// of 32 values (2 per lane).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void quantize_q8(const __global xt* x, int x_st, __global char* qa, __global float2* ds, int K) {
  const int m = get_global_id(1);
  const int b = get_global_id(0) / SG;  // block
  const int lane = get_sub_group_local_id();
  const float2 v = load_x2(x + (size_t)m * x_st + b * 32 + lane * 2);
  const float amax = sub_group_reduce_max(fmax(fabs(v.x), fabs(v.y)));
  const float d = amax / 127.0f;
  const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
  const int q0 = convert_int_rte(v.x * id), q1 = convert_int_rte(v.y * id);
  vstore2((char2)((char)q0, (char)q1), 0, qa + (size_t)m * K + b * 32 + lane * 2);
  const int qs = sub_group_reduce_add(q0 + q1);
  if (lane == 0) ds[(size_t)m * (K / 32) + b] = (float2)(d, d * (float)qs);
}

// y [M, N] half (row stride y_st) = qa x W^T for M <= MR rows (decoding, speculative verification). Each subgroup
// computes R output rows; its lanes take every 16th block of K, and every weight block is used for all M rows.
#ifndef MR
#define MR 1
#endif
#ifndef R
#define R 2
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemv(const __global uint4* wq, const __global half* wd, const __global int8* qa,
                   const __global float2* ds, __global xt* y, int y_st, int M, int N, int K) {
  const int G = K / 32;
  const int n0 = (get_global_id(0) / SG) * R;
  const int lane = get_sub_group_local_id();
  if (n0 >= N) return;
  float acc[R][MR];
  for (int r = 0; r < R; r++)
    for (int m = 0; m < MR; m++) acc[r][m] = 0.0f;
  for (int g = lane; g < G; g += SG) {
    uint4 w[R];
    float dw[R];
    for (int r = 0; r < R; r++) {
      const size_t i = (size_t)(n0 + r) * G + g;
      w[r] = wq[i];
      dw[r] = vload_half(i / GR, wd);
    }
    for (int m = 0; m < MR; m++) {
      if (m < M) {
        const int8 a = qa[(size_t)m * G + g];
        const float2 d = ds[(size_t)m * G + g];
        for (int r = 0; r < R; r++) acc[r][m] += dw[r] * (d.x * (float)block_dot(w[r], a) - 8.0f * d.y);
      }
    }
  }
  for (int r = 0; r < R; r++)
    for (int m = 0; m < MR; m++) {
      if (m < M) {
        const float v = sub_group_reduce_add(acc[r][m]);
        if (lane == 0) store_x(v, y + (size_t)m * y_st + n0 + r);
      }
    }
}

// y [M, N] = qa x W^T for prompts: a work-group of 16 subgroups computes 16 * TM rows x 16 * TN columns; each
// work-item TM rows (the same for its subgroup, so the activation loads are uniform) x TN columns (lane + 16 * j).
#ifndef TM
#define TM 4
#endif
#ifndef TN
#define TN 8
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm(const __global uint4* wq, const __global half* wd, const __global int8* qa,
                   const __global float2* ds, __global xt* y, int y_st, int M, int N, int K) {
  const int G = K / 32;
  const int lane = get_sub_group_local_id();
  const int m0 = get_group_id(1) * (16 * TM) + get_sub_group_id() * TM;
  const int nb = get_group_id(0) * (16 * TN) + lane;
  float acc[TM][TN];
  for (int i = 0; i < TM; i++)
    for (int j = 0; j < TN; j++) acc[i][j] = 0.0f;
  int rows[TM];
  for (int i = 0; i < TM; i++) rows[i] = min(m0 + i, M - 1);
  int cols[TN];
  for (int j = 0; j < TN; j++) cols[j] = min(nb + 16 * j, N - 1);
  for (int g = 0; g < G; g++) {
    uint4 w[TN];
    float dw[TN];
    for (int j = 0; j < TN; j++) {
      const size_t i = (size_t)cols[j] * G + g;
      w[j] = wq[i];
      dw[j] = vload_half(i / GR, wd);
    }
    for (int i = 0; i < TM; i++) {
      const int8 a = qa[(size_t)rows[i] * G + g];
      const float2 d = ds[(size_t)rows[i] * G + g];
      for (int j = 0; j < TN; j++) acc[i][j] += dw[j] * (d.x * (float)block_dot(w[j], a) - 8.0f * d.y);
    }
  }
  for (int i = 0; i < TM; i++) {
    if (m0 + i >= M) break;
    for (int j = 0; j < TN; j++) {
      const int n = nb + 16 * j;
      if (n < N) store_x(acc[i][j], y + (size_t)(m0 + i) * y_st + n);
    }
  }
}
