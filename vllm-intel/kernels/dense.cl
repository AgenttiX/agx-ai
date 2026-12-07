// Linear layers with unquantized fp16 or bf16 weights for a few rows (agx-ai, ../README.md): oneDNN's GEMV read
// these weights at only ~4.5 GB/s on Meteor Lake's iGPU (e.g. Qwen4-35B-A3B's hyper-connection projections).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define SG 16

// The weights and activations: half, or bfloat16 with -DBF16 (stored as ushort, rounded to nearest even).
#ifdef BF16
typedef ushort xt;
inline float8 load8(const __global ushort* p) {
  const uint4 v = *(const __global uint4*)p;
  return (float8)(as_float(v.x << 16), as_float(v.x & 0xFFFF0000u), as_float(v.y << 16),
                  as_float(v.y & 0xFFFF0000u), as_float(v.z << 16), as_float(v.z & 0xFFFF0000u),
                  as_float(v.w << 16), as_float(v.w & 0xFFFF0000u));
}
inline void store_x(const float f, __global ushort* p) {
  const uint u = as_uint(f);
  *p = (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
#else
typedef half xt;
#define load8(p) vload_half8(0, p)
#define store_x(v, p) vstore_half_rte(v, 0, p)
#endif

inline float dot8(const float8 a, const float8 b) { return dot(a.lo, b.lo) + dot(a.hi, b.hi); }

// y [M, N] (row stride y_st) = x [M, K] (row stride x_st) x W^T, W [N, K] contiguous, for M <= MR rows. Each
// subgroup computes R output rows; its lanes take 8 consecutive inputs at a time (16 bytes per weight row), so a
// subgroup reads 256 contiguous bytes of each of its rows per step. K, x_st and the addresses: multiples of 8 values.
#ifndef MR
#define MR 1
#endif
#ifndef R
#define R 2
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemv(const __global xt* w, const __global xt* x, int x_st, __global xt* y, int y_st, int M, int N,
                   int K) {
  const int n0 = (get_global_id(0) / SG) * R;
  const int lane = get_sub_group_local_id();
  if (n0 >= N) return;
  float acc[R][MR];
  for (int r = 0; r < R; r++)
    for (int m = 0; m < MR; m++) acc[r][m] = 0.0f;
  for (int k = lane * 8; k < K; k += SG * 8) {
    float8 xv[MR];
    for (int m = 0; m < MR; m++)
      if (m < M) xv[m] = load8(x + (size_t)m * x_st + k);
    for (int r = 0; r < R; r++) {
      if (n0 + r < N) {
        const float8 wv = load8(w + (size_t)(n0 + r) * K + k);
        for (int m = 0; m < MR; m++)
          if (m < M) acc[r][m] += dot8(wv, xv[m]);
      }
    }
  }
  for (int r = 0; r < R; r++)
    for (int m = 0; m < MR; m++) {
      if (m < M && n0 + r < N) {
        const float v = sub_group_reduce_add(acc[r][m]);
        if (lane == 0) store_x(v, y + (size_t)m * y_st + n0 + r);
      }
    }
}
