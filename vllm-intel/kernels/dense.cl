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
inline ushort to_bf16(const float f) {
  const uint u = as_uint(f);
  return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline void store_x(const float f, __global ushort* p) { *p = to_bf16(f); }
inline float load_x(const __global ushort* p) { return as_float((uint)*p << 16); }
inline float round_x(const float f) { return as_float((uint)to_bf16(f) << 16); }
#else
typedef half xt;
#define load8(p) vload_half8(0, p)
#define store_x(v, p) vstore_half_rte(v, 0, p)
#define load_x(p) vload_half(0, p)
#define round_x(f) ((float)convert_half_rte(f))
#endif

// The hyper-connections of Qwen4-35B-A3B (models/qwen4_exp/xpu/ops/hc.py): hc_silu(v) = silu(v / HC) of the
// low-rank outputs, from the output rounded to xt as in the unfused ops.
#ifndef HC_COUNT
#define HC_COUNT 4
#endif
inline float sigmoid(const float v) { return 1.0f / (1.0f + exp(-v)); }
#ifdef SILU_N
// The first SILU_N outputs (the low-rank projection) through hc_silu; the rest (the injection logits) as they are.
inline float epilogue(const float v, const int n) {
  if (n >= SILU_N) return v;
  const float t = round_x(v) / HC_COUNT;
  return t * sigmoid(t);
}
#else
#define epilogue(v, n) (v)
#endif

inline float dot8(const float8 a, const float8 b) { return dot(a.lo, b.lo) + dot(a.hi, b.hi); }

// y [M, N] (row stride y_st) = x [M, K] (row stride x_st) x W^T, W [N, K] contiguous, for M <= MR rows. Each
// subgroup computes R output rows; its lanes take 8 consecutive inputs at a time (16 bytes per weight row), so a
// subgroup reads 256 contiguous bytes of each of its rows per step. K, x_st and the addresses: multiples of 8 values.
// With KS > 1 (split K, for few long rows such as the hyper-connections' 272 x 8192), a work-group of KS subgroups
// shares the R rows, each subgroup taking every KS-th step of 256 bytes, and the first subgroup adds up the parts:
// otherwise N / R subgroups are too few to keep the GPU's 512 threads busy.
#ifndef MR
#define MR 1
#endif
#ifndef R
#define R 2
#endif
#ifndef KS
#define KS 1
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemv(const __global xt* w, const __global xt* x, int x_st, __global xt* y, int y_st, int M, int N,
                   int K) {
#if KS > 1
  const int n0 = get_group_id(0) * R;
  const int sg = get_sub_group_id();
#else
  const int n0 = (get_global_id(0) / SG) * R;
  const int sg = 0;
#endif
  const int lane = get_sub_group_local_id();
  if (n0 >= N) return;  // the same for the whole work-group with KS > 1
  float acc[R][MR];
  for (int r = 0; r < R; r++)
    for (int m = 0; m < MR; m++) acc[r][m] = 0.0f;
  for (int k = (sg * SG + lane) * 8; k < K; k += KS * SG * 8) {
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
#if KS > 1
  __local float part[KS][R * MR];
  for (int r = 0; r < R; r++)
    for (int m = 0; m < MR; m++) {
      const float v = sub_group_reduce_add(acc[r][m]);
      if (lane == 0) part[sg][r * MR + m] = v;
    }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = lane; sg == 0 && i < R * MR; i += SG) {
    const int r = i / MR, m = i - r * MR;
    if (m < M && n0 + r < N) {
      float v = 0.0f;
      for (int s = 0; s < KS; s++) v += part[s][i];
      store_x(epilogue(v, n0 + r), y + (size_t)m * y_st + n0 + r);
    }
  }
#else
  for (int r = 0; r < R; r++)
    for (int m = 0; m < MR; m++) {
      if (m < M && n0 + r < N) {
        const float v = sub_group_reduce_add(acc[r][m]);
        if (lane == 0) store_x(epilogue(v, n0 + r), y + (size_t)m * y_st + n0 + r);
      }
    }
#endif
}

// The up projection of a hyper-connection fused with hc_gate_mix: y [M, HD] (row stride y_st), y_md = the mean over
// the HC streams s of sigmoid(g_m,(s*HD+d)) * xn_m,(s*HD+d), where g = x W^T (W [HC * HD, K] contiguous, rounded to
// xt as in the unfused ops) and xn [M, HC * HD] (row stride xn_st). A work-group of HC subgroups computes R outputs:
// subgroup s the gate rows s * HD + d0 + r, whose sigmoids the first subgroup mixes from local memory.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemv_gate_mix(const __global xt* w, const __global xt* x, int x_st, const __global xt* xn, int xn_st,
                            __global xt* y, int y_st, int M, int HD, int K) {
  __local float part[HC_COUNT][R * MR];
  const int d0 = get_group_id(0) * R;
  const int s = get_sub_group_id();
  const int lane = get_sub_group_local_id();
  const size_t row0 = (size_t)s * HD + d0;
  float acc[R][MR];
  for (int r = 0; r < R; r++)
    for (int m = 0; m < MR; m++) acc[r][m] = 0.0f;
  for (int k = lane * 8; k < K; k += SG * 8) {
    float8 xv[MR];
    for (int m = 0; m < MR; m++)
      if (m < M) xv[m] = load8(x + (size_t)m * x_st + k);
    for (int r = 0; r < R; r++) {
      if (d0 + r < HD) {
        const float8 wv = load8(w + (row0 + r) * K + k);
        for (int m = 0; m < MR; m++)
          if (m < M) acc[r][m] += dot8(wv, xv[m]);
      }
    }
  }
  for (int r = 0; r < R; r++)
    for (int m = 0; m < MR; m++) {
      const float v = sub_group_reduce_add(acc[r][m]);
      if (lane == 0) part[s][r * MR + m] = sigmoid(round_x(v));
    }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = lane; s == 0 && i < R * MR; i += SG) {
    const int r = i / MR, m = i - r * MR, d = d0 + r;
    if (m < M && d < HD) {
      float a = 0.0f;
      for (int t = 0; t < HC_COUNT; t++) a += part[t][i] * load_x(xn + (size_t)m * xn_st + t * HD + d);
      store_x(a / HC_COUNT, y + (size_t)m * y_st + d);
    }
  }
}
