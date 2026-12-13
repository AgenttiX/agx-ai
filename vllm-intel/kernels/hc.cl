// Qwen4-35B-A3B's hyper-connection combine fused with the next input norm (agx-ai, ../README.md): the OpenCL C
// counterpart of _hc_combine_norm_kernel in vLLM's models/qwen4_exp/xpu/ops/hc.py, with the same roundings. Decoding
// on Meteor Lake's iGPU is limited by the host's time per kernel, and a Triton launch costs several times an OpenCL C
// one (../../agx_ai/vllm/intel/xpu_hc.py).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define SG 16
#ifndef HC_COUNT
#define HC_COUNT 4
#endif
// Values per work-item (8: a work-group of HC_DIM / 8 work-items).
#define VPI 8

#ifdef BF16
typedef ushort xt;
inline float8 load8(const __global ushort* p) {
  const uint4 v = *(const __global uint4*)p;
  return (float8)(as_float(v.x << 16), as_float(v.x & 0xFFFF0000u), as_float(v.y << 16),
                  as_float(v.y & 0xFFFF0000u), as_float(v.z << 16), as_float(v.z & 0xFFFF0000u),
                  as_float(v.w << 16), as_float(v.w & 0xFFFF0000u));
}
inline uint to_bf16(const float f) {
  const uint u = as_uint(f);
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
inline void store8(const float8 v, __global ushort* p) {
  *(__global uint4*)p = (uint4)(to_bf16(v.s0) | (to_bf16(v.s1) << 16), to_bf16(v.s2) | (to_bf16(v.s3) << 16),
                                to_bf16(v.s4) | (to_bf16(v.s5) << 16), to_bf16(v.s6) | (to_bf16(v.s7) << 16));
}
inline float8 round8(const float8 v) {
  return (float8)(as_float(to_bf16(v.s0) << 16), as_float(to_bf16(v.s1) << 16), as_float(to_bf16(v.s2) << 16),
                  as_float(to_bf16(v.s3) << 16), as_float(to_bf16(v.s4) << 16), as_float(to_bf16(v.s5) << 16),
                  as_float(to_bf16(v.s6) << 16), as_float(to_bf16(v.s7) << 16));
}
inline float load_x(const __global ushort* p) { return as_float((uint)*p << 16); }
#else
typedef half xt;
#define load8(p) vload_half8(0, p)
#define store8(v, p) vstore_half8_rte(v, 0, p)
#define round8(v) convert_float8(convert_half8_rte(v))
#define load_x(p) vload_half(0, p)
#endif

inline float sigmoid(const float v) { return 1.0f / (1.0f + exp(-v)); }

// out [N, HC * D] = residual + the block output (into each stream: times 2 sigmoid(inj / HC) with INJ, plus
// sigmoid(gate) * shared with SHARED, in FP32), rounded to xt; y = Gemma RMSNorm of each stream of out, with the
// weight w [D] (W_SHARED) or [HC * D]. A work-group per (row, stream), VPI values per work-item.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_combine_norm(const __global xt* block, int block_st, const __global xt* res, int res_st,
                              const __global xt* inj, int inj_st, const __global xt* shared, int shared_st,
                              const __global xt* gate, const __global xt* w, __global xt* out, int out_st,
                              __global xt* y, int y_st, int D, float eps) {
  __local float part[64];
  const int row = get_group_id(0) / HC_COUNT;
  const int s = get_group_id(0) - row * HC_COUNT;
  const int i = get_local_id(0) * VPI;
  const size_t o = (size_t)s * D + i;
  float8 b = load8(block + (size_t)row * block_st + i);
#ifdef SHARED
  b += sigmoid(load_x(gate + row)) * load8(shared + (size_t)row * shared_st + i);
#endif
#ifdef INJ
  b *= 2.0f * sigmoid(load_x(inj + (size_t)row * inj_st + s) / HC_COUNT);
#endif
  const float8 v = round8(load8(res + (size_t)row * res_st + o) + b);
  store8(v, out + (size_t)row * out_st + o);
  float sq = dot(v.lo, v.lo) + dot(v.hi, v.hi);
  sq = sub_group_reduce_add(sq);
  if (get_sub_group_local_id() == 0) part[get_sub_group_id()] = sq;
  barrier(CLK_LOCAL_MEM_FENCE);
  float total = 0.0f;
  for (int k = 0; k < get_num_sub_groups(); k++) total += part[k];
  const float rrms = rsqrt(total / D + eps);
#ifdef W_SHARED
  const float8 wv = load8(w + i);
#else
  const float8 wv = load8(w + o);
#endif
  const float8 t = v * rrms;
  store8(t + t * wv, y + (size_t)row * y_st + o);
}
