// One MoE layer of q4_0 experts x q8 activations on the Intel iGPU (Gemma 4 26B-A4B shapes), probe.
// Weights: per expert, rows of K/32 blocks of 16 bytes (byte j: value j in the low nibble, j + 16 in the high one,
// stored + 8) and a half scale per block. Activations: 32 int8 per block, a float scale d and s = d * sum(q).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define SG 16

#ifdef NO_DP4A
// Gen 9 (e.g. the UHD 620) has no DP4A: 16-bit multiply-adds, which it runs natively. |w * a| <= 15 * 128, so the
// sums of up to 8 products per lane fit in 16 bits.
inline int block_dot(uint4 w, const __global int* a) {
  const uchar16 wb = as_uchar16(w);
  const short16 p = convert_short16(wb & (uchar16)15) * convert_short16(as_char16(vload4(0, a))) +
                    convert_short16(wb >> (uchar16)4) * convert_short16(as_char16(vload4(1, a)));
  const short8 s8 = p.lo + p.hi;
  const int4 s4 = convert_int4(s8.lo) + convert_int4(s8.hi);
  return s4.x + s4.y + s4.z + s4.w;
}
#else
inline int block_dot(uint4 w, const __global int* a) {
  int s = 0;
  s = dot_acc_sat_4x8packed_us_int(w.x & 0x0F0F0F0Fu, a[0], s);
  s = dot_acc_sat_4x8packed_us_int(w.y & 0x0F0F0F0Fu, a[1], s);
  s = dot_acc_sat_4x8packed_us_int(w.z & 0x0F0F0F0Fu, a[2], s);
  s = dot_acc_sat_4x8packed_us_int(w.w & 0x0F0F0F0Fu, a[3], s);
  s = dot_acc_sat_4x8packed_us_int((w.x >> 4) & 0x0F0F0F0Fu, a[4], s);
  s = dot_acc_sat_4x8packed_us_int((w.y >> 4) & 0x0F0F0F0Fu, a[5], s);
  s = dot_acc_sat_4x8packed_us_int((w.z >> 4) & 0x0F0F0F0Fu, a[6], s);
  s = dot_acc_sat_4x8packed_us_int((w.w >> 4) & 0x0F0F0F0Fu, a[7], s);
  return s;
}
#endif

// h [top_k, N] = W13[ids[e]] x for the token: one subgroup per output row.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gate_up(const __global uint4* wq, const __global half* wd, const __global int* xq,
                      const __global float2* xds, const __global int* ids, __global float* h, int N, int K) {
  const int G = K / 32;
  const int row = get_global_id(0) / SG;  // e * N + n
  const int lane = get_sub_group_local_id();
  const int e = row / N, n = row - e * N;
  const size_t wrow = ((size_t)ids[e] * N + n) * G;
  float acc = 0.0f;
  for (int g = lane; g < G; g += SG) {
    const int s = block_dot(wq[wrow + g], xq + g * 8);
    const float2 ds = xds[g];
    acc += vload_half(wrow + g, wd) * (ds.x * (float)s - 8.0f * ds.y);
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) h[row] = acc;
}

// a = gelu_tanh(gate) * up per expert, quantized to q8 blocks: one work-item per block of 32.
__kernel void act_quant(const __global float* h, __global int* aq, __global float2* ads, int I) {
  const int b = get_global_id(0);  // e * (I / 32) + block
  const int GI = I / 32;
  const int e = b / GI, j = b - e * GI;
  const __global float* gate = h + (size_t)e * 2 * I + j * 32;
  const __global float* up = gate + I;
  float v[32];
  float amax = 0.0f;
  for (int i = 0; i < 32; i++) {
    const float g = gate[i];
    const float t = tanh(0.7978845608f * (g + 0.044715f * g * g * g));
    v[i] = 0.5f * g * (1.0f + t) * up[i];
    amax = fmax(amax, fabs(v[i]));
  }
  const float d = amax / 127.0f;
  int qs = 0;
  __global char* q = (__global char*)(aq + (size_t)b * 8);
  for (int i = 0; i < 32; i++) {
    const int qi = amax == 0.0f ? 0 : convert_int_rte(v[i] / d);
    q[i] = (char)qi;
    qs += qi;
  }
  ads[b] = (float2)(d, d * (float)qs);
}

// y [K] = sum_e tw[e] * W2[ids[e]] a_e: one subgroup per output row, lanes over (expert, block) pairs.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void down(const __global uint4* wq, const __global half* wd, const __global int* aq,
                   const __global float2* ads, const __global int* ids, const __global float* tw,
                   __global float* y, int K, int I, int top_k) {
  const int GI = I / 32;
  const int n = get_global_id(0) / SG;
  const int lane = get_sub_group_local_id();
  float acc = 0.0f;
  for (int p = lane; p < top_k * GI; p += SG) {
    const int e = p / GI, g = p - e * GI;
    const size_t w = ((size_t)ids[e] * K + n) * GI + g;
    const int s = block_dot(wq[w], aq + (size_t)p * 8);
    const float2 ds = ads[p];
    acc += tw[e] * vload_half(w, wd) * (ds.x * (float)s - 8.0f * ds.y);
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) y[n] = acc;
}

// down, then the last subgroup to finish bumps *done (the host spins on it instead of clFinish).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void down_signal(const __global uint4* wq, const __global half* wd, const __global int* aq,
                          const __global float2* ads, const __global int* ids, const __global float* tw,
                          __global float* y, int K, int I, int top_k, volatile __global int* count,
                          volatile __global int* done) {
  const int GI = I / 32;
  const int n = get_global_id(0) / SG;
  const int lane = get_sub_group_local_id();
  float acc = 0.0f;
  for (int p = lane; p < top_k * GI; p += SG) {
    const int e = p / GI, g = p - e * GI;
    const size_t w = ((size_t)ids[e] * K + n) * GI + g;
    const int s = block_dot(wq[w], aq + (size_t)p * 8);
    const float2 ds = ads[p];
    acc += tw[e] * vload_half(w, wd) * (ds.x * (float)s - 8.0f * ds.y);
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) {
    y[n] = acc;
    mem_fence(CLK_GLOBAL_MEM_FENCE);
    if (atomic_inc(count) == K - 1) {
      *count = 0;
      mem_fence(CLK_GLOBAL_MEM_FENCE);
      atomic_inc(done);
    }
  }
}

__kernel void empty(__global float* y) {
  if (get_global_id(0) == 0) y[0] += 1.0f;
}
