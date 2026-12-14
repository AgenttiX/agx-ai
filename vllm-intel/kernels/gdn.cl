// The Gated DeltaNet recurrence of Qwen3.5/3.6 for Intel GPUs without XMX (agx-ai, ../README.md; xpu_gdn.py).
//
// FLA's chunked prefill (chunk_gated_delta_rule) is built from tl.dot, which Triton lowers to slow FMA loops on GPUs
// without XMX/DPAS (e.g. Meteor Lake's Xe-LPG). The recurrence itself is cheap (3 x K x V FMAs per token and value
// head) and parallel over the value heads and the value columns of the state, so this kernel runs it token by token,
// for prefill and decoding alike (the CUDA version of the same idea: ../../vllm/patches/gdn_rec.cu):
//
//   S <- exp(g_t) S;   u = beta_t (v_t - S^T k_t);   S <- S + k_t u^T;   o_t = scale S^T q_t
//
// with g_t = -exp(A_log) softplus(a_t + dt_bias), beta_t = sigmoid(b_t), and q_t, k_t L2-normalized: the gating and
// the normalization are fused here, so the input is the packed output of the causal conv1d, [T, 2 H K + HV V].
//
// Layout: a subgroup of 8 lanes owns 8 value columns of one head, each lane the whole column (K = 128 keys) of the
// state in FP32 registers (128 registers of 256: built with -cl-intel-256-GRF-per-thread). Each lane loads 16 of the
// 128 values of q_t and k_t (lane l: keys 16 l .. 16 l + 15), and the products with the state broadcast them from
// that lane with a constant lane index (a register region of the FMA, not an extra instruction). So a token costs no
// shared memory, no barriers and no cross-lane reductions, apart from the two sums of squares of the L2 norms.
// The decay is applied lazily: the registers hold S / c with c the product of the decays so far, so that a token
// costs 3 instead of 4 operations per state element; c is folded back when it falls below RENORM.
// Measured on the Meteor Lake iGPU (Qwen3.6-35B-A3B, one layer of 32 value heads): ~4-5 us per prefill token (~8000
// tokens/s for the 30 layers, vs ~120 tokens/s for FLA's chunked Triton kernels), ~0.2 ms per decoding step. Tried:
// loading the next token's q, k, v before computing the current one (software pipelining) was slower (register
// pressure: the kernel spilled); 8 partial sums of the dot products instead of 4: ~5 % faster.
//
// With -DCONV (decoding: one token per sequence, or with -DSPEC up to MAXT), the causal conv1d update (+ SiLU) is fused too: x is then the
// input of the conv1d, and a work-group of HV / H x V lanes owns one key head (its q and k channels and the v channels
// of its value heads), so that it can read and update their conv states without racing other work-groups. The
// conv outputs are shared through local memory. This saves vLLM's Triton conv kernel, one launch per layer and step
// (each kernel costs ~40 us of GPU time on this iGPU even when it has no work, see xpu_gdn.py).
//
// With -DSPEC (speculative decoding: the last accepted token and the drafts of each sequence), each sequence has a
// cache line per token, state_idx[n, t] (stride sidt): the state is read from the line of the last accepted token of
// the previous step, num_acc[n] - 1, and the state after token t is written to line t, so that rejected drafts are
// rolled back by reading another line in the next step. FLA's Triton kernel took 22 ms per step of 3 tokens for the
// 30 layers of Qwen4-35B-A3B.
//
// The state is read from and written back to vLLM's SSM state cache in place: the cache line state_idx[n] of
// sequence n ([lines, HV, V, K], FP16, or FP32 with -DSTATE_F32), or zeros where has_init[n] is 0 (if given).
// Sequences with state_idx[n] <= 0 (vLLM's null block or padding) get zero outputs and keep no state.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define SG 8
#define K 128
#define V 128
#define KPL (K / SG)  // keys per lane in the q and k registers
#define RENORM 1e-20f
#define L2EPS 1e-6f
#ifndef NACC
#define NACC 8  // partial sums of the dot products (instruction-level parallelism)
#endif

#ifdef STATE_F32
typedef float state_t;
#define LOAD8(p) vload8(0, (const __global float*)(p))
#define STORE8(x, p) vstore8((x), 0, (p))
#else
typedef half state_t;
// as 4 packed words (vload_half8 unpacks each value into a register of its own: the kernel spilled)
#define LOAD8(p) convert_float8(as_half8(vload4(0, (const __global uint*)(p))))
#define STORE8(x, p) vstore4(as_uint4(convert_half8_rte(x)), 0, (__global uint*)(p))
#endif

// The activations, outputs and conv weights and state: FP16, or BF16 with -DBF16 (Qwen4), converted to FP32.
#ifdef BF16
typedef ushort io_t;
#define TOF(x) as_float((uint)(x) << 16)
#define TOIO(f) to_bf16(f)
#define UNPACK2(u) ((float2)(as_float((u) << 16), as_float((u) & 0xFFFF0000u)))
#define LOADF4(p) ((float4)(TOF((p)[0]), TOF((p)[1]), TOF((p)[2]), TOF((p)[3])))
inline ushort to_bf16(const float f) {  // round to nearest even
  const uint u = as_uint(f);
  return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
#else
typedef half io_t;
#define TOF(x) ((float)(x))
#define TOIO(f) convert_half(f)
#define UNPACK2(u) convert_float2(as_half2(u))
#define LOADF4(p) convert_float4(vload4(0, (p)))
#endif

#define BC(x, l) sub_group_broadcast((x), (l))
#ifdef CONV
#ifndef MAXT
#define MAXT 1  // the most tokens per sequence (1 when decoding; 1 + the drafted tokens with -DSPEC)
#endif
#define XS (2 * K + WGC)  // conv outputs per token in local memory
#endif

// x: [T, 2 H K + HV V] io_t (token stride sx), a, b: [T, HV] io_t (token strides sa, sb), A_log, dt_bias: [HV] fp32,
// o: [T, HV, V] io_t, state: [lines, HV, V, K] (line stride sline), cu: [N + 1] int32, state_idx: [N] int32 (stride sidx), has_init: [N]
// uchar or null. Grid: (HV V / SG x SG lanes, N); any work-group size that is a multiple of SG.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gdn_rec(const __global io_t* restrict x, int sx, const __global io_t* restrict a, int sa,
                      const __global io_t* restrict b, int sb, const __global float* restrict A_log,
                      const __global float* restrict dt_bias, __global io_t* restrict o, __global state_t* state, int sline,
                      const __global int* restrict cu, const __global int* restrict state_idx, int sidx,
                      const __global uchar* restrict has_init, int H, int HV, float scale
#ifdef SPEC
                      , const __global int* restrict num_acc, int sidt
#endif
#ifdef CONV
                      , const __global io_t* restrict conv_w, const __global io_t* restrict conv_b,
                      __global io_t* conv_state, int cs_line, int cs_dim, int cs_tap
#endif
) {
  const int lane = get_sub_group_local_id();
  const int gcol = get_global_id(0);  // hv * V + column
  const int hv = gcol / V;
  const int col = gcol % V;
  const int hk = hv / (HV / H);
  const int n = get_global_id(1);
  const int bos = cu[n];
  const int eos = cu[n + 1];
#ifdef SPEC
  const int line = state_idx[n * sidx + max(num_acc[n] - 1, 0) * sidt];
#else
  const int line = state_idx[n * sidx];
#endif
  if (line <= 0) {
    for (int t = bos; t < eos; ++t) o[((size_t)t * HV + hv) * V + col] = (io_t)0;
    return;
  }
  __global state_t* s0 = state + ((size_t)hv * V + col) * K;
  __global state_t* sp = s0 + (size_t)line * sline;
  float S[K];
  if (has_init == 0 || has_init[n]) {
#pragma unroll
    for (int i = 0; i < K; i += 8) {
      const float8 s = LOAD8(sp + i);
      S[i] = s.s0; S[i + 1] = s.s1; S[i + 2] = s.s2; S[i + 3] = s.s3;
      S[i + 4] = s.s4; S[i + 5] = s.s5; S[i + 6] = s.s6; S[i + 7] = s.s7;
    }
  } else {
#pragma unroll
    for (int i = 0; i < K; ++i) S[i] = 0.0f;
  }
  const float neg_a = -exp(A_log[hv]);
  const float dtb = dt_bias[hv];
  const int qoff = hk * K + lane * KPL;
  const int koff = H * K + qoff;
  const int voff = 2 * H * K + gcol;
  float c = 1.0f;

#ifdef CONV
  // The conv1d update of the work-group's channels: q and k of key head hk (2 K channels), then v of its value heads
  // (the work-group's V HV / H columns), in this order in xs, one row of XS per token (up to MAXT tokens). The conv
  // state of a channel holds the last inputs: [s0, s1, s2] when decoding, and with -DSPEC (vLLM's causal_conv1d_update
  // with num_accepted_tokens) the window of token t starts at num_acc[n] - 1 (the last accepted token of the previous
  // step), in the sequence's line state_idx[n, 0], and the new state is that window's inputs shifted by one and
  // followed by the step's inputs: [s1, s2, x_0, x_1, ...].
  __local float xs[MAXT * XS];
#ifdef SPEC
  const int cline = state_idx[n * sidx];
  const int coff = max(num_acc[n] - 1, 0);
#else
  const int cline = line;
  const int coff = 0;
#endif
  const int vh0 = 2 * H * K + hk * WGC;  // first v channel of the key head
  for (int i = get_local_id(0); bos < eos && i < XS; i += WGC) {
    const int ch = i < K ? hk * K + i : i < 2 * K ? H * K + hk * K + i - K : vh0 + i - 2 * K;
    __global io_t* cs = conv_state + (size_t)cline * cs_line + (size_t)ch * cs_dim;
    const float4 w = LOADF4(conv_w + (size_t)ch * 4);
    io_t s0 = cs[coff * cs_tap], s1 = cs[(coff + 1) * cs_tap], s2 = cs[(coff + 2) * cs_tap];
    cs[0] = s1;
    cs[cs_tap] = s2;
    for (int t = bos; t < eos; ++t) {
      const io_t xn = x[(size_t)t * sx + ch];
      float y = w.x * TOF(s0) + w.y * TOF(s1) + w.z * TOF(s2) + w.w * TOF(xn);
      if (conv_b) y += TOF(conv_b[ch]);
      xs[(t - bos) * XS + i] = y / (1.0f + exp(-y));  // SiLU
      cs[(2 + t - bos) * cs_tap] = xn;
      s0 = s1;
      s1 = s2;
      s2 = xn;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#else
  uint8 qn, kn;  // 16 FP16 or BF16 values each, packed (unpacked values take a register each)
  io_t vn, an, bn;
#endif
  for (int t = bos; t < eos; ++t) {
    float q[KPL], k[KPL];
#ifdef CONV
    // q and k of the key head, then v of its value heads, from the conv outputs in local memory
    const __local float* xr = xs + (t - bos) * XS;
#pragma unroll
    for (int j = 0; j < KPL; ++j) {
      q[j] = xr[lane * KPL + j];
      k[j] = xr[K + lane * KPL + j];
    }
    const float v = xr[2 * K + get_local_id(0)];
    const float av = TOF(a[(size_t)t * sa + hv]), bv = TOF(b[(size_t)t * sb + hv]);
#else
    {
      const __global io_t* xt = x + (size_t)t * sx;
      qn = vload8(0, (const __global uint*)(xt + qoff));
      kn = vload8(0, (const __global uint*)(xt + koff));
      vn = xt[voff];
      an = a[(size_t)t * sa + hv];
      bn = b[(size_t)t * sb + hv];
    }
#pragma unroll
    for (int j = 0; j < KPL / 2; ++j) {
      const float2 qf = UNPACK2(qn[j]);
      const float2 kf = UNPACK2(kn[j]);
      q[2 * j] = qf.x;
      q[2 * j + 1] = qf.y;
      k[2 * j] = kf.x;
      k[2 * j + 1] = kf.y;
    }
    const float v = TOF(vn), av = TOF(an), bv = TOF(bn);
#endif
    // L2 norms of q and k (over the 16 values of each lane, then the subgroup)
    float qq = 0.0f, kk = 0.0f;
#pragma unroll
    for (int j = 0; j < KPL; ++j) {
      qq = fma(q[j], q[j], qq);
      kk = fma(k[j], k[j], kk);
    }
    const float qs = scale * rsqrt(sub_group_reduce_add(qq) + L2EPS);
    const float ks = rsqrt(sub_group_reduce_add(kk) + L2EPS);
#pragma unroll
    for (int j = 0; j < KPL; ++j) {
      q[j] *= qs;
      k[j] *= ks;
    }
    // Gating: g = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b) (softplus without branches)
    const float z = av + dtb;
    c *= exp(neg_a * (fmax(z, 0.0f) + log(1.0f + exp(-fabs(z)))));
    const float beta = 1.0f / (1.0f + exp(-bv));
    if (c < RENORM) {  // the same for all lanes (one head)
#pragma unroll
      for (int i = 0; i < K; ++i) S[i] *= c;
      c = 1.0f;
    }
    // d = S^T k (the lane's column), NACC partial sums
    float acc[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int l = 0; l < SG; ++l) {
#pragma unroll
      for (int j = 0; j < KPL; ++j) acc[j % NACC] = fma(S[l * KPL + j], BC(k[j], l), acc[j % NACC]);
    }
#pragma unroll
    for (int i = NACC / 2; i > 0; i /= 2) {
#pragma unroll
      for (int m = 0; m < i; ++m) acc[m] += acc[m + i];
    }
    const float uc = beta * (v - c * acc[0]) / c;
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int l = 0; l < SG; ++l) {
#pragma unroll
      for (int j = 0; j < KPL; ++j) {
        S[l * KPL + j] = fma(BC(k[j], l), uc, S[l * KPL + j]);
        acc[j % NACC] = fma(S[l * KPL + j], BC(q[j], l), acc[j % NACC]);
      }
    }
#pragma unroll
    for (int i = NACC / 2; i > 0; i /= 2) {
#pragma unroll
      for (int m = 0; m < i; ++m) acc[m] += acc[m + i];
    }
    o[((size_t)t * HV + hv) * V + col] = TOIO(c * acc[0]);
#ifdef SPEC
    const int lt = state_idx[n * sidx + (t - bos) * sidt];
    if (lt > 0) {
      __global state_t* st = s0 + (size_t)lt * sline;
#pragma unroll
      for (int i = 0; i < K; i += 8) {
        const float8 s = c * (float8)(S[i], S[i + 1], S[i + 2], S[i + 3], S[i + 4], S[i + 5], S[i + 6], S[i + 7]);
        STORE8(s, st + i);
      }
    }
#endif
  }
#ifndef SPEC
#pragma unroll
  for (int i = 0; i < K; i += 8) {
    const float8 s = c * (float8)(S[i], S[i + 1], S[i + 2], S[i + 3], S[i + 4], S[i + 5], S[i + 6], S[i + 7]);
    STORE8(s, sp + i);
  }
#endif
}

// The gated RMSNorm after the recurrence (vLLM's RMSNormGated with norm_before_gate; FLA's Triton layer_norm_fwd
// before, with the same operations in FP32): y = x rsqrt(mean(x^2) + eps) w * act(z) over the V values of each head,
// rounded once, with act(z) = z sigmoid(z) (SiLU, Qwen3.5/3.6) or sigmoid(z) with -DGATE_SIGMOID (Qwen4). FLA's wrapper also copied z, a strided view of in_proj's output, so this saves
// two launches per layer and step. x: [T, HV, V] (token stride sx), z: [T, HV, V] (token stride sz), y: [T, HV, V]
// (token stride sy), all io_t; w: [V] io_t, or FP32 with -DW_F32. Grid: (HV x 16 lanes, T); a work-group of 16 lanes
// per head and token.
#ifdef W_F32
typedef float w_t;
#define TOFW(x) (x)
#else
typedef io_t w_t;
#define TOFW(x) TOF(x)
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gdn_norm_gate(const __global io_t* restrict x, int sx, const __global io_t* restrict z, int sz,
                            const __global w_t* restrict w, __global io_t* restrict y, int sy, float eps) {
  const size_t t = get_global_id(1);
  const int c = get_group_id(0) * V + get_sub_group_local_id() * 8;
  const __global io_t* xp = x + t * sx + c;
  const __global io_t* zp = z + t * sz + c;
  __global io_t* yp = y + t * sy + c;
  float xv[8];
  float ss = 0.0f;
  for (int j = 0; j < 8; j++) {
    xv[j] = TOF(xp[j]);
    ss += xv[j] * xv[j];
  }
  const float rstd = rsqrt(sub_group_reduce_add(ss) / V + eps);
  const int i = get_sub_group_local_id() * 8;
  for (int j = 0; j < 8; j++) {
    const float zz = TOF(zp[j]);
#ifdef GATE_SIGMOID
    const float g = 1.0f / (1.0f + exp(-zz));
#else
    const float g = zz * (1.0f / (1.0f + exp(-zz)));
#endif
    yp[j] = TOIO(xv[j] * rstd * TOFW(w[i + j]) * g);
  }
}
