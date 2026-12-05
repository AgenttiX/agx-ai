// Paged attention over vLLM's KV cache for Intel GPUs without XMX (agx-ai, ../README.md).
//
// Build options: -DD=<head size> (a multiple of 64), -DG=<query heads per KV head>, -DKV_INT8 for the int8
// per-token-head cache (a float scale per token and head in separate scale caches, otherwise FP16), and the tile
// geometry (chosen by xpu_attn.py): -DR=<query rows per work-group> (BQ = R / G tokens x the G query heads of one KV
// head), -DNSG=<subgroups per work-group>, -DRB=<rows per subgroup in Q K^T>, -DPCG=<column groups in P V>,
// -DSBUF=<S buffers: 2, or 1 when shared memory is short>. -DADDR64 when the cache offsets need 64 bits. -DMM for
// the bidirectional ranges of images and video (Gemma 4's PrefixLM mask): a query inside a range also sees the later
// keys of that range, within the sliding window.
//
// A flash-attention loop over tiles of N keys, in three phases per tile, written as register-blocked matrix products
// in which the operand shared by the lanes is broadcast from another lane's register (sub_group_broadcast with a
// constant lane is a register region of the FMA/DP4A itself, not an extra instruction):
// 1. S = Q K^T: each subgroup takes 16 keys (one per lane) x RB query rows. The lane reads its own key's row from
//    global memory with 16-byte loads and the Q rows from shared memory (16 values per lane and row, broadcast to the
//    16 keys). int8: Q is quantized per row and 64 values, and Q K^T are DP4A dot products of 4 int8 pairs (4 times
//    the MACs per instruction of FP32 FMAs; the int8 Q costs ~0.6 % relative error).
// 2. Online softmax of S (log2 domain), one subgroup per row; P is written back over S.
// 3. O += P V: each subgroup owns PC columns per lane and PR rows. Each V row is read with subgroup block reads (one
//    4-byte word per lane from an address that is the same for all lanes: scalar address arithmetic, as the GPU has
//    no 64-bit integer add, and per-lane addresses cost more instructions than the FMAs they feed), and P[r][n] is
//    broadcast from a block of 16 keys held one per lane. int8: the V scale is folded into P, so V is converted to
//    float as exact integers.
// S/P and the keys' cache offsets and V scales are double-buffered (SBUF = 2), so that a tile needs two barriers.
// The O accumulators (R x D per work-group) stay in registers, 32 floats per lane; the kernel is built with 256
// registers per thread (-cl-intel-256-GRF-per-thread; with 128, the Q K^T phase spills).
// For few query tokens (decoding), the keys are split into segments (dimension 2 of the grid) whose partial results
// attn_combine merges (flash decoding), so that a single sequence fills the GPU.
//
// Tried without gain on the Meteor Lake iGPU (Xe-LPG): P V with FP16 FMAs (2.7 times the FP32 FMA rate in a
// micro-benchmark, but the int8/FP16 -> FP16 conversions and the unpacking of the FP16 pairs cost as much as the FMAs
// saved; also with FP16 V), loading the next block of keys (V or K) while computing the current one (slower: fewer
// registers for the scheduler), 4 lanes per key in Q K^T (one 64-byte line per load instead of 16, but no faster),
// 32 rows per work-group for the int8 cache (more K/V reuse, but slower than 16 rows with 16 subgroups).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define SG 16
#ifndef R
#define R 16
#endif
#ifndef NSG
#define NSG 16
#endif
#ifndef RB
#define RB 8
#endif
#ifndef PCG
#define PCG 8
#endif
#ifndef SBUF
#define SBUF 2
#endif
#define BQ (R / G)           // query tokens per work-group
#define QRG (R / RB)         // row groups in Q K^T
#define KG (NSG / QRG)       // key groups in Q K^T
#define N (SG * KG)          // keys per tile
#define PRG (NSG / PCG)      // row groups in P V
#define PR (R / PRG)         // rows per subgroup in P V
#define PC (D / (SG * PCG))  // columns per lane in P V
#define NB (D / 64)          // 64-value blocks of a row (one int8 Q scale each)

// V is read in 4-byte words: 4 int8 or 2 FP16 values (WPL) per lane.
#ifdef KV_INT8
typedef char kv_t;
#define WPL 4
#else
typedef half kv_t;
#define WPL 2
#endif
#define NU (PC / WPL)  // V words per lane and row

#if RB > SG || RB % 4 || R % G || R % RB || NSG % QRG || NSG % PCG || R % PRG || D % (SG * PCG) || PC % WPL
#error "unsupported tile geometry"
#endif

// Offsets into the K/V caches (in elements): 32-bit where they fit (checked on the host).
#ifdef ADDR64
typedef ulong off_t;
#else
typedef int off_t;
#endif

// q [T, Hq, D] (row stride q_st per token), out [T, Hq, D] (row stride o_st); k, v: the caches with strides in
// elements (block, token in block, head), the same for both, rows 16-byte aligned; block_table [num_seqs, bt_st];
// cu_q [num_seqs + 1]; seq_k [num_seqs]. window: keys more than `window` positions before the query are masked (-1:
// none). sl2: the softmax scale times log2(e). nseg > 1: the partial results (o, m, l) go to po [nseg, T, Hq, D] and
// pm/pl [nseg, T, Hq] instead of out. mm [num_seqs, n_mm, 2] (-DMM): the inclusive ranges [start, end] of positions
// that attend to each other bidirectionally (start == end: none), as vLLM's mm_prefix_range.
// Grid: (work-groups of R rows: T / BQ + num_seqs, an upper bound) x NSG * 16 lanes, Hkv, nseg.
__attribute__((intel_reqd_sub_group_size(SG))) __attribute__((reqd_work_group_size(NSG * SG, 1, 1)))
__kernel void attn(const __global half* q, int q_st, const __global kv_t* k, const __global kv_t* v,
                   const __global float* ks, const __global float* vs,  // int8: scale caches [blocks, bs, Hkv]
                   int k_sb, int k_st, int k_sh, int s_sb, int s_st, int s_sh,  // strides of k/v and of the scales
                   const __global int* block_table, int bt_st, int bs,
                   const __global int* cu_q, const __global int* seq_k, int num_seqs,
                   __global half* out, int o_st, int T, int Hq, float sl2, int window, int nseg,
                   __global float* po, __global float* pm, __global float* pl,
                   const __global int* mm, int n_mm) {
#ifdef KV_INT8
  __local int Qs[R * D / 4];   // Q as int8, 4 per int
  __local float qsc[R * NB];   // its scales per 64 values (times sl2)
#else
  __local half Qs[R * D];
#endif
  __local float S[SBUF][R * N];  // S, then P
  __local off_t kaddr[SBUF][N];  // the cache offset of each key's row
#ifdef KV_INT8
  __local float vsc[SBUF][N];    // the V scale of each key
#endif
  __local float row_m[R], row_l[R], row_a[R];

  const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
  const int hk = get_group_id(1), seg = get_group_id(2);
  const int tile = get_group_id(0);
  // The sequence of this work-group: the first tile of sequence s is cu_q[s] / BQ + s (an upper bound).
  int lo = 0, hi = num_seqs - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (cu_q[mid] / BQ + mid <= tile) lo = mid; else hi = mid - 1;
  }
  const int s = lo;
  const int q0 = cu_q[s], qlen = cu_q[s + 1] - q0;
  const int ql = (tile - (q0 / BQ + s)) * BQ;  // first query token of the tile within the sequence
  if (ql >= qlen) return;
  const int ctx = seq_k[s];
  const int pos0 = ctx - qlen + ql;  // the position of the tile's first query token
  const int ntok = min(BQ, qlen - ql);
  const int valid_rows = ntok * G;
  const int k_lo = window >= 0 ? max(0, pos0 - window) : 0;
#ifdef MM
  // The queries of a range see its keys up to its end (those already in the cache: a range split between prefill
  // chunks sees the rest of it in the next chunk's queries, as in Triton's kernel).
  int k_hi = pos0 + ntok;
  const __global int* mms = mm + (size_t)s * n_mm * 2;
  for (int i = 0; i < n_mm; i++) {
    const int rs = mms[2 * i], re = mms[2 * i + 1];
    if (rs < re && rs <= pos0 + ntok - 1 && re >= pos0) k_hi = max(k_hi, min(ctx, re + 1));
  }
#else
  const int k_hi = pos0 + ntok;
#endif
  // This segment's keys, in whole tiles.
  const int seg_len = ((k_hi - k_lo + nseg - 1) / nseg + N - 1) / N * N;
  const int s_lo = k_lo + seg * seg_len, s_hi = min(k_hi, s_lo + seg_len);

  // Stage Q in shared memory (one subgroup per row).
  for (int r = sg; r < R; r += NSG) {
    const int ti = r / G, hq = hk * G + r % G;
    const __global half* qp = q + (size_t)(q0 + ql + ti) * q_st + hq * D;
#ifdef KV_INT8
    for (int b = 0; b < NB; b++) {
      const float4 x = ti < ntok ? vload_half4(0, qp + b * 64 + lane * 4) : (float4)0.0f;
      const float amax = sub_group_reduce_max(fmax(fmax(fabs(x.x), fabs(x.y)), fmax(fabs(x.z), fabs(x.w))));
      const char4 qi = convert_char4_rte(amax > 0.0f ? x * (127.0f / amax) : (float4)0.0f);
      Qs[r * (D / 4) + b * 16 + lane] = as_int(qi);
      if (lane == 0) qsc[r * NB + b] = amax * (1.0f / 127.0f) * sl2;
    }
#else
    for (int d = lane; d < D; d += SG) Qs[r * D + d] = ti < ntok ? qp[d] : (half)0.0f;
#endif
    if (lane == 0) { row_m[r] = -INFINITY; row_l[r] = 0.0f; }
  }

  // Phase 1 roles: key group kg (16 keys), row group rg (RB rows).
  const int kg = sg % KG, rg = sg / KG;
  // Phase 3 roles: column group (16 x PC columns from c0: lane l has words u * 16 + l), row group (PR rows from pr0).
  const int c0 = (sg % PCG) * SG * PC, pr0 = (sg / PCG) * PR;
  float acc[PR][PC];
  for (int r = 0; r < PR; r++)
    for (int c = 0; c < PC; c++) acc[r][c] = 0.0f;
  const __global int* bt = block_table + (size_t)s * bt_st;
  barrier(CLK_LOCAL_MEM_FENCE);

  int buf = 0;
  for (int t0 = s_lo; t0 < s_hi; t0 += N, buf = (buf + 1) % SBUF) {
    if (SBUF == 1) barrier(CLK_LOCAL_MEM_FENCE);  // the previous tile's P is no longer used
    // Phase 1: S = Q K^T for this subgroup's keys and rows. Keys past the segment are clamped to its last one (the
    // reads stay valid, and P V reads finite values with P = 0).
    {
      const int j = t0 + kg * SG + lane;
      const int jc = min(j, s_hi - 1);
      const int blk = bt[jc / bs], off = jc - (jc / bs) * bs;
      const off_t ka = (off_t)blk * k_sb + (off_t)off * k_st + (off_t)hk * k_sh;
      float dot[RB];
      for (int r = 0; r < RB; r++) dot[r] = 0.0f;
#ifdef KV_INT8
      const __global int4* kp = (const __global int4*)(k + ka);
      for (int b = 0; b < NB; b++) {
        int kw[16];
        for (int c = 0; c < 4; c++) {
          const int4 x = kp[b * 4 + c];
          kw[c * 4] = x.x; kw[c * 4 + 1] = x.y; kw[c * 4 + 2] = x.z; kw[c * 4 + 3] = x.w;
        }
        // Lane r holds row r's Q scale of this block.
        const float qs = lane < RB ? qsc[(rg * RB + lane) * NB + b] : 0.0f;
        // 4 rows at a time: independent DP4A chains (one chain of 16 waits for each result).
        __attribute__((opencl_unroll_hint))
        for (int r = 0; r < RB; r += 4) {
          int qw[4], d[4];
          for (int u = 0; u < 4; u++) { qw[u] = Qs[(rg * RB + r + u) * (D / 4) + b * 16 + lane]; d[u] = 0; }
          __attribute__((opencl_unroll_hint))
          for (int i = 0; i < 16; i++)
            for (int u = 0; u < 4; u++) d[u] = dot_acc_sat_4x8packed_ss_int(sub_group_broadcast(qw[u], i), kw[i], d[u]);
          for (int u = 0; u < 4; u++) dot[r + u] = fma((float)d[u], sub_group_broadcast(qs, r + u), dot[r + u]);
        }
      }
      const size_t si = (size_t)blk * s_sb + (size_t)off * s_st + (size_t)hk * s_sh;
      const float kscale = ks[si];
#else
      // 16-byte loads (vload_half16 compiles to 4-byte loads, each with its own 64-bit address arithmetic).
      const __global uint4* kp = (const __global uint4*)(k + ka);
      for (int d0 = 0; d0 < D; d0 += SG) {
        const half8 k0 = as_half8(kp[d0 / 8]), k1 = as_half8(kp[d0 / 8 + 1]);
        float kf[16];
        vstore8(convert_float8(k0), 0, kf);
        vstore8(convert_float8(k1), 1, kf);
        __attribute__((opencl_unroll_hint))
        for (int r = 0; r < RB; r += 4) {
          float qv[4];
          for (int u = 0; u < 4; u++) qv[u] = vload_half(0, Qs + (rg * RB + r + u) * D + d0 + lane);
          __attribute__((opencl_unroll_hint))
          for (int i = 0; i < 16; i++)
            for (int u = 0; u < 4; u++) dot[r + u] = fma(sub_group_broadcast(qv[u], i), kf[i], dot[r + u]);
        }
      }
      const float kscale = sl2;
#endif
      __local float* Sb = S[buf];
      for (int r = 0; r < RB; r++) {
        const int row = rg * RB + r;
        const int pos = pos0 + row / G;
#ifdef MM
        bool causal = j <= pos;
        for (int i = 0; i < n_mm; i++) {
          const int rs = mms[2 * i], re = mms[2 * i + 1];
          causal |= rs < re && pos >= rs && pos <= re && j >= rs && j <= re;
        }
        const bool ok = j < s_hi && causal && (window < 0 || j >= pos - window);
#else
        const bool ok = j < s_hi && j <= pos && (window < 0 || j >= pos - window);
#endif
        Sb[row * N + kg * SG + lane] = ok ? dot[r] * kscale : -INFINITY;
      }
      if (rg == 0) {
        kaddr[buf][kg * SG + lane] = ka;
#ifdef KV_INT8
        vsc[buf][kg * SG + lane] = vs[si];
#endif
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Phase 2: online softmax, one subgroup per row.
    for (int r = sg; r < valid_rows; r += NSG) {
      __local float* srow = S[buf] + r * N;
      float x[N / SG];
      float mx = -INFINITY;
      for (int i = 0; i < N / SG; i++) { x[i] = srow[i * SG + lane]; mx = fmax(mx, x[i]); }
      mx = sub_group_reduce_max(mx);
      const float m_old = row_m[r], m_new = fmax(m_old, mx);
      float sum = 0.0f;
      for (int i = 0; i < N / SG; i++) {
        const float p = m_new == -INFINITY ? 0.0f : native_exp2(x[i] - m_new);
        sum += p;
        srow[i * SG + lane] = p;
      }
      sum = sub_group_reduce_add(sum);
      if (lane == 0) {
        const float a = m_old == -INFINITY ? 0.0f : native_exp2(m_old - m_new);
        row_a[r] = a;
        row_l[r] = row_l[r] * a + sum;
        row_m[r] = m_new;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Phase 3: O = O * alpha + P V over this tile's keys, in blocks of 16 keys.
    for (int r = 0; r < PR; r++) {
      const float a = pr0 + r < valid_rows ? row_a[pr0 + r] : 0.0f;
      for (int c = 0; c < PC; c++) acc[r][c] *= a;
    }
    const int nk = min(N, s_hi - t0);
    for (int nb = 0; nb < nk; nb += SG) {
      float p[PR];
#ifdef KV_INT8
      const float vsk = vsc[buf][nb + lane];
      for (int r = 0; r < PR; r++) p[r] = S[buf][(pr0 + r) * N + nb + lane] * vsk;
#else
      for (int r = 0; r < PR; r++) p[r] = S[buf][(pr0 + r) * N + nb + lane];
#endif
      const off_t ad = kaddr[buf][nb + lane];
      __attribute__((opencl_unroll_hint))
      for (int i = 0; i < SG; i++) {
        // V row nb + i: this lane's PC values (word u: columns c0 + (u * 16 + lane) * WPL ...).
        const __global uint* vp = (const __global uint*)(v + (sub_group_broadcast(ad, i) + c0));
        float vv[PC];
        for (int u = 0; u < NU; u++) {
          const uint w = intel_sub_group_block_read(vp + u * SG);
#ifdef KV_INT8
          const char4 b = as_char4(w);
          vv[u * 4] = b.x; vv[u * 4 + 1] = b.y; vv[u * 4 + 2] = b.z; vv[u * 4 + 3] = b.w;
#else
          const half2 h = as_half2(w);
          vv[u * 2] = h.x; vv[u * 2 + 1] = h.y;
#endif
        }
        __attribute__((opencl_unroll_hint))
        for (int r = 0; r < PR; r++) {
          const float pr = sub_group_broadcast(p[r], i);
          for (int c = 0; c < PC; c++) acc[r][c] = fma(pr, vv[c], acc[r][c]);
        }
      }
    }
  }

  // Output: the rows' normalized results, or the segment's partial ones.
  for (int r = 0; r < PR; r++) {
    const int row = pr0 + r;
    if (row >= valid_rows) break;
    const int tok = q0 + ql + row / G, hq = hk * G + row % G;
    if (nseg > 1) {
      const size_t ri = ((size_t)seg * T + tok) * Hq + hq;
      __global float* op = po + ri * D + c0 + lane * WPL;
      for (int u = 0; u < NU; u++)
        for (int e = 0; e < WPL; e++) op[u * SG * WPL + e] = acc[r][u * WPL + e];
      if (sg % PCG == 0 && lane == 0) { pm[ri] = row_m[row]; pl[ri] = row_l[row]; }
    } else {
      const float l = row_l[row];
      const float inv = l > 0.0f ? 1.0f / l : 0.0f;
      __global half* op = out + (size_t)tok * o_st + hq * D + c0 + lane * WPL;
      for (int u = 0; u < NU; u++)
        for (int e = 0; e < WPL; e++) op[u * SG * WPL + e] = (half)(acc[r][u * WPL + e] * inv);
    }
  }
}

// Merges the nseg partial results (m in the log2 domain): one work-item per (token, head, 8 values).
__kernel void attn_combine(const __global float* po, const __global float* pm, const __global float* pl,
                           __global half* out, int o_st, int T, int Hq, int nseg) {
  const int i8 = get_global_id(0);  // 8-value chunk of the head
  const int h = get_global_id(1), t = get_global_id(2);
  const size_t r = (size_t)t * Hq + h;
  float mx = -INFINITY;
  for (int s = 0; s < nseg; s++) mx = fmax(mx, pm[s * (size_t)T * Hq + r]);
  float l = 0.0f;
  float8 o = 0.0f;
  for (int s = 0; s < nseg; s++) {
    const size_t rs = s * (size_t)T * Hq + r;
    const float w = pm[rs] == -INFINITY ? 0.0f : native_exp2(pm[rs] - mx);
    l += w * pl[rs];
    o += w * vload8(0, po + rs * D + i8 * 8);
  }
  vstore_half8(o * (l > 0.0f ? 1.0f / l : 0.0f), 0, out + (size_t)t * o_st + h * D + i8 * 8);
}
