// Paged attention over vLLM's int8 per-token-head KV cache for gfx906 (Radeon VII, MI50, MI60), for one sequence and
// head sizes 256 and 512 (Gemma 4). gfx906 has no matrix cores, so that Triton's kernel ran at ~1 TMAC/s; these use
// v_dot4 (int8 and uint8 products, up to 27 TMAC/s).
//
// Prefill (prep_kernel, attn_kernel): a wave holds 64 query rows, one per lane, and the keys and values are broadcast
// from scalar registers (s_load straight from the cache), so that no product is summed over the lanes. A workgroup of 8
// waves computes 64 query rows (8 tokens x 8 query heads per KV head, or 32 x 2) over tiles of 128 keys: Q K^T with 16
// keys per wave, the softmax online (flash attention), and P V with 1/8 of the columns per wave. P is uint8, relative
// to the row's maximum in the tile and with the V scale folded in. prep_kernel first transposes V to words of 4 keys per
// column. Q is int8 with a scale per row. With prompt chunks of 480 tokens, the 120 workgroups of a layer of Gemma 4
// 26B-A4B fill the 60 CUs exactly twice (512 tokens: 128 workgroups, the last 8 of them alone).
//
// Decoding (dec_kernel, red_kernel): 8 query rows per wave, the lanes are slices of the head dimension, the keys are
// split into segments that red_kernel combines. Q has 12 bits (two products), so that only P is rounded to 8.
#include <hip/hip_runtime.h>
#include <cstdint>
typedef uint32_t u32x4 __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t u32x16 __attribute__((ext_vector_type(16), aligned(4)));
#define CONST_AS __attribute__((address_space(4)))
#define FI __device__ __forceinline__
template <class T> FI const CONST_AS T* cptr(const void* p) { return (const CONST_AS T*)(uintptr_t)p; }
FI int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }
FI int sdot(uint32_t a, uint32_t b, int c) { return __builtin_amdgcn_sdot4(a, b, c, false); }
FI uint32_t udot(uint32_t a, uint32_t b, uint32_t c) { return __builtin_amdgcn_udot4(a, b, c, false); }

struct Args {
  const _Float16* q; int64_t q_t, q_h;
  const int8_t* kc; const int8_t* vc; int64_t st_b, st_s, st_h;
  const float* ksc; const float* vsc; int64_t ss_b, ss_s, ss_h;  // strides in floats
  const int* bt; const int* seq; const int* cuq;  // block table row, [1] sequence length, [2] query offsets
  _Float16* out; int64_t o_t, o_h;
  uint32_t* vt;   // [Hk][tiles][D][32]: V ^ 0x80, words of 4 keys
  float* sc;      // [Hk][tiles][4][128]: K scale * softmax scale (log2), log2(V scale), 1 / V scale, V scale
  int T, Hq, Hk, G, bs, window, tiles;  // tiles: an upper bound for the launch
  float scale_log2;
};
// An empty instruction that uses and defines v: the compiler does not reorder them, so that it does not interleave
// unrolled iterations, whose temporaries would not fit in the registers (spills cost time and HIP's scratch memory).
#define KEEP_ORDER(v) asm volatile("" : "+v"(v))
constexpr int TK = 128;  // keys per tile
// The sequence: its length, its query tokens (at most T; the rest is padding) and the first key tile in the window.
struct Seq { int ctx, qlen, tile0, tiles; };
template <class A> FI Seq sequence(const A& a) {
  Seq s;
  s.ctx = cptr<int>(a.seq)[0];
  s.qlen = min(a.T, cptr<int>(a.cuq)[1] - cptr<int>(a.cuq)[0]);
  const int lo = a.window >= 0 ? max(0, s.ctx - s.qlen - a.window) : 0;
  s.tile0 = lo / TK;
  s.tiles = (s.ctx - 1) / TK - s.tile0 + 1;
  return s;
}

// V transposed to words of 4 keys per column, and the scales as arrays.
template <int D> __global__ void prep_kernel(Args a) {
  constexpr int DW = D / 4;
  const int tid = threadIdx.x;  // 256 threads; 32 key groups x DW words per tile
  const int kvh = blockIdx.y, tile = blockIdx.x;
  const Seq sq = sequence(a);
  if (tile >= sq.tiles) return;
  uint32_t* vt = a.vt + ((int64_t)kvh * a.tiles + tile) * D * 32;
  const int j0 = (sq.tile0 + tile) * TK;
  for (int it = 0; it < 32 * DW / 256; it++) {
    const int i = it * 256 + tid, w = i % DW, g = i / DW;
    uint32_t x[4];
    for (int n = 0; n < 4; n++) {
      const int j = j0 + g * 4 + n;
      x[n] = 0x80808080u;
      if (j < sq.ctx) {
        const int8_t* row = a.vc + (int64_t)a.bt[j / a.bs] * a.st_b + (j % a.bs) * a.st_s + kvh * a.st_h;
        x[n] ^= reinterpret_cast<const uint32_t*>(row)[w];
      }
    }
    const uint32_t l0 = __builtin_amdgcn_perm(x[1], x[0], 0x05010400), h0 = __builtin_amdgcn_perm(x[1], x[0], 0x07030602);
    const uint32_t l1 = __builtin_amdgcn_perm(x[3], x[2], 0x05010400), h1 = __builtin_amdgcn_perm(x[3], x[2], 0x07030602);
    uint32_t* o = vt + (4 * w) * 32 + g;
    o[0] = (l0 & 0xFFFF) | (l1 << 16); o[32] = (l0 >> 16) | (l1 & 0xFFFF0000u);
    o[64] = (h0 & 0xFFFF) | (h1 << 16); o[96] = (h0 >> 16) | (h1 & 0xFFFF0000u);
  }
  if (tid < TK) {
    float* sc = a.sc + ((int64_t)kvh * a.tiles + tile) * 4 * TK;
    const int j = j0 + tid;
    float ks = 0, vs = 1;
    if (j < sq.ctx) {
      const int64_t o = (int64_t)a.bt[j / a.bs] * a.ss_b + (j % a.bs) * a.ss_s + kvh * a.ss_h;
      ks = a.ksc[o]; vs = fmaxf(a.vsc[o], 1e-30f);
    }
    sc[tid] = ks * a.scale_log2; sc[TK + tid] = __log2f(vs); sc[2 * TK + tid] = 1.0f / vs;
  }
}

template <int D, int W> __global__ __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(2, 2))) void attn_kernel(Args a) {
  constexpr int DW = D / 4, KW = TK / W, CW = D / W;  // keys and columns per wave
  __shared__ uint32_t Qs[DW][64];
  __shared__ uint32_t Ps[TK / 4][64];
  __shared__ float red[2][W][64];
  const int r = threadIdx.x & 63, w = uni(threadIdx.x >> 6), kvh = blockIdx.y, G = a.G, BQ = 64 / G;
  const int tok0 = blockIdx.x * BQ, tok = tok0 + r / G, hq = kvh * G + r % G;
  const Seq sq = sequence(a);
  if (tok0 >= sq.qlen) return;
  const bool valid = tok < sq.qlen;
  const int pos0 = sq.ctx - sq.qlen + tok0, posr = pos0 + r / G;
  const int ntok = min(BQ, sq.qlen - tok0), pos_last = pos0 + ntok - 1;
  // Q to int8 with a scale per row
  const _Float16* qp = a.q + tok * a.q_t + hq * a.q_h + w * CW;
  float qv[CW], am = 0;
  for (int i = 0; i < CW; i += 4) {
    typedef _Float16 h4 __attribute__((ext_vector_type(4), aligned(8)));
    h4 x = valid ? *reinterpret_cast<const h4*>(qp + i) : h4{0, 0, 0, 0};
    for (int n = 0; n < 4; n++) { qv[i + n] = x[n]; am = fmaxf(am, fabsf(qv[i + n])); }
  }
  red[0][w][r] = am;
  __syncthreads();
  for (int i = 0; i < W; i++) am = fmaxf(am, red[0][i][r]);
  const float qi = am > 0 ? 127.0f / am : 0.0f, qs = am / 127.0f;
  for (int i = 0; i < CW / 4; i++) {
    uint32_t x = 0;
    for (int n = 0; n < 4; n++) x |= (uint32_t(int(rintf(qv[4 * i + n] * qi))) & 255u) << (8 * n);
    Qs[w * (CW / 4) + i][r] = x;
  }
  __syncthreads();
  float acc[CW];
  for (int i = 0; i < CW; i++) acc[i] = 0;
  float m = -INFINITY, L = 0;
  const int klo = a.window >= 0 ? max(0, pos0 - a.window) : 0;
  const int* bt = a.bt;
  const int bsh = __ffs(a.bs) - 1;
  for (int t = klo / TK; t <= pos_last / TK; t++) {
    const int64_t ti = (int64_t)kvh * a.tiles + t - sq.tile0;
    const CONST_AS float* sc = cptr<float>(a.sc + ti * 4 * TK);
    const int kb = t * TK + w * KW;
    float s[KW], mt = -INFINITY;
    constexpr int KB = 8;
    for (int b = 0; b < KW; b += KB) {
      const CONST_AS u32x4* kp[KB];
      const int j0 = kb + b;
      const int8_t* k0 = a.kc + (int64_t)(j0 < sq.ctx ? cptr<int>(bt)[j0 >> bsh] : 0) * a.st_b + (j0 & (a.bs - 1)) * (int)a.st_s + kvh * a.st_h;
#pragma unroll
      for (int n = 0; n < KB; n++) {
        kp[n] = cptr<u32x4>(k0 + n * (int)a.st_s);
      }
      int si[KB];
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
          for (int i = 0; i < 4; i++) si[n] = sdot(qw[i], k[i], si[n]);
        }
      }
#pragma unroll
      for (int n = 0; n < KB; n++) {
        const int j = kb + b + n;
        float v = float(si[n]) * (qs * sc[w * KW + b + n]) + sc[TK + w * KW + b + n];
        if (j > posr || (a.window >= 0 && j < posr - a.window)) v = -INFINITY;
        s[b + n] = v; mt = fmaxf(mt, v);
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
    for (int g = 0; g < KW / 4; g++) {
      uint32_t x = 0;
#pragma unroll
      for (int n = 0; n < 4; n++) {
        const float p = __builtin_amdgcn_exp2f(s[4 * g + n] - mtf);
        l += p * sc[2 * TK + w * KW + 4 * g + n];
        x |= uint32_t(p * 255.0f + 0.5f) << (8 * n);
        KEEP_ORDER(l); KEEP_ORDER(x);
      }
      Ps[w * (KW / 4) + g][r] = x;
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
    uint32_t pw[TK / 4], ps = 0;
#pragma unroll
    for (int i = 0; i < TK / 4; i++) { pw[i] = Ps[i][r]; ps = udot(pw[i], 0x01010101u, ps); }
    const float b255 = be * (1.0f / 255.0f);
    const CONST_AS u32x16* vp = cptr<u32x16>(a.vt + (ti * D + w * CW) * 32);
#pragma unroll
    for (int c = 0; c < CW; c++) {
      const u32x16 v0 = vp[2 * c], v1 = vp[2 * c + 1];
      uint32_t o = 0;
#pragma unroll
      for (int i = 0; i < 16; i++) o = udot(pw[i], v0[i], o);
#pragma unroll
      for (int i = 0; i < 16; i++) o = udot(pw[16 + i], v1[i], o);
      acc[c] = acc[c] * al + float(int(o - (ps << 7))) * b255;
      KEEP_ORDER(acc[c]);
    }
    __syncthreads();
  }
  if (!valid) return;
  const float inv = L > 0 ? 1.0f / L : 0.0f;
  _Float16* op = a.out + tok * a.o_t + hq * a.o_h + w * CW;
  for (int c = 0; c < CW; c += 4) {
    typedef _Float16 h4 __attribute__((ext_vector_type(4), aligned(8)));
    *reinterpret_cast<h4*>(op + c) = h4{(_Float16)(acc[c] * inv), (_Float16)(acc[c + 1] * inv),
                                        (_Float16)(acc[c + 2] * inv), (_Float16)(acc[c + 3] * inv)};
  }
}


// ---- decoding: few query rows, the keys split into segments ----
template <int C> FI int dpp(int v) { return __builtin_amdgcn_mov_dpp(v, C, 0xF, 0xF, false); }
FI int perm64(int v, int lane) { return __builtin_amdgcn_ds_bpermute(lane << 2, v); }  // v of another lane
constexpr int XOR1 = 0xB1, XOR3 = 0x1B, HALF_MIRROR = 0x141, ROW_MIRROR = 0x140;
// One step of a transposing sum: N values per lane -> N / 2, each summed over the pairs of lanes that C exchanges. The
// lanes with hi set keep the odd values, the others the even ones. After log2(64) steps, each lane has the sum over all
// lanes of another value.
template <int C, int N> FI void fold(int* x, bool hi) {
#pragma unroll
  for (int i = 0; i < N / 2; i++) {
    const int a = x[2 * i], b = x[2 * i + 1];
    x[i] = (hi ? b : a) + dpp<C>(hi ? a : b);
  }
}
struct DArgs {
  const _Float16* q; int64_t q_t, q_h;
  const int8_t* kc; const int8_t* vc; int64_t st_b, st_s, st_h;
  const float* ksc; const float* vsc; int64_t ss_b, ss_s, ss_h;
  const int* bt; const int* seq; const int* cuq;
  _Float16* out; int64_t o_t, o_h;
  _Float16* po;  // [T][Hq][nseg][D]
  float* pm;     // [T][Hq][nseg] log2 of the segment's weight
  int T, Hq, Hk, G, bs, window, nseg;
  float scale_log2;
};
#ifndef DT_
#define DT_ 16
#endif
constexpr int DT = DT_;  // keys per tile
template <int D> __global__ __attribute__((amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(2, 4)))
void dec_kernel(DArgs a) {
  constexpr int NW = D / 256, NC = D / 64;  // words and columns per lane
  typedef _Float16 hc __attribute__((ext_vector_type(NC), aligned(8)));
  typedef uint32_t wv __attribute__((ext_vector_type(2), aligned(4)));
  const int lane = threadIdx.x, G = a.G, TW = 8 / G;
  const int kvh = blockIdx.y, tok0 = blockIdx.x * TW, seg = blockIdx.z;
  const int ctx = cptr<int>(a.seq)[0], qlen = min(a.T, cptr<int>(a.cuq)[1] - cptr<int>(a.cuq)[0]), pos0 = ctx - qlen;
  const int ntok = min(TW, qlen - tok0), pos_last = pos0 + tok0 + ntok - 1;
  if (ntok <= 0) return;
  const int klo = a.window >= 0 ? max(0, pos0 + tok0 - a.window) : 0, khi = pos_last + 1;
  const int t0 = klo / DT, nt = (khi - 1) / DT - t0 + 1, per = (nt + a.nseg - 1) / a.nseg;
  const int ta = t0 + seg * per, tb = min(t0 + nt, ta + per);
  if (ta >= tb) {
    if (lane < ntok * G) a.pm[((int64_t)(tok0 + lane / G) * a.Hq + kvh * G + lane % G) * a.nseg + seg] = -INFINITY;
    return;
  }
  uint32_t qhi[8][NW], qlo[8][NW];
  float qsr[8];
#pragma unroll
  for (int r = 0; r < 8; r++) {
    const int tk = r / G, ok = tk < ntok;
    hc x = {};
    if (ok) x = *reinterpret_cast<const hc*>(a.q + (tok0 + tk) * a.q_t + (kvh * G + r % G) * a.q_h + lane * NC);
    float am = 0;
#pragma unroll
    for (int i = 0; i < NC; i++) am = fmaxf(am, fabsf(float(x[i])));
    int mi = __float_as_int(am);
#define MXS(v) mi = __float_as_int(fmaxf(__int_as_float(mi), __int_as_float(v)));
    MXS(dpp<ROW_MIRROR>(mi)) MXS(dpp<HALF_MIRROR>(mi)) MXS(dpp<XOR3>(mi)) MXS(dpp<XOR1>(mi))
    am = fmaxf(fmaxf(__int_as_float(__builtin_amdgcn_readlane(mi, 0)), __int_as_float(__builtin_amdgcn_readlane(mi, 16))),
               fmaxf(__int_as_float(__builtin_amdgcn_readlane(mi, 32)), __int_as_float(__builtin_amdgcn_readlane(mi, 48))));
    const float qi = am > 0 ? 2032.0f / am : 0;
    qsr[r] = am / 2032.0f * a.scale_log2;
#pragma unroll
    for (int k = 0; k < NW; k++) {
      uint32_t h = 0, l = 0;
#pragma unroll
      for (int n = 0; n < 4; n++) {
        const int v = int(rintf(float(x[4 * k + n]) * qi));
        h |= (uint32_t(v >> 4) & 255u) << (8 * n); l |= uint32_t(v & 15) << (8 * n);
      }
      qhi[r][k] = h; qlo[r][k] = l;
    }
  }
  // lane l holds the score of row (l >> 1) & 7 and key (l & 1) | (l >> 4) << 1 of each group of 8 keys
  const int row = lane >> 1 & 7, kg = (lane & 1) | (lane >> 4) << 1;
  float qsl = 0;
#pragma unroll
  for (int r = 0; r < 8; r++) qsl = row == r ? qsr[r] : qsl;
  const int posr = row / G < ntok ? pos0 + tok0 + row / G : -1;
  const bool b0 = lane & 1, b1 = lane & 2, b2 = lane & 4, b3 = lane & 8, b4 = lane & 16, b5 = lane & 32;
  hc acc[8];
  float m = -INFINITY, L = 0;
#pragma unroll
  for (int r = 0; r < 8; r++) acc[r] = hc{};
  const int st = (int)a.st_s, bsh = __ffs(a.bs) - 1;
  const int64_t vo = a.vc - a.kc;
  for (int t = ta; t < tb; t++) {
    float s[DT / 8], iv[DT / 8], mt = -INFINITY;
    uint32_t vw[DT / 4][NC];
#pragma unroll
    for (int g = 0; g < DT / 8; g++) {
      const int jg = t * DT + 8 * g, jb = jg >> bsh;
      const int blk = jg < ctx ? cptr<int>(a.bt)[jb] : 0;  // block 0 (null) for the masked keys past the end
      const int8_t* kb = a.kc + (int64_t)blk * a.st_b + (jg & (a.bs - 1)) * st + kvh * a.st_h;
      int y[8];  // per key: the sum of row `row`, folded over 8 of the 64 lanes
      uint32_t vr[8][NW];
#pragma unroll
      for (int n = 0; n < 8; n++) {
        uint32_t k[NW];
        if constexpr (NW == 2) {
          const wv kw = reinterpret_cast<const wv*>(kb + n * st)[lane], v = reinterpret_cast<const wv*>(kb + vo + n * st)[lane];
          k[0] = kw[0]; k[1] = kw[1]; vr[n][0] = v[0]; vr[n][1] = v[1];
        } else {
          k[0] = reinterpret_cast<const uint32_t*>(kb + n * st)[lane]; vr[n][0] = reinterpret_cast<const uint32_t*>(kb + vo + n * st)[lane];
        }
        int x[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int r = (i & 1) << 2 | (i & 2) | i >> 2;  // the folds select with bit 2 of the row first
          int h = 0, l = 0;
#pragma unroll
          for (int w = 0; w < NW; w++) { h = sdot(qhi[r][w], k[w], h); l = sdot(qlo[r][w], k[w], l); }
          x[i] = (h << 4) + l;
        }
        fold<ROW_MIRROR, 8>(x, b3); fold<HALF_MIRROR, 4>(x, b2); fold<XOR3, 2>(x, b1);
        y[n] = x[0];
      }
      fold<XOR1, 8>(y, b0);  // keys 2 i + (lane & 1)
      const int y0 = (b4 ? y[1] : y[0]) + perm64(b4 ? y[0] : y[1], lane ^ 16);
      const int y1 = (b4 ? y[3] : y[2]) + perm64(b4 ? y[2] : y[3], lane ^ 16);
      const int z = (b5 ? y1 : y0) + perm64(b5 ? y0 : y1, lane ^ 32);
      const int j = jg + kg;
      const int64_t o = (int64_t)blk * a.ss_b + (j & (a.bs - 1)) * (int)a.ss_s + kvh * a.ss_h;
      const float ks = a.ksc[o], vs = fmaxf(a.vsc[o], 1e-30f);
      float v = float(z) * qsl * ks + __log2f(vs);
      if (j > posr || (a.window >= 0 && j < posr - a.window)) v = -INFINITY;
      s[g] = v; iv[g] = 1.0f / vs; mt = fmaxf(mt, v);
      // V transposed to words of 4 keys per column
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int i = 0; i < NW; i++) {
          const uint32_t x0 = vr[4 * h][i] ^ 0x80808080u, x1 = vr[4 * h + 1][i] ^ 0x80808080u, x2 = vr[4 * h + 2][i] ^ 0x80808080u,
                         x3 = vr[4 * h + 3][i] ^ 0x80808080u;
          const uint32_t l0 = __builtin_amdgcn_perm(x1, x0, 0x05010400), h0 = __builtin_amdgcn_perm(x1, x0, 0x07030602);
          const uint32_t l1 = __builtin_amdgcn_perm(x3, x2, 0x05010400), h1 = __builtin_amdgcn_perm(x3, x2, 0x07030602);
          uint32_t* w = &vw[2 * g + h][4 * i];
          w[0] = __builtin_amdgcn_perm(l1, l0, 0x05040100); w[1] = __builtin_amdgcn_perm(l1, l0, 0x07060302);
          w[2] = __builtin_amdgcn_perm(h1, h0, 0x05040100); w[3] = __builtin_amdgcn_perm(h1, h0, 0x07060302);
        }
    }
    // the tile's maximum per row, over the lanes of the same row
    auto mx = [&](int p) { mt = fmaxf(mt, __int_as_float(p)); };
    mx(dpp<XOR1>(__float_as_int(mt))); mx(perm64(__float_as_int(mt), lane ^ 16)); mx(perm64(__float_as_int(mt), lane ^ 32));
    const bool any = mt > -INFINITY;
    const float mtf = any ? mt : 0.0f;
    float l = 0;
    int pk[DT / 8];
#pragma unroll
    for (int g = 0; g < DT / 8; g++) {
      const float p = __builtin_amdgcn_exp2f(s[g] - mtf);
      l += p * iv[g];
      int x = int(uint32_t(p * 255.0f + 0.5f) << (8 * (kg & 3)));
      x |= dpp<XOR1>(x);
      pk[g] = x | perm64(x, lane ^ 16);  // the word of row and keys 4 (kg / 4) ..
    }
    auto ad = [&](int x) { l += __int_as_float(perm64(__float_as_int(l), x)); };
    l += __int_as_float(dpp<XOR1>(__float_as_int(l))); ad(lane ^ 16); ad(lane ^ 32);
    const float mn = fmaxf(m, mt);
    const float al = any ? __builtin_amdgcn_exp2f(m - mn) : 1.0f, be = any ? __builtin_amdgcn_exp2f(mtf - mn) : 0.0f;
    L = L * al + l * be; m = mn;
#pragma unroll
    for (int r = 0; r < 8; r++) {
      const float ar = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(al), 2 * r));
      const float br = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(be), 2 * r)) * (1.0f / 255.0f);
      hc ac;
      uint32_t ps = 0, pw[DT / 4];
#pragma unroll
      for (int g = 0; g < DT / 4; g++) {
        pw[g] = __builtin_amdgcn_readlane(pk[g / 2], 2 * r + (g & 1) * 32);
        ps += (pw[g] & 255) + (pw[g] >> 8 & 255) + (pw[g] >> 16 & 255) + (pw[g] >> 24);
      }
#pragma unroll
      for (int c = 0; c < NC; c++) {
        uint32_t o = 0;
#pragma unroll
        for (int g = 0; g < DT / 4; g++) o = udot(vw[g][c], pw[g], o);
        ac[c] = (_Float16)(float(int(o - (ps << 7))) * br);
      }
      acc[r] = acc[r] * (_Float16)ar + ac;
    }
  }
#pragma unroll
  for (int r = 0; r < 8; r++) {
    const int tk = r / G;
    if (tk >= ntok) break;
    const float lr = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(L), 2 * r));
    const float mr = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m), 2 * r));
    const int64_t ix = ((int64_t)(tok0 + tk) * a.Hq + kvh * G + r % G) * a.nseg + seg;
    const float inv = lr > 0 ? 1.0f / lr : 0.0f;
    hc o;
#pragma unroll
    for (int c = 0; c < NC; c++) o[c] = (_Float16)(float(acc[r][c]) * inv);
    reinterpret_cast<hc*>(a.po + ix * D)[lane] = o;
    if (lane == 0) a.pm[ix] = lr > 0 ? mr + __log2f(lr) : -INFINITY;
  }
}
template <int D> __global__ __attribute__((amdgpu_flat_work_group_size(64, 64))) void red_kernel(DArgs a) {
  constexpr int NC = D / 64;
  typedef _Float16 hc __attribute__((ext_vector_type(NC), aligned(8)));
  const int lane = threadIdx.x;
  const int64_t ix = ((int64_t)blockIdx.x * a.Hq + blockIdx.y) * a.nseg;
  if ((int)blockIdx.x >= cptr<int>(a.cuq)[1] - cptr<int>(a.cuq)[0]) return;  // padding
  const CONST_AS float* pm = cptr<float>(a.pm + ix);
  float M = -INFINITY, L = 0, o[NC] = {};
  for (int s = 0; s < a.nseg; s++) M = fmaxf(M, pm[s]);
  const hc* po = reinterpret_cast<const hc*>(a.po + ix * D) + lane;
  for (int s = 0; s < a.nseg; s += 8) {
    hc v[8];
#pragma unroll
    for (int n = 0; n < 8; n++) v[n] = po[(int64_t)(s + n) * 64];
#pragma unroll
    for (int n = 0; n < 8; n++) {
      const float w = __builtin_amdgcn_exp2f(pm[s + n] - M);
      if (!(w > 0)) continue;
      L += w;
#pragma unroll
      for (int c = 0; c < NC; c++) o[c] += w * float(v[n][c]);
    }
  }
  hc r;
#pragma unroll
  for (int c = 0; c < NC; c++) r[c] = (_Float16)(o[c] / L);
  reinterpret_cast<hc*>(a.out + blockIdx.x * a.o_t + blockIdx.y * a.o_h)[lane] = r;
}
extern "C" int agx_attn_decode(const DArgs* p, int D, hipStream_t st) {
  DArgs a = *p;
  const int TW = 8 / a.G;
  const dim3 g((a.T + TW - 1) / TW, a.Hk, a.nseg), r(a.T, a.Hq);
  if (D == 512) { dec_kernel<512><<<g, 64, 0, st>>>(a); red_kernel<512><<<r, 64, 0, st>>>(a); }
  else { dec_kernel<256><<<g, 64, 0, st>>>(a); red_kernel<256><<<r, 64, 0, st>>>(a); }
  return hipGetLastError();
}

extern "C" int agx_attn_prefill(const Args* p, int D, hipStream_t st) {
  Args a = *p;
  const int BQ = 64 / a.G, rt = (a.T + BQ - 1) / BQ;
  if (D == 512) {
    prep_kernel<512><<<dim3(a.tiles, a.Hk), 256, 0, st>>>(a);
    attn_kernel<512, 8><<<dim3(rt, a.Hk), 512, 0, st>>>(a);
  } else {
    prep_kernel<256><<<dim3(a.tiles, a.Hk), 256, 0, st>>>(a);
    attn_kernel<256, 8><<<dim3(rt, a.Hk), 512, 0, st>>>(a);
  }
  return hipGetLastError();
}
