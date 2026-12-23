// The decoding step of Qwen4-35B-A3B's layers (1 to kMaxRows tokens of one request) without PyTorch's compiled graph,
// included by qwen4_ops.cpp. The graph runs ~20 operations per layer, most of them a parallel region of their own over
// very little data: ~45 of 130 ms per token were spent between the larger ops (../changelog.md). Here a layer is one
// parallel region (Team) of stages, whose blocks the threads take from a counter, with a spinning barrier between
// them. The layers' weights are registered once (decode_register_*); the tensors share the parameters' TensorImpl, so
// they follow frame_vk when it moves weights into Vulkan memory.
//
// The arithmetic is that of the compiled graph: the hyper-connection of hc_mix, KleidiAI's GEMVs, BF16 where the graph
// stores BF16 (the hyper-connection's normed input and output, the Gated DeltaNet's q, k, v and output), float32
// elsewhere.
#pragma once

#define KAI_GEMV(f) kai_##f##_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod

constexpr int64_t kMaxRows = 16;
// The dense projections of at least this many rows with the GEMM kernel (FRAME_QWEN4_GEMM_ROWS, for tests)
const int64_t kGemmRows = [] {
  const char* e = std::getenv("FRAME_QWEN4_GEMM_ROWS");
  return e ? std::atoll(e) : 3;
}();

// FRAME_QWEN4_DEBUG_TIMING: the time from barrier to barrier, per source line of the stage
// (per number of tokens of the step)
struct StageTimes {
  static constexpr int kLines = 4096;
  double ticks[kMaxRows + 1][kLines] = {};
  int64_t calls[kMaxRows + 1][kLines] = {};
  int T = 1;
  int64_t last = 0;
  // The first stage of a parallel region is counted as its line + 2048 (it includes the threads' start)
  bool region_start = false;
};
StageTimes g_stage_times;
inline int64_t now_ticks() {
  int64_t t;
  __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
  return t;
}
bool stage_timing() {
  static const bool v = std::getenv("FRAME_QWEN4_DEBUG_TIMING") != nullptr;
  return v;
}

// The threads of one parallel region: blocks from a shared counter, a spinning barrier between the stages.
class Team {
 public:
  explicit Team(int n) : n_(n) {}
  int size() const { return n_; }
  // All threads; returns when each block of f(0..blocks) is done.
  template <typename F>
  void blocks(int tid, int64_t blocks, const F& f, int line = __builtin_LINE()) {
    work(blocks, f);
    barrier(tid, [] {}, line);
  }
  // Without the barrier (to be followed by one)
  template <typename F>
  void work(int64_t blocks, const F& f) {
    for (int64_t b; (b = next_.fetch_add(1, std::memory_order_relaxed)) < blocks;) f(b);
  }
  // The last thread to arrive resets the counter and runs `last`.
  template <typename F>
  void barrier(int, const F& last, int line = __builtin_LINE()) {
    const int64_t phase = phase_.load(std::memory_order_relaxed);
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_) {
      last();
      if (stage_timing()) {
        const int64_t t = now_ticks();
        if (g_stage_times.region_start) line = line % 2048 + 2048, g_stage_times.region_start = false;
        g_stage_times.ticks[g_stage_times.T][line % StageTimes::kLines] += double(t - g_stage_times.last);
        ++g_stage_times.calls[g_stage_times.T][line % StageTimes::kLines];
        g_stage_times.last = t;
      }
      next_.store(0, std::memory_order_relaxed);
      arrived_.store(0, std::memory_order_relaxed);
      phase_.store(phase + 1, std::memory_order_release);
      return;
    }
    wait_until(phase_, [phase](int64_t p) { return p != phase; });  // spins, then wfe (qwen4_ops.cpp)
  }
  void barrier(int tid, int line = __builtin_LINE()) {
    barrier(tid, [] {}, line);
  }

 private:
  const int n_;
  alignas(64) std::atomic<int64_t> next_{0};
  alignas(64) std::atomic<int> arrived_{0};
  alignas(64) std::atomic<int64_t> phase_{0};
};

// T: the tokens of the step (for the statistics)
template <typename F>
void run_team(int64_t T, const F& f) {
  const int n = at::get_num_threads();
  g_stage_times.T = int(std::clamp<int64_t>(T, 1, kMaxRows));
  Team team(n);
  g_stage_times.last = now_ticks();
  g_stage_times.region_start = true;
#pragma omp parallel num_threads(n)
  {
    TORCH_INTERNAL_ASSERT(omp_get_num_threads() == n);
    f(team, omp_get_thread_num());
  }
}

using Vf = at::vec::Vectorized<float>;

inline float32x4_t sigmoid4(float32x4_t x) {
  return static_cast<float32x4_t>(Vf(1.f) / (Vf(1.f) + (Vf(0.f) - Vf(x)).exp_u20()));
}
inline float32x4_t silu4(float32x4_t x) {
  return static_cast<float32x4_t>(Vf(x) / (Vf(1.f) + (Vf(0.f) - Vf(x)).exp_u20()));
}
inline void store_bf16x8(uint16_t* p, float32x4_t lo, float32x4_t hi) {
  vst1q_u16(p, vreinterpretq_u16_bf16(vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(lo), hi)));
}

// Rows packed for both the GEMV kernel (per row) and, for 4 rows and more, the GEMM kernel (tiles of 4 rows)
struct PackedX {
  PackedRows gemv;
  std::vector<uint8_t> gemm;
  bool has_gemm = false;
  int64_t rows = 0, K = 0;
  void resize(int64_t r, int64_t k) {
    rows = r, K = k, has_gemm = false;
    const size_t mr = KAI_GEMV(get_mr)(), kr = KAI_GEMV(get_kr)(), sr = KAI_GEMV(get_sr)();
    gemv.stride = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(1, size_t(K), mr, kr, sr);
    if (gemv.data.size() < gemv.stride * size_t(r)) gemv.data.resize(gemv.stride * size_t(r));
  }
  void pack_row(const float* x, int64_t r) {
    const size_t mr = KAI_GEMV(get_mr)(), kr = KAI_GEMV(get_kr)(), sr = KAI_GEMV(get_sr)();
    kai_run_lhs_quant_pack_qai8dxp_f32(1, size_t(K), mr, kr, sr, 0, x, size_t(K) * sizeof(float),
                                       gemv.data.data() + size_t(r) * gemv.stride);
  }
  // All rows; also for the GEMM kernel, which reads a block of the weight once for 4 rows
  void pack_all(const float* x, int64_t r, int64_t k) {
    resize(r, k);
    for (int64_t i = 0; i < r; ++i) pack_row(x + i * k, i);
    if (r >= kGemmRows) pack_rows4(x, r, k, gemm), has_gemm = true;
  }
};

// Columns [n0, n0 + 32) of packed rows [r0, r0 + rows) times the packed int4 weight w [N, K] -> y (stride ldy)
inline void gemv_cols(const PackedX& x, int64_t r0, int64_t rows, const uint8_t* w, int64_t n0, float* y, int64_t ldy) {
  if (x.has_gemm && r0 == 0 && rows == x.rows) {
    gemm_cols32(x.gemm.data(), rows, x.K, w, n0, y + n0, ldy);
    return;
  }
  const float inf = std::numeric_limits<float>::infinity();
  const uint8_t* wb = w + KAI_GEMV(get_rhs_packed_offset)(size_t(n0), size_t(x.K), kGroup);
  for (int64_t r = 0; r < rows; ++r)
    KAI_GEMV(run)(1, kGemvCols, size_t(x.K), kGroup, x.gemv.row(r0 + r), wb, y + r * ldy + n0,
                  size_t(ldy) * sizeof(float), sizeof(float), -inf, inf);
}

// A Gated DeltaNet layer before and during a verification step (more than 1 token): the convolution's history and the
// step's inputs [3 + T, C], q, k, v after the convolution [T, C], b and a [T, 64], the SSM state
struct SavedStep {
  std::vector<uint16_t> hist, qkv;
  std::vector<float> ba, ssm;
  int64_t tokens = 0, slot = 0;
};

struct HcCtx {
  at::Tensor norm, down_q, down_s, up_q, up_s, inject;  // inject [hc, hc * H] bf16 (empty: none)
  // The scales in FP16, which decoding reads: 2.1 instead of 2.4 MB per projection (hc_mix for prompts rounds the
  // dequantized weights to BF16, a larger difference)
  at::Tensor down_h, up_h;
  std::vector<float> inj;  // [T, hc] of the current step
};

struct LayerCtx {
  HcCtx attn, mlp;
  // Gated DeltaNet
  at::Tensor in_proj, ba, conv, a_log, dt_bias, norm, out_proj, conv_state, ssm_state;
  bool gdn = false;
  SavedStep saved;
  // QSA attention: q and gate [16 * 512], k, v; the indexer's projection; the norms
  at::Tensor qkv_proj, index_proj, q_norm, k_norm, o_proj;
  // and the rest of qsa.py's constants (decode_register_qsa): cos_sin float32, the indexer's norms
  at::Tensor cos_sin, index_q_norm, index_k_norm;
  double eps_q = 0, eps_index = 0, scale = 0;
  int64_t ratio = 0, index_heads = 0, block_topk = 0, width = 0;
  // MoE
  // router_q4: an int4 copy of the router (KleidiAI), for the previous layer's guess of this layer's experts
  at::Tensor router, router_q4, shared_gate, shared_gu, shared_down;
  int64_t gate_up_bytes = 0, intermediate = 0, top_k = 0;
};

struct DecodeState {
  std::vector<LayerCtx> layers;
  float eps_hc = 1e-6f, eps_norm = 1e-6f;
  int64_t hc = 4, H = 2048;
  // Work arrays, kept between the calls
  std::vector<uint16_t> normed, qkv_in, qkv;
  std::vector<int8_t> nq, gq;
  std::vector<float> ns, gs, g, x, z, qkvz, ba, y, o, logits, next_logits, sg;
  PackedX xp, op;
};
DecodeState& decode_state() {
  static DecodeState* s = new DecodeState();
  return *s;
}

template <typename T>
T* fit(std::vector<T>& v, int64_t n) {
  if (int64_t(v.size()) < n) v.resize(size_t(n));
  return v.data();
}
inline const uint16_t* bf(const at::Tensor& t) { return reinterpret_cast<const uint16_t*>(t.const_data_ptr()); }

// Row of int8 weights wr [G * 32] with FP16 scales sr times a quantized row (matmul_i8's inner loop)
inline float dot_q8(const int8_t* wr, const float16_t* sr, const int8_t* xr, const float* xsr, int64_t G) {
  float32x4_t acc = vdupq_n_f32(0);
  for (int64_t g = 0; g < G; g += 4) {
    int32x4_t s[4];
    for (int i = 0; i < 4; ++i) {
      const int8_t *w = wr + (g + i) * 32, *x = xr + (g + i) * 32;
      s[i] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w), vld1q_s8(x)), vld1q_s8(w + 16), vld1q_s8(x + 16));
    }
    const int32x4_t d = vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]));
    acc = vfmaq_f32(acc, vcvtq_f32_s32(d), vmulq_f32(vcvt_f32_f16(vld1_f16(sr + g)), vld1q_f32(xsr + g)));
  }
  return vaddvq_f32(acc);
}
inline const float16_t* f16(const at::Tensor& t) { return reinterpret_cast<const float16_t*>(t.const_data_ptr()); }

inline float dot_bf16(const uint16_t* a, const float* b, int64_t n) {
  float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
  for (int64_t d = 0; d < n; d += 8) {
    float32x4_t lo, hi;
    load_bf16x8(a + d, lo, hi);
    a0 = vfmaq_f32(a0, lo, vld1q_f32(b + d));
    a1 = vfmaq_f32(a1, hi, vld1q_f32(b + d + 4));
  }
  return vaddvq_f32(vaddq_f32(a0, a1));
}

// hc_mix for a few rows: hyper [T, hc * H] bf16 -> x [T, H] float32 (BF16 values, as hc_mix returns them), the
// injection weights in c.inj. Ends with a barrier.
void hc_mix_team(Team& team, int tid, DecodeState& s, HcCtx& c, const uint16_t* hyper, int64_t T, float* x) {
  const int64_t H = s.H, hc = s.hc, HH = H * hc, G = HH / 32, R = c.down_q.size(0), RG = R / 32;
  static uint16_t* normed;
  static int8_t *nq, *gq;
  static float *ns, *gs, *g, *inj;
  team.barrier(tid, [&] {
    normed = fit(s.normed, T * HH);
    nq = fit(s.nq, T * HH), ns = fit(s.ns, T * G);
    g = fit(s.g, T * R), gq = fit(s.gq, T * R), gs = fit(s.gs, T * RG);
    inj = fit(c.inj, T * hc);
  });
  const uint16_t* wn = bf(c.norm);
  // RMSNorm per stream, rounded to BF16, and quantized to int8
  team.blocks(tid, T * hc, [&](int64_t i) {
    const uint16_t* xr = hyper + i * H;
    uint16_t* nr = normed + i * H;
    const uint16_t* w = wn + (i % hc) * H;
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    for (int64_t d = 0; d < H; d += 8) {
      float32x4_t lo, hi;
      load_bf16x8(xr + d, lo, hi);
      s0 = vfmaq_f32(s0, lo, lo);
      s1 = vfmaq_f32(s1, hi, hi);
    }
    const float r = 1.f / std::sqrt(vaddvq_f32(vaddq_f32(s0, s1)) / float(H) + s.eps_hc);
    const float32x4_t one = vdupq_n_f32(1.f);
    alignas(16) float f[32];
    for (int64_t d = 0; d < H; d += 32) {
      for (int64_t e = 0; e < 32; e += 8) {
        float32x4_t lo, hi, wl, wh;
        load_bf16x8(xr + d + e, lo, hi);
        load_bf16x8(w + d + e, wl, wh);
        store_bf16x8(nr + d + e, vmulq_f32(vmulq_n_f32(lo, r), vaddq_f32(one, wl)),
                     vmulq_f32(vmulq_n_f32(hi, r), vaddq_f32(one, wh)));
        load_bf16x8(nr + d + e, lo, hi);
        vst1q_f32(f + e, lo);
        vst1q_f32(f + e + 4, hi);
      }
      quantize_q8(f, 1, nq + i * H + d, ns + (i * H + d) / 32);
    }
  });
  const auto* dq = c.down_q.const_data_ptr<int8_t>();
  const float16_t* ds = f16(c.down_h);
  const bool has_inject = c.inject.numel() > 0;
  // The down projection in blocks of 8 rows (16 left the fastest core idle at the end), the injection weights
  const int64_t db = R / 8, ib = has_inject ? hc : 0;
  const uint16_t* iw = has_inject ? bf(c.inject) : nullptr;
  team.work(db + ib, [&](int64_t b) {
    if (b < db) {
      for (int64_t n = b * 8; n < (b + 1) * 8; ++n)
        for (int64_t t = 0; t < T; ++t) g[t * R + n] = dot_q8(dq + n * HH, ds + n * G, nq + t * HH, ns + t * G, G);
      return;
    }
    const int64_t i = b - db;
    for (int64_t t = 0; t < T; ++t) {
      const uint16_t *nr = normed + t * HH, *wr = iw + i * HH;
      float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
      for (int64_t d = 0; d < HH; d += 8) {
        float32x4_t lo, hi, wl, wh;
        load_bf16x8(nr + d, lo, hi);
        load_bf16x8(wr + d, wl, wh);
        a0 = vfmaq_f32(a0, lo, wl);
        a1 = vfmaq_f32(a1, hi, wh);
      }
      inj[t * hc + i] = 2.f / (1.f + std::exp(-vaddvq_f32(vaddq_f32(a0, a1)) / float(hc)));
    }
  });
  team.barrier(tid, [&] {
    for (int64_t i = 0; i < T * R; i += 4) vst1q_f32(g + i, silu4(vmulq_n_f32(vld1q_f32(g + i), 1.f / float(hc))));
    quantize_q8(g, T * RG, gq, gs);
  });
  // The up projection and the mean over the streams of sigmoid(up) * normed, in blocks of 32 values
  constexpr int64_t UB = 32;
  const auto* uq = c.up_q.const_data_ptr<int8_t>();
  const float16_t* us = f16(c.up_h);
  team.blocks(tid, H / UB, [&](int64_t b) {
    alignas(16) float u[UB];
    for (int64_t t = 0; t < T; ++t) {
      float32x4_t sum[UB / 4];
      for (auto& v : sum) v = vdupq_n_f32(0);
      for (int64_t st = 0; st < hc; ++st) {
        const int64_t n0 = st * H + b * UB;
        for (int64_t n = 0; n < UB; ++n)
          u[n] = dot_q8(uq + (n0 + n) * R, us + (n0 + n) * RG, gq + t * R, gs + t * RG, RG);
        for (int64_t n = 0; n < UB; n += 8) {
          float32x4_t lo, hi;
          load_bf16x8(normed + t * HH + n0 + n, lo, hi);
          sum[n / 4] = vaddq_f32(sum[n / 4], vmulq_f32(lo, sigmoid4(vld1q_f32(u + n))));
          sum[n / 4 + 1] = vaddq_f32(sum[n / 4 + 1], vmulq_f32(hi, sigmoid4(vld1q_f32(u + n + 4))));
        }
      }
      uint16_t r[8];
      for (int64_t n = 0; n < UB; n += 8) {  // rounded to BF16
        float32x4_t lo, hi;
        store_bf16x8(r, vmulq_n_f32(sum[n / 4], 1.f / float(hc)), vmulq_n_f32(sum[n / 4 + 1], 1.f / float(hc)));
        load_bf16x8(r, lo, hi);
        vst1q_f32(x + t * H + b * UB + n, lo);
        vst1q_f32(x + t * H + b * UB + n + 4, hi);
      }
    }
  });
}

// hyper[t, s, d0:d1] += out[t, d0:d1] * inj[t, s], BF16
inline void hc_combine_cols(uint16_t* hyper, const float* out, const float* inj, int64_t t, int64_t hc, int64_t H,
                            int64_t d0, int64_t d1) {
  for (int64_t st = 0; st < hc; ++st) {
    const float w = inj[t * hc + st];
    uint16_t* h = hyper + (t * hc + st) * H;
    for (int64_t d = d0; d < d1; d += 8) {
      float32x4_t lo, hi;
      load_bf16x8(h + d, lo, hi);
      store_bf16x8(h + d, vaddq_f32(lo, vmulq_n_f32(vld1q_f32(out + d), w)),
                   vaddq_f32(hi, vmulq_n_f32(vld1q_f32(out + d + 4), w)));
    }
  }
}

// One head of the Gated DeltaNet's recurrence for one token (vLLM's fused_sigmoid_gating_delta_rule_update_cpu):
// S [D, D] float32, rows of keys; q, k, v [D] BF16: S = g S + k (beta (v - g k S))^T, o = q S / sqrt(D), with q and k
// scaled by qs and ks. Both passes go through the 64 KB of the state row by row, 4 rows at a time; vLLM's kernel goes
// through all 128 rows twice for every 8 columns.
void gdn_head(const uint16_t* q, const uint16_t* k, const uint16_t* v, float qs, float ks, float g, float beta,
              float* S, float* o) {
  constexpr int64_t D = 128;
  alignas(64) float kf[D], qf[D], dt[D];
  const float qn = qs / std::sqrt(float(D));
  for (int64_t d = 0; d < D; d += 8) {
    float32x4_t lo, hi;
    load_bf16x8(k + d, lo, hi);
    vst1q_f32(kf + d, vmulq_n_f32(lo, ks)), vst1q_f32(kf + d + 4, vmulq_n_f32(hi, ks));
    load_bf16x8(q + d, lo, hi);
    vst1q_f32(qf + d, vmulq_n_f32(lo, qn)), vst1q_f32(qf + d + 4, vmulq_n_f32(hi, qn));
  }
  std::memset(dt, 0, sizeof(dt));
  for (int64_t i = 0; i < D; i += 4) {  // dt = k S
    const float32x4_t kv = vld1q_f32(kf + i);
    const float* s = S + i * D;
    for (int64_t c = 0; c < D; c += 8) {
      if (c % 16 == 0)
        for (int64_t r = 4; r < 8; ++r) __builtin_prefetch(s + r * D + c, 1);
      float32x4_t a = vld1q_f32(dt + c), b = vld1q_f32(dt + c + 4);
      a = vfmaq_laneq_f32(a, vld1q_f32(s + c), kv, 0), b = vfmaq_laneq_f32(b, vld1q_f32(s + c + 4), kv, 0);
      a = vfmaq_laneq_f32(a, vld1q_f32(s + D + c), kv, 1), b = vfmaq_laneq_f32(b, vld1q_f32(s + D + c + 4), kv, 1);
      a = vfmaq_laneq_f32(a, vld1q_f32(s + 2 * D + c), kv, 2), b = vfmaq_laneq_f32(b, vld1q_f32(s + 2 * D + c + 4), kv, 2);
      a = vfmaq_laneq_f32(a, vld1q_f32(s + 3 * D + c), kv, 3), b = vfmaq_laneq_f32(b, vld1q_f32(s + 3 * D + c + 4), kv, 3);
      vst1q_f32(dt + c, a), vst1q_f32(dt + c + 4, b);
    }
  }
  for (int64_t c = 0; c < D; c += 8) {  // dt = beta (v - g dt)
    float32x4_t lo, hi;
    load_bf16x8(v + c, lo, hi);
    vst1q_f32(dt + c, vmulq_n_f32(vfmsq_n_f32(lo, vld1q_f32(dt + c), g), beta));
    vst1q_f32(dt + c + 4, vmulq_n_f32(vfmsq_n_f32(hi, vld1q_f32(dt + c + 4), g), beta));
  }
  std::memset(o, 0, D * sizeof(float));
  for (int64_t i = 0; i < D; i += 4) {
    const float32x4_t kv = vld1q_f32(kf + i), qv = vld1q_f32(qf + i);
    float* s = S + i * D;
    for (int64_t c = 0; c < D; c += 4) {
      const float32x4_t d = vld1q_f32(dt + c);
      const float32x4_t s0 = vfmaq_laneq_f32(vmulq_n_f32(vld1q_f32(s + c), g), d, kv, 0);
      const float32x4_t s1 = vfmaq_laneq_f32(vmulq_n_f32(vld1q_f32(s + D + c), g), d, kv, 1);
      const float32x4_t s2 = vfmaq_laneq_f32(vmulq_n_f32(vld1q_f32(s + 2 * D + c), g), d, kv, 2);
      const float32x4_t s3 = vfmaq_laneq_f32(vmulq_n_f32(vld1q_f32(s + 3 * D + c), g), d, kv, 3);
      vst1q_f32(s + c, s0), vst1q_f32(s + D + c, s1), vst1q_f32(s + 2 * D + c, s2), vst1q_f32(s + 3 * D + c, s3);
      float32x4_t a = vfmaq_laneq_f32(vld1q_f32(o + c), s0, qv, 0);
      a = vfmaq_laneq_f32(a, s1, qv, 1);
      a = vfmaq_laneq_f32(a, s2, qv, 2);
      vst1q_f32(o + c, vfmaq_laneq_f32(a, s3, qv, 3));
    }
  }
}

inline float softplus1(float x) { return x > 20.f ? x : x < -20.f ? std::exp(x) : std::log1p(std::exp(x)); }

// The recurrence of head h for one token: qkv [C] BF16, ba [64], the head's state S -> o [128]
inline void gdn_token(const LayerCtx& l, const uint16_t* qkv, const float* ba, int64_t h, float* S, float* o) {
  constexpr int64_t D = 128, Hk = 16, Hv = 32;
  const uint16_t *q = qkv + h / 2 * D, *k = q + Hk * D, *v = qkv + 2 * Hk * D + h * D;
  float32x4_t sq = vdupq_n_f32(0), sk = vdupq_n_f32(0);
  for (int64_t d = 0; d < D; d += 8) {
    sq = vbfdotq_f32(sq, bf16x8(q + d), bf16x8(q + d));
    sk = vbfdotq_f32(sk, bf16x8(k + d), bf16x8(k + d));
  }
  const float a = ba[Hv + h] + from_bf16(bf(l.dt_bias)[h]);
  const float g = std::exp(-std::exp(l.a_log.const_data_ptr<float>()[h]) * softplus1(a));
  // vLLM's kernel computes beta in BF16 (std::exp of a BFloat16 returns one), this one in float32
  gdn_head(q, k, v, 1.f / std::sqrt(vaddvq_f32(sq) + 1e-5f), 1.f / std::sqrt(vaddvq_f32(sk) + 1e-5f), g,
           1.f / (1.f + std::exp(-ba[h])), S, o);
}

// A Gated DeltaNet layer's attention half: hyper += inject * out_proj(norm(recurrence(conv(in_proj(mix(hyper))))))
void gdn_team(Team& team, int tid, DecodeState& s, LayerCtx& l, uint16_t* hyper, int64_t T, int64_t slot) {
  constexpr int64_t D = 128, Hk = 16, Hv = 32, C = 2 * Hk * D + Hv * D;  // q, k, v channels
  const int64_t H = s.H, N = C + Hv * D;
  static float *x, *qkvz, *ba, *o;
  static uint16_t *hist, *qkv;
  team.barrier(tid, [&] { x = fit(s.x, T * H); });
  hc_mix_team(team, tid, s, l.attn, hyper, T, x);
  team.barrier(tid, [&] {
    s.xp.pack_all(x, T, H);
    qkvz = fit(s.qkvz, T * N), ba = fit(s.ba, T * 2 * Hv), o = fit(s.o, T * Hv * D);
    hist = fit(s.qkv_in, (T + 3) * C), qkv = fit(s.qkv, T * C);
  });
  const auto* iw = l.in_proj.const_data_ptr<uint8_t>();
  const uint16_t* bw = bf(l.ba);
  // The input projections; q, k and v rounded to BF16 behind the 3 tokens of the convolution's history
  const at::Tensor& cs = l.conv_state;  // [slots, 3, C] or [slots, C, 3]
  const bool dim_first = cs.size(1) == C;
  auto* csp = reinterpret_cast<uint16_t*>(cs.data_ptr()) + slot * cs.stride(0);
  const int64_t s_w = cs.stride(dim_first ? 2 : 1), s_c = cs.stride(dim_first ? 1 : 2);
  team.blocks(tid, N / kGemvCols + 8, [&](int64_t b) {
    if (b >= N / kGemvCols) {
      const int64_t i = b - N / kGemvCols;
      for (int64_t n = i * 8; n < (i + 1) * 8; ++n)
        for (int64_t t = 0; t < T; ++t)
          ba[t * 2 * Hv + n] = from_bf16(to_bf16(dot_bf16(bw + n * H, x + t * H, H)));
      return;
    }
    const int64_t n0 = b * kGemvCols;
    gemv_cols(s.xp, 0, T, iw, n0, qkvz, N);
    if (n0 >= C) return;
    for (int64_t t = 0; t < T; ++t)
      for (int64_t c = n0; c < n0 + kGemvCols; c += 8)
        store_bf16x8(hist + (t + 3) * C + c, vld1q_f32(qkvz + t * N + c), vld1q_f32(qkvz + t * N + c + 4));
    for (int64_t w = 0; w < 3; ++w) {
      if (s_c == 1) {
        std::memcpy(hist + w * C + n0, csp + w * s_w + n0, kGemvCols * 2);
      } else {
        for (int64_t c = n0; c < n0 + kGemvCols; ++c) hist[w * C + c] = csp[w * s_w + c * s_c];
      }
    }
    // The depthwise convolution (4 taps, vLLM's packed weights: per 8 channels 2 pairs of taps) and its SiLU
    for (int64_t c = n0; c < n0 + kGemvCols; c += 8) {
      const uint16_t* wp = bf(l.conv) + c * 4;
      const bfloat16x8_t w0 = bf16x8(wp), w1 = bf16x8(wp + 8), w2 = bf16x8(wp + 16), w3 = bf16x8(wp + 24);
      for (int64_t t = 0; t < T; ++t) {
        const uint16x8_t a0 = vld1q_u16(hist + t * C + c), a1 = vld1q_u16(hist + (t + 1) * C + c);
        const uint16x8_t a2 = vld1q_u16(hist + (t + 2) * C + c), a3 = vld1q_u16(hist + (t + 3) * C + c);
        float32x4_t lo = vbfdotq_f32(vdupq_n_f32(0), vreinterpretq_bf16_u16(vzip1q_u16(a0, a1)), w0);
        float32x4_t hi = vbfdotq_f32(vdupq_n_f32(0), vreinterpretq_bf16_u16(vzip2q_u16(a0, a1)), w1);
        lo = vbfdotq_f32(lo, vreinterpretq_bf16_u16(vzip1q_u16(a2, a3)), w2);
        hi = vbfdotq_f32(hi, vreinterpretq_bf16_u16(vzip2q_u16(a2, a3)), w3);
        store_bf16x8(qkv + t * C + c, silu4(lo), silu4(hi));
      }
    }
    for (int64_t w = 0; w < 3; ++w) {  // the last 3 tokens
      const uint16_t* src = hist + (T + w) * C;
      if (s_c == 1) {
        std::memcpy(csp + w * s_w + n0, src + n0, kGemvCols * 2);
      } else {
        for (int64_t c = n0; c < n0 + kGemvCols; ++c) csp[w * s_w + c * s_c] = src[c];
      }
    }
  });
  // The recurrence and the gated RMSNorm per head
  if (T > 1 && tid == 0) {
    SavedStep& v = l.saved;
    v.tokens = T, v.slot = slot;
    v.hist.assign(hist, hist + (T + 3) * C), v.qkv.assign(qkv, qkv + T * C), v.ba.assign(ba, ba + T * 2 * Hv);
    fit(v.ssm, Hv * D * D);
  }
  if (T > 1) team.barrier(tid);
  float* ss = l.ssm_state.data_ptr<float>() + slot * l.ssm_state.stride(0);
  const uint16_t* nw = bf(l.norm);
  team.blocks(tid, Hv, [&](int64_t h) {
    alignas(64) float f[D];
    if (T > 1) std::memcpy(l.saved.ssm.data() + h * D * D, ss + h * D * D, D * D * sizeof(float));
    for (int64_t t = 0; t < T; ++t) {
      gdn_token(l, qkv + t * C, ba + t * 2 * Hv, h, ss + h * D * D, f);
      float32x4_t sum = vdupq_n_f32(0);
      uint16_t r[8];
      for (int64_t d = 0; d < D; d += 8) {  // rounded to BF16, as vLLM's kernel returns it
        float32x4_t lo, hi;
        store_bf16x8(r, vld1q_f32(f + d), vld1q_f32(f + d + 4));
        load_bf16x8(r, lo, hi);
        vst1q_f32(f + d, lo), vst1q_f32(f + d + 4, hi);
        sum = vfmaq_f32(vfmaq_f32(sum, lo, lo), hi, hi);
      }
      const float n = 1.f / std::sqrt(vaddvq_f32(sum) / float(D) + s.eps_norm);
      const float* z = qkvz + t * N + C + h * D;
      float* oh = o + (t * Hv + h) * D;
      for (int64_t d = 0; d < D; d += 8) {
        float32x4_t wl, wh;
        load_bf16x8(nw + d, wl, wh);
        vst1q_f32(oh + d, vmulq_f32(vmulq_f32(vmulq_n_f32(vld1q_f32(f + d), n), wl), sigmoid4(vld1q_f32(z + d))));
        vst1q_f32(oh + d + 4,
                  vmulq_f32(vmulq_f32(vmulq_n_f32(vld1q_f32(f + d + 4), n), wh), sigmoid4(vld1q_f32(z + d + 4))));
      }
    }
  });
  static float* y;
  team.barrier(tid, [&] {
    s.op.pack_all(o, T, Hv * D);
    y = fit(s.y, T * H);
  });
  const auto* ow = l.out_proj.const_data_ptr<uint8_t>();
  team.blocks(tid, H / kGemvCols, [&](int64_t b) {
    gemv_cols(s.op, 0, T, ow, b * kGemvCols, y, H);
    for (int64_t t = 0; t < T; ++t)
      hc_combine_cols(hyper, y + t * H, l.attn.inj.data(), t, s.hc, H, b * kGemvCols, (b + 1) * kGemvCols);
  });
}

// The routed experts of one step: what moe_experts_cached prepares and computes, in stages of the team
struct MoeStep {
  // The distinct experts: weights, the tokens that use them with their router weights (rows of the packed activations)
  struct Expert {
    int64_t id;
    const uint8_t* w;
    std::shared_ptr<IoPool::Group> loading;  // null: in the cache
    int rows;
    int64_t token[kMaxRows];
    float weight[kMaxRows];
    int64_t first;  // its first (expert, token) pair
  };
  std::vector<Expert> experts;
  std::vector<int64_t> now;  // the experts computed in the current pass
  int64_t pairs = 0;
  std::vector<float> h, a, y;  // per pair: gate and up [2 I], SiLU(gate) * up [I], output [H]
  PackedX aq;
  // Per expert with at least kGemmRows tokens (verification steps): its tokens' x and SiLU(gate) * up rows packed for
  // the GEMM kernel, which reads each block of the weight once for 4 rows (the GEMV kernel once per row)
  std::vector<std::vector<uint8_t>> xg, ag;
  std::vector<float> gather;
};
MoeStep& moe_step() {
  static MoeStep* m = new MoeStep();
  return *m;
}

// FRAME_QWEN4_SKIP_WEIGHT, as in moe_experts_cached
float decode_skip_weight() {
  static const float v = [] {
    const char* e = std::getenv("FRAME_QWEN4_SKIP_WEIGHT");
    return e ? float(std::atof(e)) : 0.0f;
  }();
  return v;
}
// FRAME_QWEN4_DRAFT_SKIP_WEIGHT: the skip weight for the drafted tokens of a verification step (all but its first;
// default: FRAME_QWEN4_SKIP_WEIGHT). Lossy: the accepted tokens' states and the logits that accept them use fewer experts.
float decode_draft_skip_weight() {
  static const float v = [] {
    const char* e = std::getenv("FRAME_QWEN4_DRAFT_SKIP_WEIGHT");
    return e ? float(std::atof(e)) : decode_skip_weight();
  }();
  return v;
}
// FRAME_QWEN4_SKIP_LATE=1: the experts below the skip weight that are still being read when the others are done are
// left out too, instead of waiting for them
bool decode_skip_late() {
  static const bool v = [] {
    const char* e = std::getenv("FRAME_QWEN4_SKIP_LATE");
    return e && std::atoi(e) != 0;
  }();
  return v;
}

struct DecodeStats {
  double prep = 0, wait = 0, acquire = 0, prefetch = 0;
  int64_t layers = 0, pairs = 0, skipped = 0, late = 0, waited = 0, distinct = 0, shared_rows = 0;
};
// Per number of tokens of the step (g_stage_times.T)
DecodeStats g_decode_stats_by_T[kMaxRows + 1];
#define g_decode_stats g_decode_stats_by_T[g_stage_times.T]

// The router's choice for T tokens and the cache: fills m.experts (thread 0). logits [T, E], BF16 values.
void moe_select(LayerCtx& l, int64_t layer, int64_t T, float* logits, MoeStep& m) {
  const int64_t E = l.router.size(0), k = l.top_k;
  ExpertCache& cache = expert_cache();
  m.experts.clear();
  m.pairs = 0;
  std::vector<int64_t> order(static_cast<size_t>(E));
  for (int64_t t = 0; t < T; ++t) {
    const float skip = t == 0 ? decode_skip_weight() : decode_draft_skip_weight();
    float* p = logits + t * E;
    const float mx = *std::max_element(p, p + E);
    float32x4_t sum = vdupq_n_f32(0);
    for (int64_t e = 0; e < E; e += 4) {
      const float32x4_t v = static_cast<float32x4_t>(Vf(vsubq_f32(vld1q_f32(p + e), vdupq_n_f32(mx))).exp());
      vst1q_f32(p + e, v);
      sum = vaddq_f32(sum, v);
    }
    const float total = vaddvq_f32(sum);
    for (int64_t e = 0; e < E; ++e) order[size_t(e)] = e;
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [p](int64_t a, int64_t b) { return p[a] > p[b] || (p[a] == p[b] && a < b); });
    float top = 0, kept = 0;
    float w[64];
    bool out[64];
    for (int64_t j = 0; j < k; ++j) top += w[j] = p[order[size_t(j)]] / total;
    for (int64_t j = 0; j < k; ++j) {
      w[j] /= top;
      // (not if an earlier token of the step reads it anyway)
      const int64_t id = order[size_t(j)];
      out[j] = skip > 0 && w[j] < skip && !cache.present(layer, id) &&
               std::none_of(m.experts.begin(), m.experts.end(), [id](const auto& e) { return e.id == id; });
      if (!out[j]) kept += w[j];
    }
    if (kept <= 0) std::fill(out, out + k, false), kept = 1.f;
    for (int64_t j = 0; j < k; ++j) {
      if (out[j]) {
        ++g_decode_stats.skipped;
        continue;
      }
      const int64_t id = order[size_t(j)];
      auto it = std::find_if(m.experts.begin(), m.experts.end(), [id](const auto& e) { return e.id == id; });
      if (it == m.experts.end()) it = m.experts.insert(it, MoeStep::Expert{id, nullptr, nullptr, 0, {}, {}, 0});
      it->token[it->rows] = t;
      it->weight[it->rows++] = w[j] / kept;
      ++m.pairs;
    }
  }
  std::vector<int64_t> ids;
  for (const auto& e : m.experts) ids.push_back(e.id);
  std::vector<size_t> missing;
  std::vector<std::shared_ptr<IoPool::Group>> loading;
  const auto a0 = std::chrono::steady_clock::now();
  const std::vector<uint8_t*> slots = cache.acquire(layer, ids, missing, loading);
  g_decode_stats.acquire += std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count();
  int64_t first = 0;
  for (size_t i = 0; i < m.experts.size(); ++i) m.experts[i].w = slots[i], m.experts[i].first = first, first += m.experts[i].rows;
  for (size_t i = 0; i < missing.size(); ++i) m.experts[missing[i]].loading = loading[i];
}

// Starts reading the likely experts of layer `layer` (its router applied to the previous layer's input: logits [T, E])
void moe_prefetch(int64_t layer, int64_t T, int64_t E, const float* logits) {
  static const int64_t pk = [] {
    const char* e = std::getenv("FRAME_QWEN4_PREFETCH_K");
    return e ? std::atoll(e) : 8;
  }();
  // FRAME_QWEN4_PREFETCH_WEIGHT: only experts with at least this predicted router weight
  static const float pw = [] {
    const char* e = std::getenv("FRAME_QWEN4_PREFETCH_WEIGHT");
    return e ? float(std::atof(e)) : 0.0f;
  }();
  std::vector<int64_t> order(static_cast<size_t>(E)), likely;
  for (int64_t t = 0; t < T; ++t) {
    const float* p = logits + t * E;
    for (int64_t e = 0; e < E; ++e) order[size_t(e)] = e;
    std::partial_sort(order.begin(), order.begin() + pk, order.end(), [p](int64_t a, int64_t b) { return p[a] > p[b]; });
    float top = 0;
    for (int64_t j = 0; j < pk; ++j) top += std::exp(p[order[size_t(j)]] - p[order[0]]);
    for (int64_t j = 0; j < pk; ++j) {
      const int64_t e = order[size_t(j)];
      if (std::exp(p[e] - p[order[0]]) >= pw * top && std::find(likely.begin(), likely.end(), e) == likely.end())
        likely.push_back(e);
    }
  }
  if (!likely.empty()) expert_cache().prefetch(layer, likely, true);
}

// The experts m.now (and the shared expert's down projection, if shared_y): all stages. Ends with a barrier.
void experts_team(Team& team, int tid, DecodeState& s, LayerCtx& l, MoeStep& m, int64_t T, const float* x,
                  float* shared_h, float* shared_y) {
  const int64_t I = l.intermediate, I2 = 2 * I, H = s.H, guB = I2 / kGemvCols, dB = H / kGemvCols;
  const int64_t E = int64_t(m.now.size()), P = m.pairs;
  // FRAME_QWEN4_EXPERT_GEMM_ROWS: the experts of at least this many tokens with the GEMM kernel (default kGemmRows)
  static const int64_t gemm_rows = [] {
    const char* e = std::getenv("FRAME_QWEN4_EXPERT_GEMM_ROWS");
    return e ? std::atoll(e) : kGemmRows;
  }();
  auto gemm = [&](const MoeStep::Expert& e) { return e.rows >= gemm_rows; };
  bool any = false;
  for (const int64_t i : m.now) any |= gemm(m.experts[size_t(i)]);
  if (any) {
    team.barrier(tid, [&] {
      m.xg.resize(m.experts.size()), m.ag.resize(m.experts.size());
      fit(m.gather, int64_t(m.experts.size()) * kMaxRows * H);
    });
    team.blocks(tid, E, [&](int64_t i) {
      const auto& e = m.experts[size_t(m.now[size_t(i)])];
      if (!gemm(e)) return;
      float* g = m.gather.data() + m.now[size_t(i)] * kMaxRows * H;
      for (int r = 0; r < e.rows; ++r) std::memcpy(g + r * H, x + e.token[r] * H, size_t(H) * sizeof(float));
      pack_rows4(g, e.rows, H, m.xg[size_t(m.now[size_t(i)])]);
    });
  }
  team.blocks(tid, E * guB, [&](int64_t b) {
    const int64_t j = m.now[size_t(b / guB)], n0 = b % guB * kGemvCols;
    const auto& e = m.experts[size_t(j)];
    if (gemm(e)) {
      gemm_cols32(m.xg[size_t(j)].data(), e.rows, H, e.w, n0, m.h.data() + e.first * I2 + n0, I2);
      return;
    }
    for (int r = 0; r < e.rows; ++r) gemv_cols(s.xp, e.token[r], 1, e.w, n0, m.h.data() + (e.first + r) * I2, I2);
  });
  // SiLU(gate) * up, quantized per row; the shared expert's rows behind those of the pairs
  team.blocks(tid, E + (shared_h ? 1 : 0), [&](int64_t i) {
    const bool sh = i == E;
    const int64_t first = sh ? P : m.experts[size_t(m.now[size_t(i)])].first;
    const int64_t rows = sh ? T : m.experts[size_t(m.now[size_t(i)])].rows;
    for (int64_t r = 0; r < rows; ++r) {
      const float* h = sh ? shared_h + r * I2 : m.h.data() + (first + r) * I2;
      float* a = m.a.data() + (first + r) * I;
      for (int64_t c = 0; c < I; c += 4) vst1q_f32(a + c, vmulq_f32(silu4(vld1q_f32(h + c)), vld1q_f32(h + I + c)));
      m.aq.pack_row(a, first + r);
    }
    if (!sh && gemm(m.experts[size_t(m.now[size_t(i)])]))
      pack_rows4(m.a.data() + first * I, rows, I, m.ag[size_t(m.now[size_t(i)])]);
  });
  team.blocks(tid, (E + (shared_y ? 1 : 0)) * dB, [&](int64_t b) {
    const int64_t i = b / dB, n0 = b % dB * kGemvCols;
    if (i == E) {
      gemv_cols(m.aq, P, T, l.shared_down.const_data_ptr<uint8_t>(), n0, shared_y, H);
      return;
    }
    const int64_t j = m.now[size_t(i)];
    const auto& e = m.experts[size_t(j)];
    if (gemm(e)) {
      gemm_cols32(m.ag[size_t(j)].data(), e.rows, I, e.w + l.gate_up_bytes, n0, m.y.data() + e.first * H + n0, H);
      return;
    }
    gemv_cols(m.aq, e.first, e.rows, e.w + l.gate_up_bytes, n0, m.y.data() + e.first * H, H);
  });
}

// The MoE half of a layer: hyper += inject * (sigmoid(gate) * shared(x) + sum of the routed experts), x = mix(hyper)
void moe_team(Team& team, int tid, DecodeState& s, LayerCtx& l, LayerCtx* next, int64_t layer, uint16_t* hyper,
              int64_t T) {
  const int64_t H = s.H, E = l.router.size(0), I = l.intermediate, I2 = 2 * I;
  MoeStep& m = moe_step();
  static float *x, *logits, *next_logits, *shared_h, *shared_y, *sg, *o;
  static std::chrono::steady_clock::time_point t0;
  team.barrier(tid, [&] { x = fit(s.x, T * H); });
  hc_mix_team(team, tid, s, l.mlp, hyper, T, x);
  team.barrier(tid, [&] {
    logits = fit(s.logits, T * E), next_logits = next ? fit(s.next_logits, T * E) : nullptr;
    sg = fit(s.sg, T), o = fit(s.o, T * H);
    shared_h = fit(s.y, T * (I2 + H)), shared_y = shared_h + T * I2;
  });
  // The router, the shared expert's gate, the quantized activations; the next layer's router in BF16 here only without
  // its int4 copy
  const bool next_q4 = next && next->router_q4.defined();
  const uint16_t *rw = bf(l.router), *nw = next && !next_q4 ? bf(next->router) : nullptr, *gw = bf(l.shared_gate);
  const int64_t rb = E / 16;
  team.blocks(tid, 1 + rb * (nw ? 2 : 1), [&](int64_t b) {
    if (b == 0) {
      s.xp.pack_all(x, T, H);
      for (int64_t t = 0; t < T; ++t) {
        const float v = from_bf16(to_bf16(dot_bf16(gw, x + t * H, H)));
        sg[t] = 1.f / (1.f + std::exp(-v));
      }
      return;
    }
    const bool nx = b > rb;
    const uint16_t* w = nx ? nw : rw;
    float* y = nx ? next_logits : logits;
    for (int64_t e = (b - 1) % rb * 16, end = e + 16; e < end; ++e)
      for (int64_t t = 0; t < T; ++t) {
        const float v = dot_bf16(w + e * H, x + t * H, H);
        y[t * E + e] = nx ? v : from_bf16(to_bf16(v));
      }
  });
  // Thread 0 chooses the experts and starts the reads, the others compute the shared expert's first half and the
  // guess of the next layer's router (int4) meanwhile
  if (tid == 0) {
    t0 = std::chrono::steady_clock::now();
    moe_select(l, layer, T, logits, m);
    m.now.clear();
    for (size_t i = 0; i < m.experts.size(); ++i)
      if (!m.experts[i].loading) m.now.push_back(int64_t(i));
    m.aq.resize(m.pairs + T, I);
    fit(m.h, m.pairs * I2), fit(m.a, (m.pairs + T) * I), fit(m.y, m.pairs * H);
    g_decode_stats.prep += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  const auto* gu = l.shared_gu.const_data_ptr<uint8_t>();
  const uint8_t* nq = next_q4 ? next->router_q4.const_data_ptr<uint8_t>() : nullptr;
  team.blocks(tid, I2 / kGemvCols + (nq ? E / kGemvCols : 0), [&](int64_t b) {
    if (b < I2 / kGemvCols) {
      gemv_cols(s.xp, 0, T, gu, b * kGemvCols, shared_h, I2);
    } else {
      gemv_cols(s.xp, 0, T, nq, (b - I2 / kGemvCols) * kGemvCols, next_logits, E);
    }
  });
  if (tid == 0 && next) {
    const auto p0 = std::chrono::steady_clock::now();
    moe_prefetch(layer + 1, T, E, next_logits);
    g_decode_stats.prefetch += std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count();
  }
  experts_team(team, tid, s, l, m, T, x, shared_h, shared_y);
  // The experts that were being read
  static bool more;
  team.barrier(tid, [&] {
    m.now.clear();
    const auto w0 = std::chrono::steady_clock::now();
    const float skip = decode_skip_late() ? decode_skip_weight() : 0.f;
    float lost[kMaxRows] = {};
    for (size_t i = 0; i < m.experts.size(); ++i) {
      auto& e = m.experts[i];
      if (!e.loading) continue;
      if (!e.loading->done()) {
        const float mw = *std::max_element(e.weight, e.weight + e.rows);
        if (mw < skip) {
          for (int r = 0; r < e.rows; ++r) lost[e.token[r]] += e.weight[r], e.weight[r] = 0;
          ++g_decode_stats.late;
          continue;
        }
        ++g_decode_stats.waited;
        e.loading->spin_wait();
      }
      m.now.push_back(int64_t(i));
    }
    for (auto& e : m.experts)
      for (int r = 0; r < e.rows; ++r)
        if (lost[e.token[r]] > 0 && lost[e.token[r]] < 0.999f) e.weight[r] /= 1.f - lost[e.token[r]];
    more = !m.now.empty();
    g_decode_stats.wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
    g_decode_stats.pairs += m.pairs;
    g_decode_stats.distinct += int64_t(m.experts.size());
    for (const auto& e : m.experts) g_decode_stats.shared_rows += e.rows > 1 ? e.rows : 0;
    ++g_decode_stats.layers;
  });
  if (more) experts_team(team, tid, s, l, m, T, x, nullptr, nullptr);
  team.blocks(tid, H / 64, [&](int64_t b) {
    const int64_t d0 = b * 64, d1 = d0 + 64;
    for (int64_t t = 0; t < T; ++t) {
      float* ot = o + t * H;
      for (int64_t d = d0; d < d1; d += 4) vst1q_f32(ot + d, vmulq_n_f32(vld1q_f32(shared_y + t * H + d), sg[t]));
    }
    for (const auto& e : m.experts)
      for (int r = 0; r < e.rows; ++r) {
        if (e.weight[r] == 0) continue;
        const float* y = m.y.data() + (e.first + r) * H;
        float* ot = o + e.token[r] * H;
        for (int64_t d = d0; d < d1; d += 4) vst1q_f32(ot + d, vfmaq_n_f32(vld1q_f32(ot + d), vld1q_f32(y + d), e.weight[r]));
      }
    for (int64_t t = 0; t < T; ++t) hc_combine_cols(hyper, o + t * H, l.mlp.inj.data(), t, s.hc, H, d0, d1);
  });
}

HcCtx hc_ctx(const std::vector<at::Tensor>& t, size_t i) {
  HcCtx c;
  c.norm = t[i], c.down_q = t[i + 1], c.down_s = t[i + 2], c.up_q = t[i + 3], c.up_s = t[i + 4], c.inject = t[i + 5];
  c.down_h = c.down_s.to(at::kHalf).contiguous(), c.up_h = c.up_s.to(at::kHalf).contiguous();
  TORCH_CHECK(c.norm.scalar_type() == at::kBFloat16 && c.down_q.size(0) % 128 == 0 && c.up_q.is_contiguous() &&
              c.down_q.is_contiguous() && (c.inject.numel() == 0 || c.inject.scalar_type() == at::kBFloat16));
  return c;
}

// Layer `layer` for decode_layers: hc: 2 x (norm, down_q, down_s, up_q, up_s, inject); gdn: (in_proj, ba, conv, A_log,
// dt_bias, norm, out_proj, conv states, SSM states) or empty; attn: (qkv_proj, the indexer's projection, q_norm, k_norm,
// o_proj) or empty; moe: (router, shared gate, shared
// gate_up, shared down[, the router in int4 (quant.pack_int4)])
void decode_register_layer(int64_t layer, const std::vector<at::Tensor>& hc, const std::vector<at::Tensor>& gdn,
                           const std::vector<at::Tensor>& attn, const std::vector<at::Tensor>& moe,
                           int64_t gate_up_bytes, int64_t intermediate, int64_t top_k) {
  DecodeState& s = decode_state();
  if (int64_t(s.layers.size()) <= layer) s.layers.resize(size_t(layer + 1));
  LayerCtx& l = s.layers[size_t(layer)];
  l = LayerCtx();
  l.attn = hc_ctx(hc, 0), l.mlp = hc_ctx(hc, 6);
  s.hc = l.attn.inject.size(0), s.H = l.attn.norm.numel() / s.hc;
  const int64_t H = s.H, I = intermediate;
  if (!gdn.empty()) {
    l.gdn = true;
    l.in_proj = gdn[0], l.ba = gdn[1], l.conv = gdn[2], l.a_log = gdn[3], l.dt_bias = gdn[4], l.norm = gdn[5];
    l.out_proj = gdn[6], l.conv_state = gdn[7], l.ssm_state = gdn[8];
    TORCH_CHECK(l.in_proj.nbytes() == size_t(12288 / 8 * block_stride(H)) &&
                l.out_proj.nbytes() == size_t(H / 8 * block_stride(4096)) && l.ba.scalar_type() == at::kBFloat16 &&
                l.ba.size(0) == 64 && l.conv.numel() == 8192 * 4 && l.conv.scalar_type() == at::kBFloat16 &&
                l.a_log.scalar_type() == at::kFloat && l.dt_bias.scalar_type() == at::kBFloat16 &&
                l.norm.numel() == 128 && l.norm.scalar_type() == at::kBFloat16 &&
                l.conv_state.scalar_type() == at::kBFloat16 && l.ssm_state.scalar_type() == at::kFloat &&
                l.ssm_state[0].numel() == 32 * 128 * 128 && l.ssm_state[0].is_contiguous(),
                "decode_register_layer: unexpected Gated DeltaNet tensors");
  }
  if (!attn.empty()) {
    l.qkv_proj = attn[0], l.index_proj = attn[1], l.o_proj = attn[4];
    l.q_norm = attn[2].to(at::kFloat).contiguous(), l.k_norm = attn[3].to(at::kFloat).contiguous();
    TORCH_CHECK(l.qkv_proj.nbytes() == size_t(9216 / 8 * block_stride(H)) && l.index_proj.size(0) == 640 &&
                l.index_proj.scalar_type() == at::kBFloat16 && l.q_norm.numel() == 256 && l.k_norm.numel() == 256 &&
                l.o_proj.nbytes() == size_t(H / 8 * block_stride(4096)),
                "decode_register_layer: unexpected attention tensors");
  }
  l.router = moe[0], l.shared_gate = moe[1], l.shared_gu = moe[2], l.shared_down = moe[3];
  if (moe.size() > 4) {
    l.router_q4 = moe[4];
    TORCH_CHECK(l.router_q4.nbytes() == size_t(l.router.size(0) / 8 * block_stride(H)) && l.router.size(0) % kGemvCols == 0,
                "decode_register_layer: unexpected int4 router");
  }
  l.gate_up_bytes = gate_up_bytes, l.intermediate = I, l.top_k = top_k;
  TORCH_CHECK(l.router.scalar_type() == at::kBFloat16 && l.shared_gate.scalar_type() == at::kBFloat16 &&
              l.shared_gu.nbytes() == size_t(2 * I / 8 * block_stride(H)) &&
              l.shared_down.nbytes() == size_t(H / 8 * block_stride(I)) && expert_cache().enabled() && top_k <= 64,
              "decode_register_layer: unexpected MoE tensors");
}

// The Gated DeltaNet layers from `first` on, as many as `slots` (of their states), for hyper [T, hc * H] bf16, in place
void decode_layers(at::Tensor& hyper, int64_t first, at::IntArrayRef slots) {
  DecodeState& s = decode_state();
  const int64_t T = hyper.size(0);
  TORCH_CHECK(T <= kMaxRows && hyper.is_contiguous() && hyper.scalar_type() == at::kBFloat16 &&
              hyper.size(1) == s.hc * s.H && first + int64_t(slots.size()) <= int64_t(s.layers.size()));
  auto* h = reinterpret_cast<uint16_t*>(hyper.data_ptr());
  run_team(T, [&](Team& team, int tid) {
    for (int64_t i = first; i < first + int64_t(slots.size()); ++i) {
      LayerCtx& l = s.layers[size_t(i)];
      TORCH_INTERNAL_ASSERT(l.gdn);
      gdn_team(team, tid, s, l, h, T, slots[size_t(i - first)]);
      moe_team(team, tid, s, l, i + 1 < int64_t(s.layers.size()) ? &s.layers[size_t(i + 1)] : nullptr, i, h, T);
    }
  });
}

// An attention layer up to its attention (Qwen4ExpCPUQSAAttention.forward): mix(hyper), the projections, the norms and
// the rotation. cos_sin [positions, 2 * 32] float32, positions [T]. Returns q [T, 16, 256] float32, k, v [T, 2, 256]
// BF16, the gate (before its sigmoid) [T, 4096] float32 and the indexer's projection [T, 640] BF16; the injection
// weights are kept for decode_moe.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> decode_attn_input(
    const at::Tensor& hyper, int64_t layer, const at::Tensor& positions, const at::Tensor& cos_sin, double eps) {
  constexpr int64_t D = 256, Hq = 16, Hkv = 2, Q = Hq * 2 * D, N = Q + 2 * Hkv * D, R = 640;
  DecodeState& s = decode_state();
  LayerCtx& l = s.layers[size_t(layer)];
  const int64_t T = hyper.size(0), H = s.H, half = cos_sin.size(1) / 2;
  TORCH_CHECK(T <= kMaxRows && l.qkv_proj.defined() && cos_sin.scalar_type() == at::kFloat && half % 4 == 0);
  const auto fo = hyper.options().dtype(at::kFloat);
  at::Tensor q = at::empty({T, Hq, D}, fo), k = at::empty({T, Hkv, D}, hyper.options());
  at::Tensor v = at::empty({T, Hkv, D}, hyper.options()), gate = at::empty({T, Hq * D}, fo);
  at::Tensor pq = at::empty({T, R}, hyper.options());
  float *qp = q.data_ptr<float>(), *gp = gate.data_ptr<float>();
  auto *kp = reinterpret_cast<uint16_t*>(k.data_ptr()), *vp = reinterpret_cast<uint16_t*>(v.data_ptr());
  auto* pp = reinterpret_cast<uint16_t*>(pq.data_ptr());
  float *x = fit(s.x, T * H), *y = fit(s.qkvz, T * N);
  const auto* w = l.qkv_proj.const_data_ptr<uint8_t>();
  const uint16_t* iw = bf(l.index_proj);
  const at::Tensor pos = positions.to(at::kLong).contiguous();
  const int64_t* ps = pos.const_data_ptr<int64_t>();
  const float* cs = cos_sin.const_data_ptr<float>();
  run_team(T, [&](Team& team, int tid) {
    hc_mix_team(team, tid, s, l.attn, bf(hyper), T, x);
    team.barrier(tid, [&] { s.xp.pack_all(x, T, H); });
    team.blocks(tid, N / kGemvCols + R / 16, [&](int64_t b) {
      if (b < N / kGemvCols) {
        gemv_cols(s.xp, 0, T, w, b * kGemvCols, y, N);
        return;
      }
      const int64_t n0 = (b - N / kGemvCols) * 16;
      for (int64_t n = n0; n < n0 + 16; ++n)
        for (int64_t t = 0; t < T; ++t) pp[t * R + n] = to_bf16(dot_bf16(iw + n * H, x + t * H, H));
    });
    // Per head: q and its gate, k, v; norm and rotation rounded to BF16, as vLLM's
    team.blocks(tid, T * (Hq + Hkv), [&](int64_t i) {
      const int64_t t = i / (Hq + Hkv), h = i % (Hq + Hkv);
      uint16_t b[D];
      float f[D];
      const bool query = h < Hq;
      const float* src = y + t * N + (query ? h * 2 * D : Q + (h - Hq) * D);
      for (int64_t d = 0; d < D; d += 8) store_bf16x8(b + d, vld1q_f32(src + d), vld1q_f32(src + d + 4));
      gemma_rms_norm(b, query ? l.q_norm : l.k_norm, D, float(eps), f);
      rope_neox(f, cs + ps[t] * 2 * half, half);
      if (query) {
        for (int64_t d = 0; d < D; ++d) qp[(t * Hq + h) * D + d] = from_bf16(to_bf16(f[d]));
        std::memcpy(gp + (t * Hq + h) * D, src + D, D * sizeof(float));
      } else {
        uint16_t* kd = kp + (t * Hkv + h - Hq) * D;
        uint16_t* vd = vp + (t * Hkv + h - Hq) * D;
        const float* vs = y + t * N + Q + (Hkv + h - Hq) * D;
        for (int64_t d = 0; d < D; d += 8) {
          store_bf16x8(kd + d, vld1q_f32(f + d), vld1q_f32(f + d + 4));
          store_bf16x8(vd + d, vld1q_f32(vs + d), vld1q_f32(vs + d + 4));
        }
      }
    });
  });
  return {q, k, v, gate, pq};
}

// The rest of an attention layer: hyper += inject * o_proj(attn * sigmoid(gate)), then its MoE half, in place.
// attn [T, 16, 256] and gate [T, 4096] float32.
void decode_attn_output(at::Tensor& hyper, const at::Tensor& attn, const at::Tensor& gate, int64_t layer) {
  DecodeState& s = decode_state();
  const int64_t T = hyper.size(0), O = gate.size(1), H = s.H;
  TORCH_CHECK(attn.scalar_type() == at::kFloat && attn.is_contiguous() && attn.numel() == T * O &&
              gate.scalar_type() == at::kFloat && gate.is_contiguous());
  auto* h = reinterpret_cast<uint16_t*>(hyper.data_ptr());
  LayerCtx& l = s.layers[size_t(layer)];
  const float *a = attn.const_data_ptr<float>(), *g = gate.const_data_ptr<float>();
  float *o = fit(s.o, T * O), *y = fit(s.y, T * H);
  for (int64_t i = 0; i < T * O; i += 4) vst1q_f32(o + i, vmulq_f32(vld1q_f32(a + i), sigmoid4(vld1q_f32(g + i))));
  s.op.pack_all(o, T, O);
  const auto* w = l.o_proj.const_data_ptr<uint8_t>();
  run_team(T, [&](Team& team, int tid) {
    team.blocks(tid, H / kGemvCols, [&](int64_t b) {
      gemv_cols(s.op, 0, T, w, b * kGemvCols, y, H);
      for (int64_t t = 0; t < T; ++t)
        hc_combine_cols(h, y + t * H, l.attn.inj.data(), t, s.hc, H, b * kGemvCols, (b + 1) * kGemvCols);
    });
    moe_team(team, tid, s, l, layer + 1 < int64_t(s.layers.size()) ? &s.layers[size_t(layer + 1)] : nullptr, layer, h, T);
  });
}

// The final mixer (norm, down_q, down_s, up_q, up_s of hc_mix): [T, H] bf16
at::Tensor decode_mixer(const at::Tensor& hyper, const std::vector<at::Tensor>& hc) {
  DecodeState& s = decode_state();
  const int64_t T = hyper.size(0);
  static HcCtx c;  // converted once
  if (!c.down_q.defined() || !c.down_q.is_same(hc[1])) c = hc_ctx(hc, 0);
  at::Tensor out = at::empty({T, s.H}, hyper.options());
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  float* x = fit(s.x, T * s.H);
  run_team(T, [&](Team& team, int tid) { hc_mix_team(team, tid, s, c, bf(hyper), T, x); });
  for (int64_t d = 0; d < T * s.H; d += 8) store_bf16x8(op + d, vld1q_f32(x + d), vld1q_f32(x + d + 4));
  return out;
}

// After a verification step: the recurrent states of all Gated DeltaNet layers after its first `keep` tokens
void decode_rollback(int64_t keep) {
  constexpr int64_t D = 128, Hv = 32, C = 8192;
  DecodeState& s = decode_state();
  std::vector<LayerCtx*> ls;
  for (auto& l : s.layers)
    if (l.gdn && l.saved.tokens > keep) ls.push_back(&l);
  run_team(keep, [&](Team& team, int tid) {
    team.blocks(tid, int64_t(ls.size()) * (Hv + 1), [&](int64_t i) {
      LayerCtx& l = *ls[size_t(i / (Hv + 1))];
      const SavedStep& v = l.saved;
      const int64_t h = i % (Hv + 1);
      if (h < Hv) {
        float f[D];
        float* S = l.ssm_state.data_ptr<float>() + v.slot * l.ssm_state.stride(0) + h * D * D;
        std::memcpy(S, v.ssm.data() + h * D * D, D * D * sizeof(float));
        for (int64_t t = 0; t < keep; ++t) gdn_token(l, v.qkv.data() + t * C, v.ba.data() + t * 2 * Hv, h, S, f);
        return;
      }
      const at::Tensor& cs = l.conv_state;
      const bool dim_first = cs.size(1) == C;
      auto* csp = reinterpret_cast<uint16_t*>(cs.data_ptr()) + v.slot * cs.stride(0);
      const int64_t s_w = cs.stride(dim_first ? 2 : 1), s_c = cs.stride(dim_first ? 1 : 2);
      for (int64_t w = 0; w < 3; ++w)
        for (int64_t c = 0; c < C; ++c) csp[w * s_w + c * s_c] = v.hist[size_t((keep + w) * C + c)];
    });
  });
  for (auto* l : ls) l->saved.tokens = 0;
}

// The rest of qsa.py's constants of attention layer `layer`, for decode_attn: cos_sin [positions, 2 * half] float32,
// the norms of the indexer's queries and keys and their epsilon, the q/k norms' epsilon, the compression ratio, the
// indexer's heads, the groups selected, the width of a selection and the attention's scale
void decode_register_qsa(int64_t layer, const at::Tensor& cos_sin, const at::Tensor& index_q_norm,
                         const at::Tensor& index_k_norm, double eps_index, double eps_q, int64_t ratio,
                         int64_t index_heads, int64_t block_topk, int64_t width, double scale) {
  LayerCtx& l = decode_state().layers[size_t(layer)];
  TORCH_CHECK(l.qkv_proj.defined() && cos_sin.scalar_type() == at::kFloat && cos_sin.is_contiguous(),
              "decode_register_qsa: register the layer first");
  l.cos_sin = cos_sin, l.index_q_norm = index_q_norm, l.index_k_norm = index_k_norm;
  l.eps_index = eps_index, l.eps_q = eps_q, l.ratio = ratio, l.index_heads = index_heads;
  l.block_topk = block_topk, l.width = width, l.scale = scale;
}

// The scores of NT (1 or 2) queries for 8 keys kr[c * stride]: a [NT][2 pairs of heads][D4][2 heads x 4 dims] bf16
// (as qsa_scores_mmla packs them) -> out[t][8]
template <int NT>
inline void score_tile(const uint16_t* a, int64_t D4, const uint16_t* kr, int64_t stride, float (*out)[8]) {
  float32x4_t acc[NT][2][4];
#pragma GCC unroll 8
  for (int i = 0; i < NT * 2 * 4; ++i) acc[i / 8][i / 4 % 2][i % 4] = vdupq_n_f32(0.f);
  for (int64_t d4 = 0; d4 < D4; ++d4) {
    bfloat16x8_t bv[4];
#pragma GCC unroll 4
    for (int c = 0; c < 4; ++c)
      bv[c] = vreinterpretq_bf16_u16(
          vcombine_u16(vld1_u16(kr + 2 * c * stride + 4 * d4), vld1_u16(kr + (2 * c + 1) * stride + 4 * d4)));
#pragma GCC unroll 2
    for (int t = 0; t < NT; ++t)
#pragma GCC unroll 2
      for (int hp = 0; hp < 2; ++hp) {
        const bfloat16x8_t av = bf16x8(a + ((t * 2 + hp) * D4 + d4) * 8);
#pragma GCC unroll 4
        for (int c = 0; c < 4; ++c) acc[t][hp][c] = vbfmmlaq_f32(acc[t][hp][c], av, bv[c]);
      }
  }
  const float32x4_t zero = vdupq_n_f32(0.f);
  for (int t = 0; t < NT; ++t)
    for (int c = 0; c < 4; ++c) {
      const float32x4_t r = vaddq_f32(vmaxq_f32(acc[t][0][c], zero), vmaxq_f32(acc[t][1][c], zero));
      vst1_f32(out[t] + 2 * c, vadd_f32(vget_low_f32(r), vget_high_f32(r)));
    }
}

// QSAIndexerCPU._scores for a few queries: [n, m] = the sum over the heads of relu(q . key) for the compressed keys
// of groups 0..m of one request; q [n, 4, hd] float32, compressed [blocks, rows, hd] bf16, block_table: the
// request's blocks. BF16 matrix instructions on the queries rounded to bf16, as qsa_scores_mmla for the prompts, on
// the keys where they are in the cache. (2026-12-22; float32 FMAs took,
// over 32256 groups and ten layers, 5.2 ms for one query and 32 ms for 8, now 2.7 and 5.5 ms: one query reads the
// 80 MB of keys at ~31 GB/s.)
at::Tensor qsa_scores(const at::Tensor& q, const at::Tensor& compressed, const at::Tensor& block_table, int64_t m) {
  const int64_t n = q.size(0), hd = q.size(2), rows = compressed.size(1), D4 = hd / 4;
  TORCH_CHECK(q.is_contiguous() && q.scalar_type() == at::kFloat && q.size(1) == 4 && hd % 4 == 0 && hd <= 256 &&
              compressed.stride(2) == 1 && compressed.scalar_type() == at::kBFloat16 &&
              block_table.numel() * rows >= m);
  const at::Tensor bt = block_table.to(at::kLong).contiguous();
  const int64_t* table = bt.const_data_ptr<int64_t>();
  at::Tensor out = at::empty({n, m}, q.options());
  const float* qp = q.const_data_ptr<float>();
  float* op = out.data_ptr<float>();
  const auto* cp = reinterpret_cast<const uint16_t*>(compressed.const_data_ptr());
  const int64_t s0 = compressed.stride(0), s1 = compressed.stride(1);
  std::vector<uint16_t> qa(size_t(n * 4 * hd));
  for (int64_t t = 0; t < n; ++t)
    for (int64_t hp = 0; hp < 2; ++hp)
      for (int64_t d4 = 0; d4 < D4; ++d4) {
        const float* h0 = qp + (t * 4 + 2 * hp) * hd + 4 * d4;
        vst1q_u16(qa.data() + ((t * 2 + hp) * D4 + d4) * 8,
                  vreinterpretq_u16_bf16(vcombine_bf16(vcvt_bf16_f32(vld1q_f32(h0)), vcvt_bf16_f32(vld1q_f32(h0 + hd)))));
      }
  at::parallel_for(0, (m + 7) / 8, 16, [&](int64_t a, int64_t b) {
    uint16_t tmp[8 * 256];
    float v[2][8];
    for (int64_t kb = a; kb < b; ++kb) {
      const int64_t j = kb * 8, cnt = std::min<int64_t>(8, m - j);
      const uint16_t* kr = cp + table[j / rows] * s0 + (j % rows) * s1;
      int64_t stride = s1;
      if (cnt < 8 || j % rows + 8 > rows) {  // the last keys, or keys of two blocks: copied, padded with zeros
        std::fill(tmp, tmp + 8 * hd, uint16_t(0));
        for (int64_t i = 0; i < cnt; ++i)
          std::memcpy(tmp + i * hd, cp + table[(j + i) / rows] * s0 + ((j + i) % rows) * s1, size_t(hd) * 2);
        kr = tmp, stride = hd;
      }
      for (int64_t t = 0; t < n; t += 2) {
        const int64_t nt = std::min<int64_t>(2, n - t);
        if (nt == 2) score_tile<2>(qa.data() + t * 4 * hd, D4, kr, stride, v);
        else score_tile<1>(qa.data() + t * 4 * hd, D4, kr, stride, v);
        for (int64_t i = 0; i < nt; ++i) std::memcpy(op + (t + i) * m + j, v[i], size_t(cnt) * sizeof(float));
      }
    }
  });
  return out;
}

// A QSA layer's decoding step of one request, in place: decode_attn_input, then Qwen4ExpCPUQSAAttention._attend
// (qsa_prepare, the indexer's scores and qsa_select, qsa_attention), then decode_attn_output (with the MoE half). The
// Python between these ops took ~0.4 ms per layer. The caches as qsa.py has them: kv_cache [blocks, Hkv, block_size,
// 2 D] (bf16; or 2 (D / 2 + D / 16) bytes of NVFP4 rows), ring [blocks, capacity, 1, hd], compressed [blocks, rows, 1,
// hd]; the metadata of the main cache (slot_mapping, block_table), of the ring (raw_*) and of the compressed keys
// (comp_block_table, visible, logical_positions).
void decode_attn(at::Tensor& hyper, int64_t layer, const at::Tensor& positions, at::Tensor& kv_cache, at::Tensor& ring,
                 at::Tensor& compressed, const at::Tensor& slot_mapping, const at::Tensor& block_table,
                 const at::Tensor& raw_query_start_loc, const at::Tensor& raw_seq_lens,
                 const at::Tensor& raw_block_table, const at::Tensor& raw_slot_mapping, int64_t raw_tokens,
                 const at::Tensor& token_to_req, const at::Tensor& comp_block_table, const at::Tensor& visible,
                 const at::Tensor& logical_positions) {
  const LayerCtx& l = decode_state().layers[size_t(layer)];
  TORCH_CHECK(l.cos_sin.defined(), "decode_attn: decode_register_qsa first");
  const int64_t n = hyper.size(0);
  auto [q, k, v, gate, pq] = decode_attn_input(hyper, layer, positions, l.cos_sin, l.eps_q);
  const int64_t D = q.size(2);
  // [blocks, block_size, Hkv, 2 C]: C = D (bf16) or D / 2 + D / 16 bytes (NVFP4 rows)
  const at::Tensor kv = kv_cache.transpose(1, 2);
  const int64_t C = kv.size(3) / 2;
  TORCH_CHECK(C == (kv_cache.scalar_type() == at::kByte ? D / 2 + D / 16 : D), "decode_attn: the K/V cache's rows");
  at::Tensor key_cache = kv.narrow(3, 0, C), value_cache = kv.narrow(3, C, C);
  at::Tensor rv = ring.select(2, 0), cv = compressed.select(2, 0);
  const at::Tensor iq = qsa_prepare(k, v, key_cache, value_cache, slot_mapping.narrow(0, 0, n), pq,
                                    positions.narrow(0, 0, n), l.cos_sin, l.index_q_norm, l.index_k_norm, l.eps_index,
                                    rv, raw_query_start_loc, raw_seq_lens, raw_block_table, raw_slot_mapping,
                                    raw_tokens, cv, comp_block_table, l.ratio, l.index_heads);
  const at::Tensor vis = visible.narrow(0, 0, n).to(at::kLong), ttr = token_to_req.narrow(0, 0, n).to(at::kInt);
  const int64_t* vp = vis.const_data_ptr<int64_t>();
  const int64_t max_visible = *std::max_element(vp, vp + n);
  const int32_t* tp = ttr.const_data_ptr<int32_t>();
  TORCH_CHECK(std::all_of(tp, tp + n, [&](int32_t r) { return r == tp[0]; }), "decode_attn: one request");
  at::Tensor scores = at::empty({0}, iq.options());
  if (max_visible > l.block_topk) {
    scores = qsa_scores(iq, cv, comp_block_table[tp[0]], max_visible);
  }
  auto [rows, count] = qsa_select(scores, vis, logical_positions.narrow(0, 0, n), l.block_topk, l.ratio, l.width);
  const at::Tensor out = qsa_attention(q, key_cache, value_cache, block_table.to(at::kInt), ttr, rows, count, l.scale);
  decode_attn_output(hyper, out, gate, layer);
}

// The PLE layer (Qwen4ExpCPUPLELayer.forward) for a few tokens, in place: hyper += gated + conv with
// key, value = kv_proj(embeddings), gate = sign(a) sqrt(|a|) for a = norm_key(key) . norm_query(hyper) / sqrt(H) per stream,
// gated = sigmoid(gate) value, conv = silu(dilated depthwise convolution of norm_conv(gated)).
// embeddings [T, E] and the weights BF16 (kv [hc * H + H, E], conv [hc * H, K]); state: the slot's history [window, hc * H]
// BF16 (strided), updated. Returns the history and the convolution's inputs [window + T, hc * H], for a rollback.
at::Tensor decode_ple(at::Tensor& hyper, const at::Tensor& embeddings, const at::Tensor& kv, const at::Tensor& norm_key,
                      const at::Tensor& norm_query, const at::Tensor& norm_conv, const at::Tensor& conv,
                      at::Tensor& state, double eps) {
  const int64_t T = hyper.size(0), HH = hyper.size(1), E = embeddings.size(1), H = kv.size(0) - HH, hc = HH / H;
  const int64_t W = state.size(0), K = conv.size(1), dil = W / (K - 1);
  TORCH_CHECK(T <= kMaxRows && hyper.is_contiguous() && embeddings.is_contiguous() && kv.is_contiguous() &&
              conv.is_contiguous() && kv.size(1) == E && conv.size(0) == HH && state.size(1) == HH && W % (K - 1) == 0 &&
              state.scalar_type() == at::kBFloat16 && kv.scalar_type() == at::kBFloat16 && kv.size(0) % 16 == 0);
  at::Tensor seq = at::empty({W + T, HH}, hyper.options());
  auto* sq = reinterpret_cast<uint16_t*>(seq.data_ptr());
  auto* st = reinterpret_cast<uint16_t*>(state.data_ptr());
  auto* hp = reinterpret_cast<uint16_t*>(hyper.data_ptr());
  const int64_t sw = state.stride(0), sc = state.stride(1), N = HH + H;
  const uint16_t *w = bf(kv), *cw = bf(conv), *nk = bf(norm_key), *nq = bf(norm_query), *nc = bf(norm_conv);
  std::vector<float> x(size_t(T * E)), y(size_t(T * N));
  const uint16_t* ep = bf(embeddings);
  for (int64_t i = 0; i < T * E; ++i) x[size_t(i)] = from_bf16(ep[i]);
  // Gemma's RMSNorm of float32 values, rounded to BF16
  auto norm = [&](const float* a, const uint16_t* wn, float* o) {
    float32x4_t s0 = vdupq_n_f32(0);
    for (int64_t d = 0; d < H; d += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + d), vld1q_f32(a + d));
    const float r = 1.f / std::sqrt(vaddvq_f32(s0) / float(H) + float(eps));
    for (int64_t d = 0; d < H; ++d) o[d] = from_bf16(to_bf16(a[d] * r * (1.f + from_bf16(wn[d]))));
  };
  run_team(T, [&](Team& team, int tid) {
    team.blocks(tid, N / 16, [&](int64_t b) {
      for (int64_t n = b * 16; n < (b + 1) * 16; ++n)
        for (int64_t t = 0; t < T; ++t)
          y[size_t(t * N + n)] = from_bf16(to_bf16(dot_bf16(w + n * E, x.data() + t * E, E)));
    });
    team.blocks(tid, hc, [&](int64_t s) {
      std::vector<float> f(size_t(4 * H));
      float *k = f.data(), *q = k + H, *g = q + H, *c = g + H;
      const int64_t c0 = s * H;
      for (int64_t i = 0; i < W; ++i)
        for (int64_t d = 0; d < H; ++d) sq[i * HH + c0 + d] = st[i * sw + (c0 + d) * sc];
      for (int64_t t = 0; t < T; ++t) {
        uint16_t* h = hp + t * HH + c0;
        for (int64_t d = 0; d < H; ++d) g[d] = from_bf16(h[d]);
        norm(y.data() + t * N + c0, nk + c0, k);
        norm(g, nq + c0, q);
        float a = 0;
        for (int64_t d = 0; d < H; ++d) a += k[d] * q[d];
        a /= std::sqrt(float(H));
        a = std::sqrt(std::max(std::fabs(a), 1e-6f)) * float((a > 0) - (a < 0));
        const float sg = 1.f / (1.f + std::exp(-a));
        const float* v = y.data() + t * N + HH;
        for (int64_t d = 0; d < H; ++d) g[d] = from_bf16(to_bf16(sg * v[d]));
        norm(g, nc + c0, c);
        uint16_t* in = sq + (W + t) * HH + c0;
        for (int64_t d = 0; d < H; ++d) in[d] = to_bf16(c[d]);
        for (int64_t d = 0; d < H; d += 4) {
          alignas(16) float acc[4];
          for (int64_t e = 0; e < 4; ++e) {
            float u = 0;
            for (int64_t i = 0; i < K; ++i) u += from_bf16(cw[(c0 + d + e) * K + i]) * from_bf16(sq[(t + i * dil) * HH + c0 + d + e]);
            acc[e] = from_bf16(to_bf16(u));  // F.conv1d rounds to the model's dtype before the SiLU
          }
          vst1q_f32(acc, silu4(vld1q_f32(acc)));
          for (int64_t e = 0; e < 4; ++e)
            h[d + e] = to_bf16(from_bf16(h[d + e]) + from_bf16(to_bf16(g[d + e] + from_bf16(to_bf16(acc[e])))));
        }
      }
      for (int64_t i = 0; i < W; ++i)
        for (int64_t d = 0; d < H; ++d) st[i * sw + (c0 + d) * sc] = sq[(T + i) * HH + c0 + d];
    });
  });
  return seq;
}

// (seconds in moe_select, seconds waiting for reads, layers, expert-token pairs, skipped, left out late, waited for,
// seconds in the cache's acquire (part of moe_select), seconds in moe_prefetch), then the cache's counters (totals since
// the start: ExpertCache::counters)
std::vector<double> decode_stats() {
  DecodeStats d;
  for (int b = 1; b <= kMaxRows; ++b) {
    const DecodeStats& e = g_decode_stats_by_T[b];
    if (stage_timing() && e.layers) {
      int64_t f;
      __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
      const double n = double(e.layers);
      fprintf(stderr, "decode_step.h T=%d: %.0f layers, wait %.0f us, waited for %.2f, pairs %.2f, distinct %.2f, pairs of shared experts %.2f, skipped %.2f\n",
              b, n, e.wait / n * 1e6, double(e.waited) / n, double(e.pairs) / n, double(e.distinct) / n,
              double(e.shared_rows) / n, double(e.skipped) / n);
      for (int i = 0; i < StageTimes::kLines; ++i)
        if (g_stage_times.calls[b][i])
          fprintf(stderr, "decode_step.h T=%d:%d: %.1f us x %.2f per layer\n", b, i,
                  g_stage_times.ticks[b][i] / double(f) / double(g_stage_times.calls[b][i]) * 1e6,
                  double(g_stage_times.calls[b][i]) / n);
    }
    d.prep += e.prep, d.wait += e.wait, d.acquire += e.acquire, d.prefetch += e.prefetch, d.layers += e.layers;
    d.pairs += e.pairs, d.skipped += e.skipped, d.late += e.late, d.waited += e.waited;
  }
  if (stage_timing()) std::memset(static_cast<void*>(&g_stage_times), 0, sizeof(g_stage_times)), g_stage_times.T = 1;
  std::vector<double> v{d.prep, d.wait, double(d.layers), double(d.pairs), double(d.skipped), double(d.late),
                        double(d.waited), d.acquire, d.prefetch};
  for (const double c : expert_cache().counters()) v.push_back(c);
  for (auto& e : g_decode_stats_by_T) e = DecodeStats();
  return v;
}

#undef g_decode_stats
#undef KAI_GEMV
