// SPDX-License-Identifier: Apache-2.0
// agx-ai: Cold experts on the Radeon VII (QWEN38_RVII, rvii_protocol.h), the usage counts of the experts
// (QWEN38_EXPERT_USAGE) and the decode trace (QWEN38_DECODE_TRACE). Included by cpu_moe.cpp before the GPU request
// server.
// (vllm-rtx3090-flash-next/cpu_moe/, copied next to it by the Dockerfile; see cpu-moe.patch)

// ---------------------------------------------------------------- agx-ai: cold experts on the Radeon VII
// With QWEN38_RVII=1, a worker process in a ROCm container (rvii_worker, see rvii_protocol.h) keeps some of the cold
// experts in the VRAM of a Radeon VII. For each decode request, the experts that the worker holds are sent to it
// through /dev/shm before the pool starts on the others, and its partial sum is added to the pool's at the end. The
// worker needs ~0.1 ms per layer, the pool ~1 ms, so the worker never delays the answer. If the worker is not ready,
// stops beating or does not answer within QWEN38_RVII_TIMEOUT_US (default 20000), its experts are computed here.
struct Rvii {
  bool want = [] { const char* v = std::getenv("QWEN38_RVII"); return v && v[0] == '1'; }();
  int64_t timeout_ns = [] {
    const char* v = std::getenv("QWEN38_RVII_TIMEOUT_US");
    return (v ? std::atoll(v) : 20000LL) * 1000LL;
  }();
  char* base = nullptr;  // the mapped segment, nullptr until the worker has created it
  int64_t seq = 0;
  uint64_t beat = 0;
  std::chrono::steady_clock::time_point beat_seen{}, next_try{};
  bool was_ready = false;
  int64_t sent = 0, jobs = 0, timeouts = 0;
  RviiHeader* head() const { return reinterpret_cast<RviiHeader*>(base); }
};
Rvii g_rv;

// The worker's segment, if it is ready and alive (heartbeat seen within the last second).
static bool rvii_usable() {
  if (!g_rv.want) return false;
  using clk = std::chrono::steady_clock;
  const auto now = clk::now();
  if (!g_rv.base) {
    if (now < g_rv.next_try) return false;
    g_rv.next_try = now + std::chrono::seconds(1);
    const int fd = ::open("/dev/shm" RVII_SHM_NAME, O_RDWR);
    if (fd < 0) return false;
    void* p = mmap(nullptr, RVII_SHM_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return false;
    auto* h = reinterpret_cast<RviiHeader*>(p);
    if (h->magic != RVII_MAGIC || h->version != RVII_VERSION || h->L != RVII_L || h->E != RVII_E ||
        h->H != static_cast<uint32_t>(H) || h->I != static_cast<uint32_t>(I)) {
      munmap(p, RVII_SHM_BYTES);
      return false;
    }
    g_rv.base = static_cast<char*>(p);
    g_rv.beat = h->heartbeat;
    g_rv.beat_seen = now;
    // Continue the worker's sequence: a restarted CPU side must not repeat an old one.
    g_rv.seq = __atomic_load_n(reinterpret_cast<int64_t*>(g_rv.base + RVII_RESP_OFFSET), __ATOMIC_ACQUIRE);
  }
  const RviiHeader* h = g_rv.head();
  const bool ready = __atomic_load_n(&h->ready, __ATOMIC_ACQUIRE) == 1;
  if (ready != g_rv.was_ready) {
    g_rv.was_ready = ready;
    std::fprintf(stderr, "cpu_moe: Radeon VII expert worker %s (%u experts)\n", ready ? "ready" : "not ready",
                 h->n_experts);
    if (ready) g_rv.beat_seen = now;
  }
  const uint64_t b = __atomic_load_n(&h->heartbeat, __ATOMIC_RELAXED);
  if (b != g_rv.beat) { g_rv.beat = b; g_rv.beat_seen = now; }
  if (ready && now - g_rv.beat_seen < std::chrono::seconds(1)) return true;
  // Not ready or no heartbeat for a second: the worker is loading, has exited or has died. A restarted worker creates
  // a new segment, so drop this mapping and open the segment again (at most once per second).
  if (now - g_rv.beat_seen > std::chrono::seconds(1)) {
    if (g_rv.was_ready) std::fprintf(stderr, "cpu_moe: Radeon VII expert worker gone\n");
    g_rv.was_ready = false;
    munmap(g_rv.base, RVII_SHM_BYTES);
    g_rv.base = nullptr;
    g_rv.next_try = now + std::chrono::seconds(1);
  }
  return false;
}

// With QWEN38_EXPERT_USAGE=<file>, the decode requests of each expert are counted (uint32 [48][512]; the hot experts
// of the GPU too, as their ids are in the request; not the cold ones that the GPU share masked) and written to the
// file every 256 decode steps, e.g. to choose the GPU's and the Radeon VII's experts from real use instead of the
// static rankings.
// agx-ai: decode trace (QWEN38_DECODE_TRACE=<file>) for cpu_moe_bench (analyze_trace.py, the replay mode of bench):
// per decode request {t_req, t_cpu_end, t_done (ns, steady clock), layer, T, ids[80]} (ids[40] before 2026-11-26),
// buffered and written every 4096
// records (the last ones are lost when the server stops).
struct TraceRec { int64_t t_req, t_cpu, t_done; int32_t layer, T; int32_t ids[MAXT * 10]; };
struct DecodeTrace {
  FILE* f = nullptr;
  std::vector<TraceRec> buf;
  int64_t t_cpu = 0;
  DecodeTrace() {
    if (const char* p = std::getenv("QWEN38_DECODE_TRACE")) { f = std::fopen(p, "wb"); buf.reserve(4096); }
  }
  void add(const TraceRec& r) {
    if (!f) return;
    buf.push_back(r);
    if (buf.size() >= 4096) { std::fwrite(buf.data(), sizeof(TraceRec), buf.size(), f); std::fflush(f); buf.clear(); }
  }
};
DecodeTrace g_trace;
// agx-ai: QWEN38_DECODE_XDUMP=<file>: per decode request also {layer, T, ids[40], x[4][H] (FP32)}, for at most
// QWEN38_DECODE_XDUMP_MAX requests (default 24000, ~1 GB), e.g. to evaluate predicting a layer's experts from the
// previous layer's input (cpu_moe_bench/pregate_eval.py).
struct XDump {
  FILE* f = nullptr;
  int64_t left = 0;
  XDump() {
    if (const char* p = std::getenv("QWEN38_DECODE_XDUMP")) {
      f = std::fopen(p, "wb");
      const char* m = std::getenv("QWEN38_DECODE_XDUMP_MAX");
      left = m ? std::atoll(m) : 24000;
    }
  }
  void add(int32_t layer, int32_t T, const int32_t* ids, const float* x) {
    if (!f || left <= 0 || T > 4) return;  // agx-ai: the dump's format has 4 tokens (steps with more are left out)
    int32_t head[42];
    head[0] = layer; head[1] = T;
    for (int i = 0; i < 40; ++i) head[2 + i] = i < T * 10 ? ids[i] : -1;
    std::fwrite(head, sizeof(head), 1, f);
    static float zero[4 * 2560] = {};
    std::fwrite(x, sizeof(float), static_cast<size_t>(T) * 2560, f);
    std::fwrite(zero, sizeof(float), static_cast<size_t>(4 - T) * 2560, f);
    if (--left == 0) { std::fclose(f); f = nullptr; }
  }
};
XDump g_xdump;
static inline int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct ExpertUsage {
  const char* path = std::getenv("QWEN38_EXPERT_USAGE");
  std::vector<uint32_t> n = std::vector<uint32_t>(RVII_L * RVII_E, 0);
  int64_t steps = 0;
};
ExpertUsage g_xusage;

static void count_usage(int layer, int E, const uint8_t* sk, int T, int topk, const int32_t* idp) {
  if (!g_xusage.path || layer < 0 || layer >= RVII_L || E != RVII_E) return;
  for (int i = 0; i < T * topk; ++i) {
    const int e = idp[i];
    if (e >= 0 && e < E) g_xusage.n[layer * RVII_E + e] += 1;
  }
  if (layer == RVII_L - 1 && ++g_xusage.steps % 256 == 0) {
    if (FILE* f = std::fopen(g_xusage.path, "wb")) {
      std::fwrite(g_xusage.n.data(), sizeof(uint32_t), g_xusage.n.size(), f);
      std::fclose(f);
    }
  }
}

// compute_layer with the worker's experts of this layer computed by the worker.
static void compute_layer_rv(int layer, const int64_t* tab, int E, const uint8_t* sk, int T, int topk,
                             const int32_t* idp, const float* wp, const float* xp, float* op, float* sp,
                             size_t scratch_floats, const uint8_t* tm) {
  count_usage(layer, E, sk, T, topk, idp);
  if (layer < 0 || layer >= RVII_L || E != RVII_E || !rvii_usable()) {
    compute_layer(tab, E, sk, T, topk, idp, wp, xp, op, sp, scratch_floats, tm);
    return;
  }
  const int16_t* map = reinterpret_cast<const int16_t*>(g_rv.base + RVII_MAP_OFFSET) + layer * RVII_E;
  char* rq = g_rv.base + RVII_REQ_OFFSET;
  RviiJob* jobs = reinterpret_cast<RviiJob*>(rq + RVII_REQ_JOBS);
  uint8_t skl[RVII_E];  // the pool skips the worker's experts too
  std::memcpy(skl, sk, RVII_E);
  int J = 0;
  for (int t = 0; t < T; ++t)
    for (int k = 0; k < topk; ++k) {
      const int e = idp[t * topk + k];
      if (e < 0 || e >= E || sk[e] || map[e] < 0) continue;
      skl[e] = 1;
      int j = 0;
      // agx-ai: a job has at most RVII_JOBN (4) tokens; an expert with more gets a second job
      while (j < J && !(jobs[j].e == e && jobs[j].n < RVII_JOBN)) ++j;
      if (j == J) { jobs[J].e = e; jobs[J].n = 0; ++J; }
      jobs[j].tok[jobs[j].n] = t; jobs[j].wt[jobs[j].n] = wp[t * topk + k]; jobs[j].n++;
    }
  if (J == 0) {
    compute_layer(tab, E, sk, T, topk, idp, wp, xp, op, sp, scratch_floats, tm);
    return;
  }
  auto* rh = reinterpret_cast<RviiReqHead*>(rq);
  rh->T = T; rh->layer = layer; rh->J = J;
  std::memcpy(rq + RVII_REQ_X, xp, sizeof(float) * T * H);
  const int64_t q = ++g_rv.seq;
  __atomic_store_n(&rh->seq, q, __ATOMIC_RELEASE);
  g_rv.sent += 1; g_rv.jobs += J;
  compute_layer(tab, E, skl, T, topk, idp, wp, xp, op, sp, scratch_floats, tm);
  g_trace.t_cpu = now_ns();
  const char* rs = g_rv.base + RVII_RESP_OFFSET;
  const auto t0 = std::chrono::steady_clock::now();
  for (int spin = 0;; ++spin) {
    if (__atomic_load_n(reinterpret_cast<const int64_t*>(rs), __ATOMIC_ACQUIRE) == q) {
      const float* y = reinterpret_cast<const float*>(rs + RVII_RESP_Y);
      for (int i = 0; i < T * H; i += 8)
        _mm256_storeu_ps(op + i, _mm256_add_ps(_mm256_loadu_ps(op + i), _mm256_loadu_ps(y + i)));
      return;
    }
    _mm_pause();
    if ((spin & 255) == 255 && std::chrono::steady_clock::now() - t0 > std::chrono::nanoseconds(g_rv.timeout_ns))
      break;
  }
  // No answer: compute the worker's experts here (the pool skips all others), and stop using the worker until it
  // reports ready again.
  g_rv.timeouts += 1;
  // agx-ai: the first 3 timeouts, then every 100th (with a short timeout, a loaded host gives a few per minute).
  if (g_rv.timeouts <= 3 || g_rv.timeouts % 100 == 0)
    std::fprintf(stderr, "cpu_moe: the Radeon VII expert worker did not answer within %lld us; using the CPU "
                 "(%lld timeouts so far)\n", static_cast<long long>(g_rv.timeout_ns / 1000),
                 static_cast<long long>(g_rv.timeouts));
  g_rv.was_ready = false;
  uint8_t only[RVII_E];
  for (int e = 0; e < RVII_E; ++e) only[e] = (skl[e] && !sk[e]) ? 0 : 1;
  static thread_local std::vector<float> tmp(MAXT * H);
  g_cur_layer = -1;
  compute_layer(tab, E, only, T, topk, idp, wp, xp, tmp.data(), sp, scratch_floats, tm);
  for (int i = 0; i < T * H; ++i) op[i] += tmp[i];
}

std::vector<int64_t> rvii_stats() { return {g_rv.sent, g_rv.jobs, g_rv.timeouts}; }

// agx-ai: pre-gating hints (QWEN38_CPU_EXPERTS_PREGATE=1, cpu_experts.py): after submitting layer l, the GPU applies
// layer l+1's router to layer l's MoE input and writes the top 10 experts of each token into layer l+1's hint slot
// (seq int64 @0 = the request seq that layer l+1 will have, T int32 @8, ids int32[80] @16). These predict ~70 % of
// the prefetched experts correctly, against ~50 % for the previous step's experts (cpu_moe_bench/pregate_eval.py).
constexpr int HINT_BYTES = 512;  // agx-ai: ids int32[80] @16 (8 tokens)
char* g_pregate = nullptr;
std::atomic<int64_t> g_hint_layers{0}, g_hint_missing{0};
void set_hints(int64_t addr) { g_pregate = reinterpret_cast<char*>(addr); }

// agx-ai: post the prefetch of the likely CPU experts of `layer` to the idle workers: from its pre-gating hint if
// one with the seq `expect` is there (sk: the layer's experts that the GPU keeps), else the previous step's.
static void post_prefetch(const int64_t* tab, int E, int layer, const uint8_t* sk = nullptr, int64_t expect = -1) {
  if (g_pf_per_worker <= 0 || layer < 0 || layer >= 64 || !g_pool) return;
  const int nw = g_pool->size();
  for (int e = 0; e < 512 && e < E; ++e) g_pf_owner[layer][e] = -1;
  PrevJobs hinted;
  const PrevJobs* src = &g_prev[layer];
  if (g_pregate && sk && expect >= 0 && E <= 512) {
    const char* h = g_pregate + static_cast<int64_t>(HINT_BYTES) * layer;
    if (__atomic_load_n(reinterpret_cast<const int64_t*>(h), __ATOMIC_ACQUIRE) == expect) {
      const int T = std::min(*reinterpret_cast<const int32_t*>(h + 8), MAXT);
      const int32_t* ids = reinterpret_cast<const int32_t*>(h + 16);
      const int16_t* rmap = (g_rv.base && g_rv.was_ready && layer < RVII_L && E == RVII_E)
          ? reinterpret_cast<const int16_t*>(g_rv.base + RVII_MAP_OFFSET) + layer * RVII_E : nullptr;
      int rank[MAXT * 16];
      for (int i = 0; i < T * 10; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= E || sk[e] || (rmap && rmap[e] >= 0)) continue;  // the GPU's or the Radeon VII's
        int j = 0;
        while (j < hinted.n && hinted.e[j] != e) ++j;
        if (j == hinted.n) {
          if (hinted.n == MAXT * 16) continue;
          hinted.e[j] = e; hinted.cnt[j] = 0; rank[j] = 10; ++hinted.n;
        }
        hinted.cnt[j] += 1;
        rank[j] = std::min(rank[j], i % 10);
      }
      // most tokens first, then the best rank of a token's choice (cnt * 16 - rank keeps both in one key)
      for (int j = 0; j < hinted.n; ++j) hinted.cnt[j] = hinted.cnt[j] * 16 - rank[j];
      src = &hinted;
      g_hint_layers.fetch_add(1, std::memory_order_relaxed);
    } else {
      g_hint_missing.fetch_add(1, std::memory_order_relaxed);
    }
  }
  const PrevJobs& pj = *src;
  int order[MAXT * 16];
  for (int j = 0; j < pj.n; ++j) order[j] = j;
  std::stable_sort(order, order + pj.n, [&](int a, int b) { return pj.cnt[a] > pj.cnt[b]; });
  static std::vector<std::vector<Pool::Range>> per(256);
  for (int w = 0; w < nw; ++w) per[w].clear();
  int k = 0;
  for (int r = 0; r < g_pf_per_worker; ++r)
    for (int w = 1; w < nw && k < pj.n; ++w, ++k) {
      const int e = pj.e[order[k]];
      g_pf_owner[layer][e] = w;
      const int64_t* p = tab + static_cast<int64_t>(e) * 6;
      static const size_t sizes[6] = {819200, 25600, 819200, 25600, 819200, 25600};
      for (int i = 0; i < 6 && static_cast<int>(per[w].size()) < Pool::kMaxPf; ++i)
        per[w].push_back({reinterpret_cast<const char*>(p[i]), sizes[i]});
    }
  g_pf_jobs.fetch_add(k, std::memory_order_relaxed);
  g_pool->prefetch(per);
}
