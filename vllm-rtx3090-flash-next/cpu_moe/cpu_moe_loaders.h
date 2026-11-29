// SPDX-License-Identifier: Apache-2.0
// agx-ai: The prefetch of the next layer's likely experts (QWEN38_CPU_EXPERTS_PREFETCH) and the loader threads
// (QWEN38_CPU_EXPERTS_LOADER_CPUS). Included by cpu_moe.cpp after the definition of Job.
// (vllm-rtx3090-flash-next/cpu_moe/, copied next to it by the Dockerfile; see cpu-moe.patch)

// agx-ai: prefetch of the next layer's likely experts (QWEN38_CPU_EXPERTS_PREFETCH=N experts per worker, 0 = off):
// the CPU experts of each layer in the previous decode step (most tokens first) are prefetched by the idle workers
// into their caches while the GPU computes, and each worker then computes the experts that it prefetched.
int g_pf_per_worker = [] { const char* v = std::getenv("QWEN38_CPU_EXPERTS_PREFETCH"); return v ? std::atoi(v) : 0; }();
int g_cur_layer = -1;  // the decode layer of the current compute_layer call (-1: none)
struct PrevJobs { int n = 0; int e[MAXT * 16]; int cnt[MAXT * 16]; };
PrevJobs g_prev[64];
struct PfOwner {  // layer -> expert -> worker that prefetched it in this step (-1: none)
  int8_t w[64][512];
  PfOwner() { std::memset(w, -1, sizeof(w)); }
  int8_t* operator[](int l) { return w[l]; }
};
PfOwner g_pf_owner;
// agx-ai: loader threads (QWEN38_CPU_EXPERTS_LOADER_CPUS: one CPU per pool thread, in the order of the pool's CPUs,
// on the same CCX): when pool thread w starts an expert, loader w reads the expert's weights in the kernel's order
// with plain loads, ahead of the pool thread, so that the pool thread finds them in the CCX's L3 instead of waiting
// for the RAM (the kernel's loop reaches ~61 GB/s of the RAM's 71 GB/s; plain loads, 71). A new expert of the same
// pool thread interrupts the loader (checked every 4 KB). Another core of the CCX: -5 % CPU time per step in the
// replay of a decode trace, +2.5-6 % in the server; the SMT sibling of the pool thread: -1 %.
struct alignas(64) LoaderSlot {
  std::atomic<uint64_t> seq{0};
  const int64_t* e = nullptr;  // the expert's 6 pointers
  int c0 = 0, c1 = I;          // its intermediate columns (slices)
};
struct Loaders {
  std::vector<std::thread> th;
  LoaderSlot slot[256];
  std::atomic<bool> stop{false};
  int n = 0;
  std::atomic<int64_t> bytes{0};
  void start(const std::vector<int>& cpus) {
    n = static_cast<int>(cpus.size());
    for (int i = 0; i < n; ++i) th.emplace_back([this, i, c = cpus[i]] {
      cpu_set_t set; CPU_ZERO(&set); CPU_SET(c, &set);
      pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
      set_thread_priority("loader");
      loop(i);
    });
  }
  void loop(int i) {
    LoaderSlot& sl = slot[i];
    uint64_t seen = 0;
    int spins = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      const uint64_t q = sl.seq.load(std::memory_order_acquire);
      if (q == seen) {
        if (++spins < (1 << 16)) { _mm_pause(); continue; }
        sl.seq.wait(seen, std::memory_order_acquire);
        continue;
      }
      seen = q; spins = 0;
      if (stop.load(std::memory_order_relaxed)) break;
      const int64_t* e = sl.e;
      if (!e) continue;
      static const size_t sizes[6] = {819200, 25600, 819200, 25600, 819200, 25600};
      int64_t done = 0;
      for (int part = 0; part < 6; ++part) {
        const char* p = reinterpret_cast<const char*>(e[part]);
        const size_t n = sizes[part];
        bool interrupted = false;
        for (size_t off = 0; off < n; off += 4096) {
          if (sl.seq.load(std::memory_order_relaxed) != seen) { interrupted = true; break; }
          const size_t end = std::min(n, off + 4096);
          __m256i a = _mm256_setzero_si256();
          for (size_t b = off; b + 64 <= end; b += 64)
            a = _mm256_or_si256(a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + b)));
          asm volatile("" : : "x"(a));
          done += static_cast<int64_t>(end - off);
        }
        if (interrupted) break;
      }
      bytes.fetch_add(done, std::memory_order_relaxed);
    }
  }
  ~Loaders() {
    stop.store(true, std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) { slot[i].seq.fetch_add(1, std::memory_order_release); slot[i].seq.notify_one(); }
    for (auto& t : th) t.join();
  }
  void post(int w, const int64_t* e) {
    if (w >= n) return;
    LoaderSlot& sl = slot[w];
    sl.e = e;
    sl.seq.fetch_add(1, std::memory_order_release);
    sl.seq.notify_one();
  }
};
Loaders g_loaders;
const bool g_loaders_env = [] {
  const char* v = std::getenv("QWEN38_CPU_EXPERTS_LOADER_CPUS");
  if (!v || !*v) return false;
  std::vector<int> cpus;
  std::string str(v);
  size_t p = 0;
  while (p < str.size()) {
    size_t q = str.find(',', p);
    std::string tok = str.substr(p, q == std::string::npos ? std::string::npos : q - p);
    size_t d = tok.find('-');
    if (d == std::string::npos) cpus.push_back(std::stoi(tok));
    else for (int i = std::stoi(tok.substr(0, d)); i <= std::stoi(tok.substr(d + 1)); ++i) cpus.push_back(i);
    if (q == std::string::npos) break;
    p = q + 1;
  }
  g_loaders.start(cpus);
  return true;
}();
std::atomic<int64_t> g_pf_jobs{0}, g_pf_hits{0};
