// The CPU's side of the cold experts (bridge.h): one thread polls the doorbell, and a pool computes the experts.
#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <new>
#include <thread>
#include <vector>

#include "bridge.h"
#include "expert_kernel.h"

using namespace nemo;

namespace {

void pin(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

struct Job {
  const uint8_t* expert;
  const int* tokens;
  const float* weights;
  int n, part;  // the half of the neurons: one expert is two jobs, for an even load on the threads
};

// Work from the host instead of the GPU (a prompt chunk): the pairs of expert j are offsets[j]..offsets[j + 1].
struct HostWork {
  const uint8_t* const* experts;
  const int *offsets, *pairs;
  const float *weights, *x;
  float* y;
  int n_experts, tokens;
};

class Server {
 public:
  Server(Shared* shared, const uint8_t* const* experts, const int* cpus, int n_cpus)
      : shared_(shared), experts_(experts), n_(n_cpus) {
    outputs_.resize(n_);
    for (int i = 0; i < n_; ++i) {
      scratch_.push_back(new (std::align_val_t(64)) Scratch);
    }
    for (int i = 1; i < n_; ++i)
      threads_.emplace_back([this, i, cpu = cpus[i]] { pin(cpu); worker(i); });
    threads_.emplace_back([this, cpu = cpus[0]] { pin(cpu); poll(); });
  }

  ~Server() {
    stop_.store(true);
    epoch_.fetch_add(1);
    epoch_.notify_all();
    for (auto& t : threads_) t.join();
    for (auto* s : scratch_) ::operator delete(s, std::align_val_t(64));
  }

  uint64_t stats[4] = {}, last_[4] = {};
  uint64_t stats_every_ = std::getenv("NEMOCHONK_STATS") ? std::strtoull(std::getenv("NEMOCHONK_STATS"), nullptr, 10) : 0;
  std::chrono::steady_clock::time_point last_time_ = std::chrono::steady_clock::now();  // of the GPU's requests: number, expert calls, tokens x experts, ns

  // Start work of the host (one at a time, and only while the GPU sends no requests), and wait for its end.
  void start(const HostWork& work) {
    work_ = work;
    work_done_.store(false, std::memory_order_relaxed);
    work_ready_.store(true, std::memory_order_release);
  }
  void wait() {
    while (!work_done_.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::microseconds(20));
  }

 private:
  void poll() {
    uint64_t seen = 0;
    auto last = std::chrono::steady_clock::now();
    for (uint64_t spins = 0; !stop_.load(std::memory_order_relaxed);) {
      const uint64_t bell = __atomic_load_n(&shared_->doorbell, __ATOMIC_ACQUIRE);
      if (work_ready_.load(std::memory_order_acquire)) {
        work_ready_.store(false, std::memory_order_relaxed);
        serve_host();
        last = std::chrono::steady_clock::now();
      }
      if (bell == seen) {
        // Between the blocks of a step: spin. Without requests for 50 ms: sleep, so that an idle server takes no core.
        if (++spins % 1024 == 0 && std::chrono::steady_clock::now() - last > std::chrono::milliseconds(50))
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        _mm_pause();
        continue;
      }
      seen = bell;
      serve(static_cast<int>(bell % 64), bell / 64);
      last = std::chrono::steady_clock::now();
      spins = 0;
    }
  }

  void serve(int block, uint64_t number) {
    const auto start = std::chrono::steady_clock::now();
    const Request& r = shared_->requests[block];
    Response& out = shared_->responses[block];
    const int tokens = r.tokens;
    int count[EXPERTS] = {}, at[EXPERTS], pairs = 0;
    for (int i = 0; i < tokens * TOP_K; ++i)
      if (r.ids[i] >= 0) ++count[r.ids[i]];
    jobs_.clear();
    for (int e = 0; e < EXPERTS; ++e) {
      if (!count[e]) continue;
      at[e] = pairs;
      for (int part = 0; part < 2; ++part)
        jobs_.push_back(Job{experts_[block * EXPERTS + e], pair_tokens_ + pairs, pair_weights_ + pairs, count[e], part});
      pairs += count[e];
    }
    for (int i = 0; i < tokens * TOP_K; ++i) {
      const int e = r.ids[i];
      if (e < 0) continue;
      pair_tokens_[at[e]] = i / TOP_K;
      pair_weights_[at[e]++] = r.weights[i];
    }
    for (size_t i = 0; i < static_cast<size_t>(tokens) * LATENT; ++i) {
      const uint32_t bits = static_cast<uint32_t>(r.x[i]) << 16;
      std::memcpy(&x_[i], &bits, 4);
    }
    compute(x_, tokens, out.y);
    __atomic_store_n(&out.number, number, __ATOMIC_RELEASE);
    ++stats[0];
    stats[1] += jobs_.size() / 2;
    stats[2] += pairs;
    const auto end = std::chrono::steady_clock::now();
    stats[3] += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    // NEMOCHONK_STATS=n: the CPU's share of the decode steps every n requests (the time between two requests is the
    // GPU's work, mostly)
    if (stats_every_ && stats[0] % stats_every_ == 0) {
      const double n = static_cast<double>(stats[0] - last_[0]);
      const double wall = std::chrono::duration<double>(end - last_time_).count();
      std::fprintf(stderr, "nemo cpu: %.0f us per request (%.1f experts, %.1f pairs), %.0f us between requests\n",
                   (stats[3] - last_[3]) / n / 1e3, (stats[1] - last_[1]) / n, (stats[2] - last_[2]) / n,
                   wall / n * 1e6 - (stats[3] - last_[3]) / n / 1e3);
      std::copy(stats, stats + 4, last_);
      last_time_ = end;
    }
  }

  void serve_host() {
    jobs_.clear();
    for (int j = 0; j < work_.n_experts; ++j) {
      const int from = work_.offsets[j];
      for (int part = 0; part < 2; ++part)
        jobs_.push_back(Job{work_.experts[j], work_.pairs + from, work_.weights + from, work_.offsets[j + 1] - from, part});
    }
    compute(work_.x, work_.tokens, work_.y);
    work_done_.store(true, std::memory_order_release);
  }

  // y = the sum of all jobs for the tokens x
  void compute(const float* x, int tokens, float* y) {
    const size_t values = static_cast<size_t>(tokens) * LATENT;
    if (jobs_.empty()) {
      std::memset(y, 0, values * sizeof(float));
      return;
    }
    // The experts with the most tokens first, as they take the longest
    std::stable_sort(jobs_.begin(), jobs_.end(), [](const Job& a, const Job& b) { return a.n > b.n; });
    if (qx_.size() < values) {
      qx_.resize(values);
      xs_.resize(values / BLOCK);
      for (auto& o : outputs_) o.resize(values);
    }
    quantize_signed(x, static_cast<int>(values), qx_.data(), xs_.data());
    tokens_ = tokens;
    y_ = y;
    run([this](int id) { work(id); });
    run([this](int id) { merge(id); });
  }

  // fn(thread) on all threads
  void run(std::function<void(int)> fn) {
    fn_ = std::move(fn);
    next_.store(0, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    epoch_.notify_all();
    fn_(0);
    while (done_.load(std::memory_order_acquire) != n_ - 1) _mm_pause();
  }

  void work(int id) {
    used_[id] = false;
    for (;;) {
      const size_t i = next_.fetch_add(1, std::memory_order_relaxed);
      if (i >= jobs_.size()) return;
      if (!used_[id]) {
        std::memset(outputs_[id].data(), 0, static_cast<size_t>(tokens_) * LATENT * sizeof(float));
        used_[id] = true;
      }
      const Job& j = jobs_[i];
      expert_forward(Expert{j.expert}, j.tokens, j.weights, j.n, qx_.data(), xs_.data(), outputs_[id].data(),
                     *scratch_[id], j.part * (I / 2), (j.part + 1) * (I / 2));
    }
  }

  void merge(int id) {
    const size_t values = static_cast<size_t>(tokens_) * LATENT, part = (values / n_ + 15) / 16 * 16;
    const size_t from = std::min(values, part * id), to = std::min(values, from + part);
    if (from == to) return;
    std::memset(y_ + from, 0, (to - from) * sizeof(float));
    for (int w = 0; w < n_; ++w) {
      if (!used_[w]) continue;
      const float* o = outputs_[w].data();
      for (size_t i = from; i < to; ++i) y_[i] += o[i];
    }
  }

  void worker(int id) {
    uint64_t seen = 0;
    for (;;) {
      uint64_t e;
      for (int spins = 0; (e = epoch_.load(std::memory_order_acquire)) == seen;) {
        if (++spins < (1 << 16)) _mm_pause();  // ~1-2 ms: the GPU's work between two blocks
        else epoch_.wait(seen, std::memory_order_acquire);
      }
      seen = e;
      if (stop_.load()) return;
      fn_(id);
      done_.fetch_add(1, std::memory_order_acq_rel);
    }
  }

  Shared* shared_;
  const uint8_t* const* experts_;  // [BLOCKS * EXPERTS]
  int n_;
  std::vector<std::thread> threads_;
  std::vector<std::vector<float>> outputs_;
  std::vector<Scratch*> scratch_;
  std::vector<Job> jobs_;
  bool used_[256] = {};
  int tokens_ = 0;
  float* y_ = nullptr;
  std::function<void(int)> fn_;
  int pair_tokens_[STEP_TOKENS * TOP_K];
  float pair_weights_[STEP_TOKENS * TOP_K];
  alignas(64) float x_[STEP_TOKENS * LATENT];
  std::vector<int8_t> qx_;
  std::vector<float> xs_;
  HostWork work_{};
  alignas(64) std::atomic<bool> work_ready_{false};
  std::atomic<bool> work_done_{true};
  alignas(64) std::atomic<uint64_t> epoch_{0};
  alignas(64) std::atomic<size_t> next_{0};
  alignas(64) std::atomic<int> done_{0};
  std::atomic<bool> stop_{false};
};

// The checkpoint's w2 [768][2048] (the even neuron in the low nibble) and s2 [768][128], transposed.
void transpose_w2(const uint8_t* w, const uint8_t* s, uint8_t* wt, uint8_t* st) {
  for (int j = 0; j < H; j += 2)
    for (int n = 0; n < I; n += 2) {
      const uint8_t a = w[j * static_cast<size_t>(I / 2) + n / 2], b = w[(j + 1) * static_cast<size_t>(I / 2) + n / 2];
      wt[n * static_cast<size_t>(H / 2) + j / 2] = static_cast<uint8_t>((a & 15) | (b << 4));
      wt[(n + 1) * static_cast<size_t>(H / 2) + j / 2] = static_cast<uint8_t>((a >> 4) | (b & 0xf0));
    }
  for (int j = 0; j < H; ++j)
    for (int b = 0; b < IB; ++b) st[b * static_cast<size_t>(H) + j] = s[j * static_cast<size_t>(IB) + b];
}

}  // namespace

extern "C" {

size_t nemo_expert_bytes() { return EXPERT_BYTES; }

// Copy n experts from the checkpoint (4 pointers each: w1, s1, w2, s2) to the arena's layout with some threads.
void nemo_load(const uint8_t* const* src, uint8_t* const* dst, int n, int threads) {
  std::atomic<int> next{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&] {
      for (int i; (i = next.fetch_add(1)) < n;) {
        std::memcpy(dst[i], src[4 * i], W_BYTES);
        std::memcpy(dst[i] + W_BYTES, src[4 * i + 1], S_BYTES);
        transpose_w2(src[4 * i + 2], src[4 * i + 3], dst[i] + W_BYTES + S_BYTES, dst[i] + 2 * W_BYTES + S_BYTES);
      }
    });
  for (auto& t : pool) t.join();
}

void* nemo_server_start(void* shared, const uint8_t* const* experts, const int* cpus, int n_cpus) {
  return new Server(static_cast<Shared*>(shared), experts, cpus, n_cpus);
}
void nemo_server_run(void* server, const uint8_t* const* experts, const int* offsets, const int* pairs,
                     const float* weights, const float* x, float* y, int n_experts, int tokens) {
  static_cast<Server*>(server)->start(HostWork{experts, offsets, pairs, weights, x, y, n_experts, tokens});
}
void nemo_server_wait(void* server) { static_cast<Server*>(server)->wait(); }
void nemo_server_stop(void* server) { delete static_cast<Server*>(server); }
void nemo_server_stats(void* server, uint64_t* out) {
  std::memcpy(out, static_cast<Server*>(server)->stats, sizeof(uint64_t) * 4);
}

// The kernel alone, for tests: out += weights * expert(x) for n tokens of FP32 x.
void nemo_expert_forward(const uint8_t* expert, const float* x, const float* weights, int n, float* out) {
  auto* s = new (std::align_val_t(64)) Scratch;
  std::vector<int8_t> q(static_cast<size_t>(n) * H);
  std::vector<float> scale(static_cast<size_t>(n) * HB);
  std::vector<int> tokens(n);
  for (int i = 0; i < n; ++i) tokens[i] = i;
  quantize_signed(x, n * H, q.data(), scale.data());
  expert_forward(Expert{expert}, tokens.data(), weights, n, q.data(), scale.data(), out, *s);
  ::operator delete(s, std::align_val_t(64));
}
}
