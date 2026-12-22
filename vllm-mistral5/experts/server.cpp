// The CPU's side of the cold experts (bridge.h): one thread polls the doorbell, and a pool computes the experts.
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "bridge.h"
#include "expert_kernel.h"
#include "layout.h"
#include "rvii.h"
#include "rvii_prompt.h"

using namespace nemo;

namespace {

void pin(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// A straight line y = a + b x fitted to recent measurements (each older one weighs `decay` times less), pulled
// towards a prior line by two pseudo-measurements of weight `prior` at x = 2 and x = 12. Without new measurements,
// forget() lets the prior take over again.
class Fit {
 public:
  Fit(double a0, double b0, double prior, double decay) : a0_(a0), b0_(b0), prior_(prior), decay_(decay) {}
  void add(double x, double y) {
    w_ = w_ * decay_ + 1;
    sx_ = sx_ * decay_ + x;
    sy_ = sy_ * decay_ + y;
    sxx_ = sxx_ * decay_ + x * x;
    sxy_ = sxy_ * decay_ + x * y;
    solve();
  }
  void forget() {
    if (w_ < 1e-3) return;
    w_ *= decay_;
    sx_ *= decay_;
    sy_ *= decay_;
    sxx_ *= decay_;
    sxy_ *= decay_;
    solve();
  }
  double operator()(double x) const { return a_ + b_ * x; }
  double a() const { return a_; }
  double b() const { return b_; }

 private:
  void solve() {
    const double x1 = 2, x2 = 12, y1 = a0_ + b0_ * x1, y2 = a0_ + b0_ * x2;
    const double w = w_ + 2 * prior_, sx = sx_ + prior_ * (x1 + x2), sy = sy_ + prior_ * (y1 + y2);
    const double sxx = sxx_ + prior_ * (x1 * x1 + x2 * x2), sxy = sxy_ + prior_ * (x1 * y1 + x2 * y2);
    const double var = sxx - sx * sx / w;
    b_ = var > 1e-9 ? (sxy - sx * sy / w) / var : b0_;
    if (b_ < 0) b_ = 0;  // more work never takes less time
    a_ = (sy - b_ * sx) / w;
  }
  double a0_, b0_, prior_, decay_;
  double w_ = 0, sx_ = 0, sy_ = 0, sxx_ = 0, sxy_ = 0, a_ = a0_, b_ = b0_;
};

struct Job {
  const uint8_t* expert;
  const int* tokens;
  const float* weights;
  int n, r0, r1;  // the expert's neurons r0..r1: an expert is split into parts, for an even load on the threads
};

// Work from the host instead of the GPU (a prompt chunk): the pairs of expert j are offsets[j]..offsets[j + 1].
struct HostWork {
  const uint8_t* const* experts;
  const int *offsets, *pairs;
  const float *weights, *x;
  float* y;
  int n_experts, tokens;
};

// The Radeon VII's expert worker (rvii.h), if it runs: it computes the experts that it has of a decode step while the
// CPU computes the others.
class Rvii {
 public:
  // Whether the worker is ready and alive (its heartbeat has changed in the last 100 ms). The segment is looked for
  // once a second until the worker has created it, as the worker may start after vLLM.
  bool up() {
    if (!seg_) {
      const auto now = std::chrono::steady_clock::now();
      if (now - tried_ < std::chrono::seconds(1)) return false;
      tried_ = now;
      const int fd = shm_open(nemo_rvii::SHM_NAME, O_RDWR, 0);
      if (fd < 0) return false;
      void* p = mmap(nullptr, sizeof(nemo_rvii::Segment), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      close(fd);
      if (p == MAP_FAILED) return false;
      seg_ = static_cast<nemo_rvii::Segment*>(p);
      std::fprintf(stderr, "nemo: found the Radeon VII's expert worker's segment\n");
    }
    if (seg_->magic != nemo_rvii::MAGIC || seg_->version != nemo_rvii::VERSION ||
        !__atomic_load_n(&seg_->ready, __ATOMIC_ACQUIRE))
      return false;
    if (worker_ != seg_->worker) {  // a new worker: its experts, once it has no swaps under way
      if (__atomic_load_n(&seg_->swap_done, __ATOMIC_ACQUIRE) != seg_->swap_number) return false;
      std::memcpy(slot_, seg_->slot_of, sizeof(slot_));
      swapping_ = false;
      worker_ = seg_->worker;
    }
    const auto now = std::chrono::steady_clock::now();
    const uint64_t beat = __atomic_load_n(&seg_->heartbeat, __ATOMIC_RELAXED);
    if (beat != beat_) {
      beat_ = beat;
      beat_time_ = now;
    }
    return now - beat_time_ < std::chrono::milliseconds(100);
  }

  int slot(int block, int expert) const { return slot_[block][expert]; }

  // Replace experts: n times (block, new expert, old expert). Called by the thread that also sends the jobs, between two
  // requests, so that no job uses an old expert any more. Ignored while a batch is under way. Returns false if a prompt
  // chunk uses the experts (prompt_begin()): try again.
  bool replace(const int* swaps, int n) {
    if (swapping_) return true;
    swapping_ = true;  // before the look at held_, as prompt_begin() does it the other way round
    if (held_) {
      swapping_ = false;
      return false;
    }
    if (!up() || !__atomic_load_n(&seg_->can_swap, __ATOMIC_ACQUIRE)) {
      swapping_ = false;
      return true;
    }
    int count = 0;
    for (int i = 0; i < n && count < nemo_rvii::MAX_SWAPS; ++i, swaps += 3) {
      const int block = swaps[0], slot = slot_[block][swaps[2]];
      if (slot < 0 || slot_[block][swaps[1]] >= 0) continue;
      slot_[block][swaps[2]] = -1;
      seg_->swap[count++] = nemo_rvii::Swap{slot, block, swaps[1]};
    }
    if (!count) {
      swapping_ = false;
      return true;
    }
    seg_->swaps = count;
    __atomic_store_n(&seg_->swap_number, seg_->swap_number + 1, __ATOMIC_RELEASE);
    return true;
  }

  // Use the new experts of a finished batch
  void finish_swaps() {
    if (!swapping_ || __atomic_load_n(&seg_->swap_done, __ATOMIC_ACQUIRE) != seg_->swap_number) return;
    for (int i = 0; i < seg_->swaps; ++i) slot_[seg_->swap[i].block][seg_->swap[i].expert] = seg_->swap[i].slot;
    swapping_ = false;
  }

  // The slots of the experts (-1: not on the worker, as are the new ones of a batch under way). Returns whether the
  // worker runs and has no swaps under way. May be called by another thread: the slots may then be slightly old.
  bool slots(int* out) const {
    if (worker_ < 0 || swapping_ || !__atomic_load_n(&seg_->can_swap, __ATOMIC_ACQUIRE)) return false;
    std::memcpy(out, slot_, sizeof(slot_));
    return true;
  }

  void send(const std::vector<nemo_rvii::Job>& jobs, const float* x, int tokens) {
    sent_ = std::chrono::steady_clock::now();
    seg_->tokens = tokens;
    seg_->jobs = static_cast<int>(jobs.size());
    std::memcpy(seg_->job, jobs.data(), sizeof(nemo_rvii::Job) * jobs.size());
    std::memcpy(seg_->x, x, sizeof(float) * tokens * LATENT);
    number_ = __atomic_load_n(&seg_->req_number, __ATOMIC_RELAXED) + 1;
    __atomic_store_n(&seg_->req_number, number_, __ATOMIC_RELEASE);
  }

  // Add the worker's answer to y. Returns false if it has not answered within 50 ms.
  bool receive(float* y, int tokens) {
    const auto start = std::chrono::steady_clock::now();
    while (__atomic_load_n(&seg_->resp_number, __ATOMIC_ACQUIRE) != number_) {
      _mm_pause();
      if (std::chrono::steady_clock::now() - start > std::chrono::milliseconds(50)) {
        std::fprintf(stderr, "nemo: the Radeon VII's worker has not answered: computing its experts on the CPU\n");
        beat_time_ = {};
        return false;
      }
    }
    for (int i = 0; i < tokens * LATENT; ++i) y[i] += (&seg_->y[0][0])[i];
    latency_us_ = (static_cast<double>(__atomic_load_n(&seg_->done_ns, __ATOMIC_RELAXED)) -
                   std::chrono::duration<double, std::nano>(sent_.time_since_epoch()).count()) / 1e3;
    return true;
  }

  // The worker's time for the last request that receive() got: from send() to its answer
  double latency_us() const { return latency_us_; }

  // A block of a prompt chunk (rvii_prompt.h), by the thread that computes the chunk, while no decode step is under way:
  // the segment for its batches and the slots of the experts, which stay there until prompt_wait(). Null if the worker does
  // not run, has no such kernels, or is replacing experts.
  nemo_prompt::Segment* prompt_begin(int* slots) {
    held_ = true;
    if (!swapping_ && up() && worker_ != failed_worker_ && prompt_up()) {
      std::memcpy(slots, slot_, sizeof(slot_));
      return prompt_;
    }
    held_ = false;
    return nullptr;
  }

  // The batches are complete, and x follows: the number that has to be written after it
  uint64_t prompt_send(int tokens, int batches) {
    prompt_->tokens = tokens;
    prompt_->batches = batches;
    return prompt_number_ = std::max(prompt_number_, __atomic_load_n(&prompt_->number, __ATOMIC_ACQUIRE)) + 1;
  }

  void prompt_cancel() { held_ = false; }

  // Wait for y. Returns the time when it was complete (CLOCK_MONOTONIC, s), or 0 if the worker has failed.
  double prompt_wait() {
    const auto start = std::chrono::steady_clock::now();
    bool answered;
    while (!(answered = __atomic_load_n(&prompt_->done, __ATOMIC_ACQUIRE) == prompt_number_)) {
      if (!up()) break;
      if (std::chrono::steady_clock::now() - start > std::chrono::seconds(5)) {
        failed_worker_ = worker_;  // alive, but stuck: not again before it has been restarted
        break;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    if (!answered) std::fprintf(stderr, "nemo: the Radeon VII's worker has not answered a prompt chunk\n");
    held_ = false;
    return answered ? static_cast<double>(prompt_->done_ns) / 1e9 : 0;
  }

 private:
  // Whether the worker serves prompt chunks
  bool prompt_up() {
    if (!prompt_) {
      const int fd = shm_open(nemo_prompt::SHM_NAME, O_RDWR, 0);
      if (fd < 0) return false;
      struct stat st {};
      void* p = fstat(fd, &st) == 0 && st.st_size == sizeof(nemo_prompt::Segment)
                    ? mmap(nullptr, sizeof(nemo_prompt::Segment), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)
                    : MAP_FAILED;
      close(fd);
      if (p == MAP_FAILED) return false;
      prompt_ = static_cast<nemo_prompt::Segment*>(p);
    }
    return __atomic_load_n(&prompt_->ready, __ATOMIC_ACQUIRE) && prompt_->magic == nemo_prompt::MAGIC &&
           prompt_->version == nemo_prompt::VERSION && prompt_->worker == worker_;
  }

  nemo_rvii::Segment* seg_ = nullptr;
  nemo_prompt::Segment* prompt_ = nullptr;
  uint64_t prompt_number_ = 0;
  int failed_worker_ = -1;
  std::atomic<bool> held_{false};  // a prompt chunk uses the experts: no swaps, and up() belongs to its thread
  uint64_t beat_ = 0, number_ = 0;
  std::chrono::steady_clock::time_point beat_time_{}, tried_{}, sent_{};
  int worker_ = -1;
  std::atomic<bool> swapping_{false};
  int32_t slot_[nemo_rvii::BLOCKS][nemo_rvii::EXPERTS] = {};
  double latency_us_ = 0;
};

class Server {
 public:
  Server(Shared* shared, const uint8_t* const* experts, const int* cpus, int n_cpus)
      : shared_(shared), experts_(experts), n_(n_cpus), cpus_(cpus, cpus + n_cpus) {
    outputs_.resize(n_);
    for (int i = 0; i < n_; ++i) {
      scratch_.push_back(new (std::align_val_t(64)) Scratch);
    }
    // A counter of the decode steps' requests for neighbours on the Radeon VII: the embedding pair's compute units
    // are narrowed while it changes (../../vllm-radeon-vii/cu_switch.c, CU_SWITCH_SHM=/nemochonk-busy)
    const int fd = shm_open("/nemochonk-busy", O_CREAT | O_RDWR, 0666);
    if (fd >= 0) {
      fchmod(fd, 0666);
      if (ftruncate(fd, 64) == 0) {
        void* p = mmap(nullptr, 64, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p != MAP_FAILED) busy_ = static_cast<uint64_t*>(p);
      }
      close(fd);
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

  uint64_t stats[4] = {}, last_[4] = {}, rvii_experts_ = 0;
  Rvii rvii_;
  std::vector<nemo_rvii::Job> rvii_jobs_;
  static double env_double(const char* name, double fallback) {
    const char* v = std::getenv(name);
    return v ? std::atof(v) : fallback;
  }
  // The costs that split a decode step between the CPU and the Radeon VII: the CPU's time for n experts and the
  // Radeon VII's for n jobs, as lines fitted to the measured times of the last ~100 requests (NEMOCHONK_SPLIT=measured,
  // the default), or the fixed lines of NEMOCHONK_CPU_US, NEMOCHONK_RVII_US and NEMOCHONK_RVII_FIXED_US
  // (NEMOCHONK_SPLIT=fixed), which are also the prior of the fits. The Radeon VII is slow while another process
  // computes on it (the embedding pair of ../vllm-radeon-vii-embedding): the measured split then gives the CPU more.
  double cpu_us_ = env_double("NEMOCHONK_CPU_US", 50), rvii_us_ = env_double("NEMOCHONK_RVII_US", 10),
         rvii_fixed_us_ = env_double("NEMOCHONK_RVII_FIXED_US", 45);
  bool measured_ = !std::getenv("NEMOCHONK_SPLIT") || std::string(std::getenv("NEMOCHONK_SPLIT")) != "fixed";
  Fit cpu_fit_{0, cpu_us_, 2, 0.99}, rvii_fit_{rvii_fixed_us_, rvii_us_, 2, 0.99};
  double fit_sum_[4] = {};  // for NEMOCHONK_STATS: the fitted lines' a and b, summed over the requests
  uint64_t stats_every_ = std::getenv("NEMOCHONK_STATS") ? std::strtoull(std::getenv("NEMOCHONK_STATS"), nullptr, 10) : 0;
  std::chrono::steady_clock::time_point last_time_ = std::chrono::steady_clock::now();  // of the GPU's requests: number, expert calls, tokens x experts, ns

  // Tensor parallelism: the servers of the GPUs help each other in decode steps. The all-reduce after each MoE block adds
  // the GPUs' outputs, so a job counts the same in any server's answer. Each server publishes its jobs on its board
  // (shared memory); every thread claims jobs from its own server's board and then from the others', by a
  // compare-and-swap on the board's state, so that each job is computed exactly once. The state contains the doorbell:
  // a server only claims jobs of the request that it is answering itself. A board's jobs stay valid until all claimed
  // ones are done, as no GPU sends its next request before the all-reduce has got every server's answer.
  // All servers must have the same x (the input is replicated) and the addresses of all GPUs' cold experts.
  // Called before the first request.
  // With one GPU (n = 1, NEMOCHONK_PREDICT only), the board holds the decode steps' jobs in lists per L3 cache, so that
  // the threads compute the neurons that they have read in advance (prefetch()); prompt chunks keep the server's own list.
  void share(Board* const* boards, int n, int own) {
    for (int i = 0; i < n; ++i)
      if (i != own) others_.push_back(boards[i]);
    board_ = boards[own];
    tp_ = n > 1;
    if (env_double("NEMOCHONK_PREDICT", 0) > 0) group_by_cache();
    // NEMOCHONK_PREDICT_SWITCH=1 (tests): /dev/shm/nemochonk-predict switches the prefetch of one GPU's server between
    // requests (its first 8 bytes: 0 off, else on), for comparisons within one start
    if (!tp_ && std::getenv("NEMOCHONK_PREDICT_SWITCH") && std::string(std::getenv("NEMOCHONK_PREDICT_SWITCH")) == "1") {
      const int fd = shm_open("/nemochonk-predict", O_CREAT | O_RDWR, 0666);
      if (fd >= 0) {
        fchmod(fd, 0666);
        if (ftruncate(fd, 64) == 0) {
          void* p = mmap(nullptr, 64, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
          if (p != MAP_FAILED) {
            switch_ = static_cast<uint64_t*>(p);
            __atomic_store_n(switch_, 1, __ATOMIC_RELAXED);
          }
        }
        close(fd);
      }
    }
  }

  // Start work of the host (one at a time, and only while the GPU sends no requests), and wait for its end.
  void start(const HostWork& work) {
    work_ = work;
    work_done_.store(false, std::memory_order_relaxed);
    work_ready_.store(true, std::memory_order_release);
  }
  // Replace experts of the Radeon VII (agx_offload.py), at the next moment without a request. False: one is waiting.
  bool replace(const int* swaps, int n) {
    if (swaps_ready_.load(std::memory_order_acquire)) return false;
    swaps_.assign(swaps, swaps + 3 * n);
    swaps_ready_.store(true, std::memory_order_release);
    return true;
  }
  // Wait for the end of the host's work. Returns its time (CLOCK_MONOTONIC, s).
  double wait() {
    while (!work_done_.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::microseconds(20));
    return work_end_;
  }

  uint64_t prompt_send(int tokens, int batches) {
    if (busy_) __atomic_fetch_add(busy_, 1, __ATOMIC_RELAXED);
    return rvii_.prompt_send(tokens, batches);
  }

 private:
  // The threads that share an L3 cache: the jobs of a part of each expert's neurons go to the same ones every time,
  // which read their weights in advance (prefetch).
  void group_by_cache() {
    std::vector<std::string> caches;
    std::vector<int> group(n_);
    for (int i = 0; i < n_; ++i) {
      char path[96], line[256] = {};
      std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index3/shared_cpu_list", cpus_[i]);
      if (FILE* f = std::fopen(path, "r")) {
        if (!std::fgets(line, sizeof(line), f)) line[0] = 0;
        std::fclose(f);
      }
      const auto at = std::find(caches.begin(), caches.end(), line);
      group[i] = static_cast<int>(at - caches.begin());
      if (at == caches.end()) caches.push_back(line);
    }
    const int n = static_cast<int>(caches.size());
    // A power of two: an expert's parts (at least one per cache, parts()) must be whole blocks of 32 neurons
    if (n > BOARD_LISTS || (n & (n - 1))) {
      std::fprintf(stderr, "nemo: NEMOCHONK_PREDICT is off: the CPUs have %d L3 caches instead of 1, 2, 4 or 8\n", n);
      return;
    }
    for (int i = 0; i < n_; ++i) {
      place_in_group_[i] = static_cast<int>(std::count(group.begin(), group.begin() + i, group[i]));
      group_size_[i] = static_cast<int>(std::count(group.begin(), group.end(), group[i]));
    }
    std::copy(group.begin(), group.end(), group_);
    groups_ = n;
    predict_ = true;
  }

  // Read the experts that the next block probably needs, until its request comes. Each group of threads reads the neurons
  // whose jobs it gets in publish().
  void prefetch(uint64_t bell) {
    const Prediction& p = shared_->predictions[bell % 64];
    const int n = std::min(std::max(p.n, 0), PREDICTED), block = p.block;
    if (block < 0 || block >= BLOCKS) return;
    // Not those of the Radeon VII, which the GPU sends here too (slot -1)
    const bool rvii = rvii_.up();
    run([this, &p, n, block, bell, rvii](int id) {
      const int parts = groups_ * group_size_[id], part = group_[id] * group_size_[id] + place_in_group_[id];
      const size_t from = static_cast<size_t>(I) * part / parts, to = static_cast<size_t>(I) * (part + 1) / parts;
      __m256i sum = _mm256_setzero_si256();
      const auto read = [&sum](const uint8_t* at, size_t bytes) {
        for (size_t k = 0; k < bytes; k += 64)
          sum = _mm256_xor_si256(sum, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(at + k)));
      };
      // First w1 (and s1) of all of them, then w2: the kernel reads all of w1 but only the rows of w2's active neurons
      // (~46 %), so w1 saves more reads from the RAM per byte, and the next request often comes before the end.
      for (int pass = 0; pass < 2; ++pass)
        for (int i = 0; i < n; ++i) {
          const int expert = p.ids[i];
          if (expert < 0 || expert >= EXPERTS || (rvii && rvii_.slot(block, expert) >= 0)) continue;
          const Expert e{experts_[block * EXPERTS + expert]};
          if (pass == 0) read(e.s1() + from * (LATENT / 32), (to - from) * (LATENT / 32));
          const uint8_t* w = pass == 0 ? e.w1() : e.w2();
          for (size_t row = from; row < to; row += 8) {  // 3 KiB
            if (__atomic_load_n(&shared_->doorbell, __ATOMIC_RELAXED) != bell) return;
            read(w + row * (LATENT / 2), 8 * LATENT / 2);
          }
        }
      asm volatile("" : : "x"(sum));  // the reads are not optimized away
    });
    ++prefetches_;
    prefetched_whole_ += __atomic_load_n(&shared_->doorbell, __ATOMIC_RELAXED) == bell;
  }

  void poll() {
    uint64_t seen = 0, prefetched = 0;
    bool idle = false;
    auto last = std::chrono::steady_clock::now();
    for (uint64_t spins = 0; !stop_.load(std::memory_order_relaxed);) {
      const uint64_t bell = __atomic_load_n(&shared_->doorbell, __ATOMIC_ACQUIRE);
      if (work_ready_.load(std::memory_order_acquire)) {
        work_ready_.store(false, std::memory_order_relaxed);
        serve_host();
        last = std::chrono::steady_clock::now();
        idle = false;
      }
      if (bell == seen) {
        if (predict_ && predicting() && bell != prefetched && bell &&
            __atomic_load_n(&shared_->predictions[bell % 64].bell, __ATOMIC_ACQUIRE) == bell) {
          prefetched = bell;
          prefetch(bell);
          continue;
        }
        if (idle || spins % 64 == 0) {
          rvii_.finish_swaps();
          if (swaps_ready_.load(std::memory_order_acquire)) {
            if (rvii_.replace(swaps_.data(), static_cast<int>(swaps_.size() / 3)))
              swaps_ready_.store(false, std::memory_order_release);
          }
        }
        // Between the blocks of a step: spin. Without requests for 50 ms: sleep after each look, so that an idle server
        // takes no core.
        if (!idle && ++spins % 1024 == 0)
          idle = std::chrono::steady_clock::now() - last > std::chrono::milliseconds(50);
        if (idle) std::this_thread::sleep_for(std::chrono::microseconds(50));
        else _mm_pause();
        continue;
      }
      seen = bell;
      serve(static_cast<int>(bell % 64), bell / 64);
      last = std::chrono::steady_clock::now();
      spins = 0;
      idle = false;
    }
  }

  void serve(int block, uint64_t number) {
    const auto start = std::chrono::steady_clock::now();
    if (busy_) __atomic_fetch_add(busy_, 1, __ATOMIC_RELAXED);
    const Request& r = shared_->requests[block];
    Response& out = shared_->responses[block];
    const int tokens = r.tokens;
    int count[EXPERTS] = {}, at[EXPERTS], pairs = 0;
    for (int i = 0; i < tokens * TOP_K; ++i)
      if (r.ids[i] >= 0) ++count[r.ids[i]];
    int first[EXPERTS];
    for (int e = 0; e < EXPERTS; ++e) {
      first[e] = at[e] = pairs;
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
    // The Radeon VII takes the experts that it has, as many as it computes in the time that the CPU needs for the rest
    // (the fitted lines above: by default the CPU ~cpu_us_ per expert with all threads, the Radeon VII ~rvii_us_ per
    // job and rvii_fixed_us_ per request).
    rvii_jobs_.clear();
    std::vector<int> mine, its;
    const bool rvii = rvii_.up();
    for (int e = 0; e < EXPERTS; ++e)
      if (count[e]) (rvii && rvii_.slot(block, e) >= 0 ? its : mine).push_back(e);
    int its_jobs = 0;
    for (int e : its) its_jobs += (count[e] + nemo_rvii::JOB_TOKENS - 1) / nemo_rvii::JOB_TOKENS;
    while (!its.empty()) {
      if (rvii_fit_(its_jobs) <= cpu_fit_(mine.size() + 1.0)) break;
      its_jobs -= (count[its.back()] + nemo_rvii::JOB_TOKENS - 1) / nemo_rvii::JOB_TOKENS;
      mine.push_back(its.back());  // the CPU takes some of them too
      its.pop_back();
    }
    for (int e : its)
      for (int k = 0; k < count[e]; k += nemo_rvii::JOB_TOKENS) {
        nemo_rvii::Job job{rvii_.slot(block, e), std::min(nemo_rvii::JOB_TOKENS, count[e] - k), {}, {}};
        for (int j = 0; j < job.n; ++j) {
          job.token[j] = pair_tokens_[first[e] + k + j];
          job.weight[j] = pair_weights_[first[e] + k + j];
        }
        rvii_jobs_.push_back(job);
      }
    if (predict_ && number > 1) {  // how good the prediction was, for NEMOCHONK_STATS
      const Prediction& p = shared_->predictions[(block + BLOCKS - 1) % BLOCKS];
      if (p.block == block && p.bell / 64 == number - 1) {
        // Only the experts that the CPU computes, not the Radeon VII's (which prefetch() leaves out)
        bool cpu[EXPERTS] = {};
        for (int e : mine) cpu[e] = true;
        for (int i = 0; i < std::min(p.n, PREDICTED); ++i) {
          const int e = p.ids[i];
          if (e < 0 || e >= EXPERTS || (rvii && rvii_.slot(block, e) >= 0)) continue;
          ++predicted_;
          predicted_right_ += cpu[e];
        }
        predictable_ += mine.size();
      }
    }
    jobs_.clear();
    // The board: always with tensor parallelism; with one GPU, while the prefetch is on and the jobs fit
    const bool board = board_ && (tp_ || (predicting() && mine.size() * groups_ <= static_cast<size_t>(BOARD_JOBS)));
    const int split = parts(mine.size(), board);
    for (int e : mine)
      add_jobs(experts_[block * EXPERTS + e], pair_tokens_ + first[e], pair_weights_ + first[e], count[e], split);
    if (board) publish(block, number, mine, first, count, pairs, split);
    if (!rvii_jobs_.empty()) rvii_.send(rvii_jobs_, x_, tokens);
    const auto cpu_start = std::chrono::steady_clock::now();
    compute(x_, tokens, out.y);
    bell_ = 0;
    const double cpu_time = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - cpu_start).count();
    const bool answered = !rvii_jobs_.empty() && rvii_.receive(out.y, tokens);
    if (measured_) {
      if (!mine.empty()) cpu_fit_.add(static_cast<double>(mine.size()), cpu_time);
      if (answered) rvii_fit_.add(its_jobs, rvii_.latency_us());
      else rvii_fit_.forget();  // no measurement: back towards the prior, so that the Radeon VII gets work again
    }
    fit_sum_[0] += cpu_fit_.a();
    fit_sum_[1] += cpu_fit_.b();
    fit_sum_[2] += rvii_fit_.a();
    fit_sum_[3] += rvii_fit_.b();
    if (!rvii_jobs_.empty() && !answered) {
      // The worker has failed: compute its experts too
      static thread_local std::vector<float> extra;
      extra.resize(static_cast<size_t>(tokens) * LATENT);
      jobs_.clear();
      for (int e : its)
        add_jobs(experts_[block * EXPERTS + e], pair_tokens_ + first[e], pair_weights_ + first[e], count[e],
                 parts(its.size(), false));
      compute(x_, tokens, extra.data());
      for (size_t i = 0; i < extra.size(); ++i) out.y[i] += extra[i];
    }
    rvii_experts_ += its.size();
    __atomic_store_n(&out.number, number, __ATOMIC_RELEASE);
    ++stats[0];
    stats[1] += mine.size() + its.size();
    stats[2] += pairs;
    const auto end = std::chrono::steady_clock::now();
    stats[3] += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    // NEMOCHONK_STATS=n: the CPU's share of the decode steps every n requests (the time between two requests is the
    // GPU's work, mostly)
    if (stats_every_ && stats[0] % stats_every_ == 0) {
      const double n = static_cast<double>(stats[0] - last_[0]);
      const double wall = std::chrono::duration<double>(end - last_time_).count();
      std::fprintf(stderr, "nemo cpu: %.0f us per request (%.1f experts, %.1f of them on the Radeon VII, %.1f pairs), "
                   "%.0f us between requests; split: CPU %.0f + %.1f us per expert, Radeon VII %.0f + %.1f us per job\n",
                   (stats[3] - last_[3]) / n / 1e3, (stats[1] - last_[1]) / n, rvii_experts_ / n,
                   (stats[2] - last_[2]) / n, wall / n * 1e6 - (stats[3] - last_[3]) / n / 1e3, fit_sum_[0] / n,
                   fit_sum_[1] / n, fit_sum_[2] / n, fit_sum_[3] / n);
      if (board_)
        std::fprintf(stderr, "nemo cpu: %.1f jobs per request taken from the other GPUs' servers, %.3f waits timed out\n",
                     stolen_.exchange(0) / n, timeouts_.exchange(0) / n);
      if (predict_)
        std::fprintf(stderr, "nemo cpu: predicted %.2f of the cold experts, %.2f of the predicted ones right, %.2f prefetches "
                     "per request, %.2f of them complete\n", predicted_right_ / std::max(1.0, 1.0 * predictable_),
                     predicted_right_ / std::max(1.0, 1.0 * predicted_), prefetches_ / n,
                     prefetched_whole_ / std::max(1.0, 1.0 * prefetches_));
      prefetches_ = prefetched_whole_ = predicted_ = predicted_right_ = predictable_ = 0;
      rvii_experts_ = 0;
      std::fill(fit_sum_, fit_sum_ + 4, 0.0);
      std::copy(stats, stats + 4, last_);
      last_time_ = end;
    }
  }

  // Parts per expert: the few experts of a decode step are split further, so that all threads have work (one thread
  // reads ~4-5 GB/s, 16 threads ~70 GB/s together). 2 to 16 parts of whole blocks of 32 neurons. board: the jobs go on
  // the board (always with tensor parallelism), whose lists per L3 cache need at least one part each.
  int parts(size_t experts, bool board) const {
    int p = 2;
    // On the board, smaller jobs, so that the servers finish together
    const double jobs = jobs_per_thread_ > 0 ? jobs_per_thread_ : board ? 8 : 2;
    while (p < 16 && experts * p < static_cast<size_t>(jobs * n_)) p *= 2;
    while (board && experts * p > BOARD_JOBS) p /= 2;
    if (board) p = std::max(p, groups_);
    return p;
  }

  // Whether the prefetch is on (NEMOCHONK_PREDICT_SWITCH)
  bool predicting() const { return !switch_ || __atomic_load_n(switch_, __ATOMIC_RELAXED) != 0; }

  // Put the request's jobs on the board, those with the most tokens first (as compute() sorts them)
  void publish(int block, uint64_t number, const std::vector<int>& mine, const int* first, const int* count, int pairs,
               int split) {
    int n = 0;
    order_ = mine;
    std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return count[a] > count[b]; });
    int first_job[BOARD_LISTS + 1] = {};
    for (int g = 0; g < BOARD_LISTS; first_job[++g] = n)  // the lists after the first groups_ stay empty
      for (int e : order_)
        for (int i = std::min(split, split * g / groups_); i < std::min(split, split * (g + 1) / groups_); ++i)
          board_->jobs[n++] = BoardJob{e, static_cast<int16_t>(first[e]), static_cast<int16_t>(count[e]),
                                       static_cast<int16_t>(I * i / split), static_cast<int16_t>(I * (i + 1) / split)};
    std::memcpy(board_->pair_tokens, pair_tokens_, sizeof(int) * pairs);
    std::memcpy(board_->pair_weights, pair_weights_, sizeof(float) * pairs);
    block_ = block;
    bell_ = number * 64 + block;
    for (int g = 0; g < BOARD_LISTS; ++g) {
      board_->lists[g].first = first_job[g];
      const uint64_t jobs = first_job[g + 1] - first_job[g];
      __atomic_store_n(&board_->lists[g].state, bell_ << 20 | jobs << 10, __ATOMIC_RELEASE);
    }
  }

  // The next job of a board's list for the current request, or -1 if none is left. late: the list has an older request.
  int claim(Board* board, int list, bool* late = nullptr) {
    BoardList& l = board->lists[list];
    uint64_t s = __atomic_load_n(&l.state, __ATOMIC_ACQUIRE);
    for (;;) {
      if (late) *late = s >> 20 < bell_;
      const uint64_t next = s & 1023;
      if (s >> 20 != bell_ || next >= (s >> 10 & 1023)) return -1;
      if (__atomic_compare_exchange_n(&l.state, &s, s + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        return l.first + static_cast<int>(next);
    }
  }

  void run_board_job(int id, const Board* board, int i) {
    const BoardJob& j = board->jobs[i];
    if (!used_[id]) {
      std::memset(outputs_[id].data(), 0, static_cast<size_t>(tokens_) * LATENT * sizeof(float));
      used_[id] = true;
    }
    expert_forward(Expert{experts_[block_ * EXPERTS + j.expert]}, board->pair_tokens + j.first,
                   board->pair_weights + j.first, j.n, inputs_.get(), outputs_[id].data(), *scratch_[id], j.r0, j.r1);
  }

  void work_boards(int id) {
    // The list of this thread's L3 cache first
    for (int k = 0; k < groups_; ++k)
      for (int i; (i = claim(board_, (group_[id] + k) % groups_)) >= 0;) run_board_job(id, board_, i);
    for (Board* other : others_)
      for (int k = 0; k < groups_; ++k) help(id, other, (group_[id] + k) % groups_);
  }

  // Jobs of another GPU's list
  void help(int id, Board* other, int list) {
    // The other GPU's request may arrive a little later. Its all-reduce waits for it anyway, so waiting costs nothing;
    // the limit is for a server that gets no such request at all.
    const auto start = std::chrono::steady_clock::now();
    for (bool late = true; late;) {
      const int i = claim(other, list, &late);
      if (i >= 0) {
        run_board_job(id, other, i);
        stolen_.fetch_add(1, std::memory_order_relaxed);
        late = true;
      } else if (late) {
        if (std::chrono::steady_clock::now() - start > std::chrono::microseconds(200)) {
          timeouts_.fetch_add(1, std::memory_order_relaxed);
          break;
        }
        _mm_pause();
      }
    }
  }

  void add_jobs(const uint8_t* expert, const int* tokens, const float* weights, int n, int parts) {
    for (int i = 0; i < parts; ++i) jobs_.push_back(Job{expert, tokens, weights, n, I * i / parts, I * (i + 1) / parts});
  }

  void serve_host() {
    jobs_.clear();
    for (int j = 0; j < work_.n_experts; ++j) {
      const int from = work_.offsets[j];
      add_jobs(work_.experts[j], work_.pairs + from, work_.weights + from, work_.offsets[j + 1] - from,
               parts(work_.n_experts, tp_));
    }
    compute(work_.x, work_.tokens, work_.y);
    work_end_ = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    work_done_.store(true, std::memory_order_release);
  }

  // y = the sum of all jobs for the tokens x
  void compute(const float* x, int tokens, float* y) {
    const size_t values = static_cast<size_t>(tokens) * LATENT;
    if (jobs_.empty() && !bell_) {
      std::memset(y, 0, values * sizeof(float));
      return;
    }
    // The experts with the most tokens first, as they take the longest
    std::stable_sort(jobs_.begin(), jobs_.end(), [](const Job& a, const Job& b) { return a.n > b.n; });
    if (max_tokens_ < tokens) {
      max_tokens_ = tokens;
      inputs_ = std::make_unique<Input[]>(tokens);
      for (auto& o : outputs_) o.resize(values);
    }
    for (int t = 0; t < tokens; ++t) prepare_input(x + static_cast<size_t>(t) * LATENT, inputs_[t]);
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
    if (bell_) return work_boards(id);
    for (;;) {
      const size_t i = next_.fetch_add(1, std::memory_order_relaxed);
      if (i >= jobs_.size()) return;
      if (!used_[id]) {
        std::memset(outputs_[id].data(), 0, static_cast<size_t>(tokens_) * LATENT * sizeof(float));
        used_[id] = true;
      }
      const Job& j = jobs_[i];
      expert_forward(Expert{j.expert}, j.tokens, j.weights, j.n, inputs_.get(), outputs_[id].data(), *scratch_[id],
                     j.r0, j.r1);
    }
  }

  void merge(int id) {
    const size_t values = static_cast<size_t>(tokens_) * LATENT, part = (values / n_ + 63) / 64 * 64;
    const size_t from = std::min(values, part * id), to = std::min(values, from + part);
    if (from == to) return;
    std::memset(y_ + from, 0, (to - from) * sizeof(float));
    for (int w = 0; w < n_; ++w) {
      if (!used_[w]) continue;
      add_outputs(outputs_[w].data() + from, y_ + from, to - from);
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
  uint64_t* busy_ = nullptr;
  const uint8_t* const* experts_;  // [BLOCKS * EXPERTS]
  int n_;
  std::vector<int> cpus_;
  // NEMOCHONK_PREDICT: the groups of threads that share an L3 cache, each thread's group, its place in it and its size
  bool predict_ = false;
  int groups_ = 1, group_[256] = {}, place_in_group_[256] = {}, group_size_[256] = {};
  uint64_t prefetches_ = 0, prefetched_whole_ = 0, predicted_ = 0, predicted_right_ = 0, predictable_ = 0;
  std::vector<std::thread> threads_;
  std::vector<std::vector<float>> outputs_;
  std::vector<Scratch*> scratch_;
  std::vector<Job> jobs_;
  bool used_[256] = {};
  Board* board_ = nullptr;  // with tensor parallelism: this server's, and the other servers'
  std::vector<Board*> others_;
  bool tp_ = false;              // other GPUs' servers share the boards
  uint64_t* switch_ = nullptr;  // NEMOCHONK_PREDICT_SWITCH
  std::vector<int> order_;
  uint64_t bell_ = 0;  // the request on the board that is being computed, 0 for other work
  int block_ = 0;
  std::atomic<uint64_t> stolen_{0}, timeouts_{0};
  double jobs_per_thread_ = env_double("NEMOCHONK_JOBS_PER_THREAD", 0);
  int tokens_ = 0;
  float* y_ = nullptr;
  std::function<void(int)> fn_;
  int pair_tokens_[STEP_TOKENS * TOP_K];
  float pair_weights_[STEP_TOKENS * TOP_K];
  alignas(64) float x_[STEP_TOKENS * LATENT];
  std::unique_ptr<Input[]> inputs_;  // of the tokens
  int max_tokens_ = 0;
  HostWork work_{};
  double work_end_ = 0;
  alignas(64) std::atomic<bool> work_ready_{false};
  std::atomic<bool> work_done_{true};
  std::vector<int> swaps_;
  std::atomic<bool> swaps_ready_{false};
  alignas(64) std::atomic<uint64_t> epoch_{0};
  alignas(64) std::atomic<size_t> next_{0};
  alignas(64) std::atomic<int> done_{0};
  std::atomic<bool> stop_{false};
};

int g_arena_fd = -1;
size_t g_arena_bytes = 0;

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
        nemo_layout::transpose_w2(src[4 * i + 2], src[4 * i + 3], dst[i] + W_BYTES + S_BYTES, dst[i] + 2 * W_BYTES + S_BYTES);
      }
    });
  for (auto& t : pool) t.join();
}

// The read bandwidth (GB/s) of each of n slots of EXPERT_BYTES, read by all of the server's cores together, out of the
// caches (the median of 3). The slots' pages are allocated first. With DIMMs of different sizes, a part of the physical
// memory is interleaved over fewer channels, so the speed depends on the pages that a slot has got (agx_offload.py).
void nemo_slot_speeds(uint8_t* base, int n, const int* cpus, int n_cpus, float* out) {
  std::atomic<size_t> page{0};
  const size_t pages = n * EXPERT_BYTES / 4096;
  std::vector<std::thread> threads;
  for (int t = 0; t < n_cpus; ++t)
    threads.emplace_back([&] {
      for (size_t from; (from = page.fetch_add(512)) < pages;)
        for (size_t i = from; i < std::min(pages, from + 512); ++i) base[i * 4096] = 0;
    });
  for (auto& t : threads) t.join();
  threads.clear();
  std::atomic<int> phase{0}, arrived{0};
  std::atomic<int> sink{0};
  const auto barrier = [&](int& mine) {
    ++mine;
    if (arrived.fetch_add(1) == n_cpus - 1) {
      arrived.store(0);
      phase.store(mine);
    } else {
      while (phase.load(std::memory_order_acquire) != mine) _mm_pause();
    }
  };
  for (int t = 0; t < n_cpus; ++t)
    threads.emplace_back([&, t] {
      pin(cpus[t]);
      int mine = 0;
      __m256i acc = _mm256_setzero_si256();
      for (int slot = 0; slot < n; ++slot) {
        const uint8_t* p = base + slot * EXPERT_BYTES;
        float speed[3];
        for (int rep = 0; rep < 3; ++rep) {
          const size_t from = EXPERT_BYTES / 4096 * t / n_cpus * 4096, to = EXPERT_BYTES / 4096 * (t + 1) / n_cpus * 4096;
          for (size_t i = from; i < to; i += 64) _mm_clflushopt(const_cast<uint8_t*>(p) + i);
          _mm_mfence();
          barrier(mine);
          const auto start = std::chrono::steady_clock::now();
          for (size_t i = from; i < to; i += 64)
            acc = _mm256_xor_si256(acc, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i)));
          barrier(mine);
          const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
          speed[rep] = static_cast<float>(EXPERT_BYTES / took.count() / 1e9);
        }
        std::sort(speed, speed + 3);
        if (t == 0) out[slot] = speed[1];
      }
      sink += _mm256_extract_epi32(acc, 0);
    });
  for (auto& t : threads) t.join();
}

// Anonymous shared memory for all experts (layout.h). The address, or null.
void* nemo_arena(size_t bytes) {
  const int fd = memfd_create("nemochonk-experts", MFD_CLOEXEC);
  if (fd < 0 || ftruncate(fd, static_cast<off_t>(bytes)) != 0) return nullptr;
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) return nullptr;
  g_arena_fd = fd;
  g_arena_bytes = bytes;
  return p;
}

// Pass the arena to the Radeon VII's worker whenever it connects. Call it once the experts are loaded.
int nemo_share_arena() {
  const sockaddr_un address = nemo_layout::socket_address();
  const int listener = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  unlink(address.sun_path);
  if (listener < 0 || bind(listener, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 ||
      listen(listener, 1) != 0)
    return -1;
  std::thread([listener] {
    int connection = -1;
    for (int next; (next = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC)) >= 0;) {
      if (connection >= 0) close(connection);
      connection = next;  // kept open: the worker unmaps the arena when it closes
      nemo_layout::send_file(connection, g_arena_fd, g_arena_bytes);
    }
  }).detach();
  return 0;
}

void* nemo_server_start(void* shared, const uint8_t* const* experts, const int* cpus, int n_cpus) {
  return new Server(static_cast<Shared*>(shared), experts, cpus, n_cpus);
}
size_t nemo_board_bytes() { return sizeof(Board); }
void nemo_server_share(void* server, void* const* boards, int n, int own) {
  static_cast<Server*>(server)->share(reinterpret_cast<Board* const*>(boards), n, own);
}
void nemo_server_run(void* server, const uint8_t* const* experts, const int* offsets, const int* pairs,
                     const float* weights, const float* x, float* y, int n_experts, int tokens) {
  static_cast<Server*>(server)->start(HostWork{experts, offsets, pairs, weights, x, y, n_experts, tokens});
}
double nemo_server_wait(void* server) { return static_cast<Server*>(server)->wait(); }
// The Radeon VII's part of a block of a prompt chunk (Rvii::prompt_begin and the following ones)
void* nemo_prompt_begin(void* server, int* slots) { return static_cast<Server*>(server)->rvii_.prompt_begin(slots); }
uint64_t nemo_prompt_send(void* server, int tokens, int batches) {
  return static_cast<Server*>(server)->prompt_send(tokens, batches);
}
void nemo_prompt_cancel(void* server) { static_cast<Server*>(server)->rvii_.prompt_cancel(); }
double nemo_prompt_wait(void* server) { return static_cast<Server*>(server)->rvii_.prompt_wait(); }
// The size of the segment, the offsets of its parts, and its limits
void nemo_prompt_layout(size_t* out) {
  using nemo_prompt::Segment;
  const size_t values[] = {sizeof(Segment), offsetof(Segment, slot), offsetof(Segment, token), offsetof(Segment, weight),
                           offsetof(Segment, x), offsetof(Segment, y), offsetof(Segment, number),
                           nemo_prompt::MAX_TOKENS, nemo_prompt::MAX_BATCHES};
  std::copy(std::begin(values), std::end(values), out);
}
// The Radeon VII's slots of all experts (int [BLOCKS][EXPERTS], -1: none). Returns 0 if its worker does not run or is busy
// replacing experts.
int nemo_rvii_slots(void* server, int* out) { return static_cast<Server*>(server)->rvii_.slots(out); }
// Replace experts of the Radeon VII: n times (block, new expert, old expert)
int nemo_rvii_replace(void* server, const int* swaps, int n) { return static_cast<Server*>(server)->replace(swaps, n); }
void nemo_server_stop(void* server) { delete static_cast<Server*>(server); }
void nemo_server_stats(void* server, uint64_t* out) {
  std::memcpy(out, static_cast<Server*>(server)->stats, sizeof(uint64_t) * 4);
}

// The kernel alone, for tests: out += weights * expert(x) for n tokens of FP32 x.
void nemo_expert_forward(const uint8_t* expert, const float* x, const float* weights, int n, float* out) {
  auto* s = new (std::align_val_t(64)) Scratch;
  const auto in = std::make_unique<Input[]>(n);
  std::vector<float> y(static_cast<size_t>(n) * H);
  std::vector<int> tokens(n);
  for (int i = 0; i < n; ++i) {
    tokens[i] = i;
    prepare_input(x + static_cast<size_t>(i) * H, in[i]);
  }
  expert_forward(Expert{expert}, tokens.data(), weights, n, in.get(), y.data(), *s);
  add_outputs(y.data(), out, y.size());
  ::operator delete(s, std::align_val_t(64));
}
}
