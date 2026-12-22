// CPU ops of Qwen4-35B-A3B on the Steam Frame (../../agx_ai/vllm/frame/qwen4), the extension _C_frame_qwen4.
//
// moe_experts: the routed experts of one MoE layer, packed for KleidiAI by convert_qwen4.py and memory-mapped from
// the SSD. The pages of all experts of the step are read and mapped first, in parallel (populate()).
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <arm_neon.h>
#include <sys/mman.h>
#include <torch/all.h>
#include <torch/library.h>
#include <omp.h>
#include <kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod.h>
#include <kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm.h>
#include <kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.h>

#include "kai8.h"  // ../vulkan_gemm
#include <unistd.h>
#include <linux/futex.h>
#include <sys/syscall.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <array>
#include <functional>
#include <type_traits>
#include <numeric>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <cctype>
#include <string>
#include <unordered_map>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <vector>

namespace {

constexpr int64_t kGroup = 32;

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

// CPUs of a list such as "0-2,5"
std::vector<int> parse_cpus(const char* list) {
  std::vector<int> cpus;
  for (const char* p = list; *p;) {
    char* end;
    const long a = std::strtol(p, &end, 10);
    if (end == p) break;
    long b = a;
    if (*end == '-') b = std::strtol(end + 1, &end, 10);
    for (long c = a; c <= b; ++c) cpus.push_back(int(c));
    p = *end == ',' ? end + 1 : end;
  }
  return cpus;
}

// The CPUs of the I/O threads: FRAME_QWEN4_IO_CPUS, else the online CPUs that vLLM's VLLM_CPU_OMP_THREADS_BIND leaves
// to others (on the Steam Frame 0-2 with the compute threads on 3-7), else none (no change). They would otherwise
// inherit the affinity of the thread that starts them, vLLM's first compute thread (core 3), and preempt it (moved:
// generation ~3 % faster).
std::vector<int> io_cpus() {
  if (const char* v = std::getenv("FRAME_QWEN4_IO_CPUS")) return parse_cpus(v);
  const char* bind = std::getenv("VLLM_CPU_OMP_THREADS_BIND");
  if (bind == nullptr || !std::isdigit(static_cast<unsigned char>(bind[0]))) return {};
  const std::vector<int> used = parse_cpus(bind);
  std::vector<int> free;
  for (int c = 0; c < int(sysconf(_SC_NPROCESSORS_ONLN)); ++c)
    if (std::find(used.begin(), used.end(), c) == used.end()) free.push_back(c);
  return free;
}

// How a decoding thread waits for another core (a barrier, an awaited SSD read): FRAME_QWEN4_SPINS `isb` spins
// (default 2000, ~20-25 us), then `wfe`, which stops the core until the watched cache line is written (the exclusive
// monitor's event) or the kernel's 100-us event stream. Waiting on 5 cores (the whole device, 3.2 W idle; 2026-12-14):
// `isb` 5.6 W, `wfe` 3.5 W, `sched_yield` in a loop 11.2 W; a wake-up 0.34, 0.55 and 0.77 us. FRAME_QWEN4_WAIT=yield:
// the old wait (`sched_yield` after 20000 spins, ~0.2-0.25 ms), for comparisons.
const bool kWaitYield = [] {
  const char* e = std::getenv("FRAME_QWEN4_WAIT");
  return e && std::string(e) == "yield";
}();
const int64_t kWaitSpins = [] {
  const char* e = std::getenv("FRAME_QWEN4_SPINS");
  return e ? std::atoll(e) : kWaitYield ? 20000 : 2000;
}();

// Returns once `done(a)` holds for the value of `a` (an 8-byte atomic).
template <typename T, typename F>
inline void wait_until(const std::atomic<T>& a, const F& done) {
  static_assert(sizeof(T) == 8, "ldaxr of 8 bytes");
  for (int64_t i = 0; i < kWaitSpins; ++i) {
    if (done(a.load(std::memory_order_acquire))) return;
    __asm__ volatile("isb");
  }
  if (kWaitYield) {
    while (!done(a.load(std::memory_order_acquire))) sched_yield();
    return;
  }
  __asm__ volatile("sevl" ::: "memory");  // the first wfe returns at once
  for (;;) {
    __asm__ volatile("wfe" ::: "memory");
    T v;
    __asm__ volatile("ldaxr %0, [%1]" : "=r"(v) : "r"(&a) : "memory");  // arms the monitor for the next wfe
    if (done(v)) break;
  }
  __asm__ volatile("clrex" ::: "memory");
}

// A pool of I/O threads for populate(): the SSD needs many reads in flight for its bandwidth, more than the 5 compute
// threads (FRAME_QWEN4_IO_THREADS, default 16), on CPUs of their own (io_cpus()).
class IoPool {
 public:
  IoPool() {
    const char* v = std::getenv("FRAME_QWEN4_IO_THREADS");
    const int n = v ? std::atoi(v) : 16;
    const std::vector<int> cpus = io_cpus();
    for (int i = 0; i < n; ++i) {
      threads_.emplace_back([this] { run(); });
      if (!cpus.empty()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (const int c : cpus) CPU_SET(c, &set);
        pthread_setaffinity_np(threads_.back().native_handle(), sizeof(set), &set);
      }
    }
  }
  // A set of queued jobs that can be waited for
  struct Group {
    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<size_t> remaining{0};
    bool done() const { return remaining.load(std::memory_order_acquire) == 0; }
    void wait() {
      std::unique_lock<std::mutex> lock(mutex);
      cv.wait(lock, [this] { return done(); });
    }
    // Without sleeping in the kernel (a decoding thread, whose team waits at the barrier): no wake-up latency
    void spin_wait() const {
      wait_until(remaining, [](size_t r) { return r == 0; });
    }
    void finish_one() {
      if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lock(mutex);  // a waiter has checked done() and sleeps, or sees it
        cv.notify_all();
      }
    }
  };
  // Queues jobs (after those of run_all(); with `front`, before the other queued ones); the returned group's wait()
  // waits for them.
  std::shared_ptr<Group> submit_group(std::vector<std::function<void()>>&& jobs, bool front = false) {
    std::vector<std::function<void()>> wrapped;
    auto group = add_group(std::move(jobs), wrapped);
    submit(std::move(wrapped), front);
    return group;
  }
  // The jobs as a group, appended to `batch` (to be submitted later with others)
  std::shared_ptr<Group> add_group(std::vector<std::function<void()>>&& jobs,
                                   std::vector<std::function<void()>>& batch) {
    auto group = std::make_shared<Group>();
    group->remaining = jobs.size();
    for (auto& j : jobs) {
      batch.emplace_back([group, job = std::move(j)] {
        job();
        group->finish_one();
      });
    }
    return group;
  }
  // Queues jobs that nobody waits for (prefetches); the pool runs them after the jobs of run_all(). Wakes as many
  // threads as there are jobs, in one system call: waking all 16 (condition_variable::notify_all) took ~30 us of the
  // decoding thread that starts an expert's 4 reads, and a notify_one per job more.
  void submit(std::vector<std::function<void()>>&& jobs, bool front = false) {
    if (jobs.empty()) return;
    const size_t n = jobs.size();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (front) {
        for (auto it = jobs.rbegin(); it != jobs.rend(); ++it) async_.push_front(std::move(*it));
      } else {
        for (auto& j : jobs) async_.push_back(std::move(j));
      }
      seq_.fetch_add(1, std::memory_order_relaxed);
    }
    wake(int(std::min<size_t>(n, threads_.size())));
  }
  // Runs the jobs on the pool and waits for all of them
  void run_all(std::vector<std::function<void()>>& jobs) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      jobs_ = &jobs;
      next_ = 0;
      pending_ = jobs.size();
      seq_.fetch_add(1, std::memory_order_relaxed);
    }
    wake(int(threads_.size()));
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [this] { return pending_ == 0; });
    jobs_ = nullptr;
  }

 private:
  bool has_work() const { return (jobs_ != nullptr && next_ < jobs_->size()) || !async_.empty(); }
  // Up to n threads sleeping in run()
  void wake(int n) { syscall(SYS_futex, reinterpret_cast<uint32_t*>(&seq_), FUTEX_WAKE_PRIVATE, n, nullptr, nullptr, 0); }
  void run() {
    for (;;) {
      std::function<void()>* job = nullptr;
      std::function<void()> async_job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!has_work()) {
          // seq_ changes (under mutex_) with every submission: one after this check makes the wait return at once
          const uint32_t seen = seq_.load(std::memory_order_relaxed);
          lock.unlock();
          syscall(SYS_futex, reinterpret_cast<uint32_t*>(&seq_), FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0);
          lock.lock();
        }
        if (jobs_ != nullptr && next_ < jobs_->size()) {
          job = &(*jobs_)[next_++];
        } else {
          async_job = std::move(async_.front());
          async_.pop_front();
        }
      }
      if (job == nullptr) {
        async_job();
        continue;
      }
      (*job)();
      std::lock_guard<std::mutex> lock(mutex_);
      if (--pending_ == 0) done_cv_.notify_all();
    }
  }
  std::vector<std::thread> threads_;
  std::mutex mutex_;
  std::condition_variable done_cv_;
  std::vector<std::function<void()>>* jobs_ = nullptr;
  std::deque<std::function<void()>> async_;
  size_t next_ = 0, pending_ = 0;
  std::atomic<uint32_t> seq_{0};  // the futex that idle threads sleep on: submissions so far
};

IoPool& io_pool() {
  static IoPool* pool = new IoPool();  // never destroyed: its threads run until the process exits
  return *pool;
}


// A cache of whole experts in memory, for all layers: FRAME_QWEN4_EXPERT_CACHE_MB of slots, the least recently used
// expert replaced. The page cache keeps or drops the 4 KiB pages of memory-mapped experts one by one, so that most
// experts end up partly cached and a step waits for many small random reads (2.6 ms per layer); here the missing
// experts are read whole with O_DIRECT (1.8 MB in 4 parallel parts, ~2.5 GB/s), into memory that is not page cache.
class ExpertCache {
 public:
  void add_layer(int64_t layer, const std::string& path, int64_t expert_bytes, int64_t num_experts) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (expert_bytes_ == 0) {
      expert_bytes_ = expert_bytes;
      const char* v = std::getenv("FRAME_QWEN4_EXPERT_CACHE_MB");
      const int64_t mb = v ? std::atoll(v) : 4096;
      // at least this call's, the last call's and the next layer's prefetched experts of a prompt (~225 each)
      num_slots_ = std::max<int64_t>(mb * 1000000 / expert_bytes, 768);
      if (memory_.defined()) {
        // memory that the GPU reads too (frame_vk's host_buffer, see use_memory())
        TORCH_CHECK(memory_.numel() >= num_slots_ * expert_bytes, "expert cache: the memory is too small");
        buffer_ = memory_.data_ptr<uint8_t>();
      } else {
        // Anonymous memory, touched only when a slot is first used (KleidiAI's weights need no more than 64-byte
        // alignment; O_DIRECT needs 4096)
        buffer_ = static_cast<uint8_t*>(mmap(nullptr, size_t(num_slots_ * expert_bytes), PROT_READ | PROT_WRITE,
                                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        TORCH_CHECK(buffer_ != MAP_FAILED, "expert cache: mmap failed");
      }
      slot_key_.assign(size_t(num_slots_), -1);
      slot_used_.assign(size_t(num_slots_), 0);
      slot_loading_.assign(size_t(num_slots_), nullptr);
      slot_prefetched_.assign(size_t(num_slots_), 0);
      slot_kept_.assign(size_t(num_slots_), 0);
    }
    TORCH_CHECK(expert_bytes == expert_bytes_ && expert_bytes % 4096 == 0);
    const int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    TORCH_CHECK(fd >= 0, "expert cache: cannot open ", path);
    if (int64_t(fds_.size()) <= layer) fds_.resize(size_t(layer + 1), -1);
    fds_[size_t(layer)] = fd;
    num_experts_ = num_experts;
  }
  // Before the first add_layer: the slots in this memory instead of anonymous memory (frame_vk's host_buffer, which the
  // GPU reads too: moe.py, FRAME_QWEN4_GPU_EXPERTS)
  void use_memory(const at::Tensor& memory) {
    std::lock_guard<std::mutex> lock(mutex_);
    TORCH_CHECK(expert_bytes_ == 0, "expert cache: use_memory after add_layer");
    memory_ = memory;
  }
  bool gpu_memory() const { return memory_.defined(); }
  bool enabled() const { return expert_bytes_ != 0; }
  int64_t expert_bytes() const { return expert_bytes_; }

  // The slots of the experts of a layer (all of them stay in place until the next call); the experts not in the
  // cache are read on the I/O threads. Their indices are in `missing`, and `wait` holds the loads to wait for
  // (also those of experts that a prefetch is still reading).
  // With `rows` (prompts of `tokens` tokens: the rows of each expert), the experts are read into the slots that no layer keeps for prompts,
  // and afterwards the layer keeps its experts with the most rows in prompts (see keep_for_prompts()).
  std::vector<uint8_t*> acquire(int64_t layer, const std::vector<int64_t>& experts, std::vector<size_t>& missing,
                                std::vector<std::shared_ptr<IoPool::Group>>& wait,
                                const std::vector<int64_t>* rows = nullptr, int64_t tokens = 0) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++clock_;
    prompt_ = rows != nullptr && prompt_slots_per_layer() > 0;
    demand_.clear();
    std::vector<uint8_t*> ptrs(experts.size());
    for (size_t i = 0; i < experts.size(); ++i) {
      const int64_t key = layer * num_experts_ + experts[i];
      auto it = slots_.find(key);
      int64_t slot;
      if (it != slots_.end()) {
        slot = it->second;
        auto& loading = slot_loading_[size_t(slot)];
        if (loading && !loading->done()) {
          missing.push_back(i);
          wait.push_back(loading);
          demand_.push_back(loading);
          ++in_flight_hits_;
        }
        if (slot_prefetched_[size_t(slot)]) {
          slot_prefetched_[size_t(slot)] = 0;
          ++prefetch_used_;
        }
      } else {
        slot = load(layer, experts[i], key, {});
        demand_.push_back(slot_loading_[size_t(slot)]);
        missing.push_back(i);
        wait.push_back(slot_loading_[size_t(slot)]);
        ++misses_;
      }
      slot_used_[size_t(slot)] = clock_;
      ptrs[i] = buffer_ + slot * expert_bytes_;
      ++lookups_;
    }
    io_pool().submit(std::move(batch_));
    batch_.clear();
    if (prompt_) keep_for_prompts(layer, experts, *rows, tokens);
    prompt_ = false;
    return ptrs;
  }

  // Starts reading the experts of a layer that are not in the cache (for the next layer, see moe.py); with
  // `after_demand`, once the reads that the last acquire() started or waits for are done (decoding steps: the next
  // layer's likely experts otherwise share the SSD with the ones that this layer waits for, ~690 instead of ~500 us per
  // expert waited for)
  void prefetch(int64_t layer, const std::vector<int64_t>& experts, bool after_demand = false) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const int64_t e : experts) {
      const int64_t key = layer * num_experts_ + e;
      if (slots_.count(key)) continue;
      // protected from eviction until the call after the next one
      const int64_t slot = load(layer, e, key, after_demand && prefetch_after() ? demand_ : std::vector<std::shared_ptr<IoPool::Group>>{});
      slot_used_[size_t(slot)] = clock_;
      slot_prefetched_[size_t(slot)] = 1;
      ++prefetches_;
    }
    io_pool().submit(std::move(batch_));
    batch_.clear();
  }
  // Whether the expert is in the cache or being read into it
  bool present(int64_t layer, int64_t expert) {
    std::lock_guard<std::mutex> lock(mutex_);
    return slots_.count(layer * num_experts_ + expert) != 0;
  }
  double hit_rate() const { return lookups_ ? 1.0 - double(misses_) / double(lookups_) : 0; }
  int64_t prefetches() const { return prefetches_; }
  // The prefetched experts that a later call used before they were replaced
  int64_t prefetch_used() const { return prefetch_used_; }
  // Counters for the statistics: lookups, misses, prefetched, prefetched and used, hits on experts still being read,
  // seconds with at least one read in flight
  std::vector<double> counters() const {
    return {double(lookups_), double(misses_), double(prefetches_), double(prefetch_used_), double(in_flight_hits_),
            double(busy_ns_.load()) * 1e-9};
  }

 private:
  // A slot for the expert (mutex_ held), its read added to batch_ (submitted by the caller)
  // (after the reads `after`: a prefetch would otherwise share the SSD with the reads that the step waits for)
  int64_t load(int64_t layer, int64_t expert, int64_t key, const std::vector<std::shared_ptr<IoPool::Group>>& after) {
    const int64_t slot = victim();
    if (slot_key_[size_t(slot)] >= 0) slots_.erase(slot_key_[size_t(slot)]);
    slot_kept_[size_t(slot)] = 0;
    slot_key_[size_t(slot)] = key;
    slot_prefetched_[size_t(slot)] = 0;
    slots_[key] = slot;
    const int fd = fds_[size_t(layer)];
    const int64_t eb = expert_bytes_, part = (eb / read_parts() + 4095) / 4096 * 4096;
    uint8_t* dst = buffer_ + slot * eb;
    const int64_t src = expert * eb;
    std::vector<std::function<void()>> jobs;
    for (int64_t off = 0; off < eb; off += part) {
      const int64_t n = std::min(part, eb - off);
      jobs.emplace_back([=, this] {
        for (const auto& g : after) g->wait();
        busy_begin();
        for (int64_t done = 0; done < n;) {
          const ssize_t r = pread(fd, dst + off + done, size_t(n - done), src + off + done);
          TORCH_CHECK(r > 0, "expert cache: read failed");
          done += r;
        }
        busy_end();
      });
    }
    slot_loading_[size_t(slot)] = io_pool().add_group(std::move(jobs), batch_);
    return slot;
  }
  // The least recently used slot not used in this call (a clock hand over the slots' last use)
  int64_t victim() {
    for (int64_t n = 0; n < 2 * num_slots_; ++n) {
      hand_ = (hand_ + 1) % num_slots_;
      if (slot_key_[size_t(hand_)] < 0) return hand_;
      // prompts: not one of the experts that the layers keep for prompts
      if (prompt_ && slot_kept_[size_t(hand_)]) continue;
      // not one of this call's or the last call's experts, nor one being read
      const auto& loading = slot_loading_[size_t(hand_)];
      if (slot_used_[size_t(hand_)] < clock_ - 1 && (!loading || loading->done())) return hand_;
    }
    TORCH_CHECK(false, "expert cache: all slots in use; raise FRAME_QWEN4_EXPERT_CACHE_MB");
  }
  // FRAME_QWEN4_PROMPT_STREAM_SLOTS (default 600): the slots that prompts read their experts into; the others are
  // shared out between the layers, which keep their experts with the most rows in prompts there (0: plain LRU, a
  // prompt's chunk then replaces the whole cache: ~225 experts per layer of 1152 tokens of code, 9000 for 40 layers)
  int64_t prompt_slots_per_layer() const {
    static const int64_t stream = [] {
      const char* e = std::getenv("FRAME_QWEN4_PROMPT_STREAM_SLOTS");
      return e ? std::atoll(e) : 600;
    }();
    const int64_t layers = int64_t(fds_.size());
    if (stream <= 0 || layers == 0) return 0;
    return std::max<int64_t>(0, (num_slots_ - std::max<int64_t>(stream, 2 * num_experts_)) / layers);
  }
  // After a prompt's call: the layer's score of each expert (its rows, halved every 1152 tokens of prompts; chunks of
  // fewer than 256 tokens change nothing) and the experts with the highest scores kept (those that are in the cache, i.e. all that this call used). Decoding still
  // replaces them as any other slot (LRU), only prompts do not.
  void keep_for_prompts(int64_t layer, const std::vector<int64_t>& experts, const std::vector<int64_t>& rows,
                        int64_t T) {
    const int64_t K = prompt_slots_per_layer();
    if (int64_t(score_.size()) < int64_t(fds_.size()) * num_experts_)
      score_.resize(size_t(int64_t(fds_.size()) * num_experts_), 0.0f);
    if (T < 256) return;
    float* sc = score_.data() + layer * num_experts_;
    const float decay = std::pow(0.5f, float(T) / 1152.0f);
    for (int64_t e = 0; e < num_experts_; ++e) sc[e] *= decay;
    for (size_t i = 0; i < experts.size(); ++i) sc[experts[i]] += float(rows[i]);
    std::vector<int64_t> order(static_cast<size_t>(num_experts_));
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + std::min(K, num_experts_), order.end(),
                      [sc](int64_t a, int64_t b) { return sc[a] > sc[b]; });
    for (int64_t e = 0; e < num_experts_; ++e) {
      auto it = slots_.find(layer * num_experts_ + e);
      if (it != slots_.end()) slot_kept_[size_t(it->second)] = 0;
    }
    for (int64_t j = 0; j < std::min(K, num_experts_); ++j) {
      if (sc[order[size_t(j)]] <= 0) break;
      auto it = slots_.find(layer * num_experts_ + order[size_t(j)]);
      if (it != slots_.end()) slot_kept_[size_t(it->second)] = 1;
    }
  }
  at::Tensor memory_;
  bool prompt_ = false;
  std::vector<float> score_;
  std::vector<char> slot_kept_;
  std::mutex mutex_;
  uint8_t* buffer_ = nullptr;
  int64_t expert_bytes_ = 0, num_slots_ = 0, num_experts_ = 0, hand_ = 0, clock_ = 0, lookups_ = 0, misses_ = 0;
  int64_t prefetches_ = 0, prefetch_used_ = 0, in_flight_hits_ = 0;
  // The time with any read in flight (approximate: no lock between the counter and the clock)
  std::atomic<int> reading_{0};
  std::atomic<int64_t> busy_from_{0}, busy_ns_{0};
  static int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  void busy_begin() {
    if (reading_.fetch_add(1) == 0) busy_from_ = now_ns();
  }
  void busy_end() {
    if (reading_.fetch_sub(1) == 1) busy_ns_ += now_ns() - busy_from_.load();
  }
  std::vector<std::shared_ptr<IoPool::Group>> slot_loading_;
  // The reads that the last acquire() started or waits for
  std::vector<std::shared_ptr<IoPool::Group>> demand_;
  // FRAME_QWEN4_READ_PARTS: the parallel reads of an expert (default 4)
  static int64_t read_parts() {
    static const int64_t v = [] {
      const char* e = std::getenv("FRAME_QWEN4_READ_PARTS");
      return e ? std::max<int64_t>(1, std::atoll(e)) : 4;
    }();
    return v;
  }
  // FRAME_QWEN4_PREFETCH_AFTER=0: prefetches read at once, beside the reads that the step waits for
  static bool prefetch_after() {
    static const bool v = [] {
      const char* e = std::getenv("FRAME_QWEN4_PREFETCH_AFTER");
      return !e || std::atoi(e) != 0;
    }();
    return v;
  }
  std::vector<std::function<void()>> batch_;
  std::vector<char> slot_prefetched_;
  std::vector<int> fds_;
  std::unordered_map<int64_t, int64_t> slots_;
  std::vector<int64_t> slot_key_, slot_used_;
};

ExpertCache& expert_cache() {
  static ExpertCache* cache = new ExpertCache();
  return *cache;
}

void expert_cache_add_layer(int64_t layer, const std::string& path, int64_t expert_bytes, int64_t num_experts) {
  expert_cache().add_layer(layer, path, expert_bytes, num_experts);
}

void expert_cache_use_memory(const at::Tensor& memory) { expert_cache().use_memory(memory); }

// frame_vk's ops for a GPU share of the prompts' experts (its library is loaded by vLLM's Frame plugin; nullptr if not)
struct VkMoe {
  c10::TypedOperatorHandle<void(const at::Tensor&)> begin;
  c10::TypedOperatorHandle<void(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t,
                                int64_t, int64_t)>
      submit;
  c10::TypedOperatorHandle<void(const at::Tensor&)> finish;
};
// frame_vk's hc_products_begin and _end (the hyper-connections' products of prompts on the GPU), if loaded
struct VkHc {
  c10::TypedOperatorHandle<bool(const at::Tensor&, const at::Tensor&, const at::Tensor&, double)> begin;
  c10::TypedOperatorHandle<at::Tensor()> end;
};
const VkHc* vk_hc() {
  static const VkHc* v = []() -> const VkHc* {
    auto& d = c10::Dispatcher::singleton();
    const auto b = d.findSchema({"frame_vk::hc_products_begin", ""}), e = d.findSchema({"frame_vk::hc_products_end", ""});
    if (!b || !e) return nullptr;
    return new VkHc{b->typed<bool(const at::Tensor&, const at::Tensor&, const at::Tensor&, double)>(),
                    e->typed<at::Tensor()>()};
  }();
  return v;
}

const VkMoe* vk_moe() {
  static const VkMoe* v = []() -> const VkMoe* {
    auto& d = c10::Dispatcher::singleton();
    const auto b = d.findSchema({"frame_vk::moe_begin", ""}), s = d.findSchema({"frame_vk::moe_submit", ""}),
               f = d.findSchema({"frame_vk::moe_finish", ""});
    if (!b || !s || !f) return nullptr;
    return new VkMoe{b->typed<void(const at::Tensor&)>(),
                     s->typed<void(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t,
                                   int64_t, int64_t)>(),
                     f->typed<void(const at::Tensor&)>()};
  }();
  return v;
}

// FRAME_QWEN4_GPU_EXPERTS (0: off): the GPU's speed relative to the CPU's in the prompts' experts, by which they are
// shared (only with the cache in frame_vk's memory, see moe.py)
double gpu_expert_ratio() {
  static const double v = [] {
    const char* e = std::getenv("FRAME_QWEN4_GPU_EXPERTS");
    return e ? std::atof(e) : 0.0;
  }();
  return v;
}

// Reads the pages of [offset, offset + bytes) of the mapping that are not in the page cache and maps all of them
// (MADV_POPULATE_READ): one system call instead of a page fault per 4 KiB page, and, called from several threads, the
// SSD serves the reads in parallel (~3 GB/s with 4 or more instead of ~0.2 GB/s for faults one page at a time).
void populate(const uint8_t* base, int64_t offset, int64_t bytes) {
  static const int64_t page = sysconf(_SC_PAGESIZE);
  const auto start = reinterpret_cast<uintptr_t>(base + offset) & ~uintptr_t(page - 1);
  const auto end = reinterpret_cast<uintptr_t>(base + offset + bytes);
  madvise(reinterpret_cast<void*>(start), end - start, MADV_POPULATE_READ);
}

// Rows of row_bytes at the byte offsets of an open file (the PLE's n-gram table, random rows of 256 bytes), read with
// pread on the I/O threads: the SSD serves ~16 random reads at a time, ~110k rows/s, where the page faults on the
// memory-mapped table after posix_fadvise(WILLNEED) for each page got ~14k/s. Returns [n, row_bytes] uint8.
std::shared_ptr<IoPool::Group> read_rows_group(int64_t fd, const at::Tensor& offsets, int64_t row_bytes,
                                              at::Tensor& out) {
  TORCH_CHECK(offsets.scalar_type() == at::kLong);
  const at::Tensor oc = offsets.contiguous();
  const int64_t n = oc.numel();
  out = at::empty({n, row_bytes}, at::TensorOptions().dtype(at::kByte));
  const int64_t* op = oc.const_data_ptr<int64_t>();
  uint8_t* dst = out.data_ptr<uint8_t>();
  const int64_t parts = std::min<int64_t>(n, 64);
  std::vector<std::function<void()>> jobs;
  for (int64_t j = 0; j < parts; ++j) {
    const int64_t a = n * j / parts, b = n * (j + 1) / parts;
    jobs.emplace_back([=, keep = oc, dest = out] {  // the tensors stay alive until the job has run
      for (int64_t i = a; i < b; ++i)
        for (int64_t done = 0; done < row_bytes;) {
          const ssize_t r = pread(int(fd), dst + i * row_bytes + done, size_t(row_bytes - done), op[i] + done);
          TORCH_CHECK(r > 0, "read_rows: read failed");
          done += r;
        }
    });
  }
  // Before the experts' reads that are queued (the next layer's prefetches): a decoding step waits for these rows
  return jobs.empty() ? nullptr : io_pool().submit_group(std::move(jobs), true);
}

at::Tensor read_rows(int64_t fd, const at::Tensor& offsets, int64_t row_bytes) {
  at::Tensor out;
  if (auto group = read_rows_group(fd, offsets, row_bytes, out)) group->wait();
  return out;
}

// read_rows in the background: returns the rows (to be read only after read_rows_wait(ticket)) and the ticket.
// A decoding step starts the PLE's reads before its first layer, and waits for them in the PLE layer.
std::mutex g_reads_mutex;
std::unordered_map<int64_t, std::shared_ptr<IoPool::Group>> g_reads;
int64_t g_next_read = 0;
std::tuple<at::Tensor, int64_t> read_rows_start(int64_t fd, const at::Tensor& offsets, int64_t row_bytes) {
  at::Tensor out;
  auto group = read_rows_group(fd, offsets, row_bytes, out);
  std::lock_guard<std::mutex> lock(g_reads_mutex);
  g_reads[++g_next_read] = group;
  return {out, g_next_read};
}
void read_rows_wait(int64_t ticket) {
  std::shared_ptr<IoPool::Group> group;
  {
    std::lock_guard<std::mutex> lock(g_reads_mutex);
    auto it = g_reads.find(ticket);
    TORCH_CHECK(it != g_reads.end(), "read_rows_wait: unknown ticket");
    group = std::move(it->second);
    g_reads.erase(it);
  }
  if (group) group->spin_wait();  // a decoding step's thread: no wake-up latency
}


// The routed experts' products for the experts used[i] (weights at ptrs[i], packed by convert_qwen4.py), added into
// out: split into column blocks (whole packed blocks of 8 rows) for the threads, in two phases: gate and up
// projections, then down. Inside a parallel region, _dyn_quant_matmul_4bit runs on its thread.
#define KAI_GEMV(f) kai_##f##_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod

// The rows of the activations packed for KleidiAI's GEMV micro-kernel (one row each, quantized to int8 per row).
struct PackedRows {
  std::vector<uint8_t> data;
  size_t stride = 0;
  void pack(const float* x, int64_t rows, int64_t K) {
    const size_t mr = KAI_GEMV(get_mr)(), kr = KAI_GEMV(get_kr)(), sr = KAI_GEMV(get_sr)();
    stride = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(1, size_t(K), mr, kr, sr);
    data.resize(stride * size_t(rows));
    for (int64_t r = 0; r < rows; ++r)
      kai_run_lhs_quant_pack_qai8dxp_f32(1, size_t(K), mr, kr, sr, 0, x + r * K, size_t(K) * sizeof(float),
                                         data.data() + size_t(r) * stride);
  }
  const uint8_t* row(int64_t r) const { return data.data() + size_t(r) * stride; }
};

// The threads take blocks of kGemvCols columns of all experts from a shared counter, so the faster X4 core takes more
// of them, and each block of the weight is read once for all rows of its expert.
constexpr int64_t kGemvCols = 32;

template <typename F>
void for_blocks(int64_t blocks, const F& f) {
  std::atomic<int64_t> next{0};
  const bool inference = c10::InferenceMode::is_enabled();
  at::parallel_for(0, at::get_num_threads(), 1, [&](int64_t, int64_t) {
    c10::InferenceMode guard(inference);
    for (int64_t b; (b = next.fetch_add(1, std::memory_order_relaxed)) < blocks;) f(b);
  });
}

// compute_experts for a few rows per expert (decoding): KleidiAI's GEMV micro-kernel called directly, with each
// token's activations quantized once for all its experts, instead of _dyn_quant_matmul_4bit per expert and column
// chunk (which quantized them again for every call).
void compute_experts_gemv(const at::Tensor& xc, const std::vector<std::vector<int64_t>>& rows,
                          const std::vector<int64_t>& used, const std::vector<const uint8_t*>& ptrs, const float* wp,
                          int64_t k, int64_t gate_up_bytes, int64_t I, at::Tensor& out) {
  const int64_t E = int64_t(used.size()), T = xc.size(0), H = xc.size(1), I2 = 2 * I;
  PackedRows xq;
  xq.pack(xc.const_data_ptr<float>(), T, H);
  // The (expert, row) pairs: their gate/up and down outputs
  std::vector<int64_t> first(size_t(E) + 1, 0);
  for (int64_t i = 0; i < E; ++i) first[size_t(i) + 1] = first[size_t(i)] + int64_t(rows[size_t(used[i])].size());
  const int64_t R = first[size_t(E)];
  std::vector<float> h(size_t(R * I2)), y(size_t(R * H));
  const float lo = -std::numeric_limits<float>::infinity(), hi = std::numeric_limits<float>::infinity();
  const int64_t gu_blocks = I2 / kGemvCols, down_blocks = H / kGemvCols;
  for_blocks(E * gu_blocks, [&](int64_t b) {
    const int64_t i = b / gu_blocks, n0 = (b % gu_blocks) * kGemvCols;
    const uint8_t* w = ptrs[size_t(i)] + KAI_GEMV(get_rhs_packed_offset)(size_t(n0), size_t(H), kGroup);
    const auto& r = rows[size_t(used[i])];
    for (size_t j = 0; j < r.size(); ++j)
      KAI_GEMV(run)(1, kGemvCols, size_t(H), kGroup, xq.row(r[j] / k), w,
                    h.data() + size_t((first[size_t(i)] + int64_t(j)) * I2 + n0), size_t(I2) * sizeof(float),
                    sizeof(float), lo, hi);
  });
  // SiLU(gate) * up, quantized for the down projection
  std::vector<float> a(size_t(R * I));
  for (int64_t r = 0; r < R; ++r)
    for (int64_t c = 0; c < I; ++c) {
      const float g = h[size_t(r * I2 + c)];
      a[size_t(r * I + c)] = g / (1.0f + std::exp(-g)) * h[size_t(r * I2 + I + c)];
    }
  PackedRows aq;
  aq.pack(a.data(), R, I);
  for_blocks(E * down_blocks, [&](int64_t b) {
    const int64_t i = b / down_blocks, n0 = (b % down_blocks) * kGemvCols;
    const uint8_t* w = ptrs[size_t(i)] + gate_up_bytes + KAI_GEMV(get_rhs_packed_offset)(size_t(n0), size_t(I), kGroup);
    for (int64_t r = first[size_t(i)]; r < first[size_t(i) + 1]; ++r)
      KAI_GEMV(run)(1, kGemvCols, size_t(I), kGroup, aq.row(r), w, y.data() + size_t(r * H + n0),
                    size_t(H) * sizeof(float), sizeof(float), lo, hi);
  });
  float* o = out.data_ptr<float>();
  for (int64_t i = 0; i < E; ++i) {
    const auto& r = rows[size_t(used[i])];
    for (size_t j = 0; j < r.size(); ++j) {
      const float s = wp[r[j]];
      const float* src = y.data() + size_t((first[size_t(i)] + int64_t(j)) * H);
      float* dst = o + (r[j] / k) * H;
      for (int64_t c = 0; c < H; ++c) dst[c] += s * src[c];
    }
  }
}

#undef KAI_GEMV

#define KAI_MM(f) kai_##f##_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm

// Bytes per block of 8 columns of KleidiAI's qsi4c32p8x8 layout: per group of 32 values 8 x 16 bytes of int4 and 8 bf16
// scales, then 8 float row sums and 8 float biases (as ../vulkan_gemm/frame_vk.cpp).
int64_t block_stride(int64_t K) { return 8 * (16 + 2) * (K / kGroup) + 8 * 4 * 2; }

// exp(x) for 4 floats: 2^n * p(r) with x = n ln2 + r, |r| <= ln2 / 2, p the Taylor polynomial of degree 6 (relative
// error ~1e-7, 1-2 ulp; std::expf rounds correctly). x is clamped to [-87, 88], where the result is a normal float.
inline float32x4_t exp4(float32x4_t x) {
  x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.f)), vdupq_n_f32(88.f));
  const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
  float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693145751953125f));  // ln2's leading bits, exact products
  r = vfmsq_f32(r, n, vdupq_n_f32(1.42860682030941723e-6f));          // the rest of ln2
  float32x4_t p = vdupq_n_f32(1.f / 720);
  p = vfmaq_f32(vdupq_n_f32(1.f / 120), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.f / 24), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.f / 6), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.f), p, r);
  return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}

// out = SiLU(g) * u = g / (1 + exp(-g)) * u over n values, with exp4 (the prompts' experts)
inline void silu_mul(const float* g, const float* u, float* out, int64_t n) {
  int64_t c = 0;
  const float32x4_t one = vdupq_n_f32(1.f);
  for (; c + 4 <= n; c += 4) {
    const float32x4_t x = vld1q_f32(g + c);
    vst1q_f32(out + c, vmulq_f32(vdivq_f32(x, vaddq_f32(one, exp4(vnegq_f32(x)))), vld1q_f32(u + c)));
  }
  for (; c < n; ++c) out[c] = g[c] / (1.0f + std::exp(-g[c])) * u[c];
}

// Rows packed for KleidiAI's 4 x 8 GEMM layout (tiles of 4 rows), which kai8::tile reads.
void pack_rows4(const float* x, int64_t rows, int64_t K, std::vector<uint8_t>& out) {
  const size_t mr = KAI_MM(get_mr)(), kr = KAI_MM(get_kr)(), sr = KAI_MM(get_sr)();
  out.resize(kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(size_t(rows), size_t(K), mr, kr, sr));
  kai_run_lhs_quant_pack_qai8dxp_f32(size_t(rows), size_t(K), mr, kr, sr, 0, x, size_t(K) * sizeof(float), out.data());
}

// rows x columns [n0, n0 + 32) of packed rows times a packed weight (row stride ldd floats from dst, which points at
// column n0 of the first row): kai8::tile over tiles of 8 rows, as frame_vk.cpp's kai_rows().
// (cols: a multiple of 8)
void gemm_cols32(const uint8_t* lhs, int64_t rows, int64_t K, const uint8_t* w, int64_t n0, float* dst, int64_t ldd,
                 int64_t cols = kGemvCols) {
  // Tiles of 12 rows (FRAME_QWEN4_TILE_ROWS=8: of 8), the rest in tiles of 8 and 4; each row's sums are the same.
  static const int64_t step = [] {
    const char* e = std::getenv("FRAME_QWEN4_TILE_ROWS");
    return e && std::atoll(e) == 8 ? 2 : 3;
  }();
  const int64_t tiles = (rows + 3) / 4, wstride = block_stride(K), lhs_tile = 4 * K + 32;
  for (int64_t n = n0; n < n0 + cols; n += 8)
    for (int h = 0; h < 2; ++h)
      for (int64_t t = 0; t < tiles;) {
        const int64_t m = std::min(step, tiles - t);
        const int r = int(std::min<int64_t>(4 * m, rows - 4 * t));
        float* d = dst + 4 * t * ldd + (n - n0) + 4 * h;
        const uint8_t* l = lhs + t * lhs_tile;
        if (m == 3) {
          kai8::tile<3>(l, K, w + n / 8 * wstride, h, d, ldd, r);
        } else if (m == 2) {
          kai8::tile<2>(l, K, w + n / 8 * wstride, h, d, ldd, r);
        } else {
          kai8::tile<1>(l, K, w + n / 8 * wstride, h, d, ldd, r);
        }
        t += m;
      }
}

// pack_rows4 into dst, which must hold (rows + 3) / 4 tiles of 4 K + 32 bytes
void pack_rows4_into(const float* x, int64_t rows, int64_t K, uint8_t* dst) {
  const size_t mr = KAI_MM(get_mr)(), kr = KAI_MM(get_kr)(), sr = KAI_MM(get_sr)();
  TORCH_CHECK(kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(4, size_t(K), mr, kr, sr) == size_t(4 * K + 32));
  kai_run_lhs_quant_pack_qai8dxp_f32(size_t(rows), size_t(K), mr, kr, sr, 0, x, size_t(K) * sizeof(float), dst);
}

#undef KAI_MM

// compute_experts for many rows per expert (prompts): the rows of each expert packed once, then the threads take
// 32-column blocks of all experts' gate/up projections, and 32-column blocks of the output for the down projections
// (each block of the output belongs to one thread, which adds all experts' contributions to it). kai8::tile (8 x 4
// tiles) instead of _dyn_quant_matmul_4bit, which reads each thread's share of the weight again for every 4 rows.
// FRAME_QWEN4_DEBUG_TIMING: seconds in compute_experts_gemm's stages (pack, gate/up, SiLU, down) and its calls
double g_gemm_stage_s[4] = {};
int64_t g_gemm_calls = 0;

// All rows of x [T, K] packed for kai8::tile once (each row is quantized on its own, so a row's bytes do not depend on
// the other rows of its tile), for gather_rows4. In parallel over the tiles.
std::vector<uint8_t> pack_all_rows4(const float* x, int64_t T, int64_t K) {
  const int64_t tiles = (T + 3) / 4, lt = 4 * K + 32;
  std::vector<uint8_t> out(size_t(tiles * lt));
  for_blocks((tiles + 7) / 8, [&](int64_t b) {
    const int64_t t0 = b * 8, t1 = std::min(tiles, t0 + 8);
    pack_rows4_into(x + 4 * t0 * K, std::min(T, 4 * t1) - 4 * t0, K, out.data() + t0 * lt);
  });
  return out;
}

// The rows `rows[j] / k` of a pack_all_rows4 packing, as the rows j of a packing of their own: per group of 32 values
// a tile holds 4 chunks of 8 values of its 4 rows (kai8::tile's smmla operands), then the rows' 4 offsets and scales.
void gather_rows4(const uint8_t* all, const std::vector<int64_t>& rows, int64_t k, int64_t K, std::vector<uint8_t>& out) {
  const int64_t n = int64_t(rows.size()), lt = 4 * K + 32;
  out.resize(size_t((n + 3) / 4 * lt));
  for (int64_t j = 0; j < n; ++j) {
    const int64_t tok = rows[size_t(j)] / k;
    const uint8_t* src = all + tok / 4 * lt;
    uint8_t* dst = out.data() + j / 4 * lt;
    const int64_t si = tok % 4, di = j % 4;
    for (int64_t c = 0; c < K / 8; ++c) std::memcpy(dst + c * 32 + di * 8, src + c * 32 + si * 8, 8);
    std::memcpy(dst + 4 * K + 4 * di, src + 4 * K + 4 * si, 4);
    std::memcpy(dst + 4 * K + 16 + 4 * di, src + 4 * K + 16 + 4 * si, 4);
  }
}

// xall: x packed by pack_all_rows4 (or null: each expert's rows packed from x)
void compute_experts_gemm(const at::Tensor& xc, const std::vector<std::vector<int64_t>>& rows,
                          const std::vector<int64_t>& used, const std::vector<const uint8_t*>& ptrs, const float* wp,
                          int64_t k, int64_t gate_up_bytes, int64_t I, at::Tensor& out, const uint8_t* xall) {
  const int64_t E = int64_t(used.size()), H = xc.size(1), I2 = 2 * I;
  auto s0 = std::chrono::steady_clock::now();
  auto stage = [&](int i) {
    const auto now = std::chrono::steady_clock::now();
    g_gemm_stage_s[i] += std::chrono::duration<double>(now - s0).count();
    s0 = now;
  };
  ++g_gemm_calls;
  const float* x = xc.const_data_ptr<float>();
  std::vector<std::vector<uint8_t>> lhs(static_cast<size_t>(E)), act(static_cast<size_t>(E));
  std::vector<std::vector<float>> h(static_cast<size_t>(E));
  // (the threads take the experts one by one: their sizes and the cores' speeds differ)
  for_blocks(E, [&](int64_t i) {
    const auto& r = rows[size_t(used[i])];
    if (xall) {
      gather_rows4(xall, r, k, H, lhs[size_t(i)]);
    } else {
      std::vector<float> xs(r.size() * size_t(H));
      for (size_t j = 0; j < r.size(); ++j) std::memcpy(xs.data() + j * size_t(H), x + (r[j] / k) * H, H * sizeof(float));
      pack_rows4(xs.data(), int64_t(r.size()), H, lhs[size_t(i)]);
    }
    h[size_t(i)].resize(r.size() * size_t(I2));
  });
  stage(0);
  const int64_t gu_blocks = I2 / kGemvCols;
  for_blocks(E * gu_blocks, [&](int64_t b) {
    const int64_t i = b / gu_blocks, n0 = (b % gu_blocks) * kGemvCols;
    gemm_cols32(lhs[size_t(i)].data(), int64_t(rows[size_t(used[i])].size()), H, ptrs[size_t(i)], n0,
                h[size_t(i)].data() + n0, I2);
  });
  stage(1);
  // SiLU(gate) * up, packed for the down projection
  for_blocks(E, [&](int64_t i) {
    {
      const int64_t n = int64_t(rows[size_t(used[i])].size());
      std::vector<float> av(size_t(n * I));
      const float* hp = h[size_t(i)].data();
      for (int64_t r = 0; r < n; ++r) silu_mul(hp + r * I2, hp + r * I2 + I, av.data() + r * I, I);
      pack_rows4(av.data(), n, I, act[size_t(i)]);
      std::vector<float>().swap(h[size_t(i)]);
    }
  });
  stage(2);
  float* o = out.data_ptr<float>();
  // (in blocks of FRAME_QWEN4_DOWN_COLS columns, default 32; 8 was slower: each block reads the activations again)
  static const int64_t dc = [] {
    const char* e = std::getenv("FRAME_QWEN4_DOWN_COLS");
    return e ? std::atoll(e) : 32;
  }();
  TORCH_CHECK(dc % 8 == 0 && H % dc == 0);
  for_blocks(H / dc, [&](int64_t b) {
    const int64_t n0 = b * dc;
    std::vector<float> y;
    for (int64_t i = 0; i < E; ++i) {
      const auto& r = rows[size_t(used[i])];
      y.resize(r.size() * dc);
      gemm_cols32(act[size_t(i)].data(), int64_t(r.size()), I, ptrs[size_t(i)] + gate_up_bytes, n0, y.data(), dc, dc);
      for (size_t j = 0; j < r.size(); ++j) {
        const float sc = wp[r[j]];
        float* dst = o + (r[j] / k) * H + n0;
        const float* src = y.data() + j * dc;
        for (int64_t c = 0; c < dc; ++c) dst[c] += sc * src[c];
      }
    }
  });
  stage(3);
}

// The largest number of rows of an expert for compute_experts_gemv (FRAME_QWEN4_GEMV_MAX_ROWS, 0: off)
int64_t gemv_max_rows() {
  static const int64_t v = [] {
    const char* e = std::getenv("FRAME_QWEN4_GEMV_MAX_ROWS");
    return e ? std::atoll(e) : 8;
  }();
  return v;
}

void compute_experts(const at::Tensor& xc, const std::vector<std::vector<int64_t>>& rows, const std::vector<int64_t>& used,
                     const std::vector<const uint8_t*>& ptrs, const float* wp, int64_t k, int64_t expert_bytes,
                     int64_t gate_up_bytes, int64_t I, at::Tensor& out, const uint8_t* xall = nullptr) {
  const int64_t E = int64_t(used.size());
  if (E == 0) return;
  const int64_t T = xc.size(0), H = xc.size(1), I2 = 2 * I;
  int64_t max_rows = 0;
  for (int64_t i = 0; i < E; ++i) max_rows = std::max(max_rows, int64_t(rows[size_t(used[i])].size()));
  if (max_rows <= gemv_max_rows() && xc.is_contiguous()) {
    compute_experts_gemv(xc, rows, used, ptrs, wp, k, gate_up_bytes, I, out);
    return;
  }
  static const bool kai_gemm = [] {
    const char* e = std::getenv("FRAME_QWEN4_KAI_GEMM");
    return !e || std::atoi(e) != 0;
  }();
  if (kai_gemm && xc.is_contiguous() && H % kGemvCols == 0 && I % kGemvCols == 0) {
    compute_experts_gemm(xc, rows, used, ptrs, wp, k, gate_up_bytes, I, out, xall);
    return;
  }
  const int64_t gu_chunks = 4, down_chunks = 8, gu_cols = I2 / gu_chunks, down_cols = H / down_chunks;
  TORCH_CHECK(gu_cols % 8 == 0 && down_cols % 8 == 0);
  const int64_t gu_block = gate_up_bytes / (I2 / 8), down_block = (expert_bytes - gate_up_bytes) / (H / 8);
  const size_t ne = size_t(E);
  std::vector<at::Tensor> xs(ne), hs(ne), ys(ne), toks(ne), scales(ne), ws(ne);
  const auto lopt = at::TensorOptions().dtype(at::kLong);
  for (int64_t i = 0; i < E; ++i) {
    const auto& r = rows[size_t(used[i])];
    const int64_t n = int64_t(r.size());
    toks[i] = at::empty({n}, lopt);
    scales[i] = at::empty({n, 1}, xc.options());
    for (int64_t j = 0; j < n; ++j) {
      toks[i].data_ptr<int64_t>()[j] = r[j] / k;
      scales[i].data_ptr<float>()[j] = wp[r[j]];
    }
    xs[i] = n == T ? xc : xc.index_select(0, toks[i]);
    hs[i] = at::empty({n, I2}, xc.options());
    ys[i] = at::empty({n, H}, xc.options());
    ws[i] = at::from_blob(const_cast<uint8_t*>(ptrs[i]), {expert_bytes}, at::TensorOptions().dtype(at::kByte));
  }
  // The worker threads do not inherit the caller's inference mode, in which the tensors were created.
  const bool inference = c10::InferenceMode::is_enabled();
  at::parallel_for(0, E * gu_chunks, 1, [&](int64_t a, int64_t b) {
    c10::InferenceMode guard(inference);
    for (int64_t w = a; w < b; ++w) {
      const int64_t i = w / gu_chunks, c = w % gu_chunks;
      const at::Tensor wt = ws[i].narrow(0, c * (gu_cols / 8) * gu_block, (gu_cols / 8) * gu_block);
      hs[i].narrow(1, c * gu_cols, gu_cols).copy_(at::_dyn_quant_matmul_4bit(xs[i], wt, kGroup, H, gu_cols));
    }
  });
  for (int64_t i = 0; i < E; ++i) hs[i] = at::silu(hs[i].narrow(1, 0, I)) * hs[i].narrow(1, I, I);
  at::parallel_for(0, E * down_chunks, 1, [&](int64_t a, int64_t b) {
    c10::InferenceMode guard(inference);
    for (int64_t w = a; w < b; ++w) {
      const int64_t i = w / down_chunks, c = w % down_chunks;
      const at::Tensor wt =
          ws[i].narrow(0, gate_up_bytes + c * (down_cols / 8) * down_block, (down_cols / 8) * down_block);
      ys[i].narrow(1, c * down_cols, down_cols).copy_(at::_dyn_quant_matmul_4bit(hs[i], wt, kGroup, I, down_cols));
    }
  });
  for (int64_t i = 0; i < E; ++i) out.index_add_(0, toks[i], ys[i] * scales[i]);
}

// moe_experts with the experts of a layer registered with expert_cache_add_layer (ExpertCache): the cached experts
// are computed while the missing ones are read.
at::Tensor moe_experts_cached(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights, int64_t layer,
                              int64_t gate_up_bytes, int64_t intermediate, const at::Tensor& prefetch) {
  TORCH_CHECK(x.scalar_type() == at::kFloat && weights.scalar_type() == at::kFloat && ids.scalar_type() == at::kLong);
  static const bool timing = std::getenv("FRAME_QWEN4_DEBUG_TIMING") != nullptr;
  const auto t0 = std::chrono::steady_clock::now();
  const at::Tensor xc = x.contiguous(), idc = ids.contiguous(), wc = weights.contiguous();
  const int64_t T = x.size(0), H = x.size(1), k = ids.size(1);
  ExpertCache& cache = expert_cache();
  const int64_t* id = idc.const_data_ptr<int64_t>();
  std::vector<float> w(wc.const_data_ptr<float>(), wc.const_data_ptr<float>() + T * k);
  // Decoding: the experts that are not in the cache and have a router weight below FRAME_QWEN4_SKIP_WEIGHT are left
  // out and the others' weights scaled to the same sum, so that they are not read (lossy; 0: off)
  static const float skip_weight = [] {
    const char* v = std::getenv("FRAME_QWEN4_SKIP_WEIGHT");
    return v ? float(std::atof(v)) : 0.0f;
  }();
  static int64_t skipped = 0;
  std::vector<char> skip(size_t(T * k), 0);
  if (skip_weight > 0 && T <= gemv_max_rows()) {
    for (int64_t t = 0; t < T; ++t) {
      float total = 0, kept = 0;
      for (int64_t j = t * k; j < (t + 1) * k; ++j) {
        total += w[size_t(j)];
        skip[size_t(j)] = w[size_t(j)] < skip_weight && !cache.present(layer, id[j]);
        if (!skip[size_t(j)]) kept += w[size_t(j)];
      }
      if (kept <= 0) {  // never all of them
        std::fill(skip.begin() + t * k, skip.begin() + (t + 1) * k, 0);
        continue;
      }
      for (int64_t j = t * k; j < (t + 1) * k; ++j) {
        w[size_t(j)] = skip[size_t(j)] ? 0.0f : w[size_t(j)] * total / kept;
        skipped += skip[size_t(j)];
      }
    }
  }
  // The distinct experts and the rows (token, slot) of each
  std::unordered_map<int64_t, int64_t> index;
  std::vector<int64_t> experts;
  std::vector<std::vector<int64_t>> rows;
  for (int64_t i = 0; i < T * k; ++i) {
    if (skip[size_t(i)]) continue;
    auto [it, fresh] = index.emplace(id[i], int64_t(experts.size()));
    if (fresh) {
      experts.push_back(id[i]);
      rows.emplace_back();
    }
    rows[size_t(it->second)].push_back(i);
  }
  std::vector<size_t> missing_idx;
  std::vector<std::shared_ptr<IoPool::Group>> loading;
  std::vector<int64_t> nrows;
  if (T > gemv_max_rows())
    for (const auto& r : rows) nrows.push_back(int64_t(r.size()));
  const std::vector<uint8_t*> slots =
      cache.acquire(layer, experts, missing_idx, loading, T > gemv_max_rows() ? &nrows : nullptr, T);
  // FRAME_QWEN4_MOE_TRACE=FILE: a JSON line per prompt call (the reads, waits and products of the layer, the rows per
  // expert, and how many of its experts the previous layer's prediction named; moe.py passes the prediction of
  // prompts then, which is only recorded, not read)
  static FILE* trace = [] {
    const char* e = std::getenv("FRAME_QWEN4_MOE_TRACE");
    return e ? std::fopen(e, "a") : nullptr;
  }();
  const bool tracing = trace != nullptr && T > gemv_max_rows();
  static std::unordered_map<int64_t, std::vector<int64_t>> predicted;
  const double busy0 = tracing ? cache.counters()[5] : 0;
  // The next layer's likely experts (after this layer's reads in the I/O queue)
  if (prefetch.numel()) {
    const at::Tensor u = std::get<0>(at::_unique(prefetch.reshape({-1}).to(at::kLong)));
    std::vector<int64_t> next(u.data_ptr<int64_t>(), u.data_ptr<int64_t>() + u.numel());
    // with the trace, prompts read ahead only with FRAME_QWEN4_PROMPT_PREFETCH set (moe.py)
    static const bool prompt_prefetch = [] {
      const char* e = std::getenv("FRAME_QWEN4_PROMPT_PREFETCH");
      return e && std::string(e) != "0";
    }();
    if (!tracing || prompt_prefetch) cache.prefetch(layer + 1, next);
    if (tracing) predicted[layer + 1] = std::move(next);
  }
  std::vector<bool> is_missing(experts.size(), false);
  for (const size_t i : missing_idx) is_missing[i] = true;
  std::vector<int64_t> cached, missing;
  std::vector<const uint8_t*> cached_ptrs, missing_ptrs;
  for (size_t i = 0; i < experts.size(); ++i) {
    (is_missing[i] ? missing : cached).push_back(int64_t(i));
    (is_missing[i] ? missing_ptrs : cached_ptrs).push_back(slots[i]);
  }
  at::Tensor out = at::zeros({T, H}, x.options());
  const float* wp = w.data();
  const int64_t eb = cache.expert_bytes();
  const auto t1 = std::chrono::steady_clock::now();
  auto t2 = t1, t3 = t1;
  int64_t gpu_experts = 0, gpu_rows = 0;
  std::chrono::steady_clock::duration gpu_wait{};
  if (T <= gemv_max_rows()) {
    // Decoding: the cached experts while the others are read, then those
    compute_experts(xc, rows, cached, cached_ptrs, wp, k, eb, gate_up_bytes, intermediate, out);
    t2 = std::chrono::steady_clock::now();
    for (auto& group : loading) group->wait();
    t3 = std::chrono::steady_clock::now();
    compute_experts(xc, rows, missing, missing_ptrs, wp, k, eb, gate_up_bytes, intermediate, out);
  } else {
    // Prompts, which miss most experts: computed in batches as their reads complete (in the order they were queued),
    // the cached ones first. The waits are counted as "wait", the products as "cached".
    constexpr size_t kBatch = 16;
    // each token quantized once for all its experts (FRAME_QWEN4_PACK_ONCE=0: per expert)
    static const bool pack_once = [] {
      const char* e = std::getenv("FRAME_QWEN4_PACK_ONCE");
      return !e || std::atoi(e) != 0;
    }();
    std::vector<uint8_t> xall;
    if (pack_once && H % kGemvCols == 0) xall = pack_all_rows4(xc.const_data_ptr<float>(), T, H);
    // A share on the GPU (FRAME_QWEN4_GPU_EXPERTS): each expert, as it is ready, goes where it would be done first by
    // the rows of each side and the GPU's relative speed (its tiles of 32 rows count whole), in batches of kGpuBatch
    const VkMoe* vk = cache.gpu_memory() && gpu_expert_ratio() > 0 ? vk_moe() : nullptr;
    constexpr size_t kGpuBatch = 16;
    constexpr int64_t kGpuRows = 8192;
    if (vk) vk->begin.call(xc);
    double cpu_load = 0, gpu_load = 0;
    std::vector<int64_t> gbatch, grows;
    std::vector<int64_t> gptrs, gcounts;
    const at::Tensor wt = at::from_blob(w.data(), {T * k}, at::TensorOptions().dtype(at::kFloat));
    auto submit_gpu = [&] {
      const auto opt = at::TensorOptions().dtype(at::kLong);
      vk->submit.call(at::from_blob(gptrs.data(), {int64_t(gptrs.size())}, opt),
                      at::from_blob(gcounts.data(), {int64_t(gcounts.size())}, opt),
                      at::from_blob(grows.data(), {int64_t(grows.size())}, opt), wt, k, gate_up_bytes, intermediate);
      gpu_experts += int64_t(gbatch.size());
      gpu_rows += int64_t(grows.size());
      gbatch.clear();
      gptrs.clear();
      gcounts.clear();
      grows.clear();
    };
    std::vector<int64_t> batch;
    std::vector<const uint8_t*> batch_ptrs;
    auto add = [&](int64_t i, const uint8_t* p) {
      const double r = double(rows[size_t(i)].size()), rg = double((rows[size_t(i)].size() + 31) / 32 * 32);
      if (vk && (gpu_load + rg) / gpu_expert_ratio() <= cpu_load + r) {
        // A batch stays within kGpuBatch experts and kGpuRows rows (frame_vk's buffers: rows x max(H, 2I) floats
        // within maxStorageBufferRange, 128 MiB), also when many experts are ready at once (the loop below checks only
        // after it has added all ready ones: 3456-token chunks failed the warm-up)
        if (!gbatch.empty() && (gbatch.size() >= kGpuBatch || int64_t(grows.size() + rows[size_t(i)].size()) > kGpuRows))
          submit_gpu();
        gpu_load += rg;
        gbatch.push_back(i);
        gptrs.push_back(int64_t(reinterpret_cast<uintptr_t>(p)));
        gcounts.push_back(int64_t(rows[size_t(i)].size()));
        grows.insert(grows.end(), rows[size_t(i)].begin(), rows[size_t(i)].end());
      } else {
        cpu_load += r;
        batch.push_back(i);
        batch_ptrs.push_back(p);
      }
    };
    for (size_t i = 0; i < cached.size(); ++i) add(cached[i], cached_ptrs[i]);
    std::chrono::steady_clock::duration waited{};
    for (size_t next = 0;;) {
      while (next < missing.size() && loading[next]->done()) {
        add(missing[next], missing_ptrs[next]);
        ++next;
      }
      const bool all = next == missing.size();
      if (!gbatch.empty() && (all || gbatch.size() >= kGpuBatch || int64_t(grows.size()) >= kGpuRows)) submit_gpu();
      if (batch.size() >= kBatch || (all && !batch.empty())) {
        compute_experts(xc, rows, batch, batch_ptrs, wp, k, eb, gate_up_bytes, intermediate, out,
                        xall.empty() ? nullptr : xall.data());
        batch.clear();
        batch_ptrs.clear();
      } else if (all) {
        break;
      } else {
        const auto w0 = std::chrono::steady_clock::now();
        loading[next]->wait();
        waited += std::chrono::steady_clock::now() - w0;
      }
    }
    if (vk) {
      const auto w0 = std::chrono::steady_clock::now();
      vk->finish.call(out);
      gpu_wait = std::chrono::steady_clock::now() - w0;
    }
    t2 = std::chrono::steady_clock::now() - waited;
    t3 = t2 + waited;
    if (tracing) {
      auto ms = [](auto d) { return std::chrono::duration<double>(d).count() * 1e3; };
      const auto t4 = std::chrono::steady_clock::now();
      int64_t pred = 0, pred_hit = 0, pred_hit_missing = 0;
      if (auto it = predicted.find(layer); it != predicted.end()) {
        pred = int64_t(it->second.size());
        for (const int64_t e : it->second) {
          if (auto j = index.find(e); j != index.end()) {
            ++pred_hit;
            pred_hit_missing += is_missing[size_t(j->second)];
          }
        }
        predicted.erase(it);
      }
      fprintf(trace,
              "{\"layer\": %lld, \"T\": %lld, \"distinct\": %zu, \"missing\": %zu, \"prep_ms\": %.3f, "
              "\"products_ms\": %.3f, \"wait_ms\": %.3f, \"total_ms\": %.3f, \"ssd_busy_ms\": %.3f, "
              "\"pred\": %lld, \"pred_hit\": %lld, \"pred_hit_missing\": %lld, \"gpu_experts\": %lld, "
              "\"gpu_rows\": %lld, \"gpu_wait_ms\": %.3f, \"t\": %.3f, \"rows\": [",
              (long long)layer, (long long)T, experts.size(), missing.size(), ms(t1 - t0),
              ms(t4 - t1 - waited), ms(waited), ms(t4 - t0), (cache.counters()[5] - busy0) * 1e3,
              (long long)pred, (long long)pred_hit, (long long)pred_hit_missing, (long long)gpu_experts,
              (long long)gpu_rows, ms(gpu_wait), ms(t0.time_since_epoch()));
      for (size_t i = 0; i < experts.size(); ++i)
        fprintf(trace, "%s[%lld, %zu, %d]", i ? ", " : "", (long long)experts[i], rows[i].size(), int(is_missing[i]));
      fprintf(trace, "]}\n");
      fflush(trace);
    }
  }
  if (timing) {
    static double prep_s = 0, cached_s = 0, wait_s = 0, missing_s = 0, nmiss = 0;
    static int64_t calls = 0;
    const auto t4 = std::chrono::steady_clock::now();
    auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    prep_s += sec(t0, t1), cached_s += sec(t1, t2), wait_s += sec(t2, t3), missing_s += sec(t3, t4);
    nmiss += double(missing.size());
    // FRAME_QWEN4_DEBUG_TIMING=N: every N calls (1: 400)
    static const int64_t every = [] {
      const int64_t n = std::atoll(std::getenv("FRAME_QWEN4_DEBUG_TIMING"));
      return n > 1 ? n : 400;
    }();
    if (++calls % every == 0) {
      fprintf(stderr,
              "moe_experts_cached: %lld calls; per call: prep %.2f ms, cached %.2f ms, wait %.2f ms, missing %.2f ms, "
              "%.2f experts read; hit rate %.3f, %lld prefetched, %lld of them used, %lld skipped\n",
              (long long)calls, prep_s / calls * 1e3, cached_s / calls * 1e3, wait_s / calls * 1e3,
              missing_s / calls * 1e3, nmiss / calls, cache.hit_rate(), (long long)cache.prefetches(),
              (long long)cache.prefetch_used(), (long long)skipped);
      fprintf(stderr, "compute_experts_gemm: %lld calls; per moe call: pack %.2f ms, gate/up %.2f ms, SiLU %.2f ms, down %.2f ms\n",
              (long long)g_gemm_calls, g_gemm_stage_s[0] / calls * 1e3, g_gemm_stage_s[1] / calls * 1e3,
              g_gemm_stage_s[2] / calls * 1e3, g_gemm_stage_s[3] / calls * 1e3);
    }
  }
  return out;
}

// x [T, H] float32; data: the layer's experts (uint8, memory-mapped); ids [T, k] int64; weights [T, k] float32.
// Returns sum_k weights[t, k] * expert_{ids[t, k]}(x[t]) [T, H] float32.
at::Tensor moe_experts(const at::Tensor& x, const at::Tensor& data, const at::Tensor& ids, const at::Tensor& weights,
                       int64_t expert_bytes, int64_t gate_up_bytes, int64_t intermediate) {
  TORCH_CHECK(x.scalar_type() == at::kFloat && weights.scalar_type() == at::kFloat && ids.scalar_type() == at::kLong);
  const int64_t T = x.size(0), H = x.size(1), k = ids.size(1), I = intermediate, I2 = 2 * I;
  const at::Tensor xc = x.contiguous(), idc = ids.contiguous(), wc = weights.contiguous();
  const int64_t num_experts = data.numel() / expert_bytes;
  static const int64_t page = sysconf(_SC_PAGESIZE);
  static const bool timing = std::getenv("FRAME_QWEN4_DEBUG_TIMING") != nullptr;
  const auto t0 = std::chrono::steady_clock::now();
  // The rows (token, slot) of each expert
  std::vector<std::vector<int64_t>> rows(num_experts);
  const int64_t* id = idc.const_data_ptr<int64_t>();
  for (int64_t i = 0; i < T * k; ++i) rows[id[i]].push_back(i);
  const auto* base = data.const_data_ptr<uint8_t>();
  // The experts in the page cache first: they are computed while the others are read from the SSD.
  std::vector<int64_t> cached, missing;
  std::vector<unsigned char> vec(size_t((expert_bytes + page - 1) / page + 1));
  double missing_mb = 0;
  for (int64_t e = 0; e < num_experts; ++e) {
    if (rows[e].empty()) continue;
    const auto start = reinterpret_cast<uintptr_t>(base + e * expert_bytes) & ~uintptr_t(page - 1);
    mincore(reinterpret_cast<void*>(start), size_t(expert_bytes), vec.data());
    int64_t absent = 0;
    for (const unsigned char v : vec) absent += !(v & 1);
    (absent ? missing : cached).push_back(e);
    missing_mb += double(absent * page) / 1e6;
  }
  // The pages of all experts on the I/O threads (in parts of 1/4 expert): those of the cached ones are only mapped
  // (one system call instead of a page fault per page), and these jobs are waited for first.
  constexpr int64_t kParts = 4;
  const int64_t part = (expert_bytes / kParts + 4095) / 4096 * 4096;
  auto jobs_of = [&](const std::vector<int64_t>& experts) {
    std::vector<std::function<void()>> jobs;
    for (const int64_t e : experts) {
      for (int64_t off = 0; off < expert_bytes; off += part) {
        jobs.emplace_back([=] { populate(base, e * expert_bytes + off, std::min(part, expert_bytes - off)); });
      }
    }
    return jobs;
  };
  auto missing_jobs = jobs_of(missing);
  auto missing_done = io_pool().submit_group(std::move(missing_jobs));
  auto cached_jobs = jobs_of(cached);
  io_pool().run_all(cached_jobs);
  const auto t1 = std::chrono::steady_clock::now();
  // The experts' products split into column blocks (whole packed blocks of 8 rows) for the threads, in two phases:
  // gate and up projections, then down. Inside a parallel region, _dyn_quant_matmul_4bit runs on its thread.
  const int64_t gu_chunks = 4, down_chunks = 8, gu_cols = I2 / gu_chunks, down_cols = H / down_chunks;
  TORCH_CHECK(gu_cols % 8 == 0 && down_cols % 8 == 0);
  const int64_t gu_block = gate_up_bytes / (I2 / 8), down_block = (expert_bytes - gate_up_bytes) / (H / 8);
  const float* wp = wc.const_data_ptr<float>();
  at::Tensor out = at::zeros({T, H}, x.options());
  // The worker threads do not inherit the caller's inference mode, in which the tensors were created.
  const bool inference = c10::InferenceMode::is_enabled();
  auto compute = [&](const std::vector<int64_t>& used) {
    const int64_t E = int64_t(used.size());
    if (E == 0) return;
    const size_t ne = size_t(E);
    std::vector<at::Tensor> xs(ne), hs(ne), ys(ne), toks(ne), scales(ne);
    for (int64_t i = 0; i < E; ++i) {
      const auto& r = rows[used[i]];
      const int64_t n = int64_t(r.size());
      toks[i] = at::empty({n}, idc.options());
      scales[i] = at::empty({n, 1}, x.options());
      for (int64_t j = 0; j < n; ++j) {
        toks[i].data_ptr<int64_t>()[j] = r[j] / k;
        scales[i].data_ptr<float>()[j] = wp[r[j]];
      }
      xs[i] = n == T ? xc : xc.index_select(0, toks[i]);
      hs[i] = at::empty({n, I2}, x.options());
      ys[i] = at::empty({n, H}, x.options());
    }
    at::parallel_for(0, E * gu_chunks, 1, [&](int64_t a, int64_t b) {
      c10::InferenceMode guard(inference);
      for (int64_t w = a; w < b; ++w) {
        const int64_t i = w / gu_chunks, c = w % gu_chunks;
        const at::Tensor wt = data.narrow(0, used[i] * expert_bytes + c * (gu_cols / 8) * gu_block,
                                          (gu_cols / 8) * gu_block);
        hs[i].narrow(1, c * gu_cols, gu_cols).copy_(at::_dyn_quant_matmul_4bit(xs[i], wt, kGroup, H, gu_cols));
      }
    });
    for (int64_t i = 0; i < E; ++i) hs[i] = at::silu(hs[i].narrow(1, 0, I)) * hs[i].narrow(1, I, I);
    at::parallel_for(0, E * down_chunks, 1, [&](int64_t a, int64_t b) {
      c10::InferenceMode guard(inference);
      for (int64_t w = a; w < b; ++w) {
        const int64_t i = w / down_chunks, c = w % down_chunks;
        const at::Tensor wt = data.narrow(
            0, used[i] * expert_bytes + gate_up_bytes + c * (down_cols / 8) * down_block, (down_cols / 8) * down_block);
        ys[i].narrow(1, c * down_cols, down_cols).copy_(at::_dyn_quant_matmul_4bit(hs[i], wt, kGroup, I, down_cols));
      }
    });
    for (int64_t i = 0; i < E; ++i) out.index_add_(0, toks[i], ys[i] * scales[i]);
  };
  compute(cached);
  const auto t2 = std::chrono::steady_clock::now();
  missing_done->wait();
  const auto t3 = std::chrono::steady_clock::now();
  compute(missing);
  if (timing) {
    static double map_s = 0, cached_s = 0, wait_s = 0, missing_s = 0, mb = 0;
    static int64_t calls = 0;
    const auto t4 = std::chrono::steady_clock::now();
    auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    map_s += sec(t0, t1), cached_s += sec(t1, t2), wait_s += sec(t2, t3), missing_s += sec(t3, t4), mb += missing_mb;
    if (++calls % 400 == 0) {
      fprintf(stderr,
              "moe_experts: %lld calls; per call: map %.2f ms, cached %.2f ms, wait %.2f ms, missing %.2f ms, "
              "%.2f MB missing\n",
              (long long)calls, map_s / calls * 1e3, cached_s / calls * 1e3, wait_s / calls * 1e3,
              missing_s / calls * 1e3, mb / calls);
    }
  }
  return out;
}

inline uint16_t to_bf16(float f) {  // to nearest even, as PyTorch
  return vget_lane_u16(vreinterpret_u16_bf16(vcvt_bf16_f32(vdupq_n_f32(f))), 0);
}

inline float from_bf16(uint16_t v) {
  const uint32_t u = uint32_t(v) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// 8 bf16 values -> 2 x 4 float32
inline void load_bf16x8(const uint16_t* p, float32x4_t& lo, float32x4_t& hi) {
  const uint16x8_t v = vld1q_u16(p);
  lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16));
  hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v), 16));
}

// ---------------------------------------------------------------------------------------------------------------------
// The NVFP4 K/V cache (kv-cache-dtype nvfp4; Qwen4's QAT format, as ../../vllm/patches/qsa_cc.cu writes it for the
// T480 and vLLM's _store_qat_row): a row of D values is D / 2 bytes of E2M1 pairs (byte j: dimension 2j in the low
// nibble, 2j + 1 in the high one; bit 3 the sign) and D / 16 E4M3 scales, one per 16 values, clamp(amax / 6, 2^-9, 448)
// rounded to the nearest even (0x7F, NaN, for a group with a NaN or an infinity). Each value's E2M1 code is rounded to
// the nearest even through scaled midpoints. The products of an E2M1 value (at most 2 significant bits) and an E4M3
// scale (4) are exact in BF16 (8) and float32.

// The E4M3 code of a positive float in [2^-9, 448], rounded to the nearest even (qsa_cc.cu's e4m3_rne_code).
inline uint32_t e4m3_rne_code(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  const int exp = int((bits >> 23) & 0xFF);
  const uint32_t mant = bits & 0x7FFFFFu;
  uint32_t r = mant >> 20;
  const uint32_t rem = mant & 0xFFFFFu;
  r += (rem > 0x80000u) || (rem == 0x80000u && (r & 1u));
  if (exp >= 121) return ((uint32_t(exp - 120) + (r >> 3)) << 3) | (r & 7u);
  // Subnormal E4M3 (below 2^-6): multiples of 2^-9.
  const float t = v * 512.f, m = std::floor(t), f = t - m;
  uint32_t mi = uint32_t(m);
  mi += (f > 0.5f) || (f == 0.5f && (mi & 1u));
  return mi;
}

// The float values of the 256 E4M3 codes, halved (the E2M1 table below is doubled); NaN for 0x7F and 0xFF.
const float* e4m3_half_table() {
  static const auto table = [] {
    std::array<float, 256> t{};
    for (uint32_t c = 0; c < 256; ++c) {
      const uint32_t e = (c >> 3) & 15u, m = c & 7u;
      float v = e == 0 ? float(m) / 512.f : std::ldexp(1.f + float(m) / 8.f, int(e) - 7);
      if ((c & 0x7Fu) == 0x7Fu) v = NAN;
      t[c] = (c & 0x80u ? -v : v) * 0.5f;
    }
    return t;
  }();
  return table.data();
}

// The E2M1 values x 2 by their 4-bit code (sign in bit 3).
alignas(16) constexpr int8_t kE2M1x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// The NVFP4 row of D values (a multiple of 16) of x (bf16) into dst (D / 2 + D / 16 bytes).
void nv_quant_row(const uint16_t* x, int64_t D, uint8_t* dst) {
  for (int64_t g = 0; g < D / 16; ++g) {
    float v[16];
    float amax = 0.f;
    for (int d = 0; d < 16; ++d) {
      v[d] = from_bf16(x[g * 16 + d]);
      const float a = std::fabs(v[d]);
      amax = std::fmax(amax, a == a ? a : INFINITY);  // NaN counts as infinite (fmax would drop it)
    }
    const uint32_t code = e4m3_rne_code(std::fmin(std::fmax(amax * (1.0f / 6.0f), 0.001953125f), 448.f));
    const float sc = 2.f * e4m3_half_table()[code];
    for (int d = 0; d < 16; d += 2) {
      uint32_t nib[2];
      for (int i = 0; i < 2; ++i) {
        const float a = std::fabs(v[d + i]);
        uint32_t bits;
        std::memcpy(&bits, &v[d + i], 4);
        nib[i] = uint32_t(a > 0.25f * sc) + uint32_t(a >= 0.75f * sc) + uint32_t(a > 1.25f * sc) +
                 uint32_t(a >= 1.75f * sc) + uint32_t(a > 2.5f * sc) + uint32_t(a >= 3.5f * sc) +
                 uint32_t(a > 5.f * sc) + ((bits >> 31) << 3);
      }
      dst[g * 8 + d / 2] = uint8_t(nib[0] | (nib[1] << 4));
    }
    dst[D / 2 + g] = uint8_t(amax < INFINITY ? code : 0x7Fu);
  }
}

// The 16 int8 values x 2 of the 8 bytes of E2M1 pairs at q, in dimension order.
inline int8x16_t nv_codes16(const uint8_t* q) {
  const uint8x8_t b = vld1_u8(q);
  const uint8x8_t lo = vand_u8(b, vdup_n_u8(15)), hi = vshr_n_u8(b, 4);
  return vqtbl1q_s8(vld1q_s8(kE2M1x2), vcombine_u8(vzip1_u8(lo, hi), vzip2_u8(lo, hi)));
}

// Values d..d+7 (d a multiple of 8) of an NVFP4 row of D values -> 2 x 4 float32
inline void load_nv8(const uint8_t* row, int64_t D, int64_t d, float32x4_t& lo, float32x4_t& hi) {
  const uint8x8_t b = vreinterpret_u8_u32(vld1_dup_u32(reinterpret_cast<const uint32_t*>(row + d / 2)));
  const uint8x8_t idx = vzip1_u8(vand_u8(b, vdup_n_u8(15)), vshr_n_u8(b, 4));
  const int16x8_t v = vmovl_s8(vqtbl1_s8(vld1q_s8(kE2M1x2), idx));
  const float s = e4m3_half_table()[row[D / 2 + d / 16]];
  lo = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), s);
  hi = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v))), s);
}

// A whole NVFP4 row of D values -> float32 (y) or bf16 (yb)
inline void nv_row_f32(const uint8_t* row, int64_t D, float* y) {
  const float* tab = e4m3_half_table();
  for (int64_t g = 0; g < D / 16; ++g) {
    const int8x16_t v = nv_codes16(row + g * 8);
    const float s = tab[row[D / 2 + g]];
    const int16x8_t a = vmovl_s8(vget_low_s8(v)), b = vmovl_s8(vget_high_s8(v));
    float* o = y + g * 16;
    vst1q_f32(o, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a))), s));
    vst1q_f32(o + 4, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a))), s));
    vst1q_f32(o + 8, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b))), s));
    vst1q_f32(o + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(b))), s));
  }
}

inline void nv_row_bf16(const uint8_t* row, int64_t D, uint16_t* y) {
  const float* tab = e4m3_half_table();
  for (int64_t g = 0; g < D / 16; ++g) {
    const int8x16_t v = nv_codes16(row + g * 8);
    const float s = tab[row[D / 2 + g]];
    const int16x8_t a = vmovl_s8(vget_low_s8(v)), b = vmovl_s8(vget_high_s8(v));
    // exact: the conversion to bf16 does not round
    const bfloat16x8_t x0 = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a))), s)),
                                                vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a))), s));
    const bfloat16x8_t x1 = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b))), s)),
                                                vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(b))), s));
    vst1q_u16(y + g * 16, vreinterpretq_u16_bf16(x0));
    vst1q_u16(y + g * 16 + 8, vreinterpretq_u16_bf16(x1));
  }
}

// The cache element of a row: bf16 (uint16_t) or NVFP4 bytes (uint8_t); strides in these elements.
template <typename T>
inline void load_row8(const T* row, int64_t D, int64_t d, float32x4_t& lo, float32x4_t& hi) {
  if constexpr (std::is_same_v<T, uint8_t>) load_nv8(row, D, d, lo, hi);
  else load_bf16x8(row + d, lo, hi);
}

// The query rows of one KV head (G x D) against keys rows[j0:j1]: partial softmax (max, sum) and the weighted sum of
// the values (acc, G x D, unnormalized) of these rows. T: the cache's element (see load_row8).
template <typename T>
void attend_chunk(const float* qt, int64_t G, int64_t D, const int32_t* rows, int64_t j0, int64_t j1,
                  const int32_t* table, int64_t bs, const T* kp, int64_t ks0, int64_t ks1,
                  const T* vp, int64_t vs0, int64_t vs1, float sc, float* mx, float* sum, float* acc,
                  std::vector<float>& s) {
  using Vec = at::vec::Vectorized<float>;
  const int64_t m = j1 - j0;
  TORCH_CHECK(G == 8 && D % 8 == 0 && D <= 512);
  s.resize(size_t(m * G));
  // Q K^T: each key row converted once for the G query heads; s [m, G] (the heads of a token together)
  float k[512];
  for (int64_t j = 0; j < m; ++j) {
    const int64_t pos = rows[j0 + j];
    const T* kr = kp + int64_t(table[pos / bs]) * ks0 + (pos % bs) * ks1;
    if constexpr (std::is_same_v<T, uint8_t>) {
      nv_row_f32(kr, D, k);
    } else {
      for (int64_t d = 0; d < D; d += 8) {
        float32x4_t lo, hi;
        load_bf16x8(kr + d, lo, hi);
        vst1q_f32(k + d, lo);
        vst1q_f32(k + d + 4, hi);
      }
    }
    for (int64_t g = 0; g < G; ++g) {
      const float* qg = qt + g * D;
      float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
      for (int64_t d = 0; d < D; d += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(k + d), vld1q_f32(qg + d));
        a1 = vfmaq_f32(a1, vld1q_f32(k + d + 4), vld1q_f32(qg + d + 4));
      }
      s[size_t(j * G + g)] = vaddvq_f32(vaddq_f32(a0, a1)) * sc;
    }
  }
  // softmax per head (vectorized exp over the 8 heads of a token)
  float32x4_t x0 = vdupq_n_f32(-INFINITY), x1 = x0;
  for (int64_t j = 0; j < m; ++j) {
    x0 = vmaxq_f32(x0, vld1q_f32(s.data() + j * G));
    x1 = vmaxq_f32(x1, vld1q_f32(s.data() + j * G + 4));
  }
  float xm[8];
  vst1q_f32(xm, x0);
  vst1q_f32(xm + 4, x1);
  static_assert(8 % Vec::size() == 0);
  for (int64_t g = 0; g < 8; g += Vec::size()) {
    const Vec xv = Vec::loadu(xm + g);
    Vec total(0.f);
    for (int64_t j = 0; j < m; ++j) {
      const Vec e = (Vec::loadu(s.data() + j * G + g) - xv).exp_u20();
      e.store(s.data() + j * G + g);
      total = total + e;
    }
    total.store(sum + g);
  }
  std::memcpy(mx, xm, sizeof(xm));
  // P V: the output of 8 dims of the 8 heads in registers, over blocks of 64 tokens
  std::fill(acc, acc + G * D, 0.f);
  for (int64_t jb = 0; jb < m; jb += 64) {
    const int64_t je = std::min(m, jb + 64);
    for (int64_t d = 0; d < D; d += 8) {
      float32x4_t o[8][2];
      for (int g = 0; g < 8; ++g) o[g][0] = vld1q_f32(acc + g * D + d), o[g][1] = vld1q_f32(acc + g * D + d + 4);
      for (int64_t j = jb; j < je; ++j) {
        const int64_t pos = rows[j0 + j];
        float32x4_t lo, hi;
        load_row8(vp + int64_t(table[pos / bs]) * vs0 + (pos % bs) * vs1, D, d, lo, hi);
        const float32x4_t p0 = vld1q_f32(s.data() + j * G), p1 = vld1q_f32(s.data() + j * G + 4);
        o[0][0] = vfmaq_laneq_f32(o[0][0], lo, p0, 0), o[0][1] = vfmaq_laneq_f32(o[0][1], hi, p0, 0);
        o[1][0] = vfmaq_laneq_f32(o[1][0], lo, p0, 1), o[1][1] = vfmaq_laneq_f32(o[1][1], hi, p0, 1);
        o[2][0] = vfmaq_laneq_f32(o[2][0], lo, p0, 2), o[2][1] = vfmaq_laneq_f32(o[2][1], hi, p0, 2);
        o[3][0] = vfmaq_laneq_f32(o[3][0], lo, p0, 3), o[3][1] = vfmaq_laneq_f32(o[3][1], hi, p0, 3);
        o[4][0] = vfmaq_laneq_f32(o[4][0], lo, p1, 0), o[4][1] = vfmaq_laneq_f32(o[4][1], hi, p1, 0);
        o[5][0] = vfmaq_laneq_f32(o[5][0], lo, p1, 1), o[5][1] = vfmaq_laneq_f32(o[5][1], hi, p1, 1);
        o[6][0] = vfmaq_laneq_f32(o[6][0], lo, p1, 2), o[6][1] = vfmaq_laneq_f32(o[6][1], hi, p1, 2);
        o[7][0] = vfmaq_laneq_f32(o[7][0], lo, p1, 3), o[7][1] = vfmaq_laneq_f32(o[7][1], hi, p1, 3);
      }
      for (int g = 0; g < 8; ++g) vst1q_f32(acc + g * D + d, o[g][0]), vst1q_f32(acc + g * D + d + 4, o[g][1]);
    }
  }
}

// FRAME_QWEN4_DEBUG_TIMING: the time of an op per call, separately for decoding (<= 8 rows) and prompts, printed
// every 400 calls (decoding) or 10 calls (prompts).
class OpTimer {
 public:
  OpTimer(const char* name, int64_t rows) : name_(name), prompt_(rows > 8), t0_(std::chrono::steady_clock::now()) {}
  ~OpTimer() {
    static const bool on = std::getenv("FRAME_QWEN4_DEBUG_TIMING") != nullptr;
    if (!on) return;
    static std::mutex mutex;
    static std::unordered_map<std::string, std::pair<double, int64_t>> stats;
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    std::lock_guard<std::mutex> lock(mutex);
    auto& [total, calls] = stats[std::string(name_) + (prompt_ ? " (prompt)" : " (decode)")];
    total += dt;
    if (++calls % (prompt_ ? 10 : 400) == 0)
      fprintf(stderr, "%s%s: %lld calls, %.3f ms per call\n", name_, prompt_ ? " (prompt)" : " (decode)",
              (long long)calls, total / double(calls) * 1e3);
  }

 private:
  const char* name_;
  bool prompt_;
  std::chrono::steady_clock::time_point t0_;
};

// The tokens that QSA's queries attend to (QSAIndexerCPU.select in ../../agx_ai/vllm/frame/qwen4/qsa.py, without a
// Python loop over the queries): for query i with visible[i] complete groups of `ratio` tokens, the groups of its
// block_topk best scores[i, :visible[i]] (all groups if there are no more than that; scores [m, max visible] float32,
// may be empty then), in ascending order, and the tokens of its open group up to positions[i]. Returns the tokens
// [m, width] int32 (positions in the request; 0 after count[i]) and count [m] int32.
std::tuple<at::Tensor, at::Tensor> qsa_select(const at::Tensor& scores, const at::Tensor& visible,
                                              const at::Tensor& positions, int64_t block_topk, int64_t ratio,
                                              int64_t width) {
  const at::Tensor vis = visible.to(at::kLong).contiguous(), pos = positions.to(at::kLong).contiguous();
  const at::Tensor sc = scores.numel() ? scores.to(at::kFloat).contiguous() : scores;
  const int64_t m = vis.numel();
  at::Tensor rows = at::zeros({m, width}, vis.options().dtype(at::kInt));
  at::Tensor count = at::empty({m}, vis.options().dtype(at::kInt));
  const int64_t* vp = vis.const_data_ptr<int64_t>();
  const int64_t* pp = pos.const_data_ptr<int64_t>();
  int32_t* rp = rows.data_ptr<int32_t>();
  int32_t* cp = count.data_ptr<int32_t>();
  // Few queries over many groups (verification steps at long contexts) on several threads too
  const int64_t grain = scores.numel() && sc.size(1) >= 4096 ? 1 : 16;
  at::parallel_for(0, m, grain, [&](int64_t a, int64_t b) {
    std::vector<int32_t> idx;
    std::vector<uint64_t> keys;
    std::vector<float> sample;
    for (int64_t i = a; i < b; ++i) {
      const int64_t vb = vp[i];
      TORCH_CHECK(std::min(vb, block_topk) * ratio + std::max<int64_t>(0, pp[i] + 1 - vb * ratio) <= width,
                  "qsa_select: more tokens than the width");
      int32_t* r = rp + i * width;
      int64_t c = 0;
      auto add_group = [&](int64_t g) {
        for (int64_t o = 0; o < ratio; ++o) r[c++] = int32_t(g * ratio + o);
      };
      if (vb > block_topk) {
        TORCH_CHECK(sc.numel() && vb <= sc.size(1), "qsa_select: no scores for a query");
        const float* s = sc.const_data_ptr<float>() + i * sc.size(1);
        idx.resize(size_t(vb));
        const auto key = [&](int64_t g) {
          const float x = s[g] + 0.f;  // -0 -> +0
          uint32_t bits;
          std::memcpy(&bits, &x, 4);
          return (uint64_t(bits) << 32) | uint64_t(~uint32_t(g));
        };
        // The block_topk largest (ties to the lower group, as a stable order). The scores are sums of ReLUs (>= 0),
        // whose float bits order as integers: keys (bits << 32 | ~group) select them without indirection, ~3 times
        // as fast as comparing through the scores (0.19 s per layer of 2304 queries over 32768 groups). Of many groups,
        // only those that reach a threshold from a sample (aiming at 1.5 times block_topk) are candidates: if there are
        // at least block_topk, the best ones are among them, with all their ties. Otherwise all groups are.
        keys.clear();
        const int64_t stride = vb / 2048;
        if (stride >= 2) {
          sample.clear();
          for (int64_t g = 0; g < vb; g += stride) sample.push_back(s[g]);
          const size_t rank = size_t(block_topk * 3 / 2 / stride);
          std::nth_element(sample.begin(), sample.begin() + rank, sample.end(), std::greater<float>());
          const float th = sample[rank];
          if (th > 0.f) {
            const float32x4_t tv = vdupq_n_f32(th);
            const int64_t vb16 = vb / 16 * 16;
            for (int64_t g = 0; g < vb16; g += 16) {
              const uint16x8_t c0 = vcombine_u16(vmovn_u32(vcgeq_f32(vld1q_f32(s + g), tv)),
                                                 vmovn_u32(vcgeq_f32(vld1q_f32(s + g + 4), tv)));
              const uint16x8_t c1 = vcombine_u16(vmovn_u32(vcgeq_f32(vld1q_f32(s + g + 8), tv)),
                                                 vmovn_u32(vcgeq_f32(vld1q_f32(s + g + 12), tv)));
              // 4 bits per group
              uint64_t mask = vget_lane_u64(
                  vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vcombine_u8(vmovn_u16(c0), vmovn_u16(c1))), 4)), 0);
              for (; mask; mask &= ~(uint64_t(15) << (__builtin_ctzll(mask) & ~3)))
                keys.push_back(key(g + __builtin_ctzll(mask) / 4));
            }
            for (int64_t g = vb16; g < vb; ++g)
              if (s[g] >= th) keys.push_back(key(g));
          }
        }
        bool nonneg = true;
        if (int64_t(keys.size()) < block_topk) {
          keys.resize(size_t(vb));
          for (int64_t g = 0; g < vb; ++g) {
            keys[size_t(g)] = key(g);
            nonneg &= (keys[size_t(g)] >> 63) == 0;
          }
        }
        if (nonneg) {
          if (int64_t(keys.size()) > block_topk)
            std::nth_element(keys.begin(), keys.begin() + block_topk, keys.end(), std::greater<uint64_t>());
          for (int64_t j = 0; j < block_topk; ++j) idx[size_t(j)] = int32_t(~uint32_t(keys[size_t(j)]));
        } else {
          for (int64_t g = 0; g < vb; ++g) idx[size_t(g)] = int32_t(g);
          std::nth_element(idx.begin(), idx.begin() + block_topk, idx.end(), [s](int32_t x, int32_t y) {
            return s[x] > s[y] || (s[x] == s[y] && x < y);
          });
        }
        std::sort(idx.begin(), idx.begin() + block_topk);
        for (int64_t j = 0; j < block_topk; ++j) add_group(idx[size_t(j)]);
      } else {
        for (int64_t g = 0; g < vb; ++g) add_group(g);
      }
      for (int64_t p = vb * ratio; p <= pp[i]; ++p) r[c++] = int32_t(p);
      cp[i] = int32_t(c);
    }
  });
  return {rows, count};
}

// Gemma's RMSNorm of n bf16 values x (strided by 1) into y, rounded to bf16 as vLLM's GemmaRMSNorm: x / rms * (1 + w)
void gemma_rms_norm(const uint16_t* x, const at::Tensor& w, int64_t n, float eps, float* y) {
  float ss = 0.f;
  for (int64_t d = 0; d < n; ++d) {
    y[d] = from_bf16(x[d]);
    ss += y[d] * y[d];
  }
  const float r = 1.f / std::sqrt(ss / float(n) + eps);
  const float* wp = w.const_data_ptr<float>();
  for (int64_t d = 0; d < n; ++d) y[d] = from_bf16(to_bf16(y[d] * r * (1.f + wp[d])));
}

// NeoX rotation of the first 2 * half values of x in place, with cs = [cos(half), sin(half)] of the position
void rope_neox(float* x, const float* cs, int64_t half) {
  for (int64_t d = 0; d < half; ++d) {
    const float x1 = x[d], x2 = x[d + half], c = cs[d], s = cs[half + d];
    x[d] = x1 * c - x2 * s;
    x[d + half] = x2 * c + x1 * s;
  }
}

// The work of a QSA layer before its selection (Qwen4ExpCPUQSAAttention._attend and QSAIndexerCPU.update_caches in
// ../../agx_ai/vllm/frame/qwen4/qsa.py, which took ~0.7 ms per layer in small PyTorch ops while decoding):
// - k and v [n, Hkv, D] (bf16) into the paged K/V cache views key_cache, value_cache [blocks, block_size, Hkv, D] at
//   slot_mapping (negative: none);
// - the indexer's queries (the first nh * hd values of projected_qk [n, (nh + 1) * hd] bf16), each head normed
//   (q_norm) and rotated at its position (cos_sin [positions, 2 * half] float32) -> returned [n, nh, hd] float32;
// - the indexer's keys (the last hd values): each group of `ratio` tokens that the batch completes pooled (mean),
//   normed (k_norm), rotated at the group's first position and stored in the compressed cache [blocks, rows, hd]
//   (comp_block_table), the keys of the open groups in the ring [blocks, capacity, hd] (raw metadata).
// As the PyTorch version, the pooled, normed and rotated keys and the normed queries are rounded to bf16.
at::Tensor qsa_prepare(const at::Tensor& k, const at::Tensor& v, at::Tensor& key_cache, at::Tensor& value_cache,
                       const at::Tensor& slot_mapping, const at::Tensor& projected_qk, const at::Tensor& positions,
                       const at::Tensor& cos_sin, const at::Tensor& q_norm, const at::Tensor& k_norm, double eps,
                       at::Tensor& ring, const at::Tensor& raw_query_start_loc, const at::Tensor& raw_seq_lens,
                       const at::Tensor& raw_block_table, const at::Tensor& raw_slot_mapping, int64_t raw_tokens,
                       at::Tensor& compressed, const at::Tensor& comp_block_table, int64_t ratio, int64_t nh) {
  OpTimer timer("qsa_prepare", k.size(0));
  const int64_t n = k.size(0), Hkv = k.size(1), D = k.size(2), hd = ring.size(2), half = cos_sin.size(1) / 2;
  // The K/V cache in bf16, or NVFP4 rows (uint8, D / 2 + D / 16 bytes per head)
  const bool nv = key_cache.scalar_type() == at::kByte;
  TORCH_CHECK(nv ? value_cache.scalar_type() == at::kByte && D % 16 == 0 && key_cache.size(3) == D / 2 + D / 16 &&
                       value_cache.size(3) == D / 2 + D / 16
                 : key_cache.scalar_type() == at::kBFloat16 && value_cache.scalar_type() == at::kBFloat16,
              "qsa_prepare: a bf16 or NVFP4 K/V cache");
  TORCH_CHECK(k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16 &&
              projected_qk.scalar_type() == at::kBFloat16 &&
              ring.scalar_type() == at::kBFloat16 && compressed.scalar_type() == at::kBFloat16 &&
              cos_sin.scalar_type() == at::kFloat && cos_sin.is_contiguous());
  TORCH_CHECK(k.stride(2) == 1 && v.stride(2) == 1 && key_cache.stride(3) == 1 && value_cache.stride(3) == 1 &&
              projected_qk.stride(1) == 1 && ring.stride(2) == 1 && compressed.stride(2) == 1 &&
              projected_qk.size(1) == (nh + 1) * hd && 2 * half <= hd && hd <= 256);
  const at::Tensor sm = slot_mapping.to(at::kLong).contiguous(), pos = positions.to(at::kLong).contiguous(),
                   qsl = raw_query_start_loc.to(at::kLong).contiguous(), sl = raw_seq_lens.to(at::kLong).contiguous(),
                   rbt = raw_block_table.to(at::kLong).contiguous(), rsm = raw_slot_mapping.to(at::kLong).contiguous(),
                   cbt = comp_block_table.to(at::kLong).contiguous(), qw = q_norm.to(at::kFloat).contiguous(),
                   kw = k_norm.to(at::kFloat).contiguous();
  const auto* kp = reinterpret_cast<const uint16_t*>(k.const_data_ptr());
  const auto* vp = reinterpret_cast<const uint16_t*>(v.const_data_ptr());
  const int64_t bs = key_cache.size(1);
  const int64_t* smp = sm.const_data_ptr<int64_t>();
  if (nv) {
    auto* kc = reinterpret_cast<uint8_t*>(key_cache.data_ptr());
    auto* vc = reinterpret_cast<uint8_t*>(value_cache.data_ptr());
    at::parallel_for(0, n * Hkv, 16, [&](int64_t a, int64_t b) {
      for (int64_t j = a; j < b; ++j) {
        const int64_t i = j / Hkv, h = j % Hkv, slot = smp[i];
        if (slot < 0) continue;
        const int64_t blk = slot / bs, off = slot % bs;
        nv_quant_row(kp + i * k.stride(0) + h * k.stride(1), D,
                     kc + blk * key_cache.stride(0) + off * key_cache.stride(1) + h * key_cache.stride(2));
        nv_quant_row(vp + i * v.stride(0) + h * v.stride(1), D,
                     vc + blk * value_cache.stride(0) + off * value_cache.stride(1) + h * value_cache.stride(2));
      }
    });
  }
  auto* kc = reinterpret_cast<uint16_t*>(key_cache.data_ptr());
  auto* vc = reinterpret_cast<uint16_t*>(value_cache.data_ptr());
  for (int64_t i = 0; i < (nv ? 0 : n); ++i) {
    const int64_t slot = smp[i];
    if (slot < 0) continue;
    const int64_t blk = slot / bs, off = slot % bs;
    for (int64_t h = 0; h < Hkv; ++h) {
      std::memcpy(kc + blk * key_cache.stride(0) + off * key_cache.stride(1) + h * key_cache.stride(2),
                  kp + i * k.stride(0) + h * k.stride(1), size_t(D) * 2);
      std::memcpy(vc + blk * value_cache.stride(0) + off * value_cache.stride(1) + h * value_cache.stride(2),
                  vp + i * v.stride(0) + h * v.stride(1), size_t(D) * 2);
    }
  }
  // The queries
  const auto* pq = reinterpret_cast<const uint16_t*>(projected_qk.const_data_ptr());
  const int64_t ps = projected_qk.stride(0);
  const float* cs = cos_sin.const_data_ptr<float>();
  const int64_t* pp = pos.const_data_ptr<int64_t>();
  at::Tensor iq = at::empty({n, nh, hd}, k.options().dtype(at::kFloat));
  float* iqp = iq.data_ptr<float>();
  at::parallel_for(0, n * nh, 64, [&](int64_t a, int64_t b) {
    for (int64_t j = a; j < b; ++j) {
      const int64_t i = j / nh, h = j % nh;
      float* y = iqp + j * hd;
      gemma_rms_norm(pq + i * ps + h * hd, qw, hd, float(eps), y);
      rope_neox(y, cs + pp[i] * 2 * half, half);
    }
  });
  // The compressed keys of the groups that the batch completes, then the keys of the open groups in the ring
  auto* rp = reinterpret_cast<uint16_t*>(ring.data_ptr());
  auto* cp = reinterpret_cast<uint16_t*>(compressed.data_ptr());
  const int64_t capacity = ring.size(1), rows = compressed.size(1);
  const int64_t* qp = qsl.const_data_ptr<int64_t>();
  const int64_t* slp = sl.const_data_ptr<int64_t>();
  auto raw_key = [&](int64_t t) { return pq + t * ps + nh * hd; };
  float acc[256], y[256];
  for (int64_t r = 0; r + 1 < qsl.numel(); ++r) {
    const int64_t start = qp[r], end = qp[r + 1];
    if (end <= start) continue;
    const int64_t first = slp[r] - (end - start), group_start = first - first % ratio, last_group = slp[r] / ratio;
    const int64_t ring_block = rbt.const_data_ptr<int64_t>()[r * rbt.size(1)];
    for (int64_t g = group_start / ratio; g < last_group; ++g) {
      std::fill(acc, acc + hd, 0.f);
      for (int64_t p = g * ratio; p < (g + 1) * ratio; ++p) {
        const uint16_t* key = p < first ? rp + ring_block * ring.stride(0) + (p % capacity) * ring.stride(1)
                                        : raw_key(start + p - first);
        for (int64_t d = 0; d < hd; ++d) acc[d] += from_bf16(key[d]);
      }
      uint16_t pooled[256];
      for (int64_t d = 0; d < hd; ++d) pooled[d] = to_bf16(acc[d] / float(ratio));
      gemma_rms_norm(pooled, kw, hd, float(eps), y);
      rope_neox(y, cs + g * ratio * 2 * half, half);
      const int64_t blk = cbt.const_data_ptr<int64_t>()[r * cbt.size(1) + g / rows];
      uint16_t* dst = cp + blk * compressed.stride(0) + (g % rows) * compressed.stride(1);
      for (int64_t d = 0; d < hd; ++d) dst[d] = to_bf16(y[d]);
    }
  }
  const int64_t* rsp = rsm.const_data_ptr<int64_t>();
  for (int64_t t = 0; t < raw_tokens; ++t) {
    const int64_t slot = rsp[t];
    if (slot < 0) continue;
    std::memcpy(rp + (slot / capacity) * ring.stride(0) + (slot % capacity) * ring.stride(1), raw_key(t),
                size_t(hd) * 2);
  }
  return iq;
}

inline bfloat16x8_t bf16x8(const uint16_t* p) { return vreinterpretq_bf16_u16(vld1q_u16(p)); }

// The QSA indexer's scores of prompt queries (QSAIndexerCPU._scores of ../../agx_ai/vllm/frame/qwen4/qsa.py, which
// took 0.87 s per layer of a 2304-token chunk over 32768 groups (131072 tokens) with a float32 einsum and its
// [rows, heads, groups] intermediate): the sum over the 4 heads of relu(q . key), with BF16 matrix instructions
// (BFMMLA) on the queries rounded to bf16 and the keys as cached (bf16), float32 sums; the ReLU and the sum over the
// heads in registers. q [n, 4, hd] float32, keys [m, hd] bf16 (both contiguous, hd a multiple of 4, at most 256).
// Returns [n, m] float32. A tile is 2 queries (4 pairs of heads) x 8 keys: 16 accumulators of 2 x 2 values.
at::Tensor qsa_scores_mmla(const at::Tensor& q, const at::Tensor& keys) {
  OpTimer timer("qsa_scores_mmla", q.size(0));
  const int64_t n = q.size(0), nh = q.size(1), hd = q.size(2), m = keys.size(0);
  TORCH_CHECK(q.is_contiguous() && q.scalar_type() == at::kFloat && nh == 4 && hd % 4 == 0 && hd <= 256 &&
                  keys.is_contiguous() && keys.scalar_type() == at::kBFloat16 && keys.size(1) == hd,
              "qsa_scores_mmla: q [n, 4, hd] float32, keys [m, hd] bf16");
  at::Tensor out = at::empty({n, m}, q.options());
  if (n == 0 || m == 0) return out;
  const int64_t D4 = hd / 4, np = (n + 1) / 2, mb = (m + 7) / 8;
  // The queries as [token][pair of heads][D4][2 heads x 4 dims] bf16 (a zero token after an odd last one)
  std::vector<uint16_t> qa(size_t(2 * np * 2 * D4 * 8), 0);
  const float* qp = q.const_data_ptr<float>();
  at::parallel_for(0, n, 64, [&](int64_t a, int64_t b) {
    for (int64_t t = a; t < b; ++t)
      for (int64_t hp = 0; hp < 2; ++hp)
        for (int64_t d4 = 0; d4 < D4; ++d4) {
          const float* h0 = qp + (t * 4 + 2 * hp) * hd + 4 * d4;
          vst1q_u16(qa.data() + ((t * 2 + hp) * D4 + d4) * 8,
                    vreinterpretq_u16_bf16(vcombine_bf16(vcvt_bf16_f32(vld1q_f32(h0)), vcvt_bf16_f32(vld1q_f32(h0 + hd)))));
        }
  });
  // The last keys padded to 8 with zeros (their scores are not stored)
  const auto* kp = reinterpret_cast<const uint16_t*>(keys.const_data_ptr());
  std::vector<uint16_t> tail(size_t(8 * hd), 0);
  std::memcpy(tail.data(), kp + (mb - 1) * 8 * hd, size_t((m - (mb - 1) * 8) * hd) * 2);
  float* op = out.data_ptr<float>();
  // Work items: 64 keys x 32 token pairs (the keys' 16 KiB stay in L1 for the token pairs)
  constexpr int64_t KB = 8, TB = 32;
  const int64_t kchunks = (mb + KB - 1) / KB, tchunks = (np + TB - 1) / TB;
  for_blocks(kchunks * tchunks, [&](int64_t item) {
    const int64_t kc = item % kchunks, tc = item / kchunks;
    for (int64_t tpi = tc * TB; tpi < std::min(np, tc * TB + TB); ++tpi) {
      const uint16_t* a = qa.data() + tpi * 2 * 2 * D4 * 8;  // tokens 2 tpi, 2 tpi + 1
      for (int64_t kb = kc * KB; kb < std::min(mb, kc * KB + KB); ++kb) {
        const uint16_t* kr = kb == mb - 1 ? tail.data() : kp + kb * 8 * hd;
        float32x4_t acc[2][2][4];
        for (auto& x : acc)
          for (auto& y : x) y[0] = y[1] = y[2] = y[3] = vdupq_n_f32(0.f);
        for (int64_t d4 = 0; d4 < D4; ++d4) {
          bfloat16x8_t bv[4];
          for (int c = 0; c < 4; ++c)
            bv[c] = vreinterpretq_bf16_u16(vcombine_u16(vld1_u16(kr + (2 * c) * hd + 4 * d4),
                                                        vld1_u16(kr + (2 * c + 1) * hd + 4 * d4)));
          for (int t = 0; t < 2; ++t)
            for (int hp = 0; hp < 2; ++hp) {
              const bfloat16x8_t av = bf16x8(a + ((t * 2 + hp) * D4 + d4) * 8);
              for (int c = 0; c < 4; ++c) acc[t][hp][c] = vbfmmlaq_f32(acc[t][hp][c], av, bv[c]);
            }
        }
        // acc[t][hp][c] = (head 2hp . key 2c, . key 2c+1, head 2hp+1 . key 2c, . key 2c+1)
        const float32x4_t zero = vdupq_n_f32(0.f);
        for (int t = 0; t < 2; ++t) {
          const int64_t tok = 2 * tpi + t;
          if (tok >= n) break;
          float v[8];
          for (int c = 0; c < 4; ++c) {
            const float32x4_t r = vaddq_f32(vmaxq_f32(acc[t][0][c], zero), vmaxq_f32(acc[t][1][c], zero));
            vst1_f32(v + 2 * c, vadd_f32(vget_low_f32(r), vget_high_f32(r)));
          }
          float* o = op + tok * m + kb * 8;
          if (kb < mb - 1) {
            vst1q_f32(o, vld1q_f32(v));
            vst1q_f32(o + 4, vld1q_f32(v + 4));
          } else {
            for (int64_t j = 0; j < m - kb * 8; ++j) o[j] = v[j];
          }
        }
      }
    }
  });
  return out;
}

// FRAME_QWEN4_QSA_MMLA=0: prompts with attend_chunk() instead of qsa_attention_mmla()
bool qsa_mmla_on() {
  static const bool v = [] {
    const char* e = std::getenv("FRAME_QWEN4_QSA_MMLA");
    return e == nullptr || std::atoi(e) != 0;
  }();
  return v;
}

// The fewest query rows that qsa_attention_mmla() takes (FRAME_QWEN4_QSA_MMLA_MIN_ROWS, default 2: prompts and
// verification steps; single tokens with attend_chunk, which splits a KV head's groups over the threads). Ten layers
// over 2048 of 126000 NVFP4 tokens, attend_chunk / BFMMLA: 1 row 5.5 / 7.2 ms, 2 rows 10.3 / 7.4, 5 rows 24.1 / 7.4,
// 8 rows 42.6 / 10.7 ms (2026-12-22, with the pack buffers kept between the calls).
int64_t qsa_mmla_min_rows() {
  static const int64_t v = [] {
    const char* e = std::getenv("FRAME_QWEN4_QSA_MMLA_MIN_ROWS");
    return e == nullptr ? int64_t(2) : std::max<int64_t>(1, std::atoll(e));
  }();
  return v;
}


// Uninitialized memory for a packed copy (a std::vector zeroes it on one thread: up to 64 MiB each), first touched by
// the threads that fill it; in huge pages where the kernel has them
// (2304 queries x 512 of 30925 random groups: 419 instead of 462 ms).
class PackBuffer {
 public:
  PackBuffer() = default;
  PackBuffer(const PackBuffer&) = delete;
  PackBuffer& operator=(const PackBuffer&) = delete;
  ~PackBuffer() {
    if (p_) munmap(p_, bytes_);
  }
  // small: memory of at least n values to use instead, or null
  void resize(size_t n, uint16_t* small) {
    if (small != nullptr) {
      data_ = small;
      return;
    }
    constexpr size_t kHuge = size_t(2) << 20;
    bytes_ = (n * 2 + kHuge - 1) / kHuge * kHuge + kHuge;
    p_ = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    TORCH_CHECK(p_ != MAP_FAILED, "PackBuffer: mmap failed");
    data_ = reinterpret_cast<uint16_t*>((reinterpret_cast<uintptr_t>(p_) + kHuge - 1) / kHuge * kHuge);
    madvise(data_, bytes_ - kHuge, MADV_HUGEPAGE);
  }
  uint16_t* data() { return data_; }

 private:
  void* p_ = nullptr;
  uint16_t* data_ = nullptr;
  size_t bytes_ = 0;
};

// qsa_attention for prompts (FRAME_QWEN4_QSA_MMLA_MIN_ROWS) with BF16 matrix instructions (BFMMLA: 2 x 4 times 4 x 2
// values per instruction) on bf16 queries and probabilities (attend_chunk: float32 FMAs, ~45 GMAC/s). The indexer selects aligned groups of 4
// tokens (the last one may be partial: the query's own group), so the keys and values of each request's positions are
// first copied into the layouts of the instructions, per group of 4 tokens: the keys as 2 pairs of tokens with 4 dims
// of each interleaved, the values as 4 tokens of 2 dims, in blocks of 8 dims. Returns false if the selection is not in
// such groups (then attend_chunk is used).
template <typename T>
bool qsa_attention_mmla(const float* qp, const T* kp, int64_t ks0, int64_t ks1, int64_t ks2,
                        const T* vp, int64_t vs0, int64_t vs1, int64_t vs2, const int32_t* btp, int64_t maxb,
                        int64_t bs, const int32_t* tp, const int32_t* sp, int64_t W, const int32_t* cp, int64_t n,
                        int64_t Hq, int64_t Hkv, int64_t D, float sc, float* op) {
  const int64_t G = Hq / Hkv;
  constexpr size_t kSmallPack = size_t(1) << 21;  // values of 2048 groups
  if (G != 8 || D % 8 != 0 || D > 512) return false;
  // The requests of the batch and the groups of positions that their queries select
  std::unordered_map<int32_t, int64_t> req_index;
  std::vector<int32_t> reqs;
  std::vector<int64_t> top_group;
  for (int64_t t = 0; t < n; ++t) {
    const int32_t* rows = sp + t * W;
    const int64_t m = cp[t];
    int64_t top = 0;
    for (int64_t j = 0; j < m; j += 4) {
      const int32_t p0 = rows[j];
      if (p0 < 0 || p0 % 4 != 0) return false;
      for (int64_t i = 1; i < 4 && j + i < m; ++i)
        if (rows[j + i] != p0 + i) return false;
      top = std::max<int64_t>(top, p0 / 4 + 1);
    }
    auto [it, added] = req_index.emplace(tp[t], int64_t(reqs.size()));
    if (added) {
      reqs.push_back(tp[t]);
      top_group.push_back(0);
    }
    top_group[size_t(it->second)] = std::max(top_group[size_t(it->second)], top);
  }
  // Only the groups that some query selects are packed (at long contexts, a chunk's queries select a part of them):
  // slot[r][group] is the group's index in the packed buffers of request r, ids[r] the groups by index.
  const int64_t R = int64_t(reqs.size()), gsize = 4 * D;
  std::vector<std::vector<int32_t>> slot(static_cast<size_t>(R)), ids(static_cast<size_t>(R));
  for (int64_t r = 0; r < R; ++r) slot[size_t(r)].assign(size_t(top_group[size_t(r)]), 0);
  for (int64_t t = 0; t < n; ++t) {
    int32_t* sl = slot[size_t(req_index.at(tp[t]))].data();
    const int32_t* rows = sp + t * W;
    for (int64_t j = 0; j < cp[t]; j += 4) sl[rows[j] / 4] = 1;
  }
  std::vector<int64_t> groups(static_cast<size_t>(R));
  for (int64_t r = 0; r < R; ++r) {
    auto& sl = slot[size_t(r)];
    for (size_t g = 0; g < sl.size(); ++g)
      if (sl[g]) {
        sl[g] = int32_t(ids[size_t(r)].size());
        ids[size_t(r)].push_back(int32_t(g));
      }
    groups[size_t(r)] = int64_t(ids[size_t(r)].size());
  }
  if (static const bool debug = std::getenv("FRAME_QWEN4_DEBUG_TIMING") != nullptr; debug) {
    static std::atomic<int64_t> calls{0};
    if (++calls % 10 == 0)
      fprintf(stderr, "qsa_attention_mmla: %lld queries packed %lld of %lld groups (%.0f MiB)\n", (long long)n,
              (long long)groups[0], (long long)top_group[0], double(2 * groups[0] * gsize * 2) / 1048576.);
  }
  // One KV head at a time (at long contexts, the queries of a chunk select nearly all groups, so the packed copy is
  // about the whole context: ~128 MiB per head at 131072 tokens).
  for (int64_t hh = 0; hh < Hkv; ++hh) {
    // Per request: keys [groups][2 pairs][D / 4][8], values [groups][D / 8][4 pairs of dims][8] (bf16) of head hh.
    // A group's values are contiguous (2 KiB): with the groups inside the blocks of 8 dims, each 64 bytes that a query
    // read at a long context were on another page (2304 queries x 512 of 30925 random groups: 847 ms, with
    // contiguous groups, blocks of kVBlock groups and prefetches 426 ms; of 3924 groups 354 -> 215 ms).
    std::vector<PackBuffer> kk(static_cast<size_t>(R)), vv(static_cast<size_t>(R));
    for (int64_t r = 0; r < R; ++r) {
      // The groups of a verification step (~1-2 MiB each for the keys and the values) in memory kept between the calls:
      // the page faults of new memory took about as long as the attention (1-5 rows: 12-13 -> 7.4 ms for ten layers)
      static std::unique_ptr<uint16_t[]> kept;
      const size_t size = size_t(groups[size_t(r)] * gsize);
      uint16_t* small = nullptr;
      if (R == 1 && size <= kSmallPack) {
        if (!kept) kept.reset(new uint16_t[2 * kSmallPack]);
        small = kept.get();
      }
      kk[size_t(r)].resize(size, small);
      vv[size_t(r)].resize(size, small ? small + kSmallPack : nullptr);
    }
    std::vector<std::pair<int64_t, int64_t>> work;  // (request, packed group)
    for (int64_t r = 0; r < R; ++r)
      for (int64_t g = 0; g < groups[size_t(r)]; ++g) work.emplace_back(r, g);
    for_blocks(int64_t(work.size() + 63) / 64, [&](int64_t b) {
      // NVFP4 rows decoded to bf16 here (exact)
      alignas(16) uint16_t dec[8][512];
      for (size_t w = size_t(b * 64); w < std::min(work.size(), size_t(b * 64 + 64)); ++w) {
        const auto [r, g] = work[w];
        const int32_t* table = btp + int64_t(reqs[size_t(r)]) * maxb;
        const int64_t ng = groups[size_t(r)], first = int64_t(ids[size_t(r)][size_t(g)]) * 4;
        for (int64_t h = hh; h <= hh; ++h) {
          const uint16_t* krow[4];
          const uint16_t* vrow[4];
          for (int64_t i = 0; i < 4; ++i) {
            const int64_t pos = first + i, blk = table[pos / bs];
            const T* kr = kp + blk * ks0 + (pos % bs) * ks1 + h * ks2;
            const T* vr = vp + blk * vs0 + (pos % bs) * vs1 + h * vs2;
            if constexpr (std::is_same_v<T, uint8_t>) {
              nv_row_bf16(kr, D, dec[i]);
              nv_row_bf16(vr, D, dec[4 + i]);
              krow[i] = dec[i], vrow[i] = dec[4 + i];
            } else {
              krow[i] = kr, vrow[i] = vr;
            }
          }
          uint16_t* kd = kk[size_t(r)].data() + ((h - hh) * ng + g) * gsize;
          for (int64_t pair = 0; pair < 2; ++pair)
            for (int64_t d = 0; d < D; d += 4) {
              uint16_t* dst = kd + pair * 2 * D + d * 2;
              vst1_u16(dst, vld1_u16(krow[2 * pair] + d));
              vst1_u16(dst + 4, vld1_u16(krow[2 * pair + 1] + d));
            }
          for (int64_t db = 0; db < D / 8; ++db) {
            // 4 tokens x 8 dims -> per pair of dims (d, d + 1): the 4 tokens' d, then their d + 1
            const uint32x4_t a = vreinterpretq_u32_u16(vld1q_u16(vrow[0] + db * 8));
            const uint32x4_t b = vreinterpretq_u32_u16(vld1q_u16(vrow[1] + db * 8));
            const uint32x4_t c = vreinterpretq_u32_u16(vld1q_u16(vrow[2] + db * 8));
            const uint32x4_t e = vreinterpretq_u32_u16(vld1q_u16(vrow[3] + db * 8));
            // 4 x 4 transpose of the 32-bit pairs: t[p] = (token 0..3 of dims 2p, 2p + 1)
            const uint32x4_t ab0 = vtrn1q_u32(a, b), ab1 = vtrn2q_u32(a, b);
            const uint32x4_t ce0 = vtrn1q_u32(c, e), ce1 = vtrn2q_u32(c, e);
            const uint16x8_t t0 = vreinterpretq_u16_u64(
                vtrn1q_u64(vreinterpretq_u64_u32(ab0), vreinterpretq_u64_u32(ce0)));
            const uint16x8_t t1 = vreinterpretq_u16_u64(
                vtrn1q_u64(vreinterpretq_u64_u32(ab1), vreinterpretq_u64_u32(ce1)));
            const uint16x8_t t2 = vreinterpretq_u16_u64(
                vtrn2q_u64(vreinterpretq_u64_u32(ab0), vreinterpretq_u64_u32(ce0)));
            const uint16x8_t t3 = vreinterpretq_u16_u64(
                vtrn2q_u64(vreinterpretq_u64_u32(ab1), vreinterpretq_u64_u32(ce1)));
            // (t0 d, t0 d+1, t1 d, t1 d+1, ...) -> (t0 d, t1 d, t2 d, t3 d, t0 d+1, ...)
            uint16_t* vd = vv[size_t(r)].data() + ((h - hh) * ng + g) * gsize + db * 32;
            const uint16x8_t ts[4] = {t0, t1, t2, t3};
            for (int p = 0; p < 4; ++p) vst1q_u16(vd + p * 8, vcombine_u16(vuzp1_u16(vget_low_u16(ts[p]), vget_high_u16(ts[p])),
                                                                           vuzp2_u16(vget_low_u16(ts[p]), vget_high_u16(ts[p]))));
          }
        }
      }
    });

    using Vec = at::vec::Vectorized<float>;
    static_assert(32 % Vec::size() == 0);
    const int64_t D4 = D / 4;
    // Groups prefetched ahead of the keys' loop (1 and 4 were the same), and the groups per block of the values' loop
    // (8 and 16: 4-8 % slower at long contexts). No prefetches for a copy that fits in the caches (6 % slower).
    constexpr int64_t kAhead = 2, kVBlock = 4, kPrefetchGroups = 2048;
    const bool far = *std::max_element(groups.begin(), groups.end()) > kPrefetchGroups;
    const auto prefetch_group = [&](const uint16_t* p) {
      if (far)
        for (int64_t i = 0; i < gsize; i += 32) __builtin_prefetch(p + i, 0, 3);
    };
    for_blocks(n, [&](int64_t item) {
      const int64_t t = item, h = hh, m = cp[t];
      float* out = op + (t * Hq + h * G) * D;
      if (m == 0) {
        std::fill(out, out + G * D, 0.f);
        return;
      }
      const int64_t r = req_index.at(tp[t]), ng = groups[size_t(r)], nq = (m + 3) / 4;
      const int32_t* sl = slot[size_t(r)].data();
      const int32_t* rows = sp + t * W;
      const uint16_t* kbase = kk[size_t(r)].data();
      const uint16_t* vbase = vv[size_t(r)].data();
      thread_local std::vector<uint16_t> q2, pb;
      thread_local std::vector<float> s, pv;
      // The queries as 4 pairs of heads, 4 dims of each interleaved
      q2.resize(size_t(4 * D4 * 8));
      const float* qh = qp + (t * Hq + h * G) * D;
      for (int64_t gp = 0; gp < 4; ++gp)
        for (int64_t d4 = 0; d4 < D4; ++d4) {
          const bfloat16x4_t lo = vcvt_bf16_f32(vld1q_f32(qh + 2 * gp * D + 4 * d4));
          const bfloat16x4_t hi = vcvt_bf16_f32(vld1q_f32(qh + (2 * gp + 1) * D + 4 * d4));
          vst1q_u16(q2.data() + (gp * D4 + d4) * 8, vreinterpretq_u16_bf16(vcombine_bf16(lo, hi)));
        }
      // Scores [groups][4 pairs of heads][2 heads][4 tokens]
      s.resize(size_t(nq * 32));
      for (int64_t j = 0; j < nq; ++j) {
        const uint16_t* kb = kbase + int64_t(sl[rows[4 * j] / 4]) * gsize;
        if (j + kAhead < nq) prefetch_group(kbase + int64_t(sl[rows[4 * (j + kAhead)] / 4]) * gsize);
        float32x4_t acc[4][2];
        for (auto& a : acc) a[0] = a[1] = vdupq_n_f32(0.f);
        for (int64_t d4 = 0; d4 < D4; ++d4) {
          const bfloat16x8_t b0 = bf16x8(kb + d4 * 8), b1 = bf16x8(kb + 2 * D + d4 * 8);
          for (int gp = 0; gp < 4; ++gp) {
            const bfloat16x8_t a = bf16x8(q2.data() + (gp * D4 + d4) * 8);
            acc[gp][0] = vbfmmlaq_f32(acc[gp][0], a, b0);
            acc[gp][1] = vbfmmlaq_f32(acc[gp][1], a, b1);
          }
        }
        // acc[gp][pair] = (h0 t0, h0 t1, h1 t0, h1 t1) of the pair's tokens
        for (int gp = 0; gp < 4; ++gp) {
          const float64x2_t x = vreinterpretq_f64_f32(acc[gp][0]), y = vreinterpretq_f64_f32(acc[gp][1]);
          vst1q_f32(s.data() + j * 32 + gp * 8, vmulq_n_f32(vreinterpretq_f32_f64(vzip1q_f64(x, y)), sc));
          vst1q_f32(s.data() + j * 32 + gp * 8 + 4, vmulq_n_f32(vreinterpretq_f32_f64(vzip2q_f64(x, y)), sc));
        }
      }
      const int64_t valid = m - 4 * (nq - 1);  // tokens of the last group
      float* last = s.data() + (nq - 1) * 32;
      for (int64_t g = 0; g < 8; ++g)
        for (int64_t i = valid; i < 4; ++i) last[g * 4 + i] = -INFINITY;
      // Softmax: the maximum per head, then the probabilities in bf16 (their sum from the rounded values)
      float32x4_t mx[8];
      for (auto& v : mx) v = vdupq_n_f32(-INFINITY);
      for (int64_t j = 0; j < nq; ++j)
        for (int g = 0; g < 8; ++g) mx[g] = vmaxq_f32(mx[g], vld1q_f32(s.data() + j * 32 + g * 4));
      alignas(16) float mxs[32];
      for (int g = 0; g < 8; ++g) vst1q_f32(mxs + g * 4, vdupq_n_f32(vmaxvq_f32(mx[g])));
      alignas(16) float sums[32] = {};
      pb.resize(size_t(nq * 32));
      for (int64_t j = 0; j < nq; ++j) {
        float* sj = s.data() + j * 32;
        for (int64_t o = 0; o < 32; o += Vec::size()) (Vec::loadu(sj + o) - Vec::loadu(mxs + o)).exp_u20().store(sj + o);
        if (j == nq - 1)
          for (int64_t g = 0; g < 8; ++g)
            for (int64_t i = valid; i < 4; ++i) sj[g * 4 + i] = 0.f;
        for (int o = 0; o < 32; o += 8) {
          const bfloat16x8_t p = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(sj + o)), vld1q_f32(sj + o + 4));
          vst1q_u16(pb.data() + j * 32 + o, vreinterpretq_u16_bf16(p));
          vst1q_f32(sums + o, vaddq_f32(vld1q_f32(sums + o), vcvtq_low_f32_bf16(p)));
          vst1q_f32(sums + o + 4, vaddq_f32(vld1q_f32(sums + o + 4), vcvtq_high_f32_bf16(p)));
        }
      }
      float inv[8];
      for (int g = 0; g < 8; ++g) inv[g] = 1.f / vaddvq_f32(vld1q_f32(sums + g * 4));
      // P V per block of 8 dims: 4 pairs of heads x 4 pairs of dims in registers, over blocks of kVBlock groups (whose
      // values stay in L1 for all dims); the sums of the 8 dims between the blocks in pv
      pv.assign(size_t(D / 8 * 64), 0.f);
      for (int64_t jb = 0; jb < nq; jb += kVBlock) {
        const int64_t je = std::min(nq, jb + kVBlock);
        const uint16_t* vg[kVBlock];
        for (int64_t j = jb; j < je; ++j) vg[j - jb] = vbase + int64_t(sl[rows[4 * j] / 4]) * gsize;
        for (int64_t j = je; j < std::min(nq, je + kVBlock); ++j)
          prefetch_group(vbase + int64_t(sl[rows[4 * j] / 4]) * gsize);
        for (int64_t db = 0; db < D / 8; ++db) {
          float* sv = pv.data() + db * 64;
          float32x4_t acc[4][4];
          for (int gp = 0; gp < 4; ++gp)
            for (int p = 0; p < 4; ++p) acc[gp][p] = vld1q_f32(sv + (gp * 4 + p) * 4);
          for (int64_t j = jb; j < je; ++j) {
            const uint16_t* v = vg[j - jb] + db * 32;
            const bfloat16x8_t b0 = bf16x8(v), b1 = bf16x8(v + 8), b2 = bf16x8(v + 16), b3 = bf16x8(v + 24);
            for (int gp = 0; gp < 4; ++gp) {
              const bfloat16x8_t a = bf16x8(pb.data() + j * 32 + gp * 8);
              acc[gp][0] = vbfmmlaq_f32(acc[gp][0], a, b0);
              acc[gp][1] = vbfmmlaq_f32(acc[gp][1], a, b1);
              acc[gp][2] = vbfmmlaq_f32(acc[gp][2], a, b2);
              acc[gp][3] = vbfmmlaq_f32(acc[gp][3], a, b3);
            }
          }
          for (int gp = 0; gp < 4; ++gp)
            for (int p = 0; p < 4; ++p) vst1q_f32(sv + (gp * 4 + p) * 4, acc[gp][p]);
        }
      }
      for (int64_t db = 0; db < D / 8; ++db) {
        float32x4_t acc[4][4];
        for (int gp = 0; gp < 4; ++gp)
          for (int p = 0; p < 4; ++p) acc[gp][p] = vld1q_f32(pv.data() + db * 64 + (gp * 4 + p) * 4);
        // acc[gp][p] = (h0 d, h0 d+1, h1 d, h1 d+1) for the dims d = db * 8 + 2p
        for (int gp = 0; gp < 4; ++gp) {
          float* o0 = out + (2 * gp) * D + db * 8;
          float* o1 = o0 + D;
          vst1q_f32(o0, vmulq_n_f32(vcombine_f32(vget_low_f32(acc[gp][0]), vget_low_f32(acc[gp][1])), inv[2 * gp]));
          vst1q_f32(o0 + 4, vmulq_n_f32(vcombine_f32(vget_low_f32(acc[gp][2]), vget_low_f32(acc[gp][3])), inv[2 * gp]));
          vst1q_f32(o1, vmulq_n_f32(vcombine_f32(vget_high_f32(acc[gp][0]), vget_high_f32(acc[gp][1])), inv[2 * gp + 1]));
          vst1q_f32(o1 + 4,
                    vmulq_n_f32(vcombine_f32(vget_high_f32(acc[gp][2]), vget_high_f32(acc[gp][3])), inv[2 * gp + 1]));
        }
      }
    });
  }
  return true;
}

// Sparse attention of QSA: each query row t attends to the tokens selected[t, :count[t]] (positions in its request,
// any order) of the paged K/V cache, all query heads of a KV head together. With few rows (decoding), the selected
// tokens of a row are split into chunks for the threads, whose partial softmaxes are merged.
// q [n, Hq, D] float32; key_cache, value_cache [blocks, block_size, Hkv, D] bf16 (strided views of vLLM's cache), or
// [blocks, block_size, Hkv, D / 2 + D / 16] uint8 NVFP4 rows (decoded exactly: in the BFMMLA kernel to bf16 when
// packed, in attend_chunk to float32 per row);
// block_table [requests, max_blocks] int32; token_to_req [n] int32; selected [n, W] int32; count [n] int32.
// Returns [n, Hq, D] float32.
// T: the cache's element, uint16_t (bf16) or uint8_t (NVFP4 rows of D / 2 + D / 16 bytes).
template <typename T>
at::Tensor qsa_attention_t(const at::Tensor& q, const at::Tensor& key_cache, const at::Tensor& value_cache,
                           const at::Tensor& block_table, const at::Tensor& token_to_req, const at::Tensor& selected,
                           const at::Tensor& count, double scale) {
  TORCH_CHECK(key_cache.stride(3) == 1 && value_cache.stride(3) == 1 && q.size(2) % 8 == 0);
  const at::Tensor qc = q.contiguous(), bt = block_table.contiguous(), ttr = token_to_req.contiguous(),
                   sel = selected.contiguous(), cnt = count.contiguous();
  const int64_t n = q.size(0), Hq = q.size(1), D = q.size(2), bs = key_cache.size(1), Hkv = key_cache.size(2);
  const int64_t G = Hq / Hkv, W = sel.size(1), maxb = bt.size(1);
  const int64_t ks0 = key_cache.stride(0), ks1 = key_cache.stride(1), ks2 = key_cache.stride(2);
  const int64_t vs0 = value_cache.stride(0), vs1 = value_cache.stride(1), vs2 = value_cache.stride(2);
  const auto* kp = reinterpret_cast<const T*>(key_cache.const_data_ptr());
  const auto* vp = reinterpret_cast<const T*>(value_cache.const_data_ptr());
  at::Tensor out = at::empty({n, Hq, D}, q.options());
  const float* qp = qc.const_data_ptr<float>();
  float* op = out.data_ptr<float>();
  const int32_t* btp = bt.const_data_ptr<int32_t>();
  const int32_t* tp = ttr.const_data_ptr<int32_t>();
  const int32_t* sp = sel.const_data_ptr<int32_t>();
  const int32_t* cp = cnt.const_data_ptr<int32_t>();
  const float sc = float(scale);
  if (n >= qsa_mmla_min_rows() && qsa_mmla_on() &&
      qsa_attention_mmla(qp, kp, ks0, ks1, ks2, vp, vs0, vs1, vs2, btp, maxb, bs, tp, sp, W, cp, n, Hq, Hkv, D, sc, op))
    return out;
  // Chunks per row: enough work items for 4 per thread
  const int64_t threads = at::get_num_threads();
  const int64_t chunks = n * Hkv >= 4 * threads ? 1 : std::max<int64_t>(1, (4 * threads + n * Hkv - 1) / (n * Hkv));
  const int64_t items = n * Hkv * chunks;
  std::vector<float> pmax(size_t(items * G)), psum(size_t(items * G)), pacc(size_t(items * G * D));
  at::parallel_for(0, items, 1, [&](int64_t a, int64_t b) {
    std::vector<float> s;
    for (int64_t i = a; i < b; ++i) {
      const int64_t c = i % chunks, th = i / chunks, t = th / Hkv, h = th % Hkv, m = cp[t];
      const int64_t step = (m + chunks - 1) / chunks, j0 = std::min(m, c * step), j1 = std::min(m, j0 + step);
      float* mx = pmax.data() + i * G;
      float* sum = psum.data() + i * G;
      float* acc = pacc.data() + i * G * D;
      if (j0 == j1) {
        std::fill(mx, mx + G, -INFINITY);
        std::fill(sum, sum + G, 0.f);
        std::fill(acc, acc + G * D, 0.f);
        continue;
      }
      attend_chunk(qp + (t * Hq + h * G) * D, G, D, sp + t * W, j0, j1, btp + int64_t(tp[t]) * maxb, bs,
                   kp + h * ks2, ks0, ks1, vp + h * vs2, vs0, vs1, sc, mx, sum, acc, s);
    }
  });
  at::parallel_for(0, n * Hkv, 1, [&](int64_t a, int64_t b) {
    for (int64_t th = a; th < b; ++th) {
      const int64_t t = th / Hkv, h = th % Hkv;
      for (int64_t g = 0; g < G; ++g) {
        float x = -INFINITY;
        for (int64_t c = 0; c < chunks; ++c) x = std::max(x, pmax[(th * chunks + c) * G + g]);
        float total = 0.f;
        float* o = op + (t * Hq + h * G + g) * D;
        std::fill(o, o + D, 0.f);
        for (int64_t c = 0; c < chunks; ++c) {
          const int64_t i = th * chunks + c;
          if (psum[i * G + g] == 0.f) continue;
          const float w = std::exp(pmax[i * G + g] - x);
          total += w * psum[i * G + g];
          const float* ac = pacc.data() + (i * G + g) * D;
          for (int64_t d = 0; d < D; ++d) o[d] += w * ac[d];
        }
        const float inv = 1.f / total;
        for (int64_t d = 0; d < D; ++d) o[d] *= inv;
      }
    }
  });
  return out;
}

at::Tensor qsa_attention(const at::Tensor& q, const at::Tensor& key_cache, const at::Tensor& value_cache,
                         const at::Tensor& block_table, const at::Tensor& token_to_req, const at::Tensor& selected,
                         const at::Tensor& count, double scale) {
  OpTimer timer("qsa_attention", q.size(0));
  TORCH_CHECK(q.scalar_type() == at::kFloat && key_cache.scalar_type() == value_cache.scalar_type());
  if (key_cache.scalar_type() == at::kByte) {
    const int64_t D = q.size(2);
    TORCH_CHECK(D % 16 == 0 && key_cache.size(3) == D / 2 + D / 16 && value_cache.size(3) == D / 2 + D / 16,
                "qsa_attention: NVFP4 rows of D / 2 + D / 16 bytes");
    return qsa_attention_t<uint8_t>(q, key_cache, value_cache, block_table, token_to_req, selected, count, scale);
  }
  TORCH_CHECK(key_cache.scalar_type() == at::kBFloat16, "qsa_attention: a bf16 or NVFP4 K/V cache");
  return qsa_attention_t<uint16_t>(q, key_cache, value_cache, block_table, token_to_req, selected, count, scale);
}


// C (M x N) = (accumulate ? C : 0) + alpha * A (M x K) B (K x N), float32, row-major with leading dimensions; M a
// multiple of 4, N of 16, K of 4. Tiles of 4 x 16 outputs in registers, 4 values of a row of A per load.
// tri 1: only the tiles of columns that meet the lower triangle (j <= i + 3), for a C of which only that is used;
// tri 2: A lower triangular (zero above the diagonal), so the rows i..i+3 need only k < i + 4.
void gemm_f32(int64_t M, int64_t N, int64_t K, const float* A, int64_t lda, const float* B, int64_t ldb, float* C,
              int64_t ldc, float alpha, bool accumulate, int tri = 0) {
  for (int64_t i = 0; i < M; i += 4) {
    const int64_t jend = tri == 1 ? std::min(N, (i + 4 + 15) / 16 * 16) : N, kend = tri == 2 ? std::min(K, i + 4) : K;
    for (int64_t j = 0; j < jend; j += 16) {
      float32x4_t acc[4][4];
      for (auto& r : acc) r[0] = r[1] = r[2] = r[3] = vdupq_n_f32(0.f);
      for (int64_t k = 0; k < kend; k += 4) {
        float32x4_t a[4];
        for (int r = 0; r < 4; ++r) a[r] = vld1q_f32(A + (i + r) * lda + k);
        for (int kk = 0; kk < 4; ++kk) {
          const float* b = B + (k + kk) * ldb + j;
          const float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4), b2 = vld1q_f32(b + 8), b3 = vld1q_f32(b + 12);
          for (int r = 0; r < 4; ++r) {
            const float32x4_t ar = a[r];
            switch (kk) {  // the lane must be a constant
              case 0:
                acc[r][0] = vfmaq_laneq_f32(acc[r][0], b0, ar, 0), acc[r][1] = vfmaq_laneq_f32(acc[r][1], b1, ar, 0);
                acc[r][2] = vfmaq_laneq_f32(acc[r][2], b2, ar, 0), acc[r][3] = vfmaq_laneq_f32(acc[r][3], b3, ar, 0);
                break;
              case 1:
                acc[r][0] = vfmaq_laneq_f32(acc[r][0], b0, ar, 1), acc[r][1] = vfmaq_laneq_f32(acc[r][1], b1, ar, 1);
                acc[r][2] = vfmaq_laneq_f32(acc[r][2], b2, ar, 1), acc[r][3] = vfmaq_laneq_f32(acc[r][3], b3, ar, 1);
                break;
              case 2:
                acc[r][0] = vfmaq_laneq_f32(acc[r][0], b0, ar, 2), acc[r][1] = vfmaq_laneq_f32(acc[r][1], b1, ar, 2);
                acc[r][2] = vfmaq_laneq_f32(acc[r][2], b2, ar, 2), acc[r][3] = vfmaq_laneq_f32(acc[r][3], b3, ar, 2);
                break;
              default:
                acc[r][0] = vfmaq_laneq_f32(acc[r][0], b0, ar, 3), acc[r][1] = vfmaq_laneq_f32(acc[r][1], b1, ar, 3);
                acc[r][2] = vfmaq_laneq_f32(acc[r][2], b2, ar, 3), acc[r][3] = vfmaq_laneq_f32(acc[r][3], b3, ar, 3);
            }
          }
        }
      }
      for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
          float* cp = C + (i + r) * ldc + j + 4 * c;
          const float32x4_t v = vmulq_n_f32(acc[r][c], alpha);
          vst1q_f32(cp, accumulate ? vaddq_f32(vld1q_f32(cp), v) : v);
        }
    }
  }
}

// BF16 operands for BFMMLA (2 x 4 by 4 x 2 per instruction, float32 sums), packed in blocks of 8 rows (A) or 8 columns
// (B): A [M/8][K/4][4 row pairs][2 rows x 4 k], B [N/8][K/4][4 column pairs][2 columns x 4 k]. M, N, K multiples of 8.
void pack_a_bf16(const float* A, int64_t lda, int64_t M, int64_t K, uint16_t* out) {
  for (int64_t i = 0; i < M; i += 8)
    for (int64_t k = 0; k < K; k += 4)
      for (int64_t p = 0; p < 4; ++p, out += 8) {
        const float* a = A + (i + 2 * p) * lda + k;
        vst1q_u16(out, vreinterpretq_u16_bf16(vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(a)), vld1q_f32(a + lda))));
      }
}

void pack_b_bf16(const float* B, int64_t ldb, int64_t K, int64_t N, uint16_t* out) {
  for (int64_t j = 0; j < N; j += 8)
    for (int64_t k = 0; k < K; k += 4) {
      for (int64_t h = 0; h < 8; h += 4) {  // 4 x 4 blocks transposed: the columns j + h .. j + h + 3 as 4 k each
        const float* b = B + k * ldb + j + h;
        const float32x4_t r0 = vld1q_f32(b), r1 = vld1q_f32(b + ldb), r2 = vld1q_f32(b + 2 * ldb),
                          r3 = vld1q_f32(b + 3 * ldb);
        const float32x4_t t01l = vtrn1q_f32(r0, r1), t01h = vtrn2q_f32(r0, r1), t23l = vtrn1q_f32(r2, r3),
                          t23h = vtrn2q_f32(r2, r3);
        const float32x4_t c0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01l), vreinterpretq_f64_f32(t23l)));
        const float32x4_t c1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01h), vreinterpretq_f64_f32(t23h)));
        const float32x4_t c2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01l), vreinterpretq_f64_f32(t23l)));
        const float32x4_t c3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01h), vreinterpretq_f64_f32(t23h)));
        vst1q_u16(out, vreinterpretq_u16_bf16(vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(c0), c1)));
        vst1q_u16(out + 8, vreinterpretq_u16_bf16(vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(c2), c3)));
        out += 16;
      }
    }
}

// C (M x N, float32) = (accumulate ? cscale C : 0) + alpha * A B from the packed operands; tri 1: only the column blocks
// that meet the lower triangle (j <= i + 7); tri 2: A lower triangular, so the
// rows i..i+7 need only k < i + 8.
void gemm_bf16(int64_t M, int64_t N, int64_t K, const uint16_t* pa, const uint16_t* pb, float* C, int64_t ldc,
               float alpha, bool accumulate, int tri = 0, float cscale = 1.f) {
  for (int64_t i = 0; i < M; i += 8) {
    const int64_t kend = tri == 2 ? std::min(K, i + 8) : K, jend = tri == 1 ? std::min(N, i + 8) : N;
    const uint16_t* ai = pa + i * K;
    for (int64_t j = 0; j < jend; j += 8) {
      const uint16_t* bj = pb + j * K;
      float32x4_t acc[4][4];
      for (auto& r : acc) r[0] = r[1] = r[2] = r[3] = vdupq_n_f32(0.f);
      for (int64_t k = 0; k < kend; k += 4) {
        const uint16_t* a = ai + k * 8;
        const uint16_t* b = bj + k * 8;
        bfloat16x8_t av[4], bv[4];
        for (int p = 0; p < 4; ++p) av[p] = bf16x8(a + 8 * p), bv[p] = bf16x8(b + 8 * p);
        for (int p = 0; p < 4; ++p)
          for (int c = 0; c < 4; ++c) acc[p][c] = vbfmmlaq_f32(acc[p][c], av[p], bv[c]);
      }
      for (int p = 0; p < 4; ++p) {
        float* r0 = C + (i + 2 * p) * ldc + j;
        float* r1 = r0 + ldc;
        for (int c = 0; c < 4; c += 2) {
          const float64x2_t x = vreinterpretq_f64_f32(acc[p][c]), y = vreinterpretq_f64_f32(acc[p][c + 1]);
          float32x4_t lo = vmulq_n_f32(vreinterpretq_f32_f64(vzip1q_f64(x, y)), alpha);
          float32x4_t hi = vmulq_n_f32(vreinterpretq_f32_f64(vzip2q_f64(x, y)), alpha);
          if (accumulate)
            lo = vaddq_f32(vmulq_n_f32(vld1q_f32(r0 + 2 * c), cscale), lo),
            hi = vaddq_f32(vmulq_n_f32(vld1q_f32(r1 + 2 * c), cscale), hi);
          vst1q_f32(r0 + 2 * c, lo), vst1q_f32(r1 + 2 * c, hi);
        }
      }
    }
  }
}

// FRAME_QWEN4_GDN_BF16=0: the float32 products (read at each call)
int gdn_bf16() {
  const char* e = std::getenv("FRAME_QWEN4_GDN_BF16");
  return e ? std::atoi(e) : 1;
}

// The prompt part of a Gated DeltaNet layer (vLLM's chunk_gated_delta_rule_cpu, whose kernel is slow on Arm without
// AMX or AVX-512): the chunked algorithm of transformers' torch_chunk_gated_delta_rule (chunks of 64 tokens; the
// PyTorch version of ../../agx_ai/vllm/frame/qwen4/gdn.py, 108 ms per layer for 1152 tokens, ~40 % of it in copies),
// per value head and sequence on a thread. In float32, except (FRAME_QWEN4_GDN_BF16, default 1) the products with the
// state and of the output with BF16 operands and float32 sums (BFMMLA, as fla's chunked kernels on vLLM's GPU
// backends; 2.6x faster in all) for more than 8 tokens; 2: also q k^T and k k^T; 0: none. q, k [T, Hk, Dk] and v [T, Hv, Dv] bf16 (Dk = Dv = 128); g, beta
// [T, Hv] float32; cu_seqlens [n + 1] int64; state [n, Hv, Dk, Dv] float32, updated in place. Returns [T, Hv, Dv] bf16.
// The gated RMSNorm after the recurrence (vLLM's RMSNormGated with norm_before_gate): each output row x of a head times
// rsqrt(mean(x^2) + eps) * weight * act(z), act = sigmoid or SiLU, on the float32 row while it is in the cache
struct GdnNorm {
  const uint16_t* z = nullptr;  // [T, Hv, D] bf16, rows zst apart
  int64_t zst = 0;
  const float* weight = nullptr;  // [D]
  float eps = 1e-6f;
  bool sigmoid = true;
};

void gdn_prefill_impl(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, const at::Tensor& g,
                      const at::Tensor& beta, const at::Tensor& cu_seqlens, at::Tensor& state, bool l2norm,
                      at::Tensor& out, const GdnNorm* norm) {
  OpTimer timer(norm ? "gdn_prefill_norm" : "gdn_prefill", query.size(0));
  constexpr int64_t C = 64, D = 128;
  TORCH_CHECK(query.scalar_type() == at::kBFloat16 && key.scalar_type() == at::kBFloat16 &&
              value.scalar_type() == at::kBFloat16 && g.scalar_type() == at::kFloat &&
              beta.scalar_type() == at::kFloat && state.scalar_type() == at::kFloat && state.is_contiguous());
  // q, k and v may be views of the rows of one [T, (2 Hk + Hv) D] tensor (rearrange_mixed_qkv of gdn.py): each
  // token's heads must be contiguous, the tokens may be further apart
  auto rows = [](const at::Tensor& t) { return t.stride(2) == 1 && t.stride(1) == t.size(2) ? t : t.contiguous(); };
  const at::Tensor q = rows(query), k = rows(key), v = rows(value), gc = g.contiguous(), bc = beta.contiguous(),
                   cu = cu_seqlens.to(at::kLong).contiguous();
  const int64_t qst = q.stride(0), kst = k.stride(0), vst = v.stride(0);
  const int64_t T = q.size(0), Hk = q.size(1), Hv = v.size(1), S = cu.numel() - 1;
  TORCH_CHECK(q.size(2) == D && k.size(2) == D && v.size(2) == D && Hv % Hk == 0 && state.size(0) == S);
  const int64_t rep = Hv / Hk;
  const auto* qp = reinterpret_cast<const uint16_t*>(q.const_data_ptr());
  const auto* kp = reinterpret_cast<const uint16_t*>(k.const_data_ptr());
  const auto* vp = reinterpret_cast<const uint16_t*>(v.const_data_ptr());
  const float* gp = gc.const_data_ptr<float>();
  const float* bp = bc.const_data_ptr<float>();
  const int64_t* cp = cu.const_data_ptr<int64_t>();
  float* sp = state.data_ptr<float>();
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.numel() == T * Hv * D);
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  const float qscale = 1.f / std::sqrt(float(D));
  const int bf16 = T > 8 ? gdn_bf16() : 0;  // verification steps as before
  for_blocks(S * Hv, [&](int64_t item) {
    const int64_t s = item / Hv, h = item % Hv, hk = h / rep, a = cp[s], b = cp[s + 1];
    float* st = sp + (s * Hv + h) * D * D;  // [Dk, Dv]
    struct Buffers {
      float qd[C * D], kn[C * D], kT[D * C], kdT[D * C], xy[C * 2 * D], qk[C * C], kk[C * C], vnew[C * D], o[C * D];
      float cum[C], beta[C], decay[C], arow[C];
      uint16_t ps[D * D], pv[C * D], pa[D * D], pk[C * D];
    };
    thread_local std::unique_ptr<Buffers> buf;
    if (!buf) buf = std::make_unique<Buffers>();
    Buffers& w = *buf;
    for (int64_t c0 = a; c0 < b; c0 += C) {
      const int64_t L = std::min(C, b - c0);
      // q and k normalized (q scaled), v * beta and k * beta * exp(cum) as the right-hand sides; the padding rows 0
      float total = 0.f;
      for (int64_t i = 0; i < C; ++i) {
        float* qr = w.qd + i * D;
        float* kr = w.kn + i * D;
        float* xr = w.xy + i * 2 * D;
        if (i >= L) {
          std::fill(qr, qr + D, 0.f), std::fill(kr, kr + D, 0.f), std::fill(xr, xr + 2 * D, 0.f);
          w.cum[i] = total, w.beta[i] = 0.f;
          continue;
        }
        const int64_t t = c0 + i;
        total += gp[t * Hv + h];
        w.cum[i] = total;
        w.beta[i] = bp[t * Hv + h];
        const uint16_t* qs = qp + t * qst + hk * D;
        const uint16_t* ks = kp + t * kst + hk * D;
        const uint16_t* vs = vp + t * vst + h * D;
        float32x4_t sq = vdupq_n_f32(0), sk = vdupq_n_f32(0);
        for (int64_t d = 0; d < D; d += 8) {
          float32x4_t lo, hi;
          load_bf16x8(qs + d, lo, hi);
          vst1q_f32(qr + d, lo), vst1q_f32(qr + d + 4, hi);
          sq = vfmaq_f32(vfmaq_f32(sq, lo, lo), hi, hi);
          load_bf16x8(ks + d, lo, hi);
          vst1q_f32(kr + d, lo), vst1q_f32(kr + d + 4, hi);
          sk = vfmaq_f32(vfmaq_f32(sk, lo, lo), hi, hi);
          load_bf16x8(vs + d, lo, hi);
          vst1q_f32(xr + d, vmulq_n_f32(lo, w.beta[i])), vst1q_f32(xr + d + 4, vmulq_n_f32(hi, w.beta[i]));
        }
        const float rq = l2norm ? 1.f / std::sqrt(vaddvq_f32(sq) + 1e-6f) : 1.f;
        const float rk = l2norm ? 1.f / std::sqrt(vaddvq_f32(sk) + 1e-6f) : 1.f;
        for (int64_t d = 0; d < D; ++d) qr[d] *= rq * qscale, kr[d] *= rk;
      }
      float ed[C];
      for (int64_t i = 0; i < C; ++i) {
        const float e = std::exp(w.cum[i]);
        ed[i] = std::exp(total - w.cum[i]);
        float* xr = w.xy + i * 2 * D + D;
        const float* kr = w.kn + i * D;
        for (int64_t d = 0; d < D; d += 4) vst1q_f32(xr + d, vmulq_n_f32(vmulq_n_f32(vld1q_f32(kr + d), w.beta[i]), e));
      }
      // k transposed, and scaled by exp(total - cum) per token, in blocks of 4 x 4
      for (int64_t i = 0; i < C; i += 4) {
        const float32x4_t e4 = vld1q_f32(ed + i);
        for (int64_t d = 0; d < D; d += 4) {
          const float32x4_t r0 = vld1q_f32(w.kn + i * D + d), r1 = vld1q_f32(w.kn + (i + 1) * D + d),
                            r2 = vld1q_f32(w.kn + (i + 2) * D + d), r3 = vld1q_f32(w.kn + (i + 3) * D + d);
          const float32x4_t t01l = vtrn1q_f32(r0, r1), t01h = vtrn2q_f32(r0, r1), t23l = vtrn1q_f32(r2, r3),
                            t23h = vtrn2q_f32(r2, r3);
          const float32x4_t c[4] = {
              vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01l), vreinterpretq_f64_f32(t23l))),
              vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01h), vreinterpretq_f64_f32(t23h))),
              vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01l), vreinterpretq_f64_f32(t23l))),
              vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01h), vreinterpretq_f64_f32(t23h)))};
          for (int r = 0; r < 4; ++r) {
            vst1q_f32(w.kT + (d + r) * C + i, c[r]);
            vst1q_f32(w.kdT + (d + r) * C + i, vmulq_f32(c[r], e4));
          }
        }
      }
      if (bf16 >= 2) {
        // k packed as A is k^T packed as B
        pack_a_bf16(w.kn, D, C, D, w.pk);
        pack_a_bf16(w.qd, D, C, D, w.pa);
        gemm_bf16(C, C, D, w.pa, w.pk, w.qk, C, 1.f, false, 1);
        gemm_bf16(C, C, D, w.pk, w.pk, w.kk, C, 1.f, false, 1);
      } else {
        gemm_f32(C, C, D, w.qd, D, w.kT, C, w.qk, C, 1.f, false, 1);
        gemm_f32(C, C, D, w.kn, D, w.kT, C, w.kk, C, 1.f, false, 1);
      }
      // Forward substitution with the strictly lower A[i][j] = beta_i k_i.k_j exp(cum_i - cum_j): (I + A) [X | Y] =
      // [v beta | k beta exp(cum)]; the decayed q.k (j <= i) for the output
      for (int64_t i = 0; i < C; ++i) {
        float* xi = w.xy + i * 2 * D;
        // exp(cum_i - cum_j) once for both uses (exp4: within 1-2 ulp of std::exp)
        const float32x4_t ci = vdupq_n_f32(w.cum[i]);
        for (int64_t j = 0; j <= i; j += 4) vst1q_f32(w.decay + j, exp4(vsubq_f32(ci, vld1q_f32(w.cum + j))));
        for (int64_t j = 0; j < i; ++j) w.arow[j] = w.beta[i] * w.kk[i * C + j] * w.decay[j];
        // 64 columns of row i in registers over all j (the same order of operations as one column at a time)
        for (int64_t d0 = 0; d0 < 2 * D; d0 += 64) {
          float32x4_t x[16];
          for (int r = 0; r < 16; ++r) x[r] = vld1q_f32(xi + d0 + 4 * r);
          for (int64_t j = 0; j < i; ++j) {
            const float* xj = w.xy + j * 2 * D + d0;
            const float aij = w.arow[j];
            for (int r = 0; r < 16; ++r) x[r] = vfmsq_n_f32(x[r], vld1q_f32(xj + 4 * r), aij);
          }
          for (int r = 0; r < 16; ++r) vst1q_f32(xi + d0 + 4 * r, x[r]);
        }
        for (int64_t j = 0; j < C; ++j) w.qk[i * C + j] = j <= i ? w.qk[i * C + j] * w.decay[j] : 0.f;
        const float e = std::exp(w.cum[i]);
        for (int64_t d = 0; d < D; ++d) w.qd[i * D + d] *= e;
      }
      // v_new = X - Y S; out = (q exp(cum)) S + intra v_new; S = S exp(cum_last) + (k exp(cum_last - cum))^T v_new
      for (int64_t i = 0; i < C; ++i) std::memcpy(w.vnew + i * D, w.xy + i * 2 * D, D * sizeof(float));
      const float decay = std::exp(total);
      if (bf16) {
        // BF16 operands, float32 sums and state (as fla's chunked kernels of vLLM's GPU backends)
        pack_b_bf16(st, D, D, D, w.ps);
        pack_a_bf16(w.xy + D, 2 * D, C, D, w.pa);
        gemm_bf16(C, D, D, w.pa, w.ps, w.vnew, D, -1.f, true);
        pack_a_bf16(w.qd, D, C, D, w.pa);
        gemm_bf16(C, D, D, w.pa, w.ps, w.o, D, 1.f, false);
        pack_b_bf16(w.vnew, D, C, D, w.pv);
        pack_a_bf16(w.qk, C, C, C, w.pa);
        gemm_bf16(C, D, C, w.pa, w.pv, w.o, D, 1.f, true, 2);
        pack_a_bf16(w.kdT, C, D, C, w.pa);
        gemm_bf16(D, D, C, w.pa, w.pv, st, D, 1.f, true, 0, decay);  // S exp(cum_last) + ...
      } else {
        gemm_f32(C, D, D, w.xy + D, 2 * D, st, D, w.vnew, D, -1.f, true);
        gemm_f32(C, D, D, w.qd, D, st, D, w.o, D, 1.f, false);
        gemm_f32(C, D, C, w.qk, C, w.vnew, D, w.o, D, 1.f, true, 2);
        for (int64_t i = 0; i < D * D; i += 4) vst1q_f32(st + i, vmulq_n_f32(vld1q_f32(st + i), decay));
        gemm_f32(D, D, C, w.kdT, C, w.vnew, D, st, D, 1.f, true);
      }
      for (int64_t i = 0; i < L; ++i) {
        uint16_t* dst = op + ((c0 + i) * Hv + h) * D;
        float* src = w.o + i * D;
        if (norm) {
          float32x4_t ss = vdupq_n_f32(0);
          for (int64_t d = 0; d < D; d += 4) {
            const float32x4_t x = vld1q_f32(src + d);
            ss = vfmaq_f32(ss, x, x);
          }
          const float r = 1.f / std::sqrt(vaddvq_f32(ss) / float(D) + norm->eps);
          const uint16_t* zr = norm->z + (c0 + i) * norm->zst + h * D;
          const float32x4_t one = vdupq_n_f32(1.f);
          for (int64_t d = 0; d < D; d += 8) {
            float32x4_t zl, zh;
            load_bf16x8(zr + d, zl, zh);
            const float32x4_t al = norm->sigmoid ? vdivq_f32(one, vaddq_f32(one, exp4(vnegq_f32(zl))))
                                                 : vdivq_f32(zl, vaddq_f32(one, exp4(vnegq_f32(zl))));
            const float32x4_t ah = norm->sigmoid ? vdivq_f32(one, vaddq_f32(one, exp4(vnegq_f32(zh))))
                                                 : vdivq_f32(zh, vaddq_f32(one, exp4(vnegq_f32(zh))));
            vst1q_f32(src + d, vmulq_f32(vmulq_f32(vmulq_n_f32(vld1q_f32(src + d), r), vld1q_f32(norm->weight + d)), al));
            vst1q_f32(src + d + 4,
                      vmulq_f32(vmulq_f32(vmulq_n_f32(vld1q_f32(src + d + 4), r), vld1q_f32(norm->weight + d + 4)), ah));
          }
        }
        for (int64_t d = 0; d < D; d += 8)
          vst1q_u16(dst + d, vreinterpretq_u16_bf16(
                                 vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(src + d)), vld1q_f32(src + d + 4))));
      }
    }
  });
}

at::Tensor gdn_prefill(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, const at::Tensor& g,
                       const at::Tensor& beta, const at::Tensor& cu_seqlens, at::Tensor& state, bool l2norm) {
  at::Tensor out = at::empty({query.size(0), value.size(1), value.size(2)}, value.options());
  gdn_prefill_impl(query, key, value, g, beta, cu_seqlens, state, l2norm, out, nullptr);
  return out;
}

// gdn_prefill with the gated RMSNorm (GdnNorm), into out [T, Hv, D] (e.g. rows of vLLM's core_attn_out). z [T, Hv, D]
// bf16 with contiguous heads (a view of the input projection's output), weight [D] float32.
void gdn_prefill_norm(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value, const at::Tensor& g,
                      const at::Tensor& beta, const at::Tensor& cu_seqlens, at::Tensor& state, bool l2norm,
                      const at::Tensor& z, const at::Tensor& weight, double eps, bool sigmoid, at::Tensor& out) {
  TORCH_CHECK(z.scalar_type() == at::kBFloat16 && z.dim() == 3 && z.size(0) == query.size(0) &&
              z.size(1) == value.size(1) && z.size(2) == value.size(2) && z.stride(2) == 1 &&
              z.stride(1) == z.size(2));
  const at::Tensor wf = weight.to(at::kFloat).contiguous();
  TORCH_CHECK(wf.numel() == value.size(2));
  GdnNorm norm;
  norm.z = reinterpret_cast<const uint16_t*>(z.const_data_ptr());
  norm.zst = z.stride(0);
  norm.weight = wf.const_data_ptr<float>();
  norm.eps = float(eps);
  norm.sigmoid = sigmoid;
  gdn_prefill_impl(query, key, value, g, beta, cu_seqlens, state, l2norm, out, &norm);
}

// Rows of x quantized to int8 in groups of 32 (as llama.cpp's Q8_0): the scale amax / 127 and the values rounded to
// nearest (even), as std::lrint.
void quantize_q8(const float* xp, int64_t groups, int8_t* xq, float* xs) {
  for (int64_t i = 0; i < groups; ++i) {
    const float* v = xp + i * 32;
    float32x4_t x[8];
    float32x4_t m = vdupq_n_f32(0);
    for (int j = 0; j < 8; ++j) x[j] = vld1q_f32(v + 4 * j), m = vmaxq_f32(m, vabsq_f32(x[j]));
    const float d = vmaxvq_f32(m) / 127.f, inv = d > 0 ? 1.f / d : 0.f;
    xs[i] = d;
    for (int j = 0; j < 8; j += 2) {
      const int16x4_t a = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x[j], inv)));
      const int16x4_t b = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x[j + 1], inv)));
      vst1_s8(xq + i * 32 + 4 * j, vqmovn_s16(vcombine_s16(a, b)));
    }
  }
}

// x [M, K] float32 times int8 weights wq [N, K] with float32 scales ws [N, K / 32] (groups of 32) -> [M, N] float32.
// Up to 8 rows (decoding): the rows of x are quantized to int8 in groups of 32 too (as llama.cpp's Q8_0) and the
// products are SDOT dot products. More rows: the weights are dequantized to BF16 for PyTorch's linear.
at::Tensor matmul_i8(const at::Tensor& x, const at::Tensor& wq, const at::Tensor& ws) {
  const int64_t K = x.size(-1), N = wq.size(0), G = K / 32;
  TORCH_CHECK(K % 32 == 0 && wq.size(1) == K && ws.size(1) == G && wq.scalar_type() == at::kChar);
  if (x.numel() / K > 8) {
    const at::Tensor w = (wq.to(at::kFloat).view({N, G, 32}) * ws.unsqueeze(-1)).view({N, K}).to(at::kBFloat16);
    return at::linear(x.reshape({-1, K}).to(at::kBFloat16), w).to(at::kFloat);
  }
  const at::Tensor xf = x.reshape({-1, K}).to(at::kFloat).contiguous();
  const int64_t M = xf.size(0);
  std::vector<int8_t> xq(size_t(M * K));
  std::vector<float> xs(size_t(M * G));
  const float* xp = xf.const_data_ptr<float>();
  at::parallel_for(0, M * G, 256, [&](int64_t a, int64_t b) {
    quantize_q8(xp + a * 32, b - a, xq.data() + a * 32, xs.data() + a);
  });
  at::Tensor y = at::empty({M, N}, xf.options());
  float* yp = y.data_ptr<float>();
  const auto* wp = wq.const_data_ptr<int8_t>();
  const float* sp = ws.const_data_ptr<float>();
  at::parallel_for(0, N, std::max<int64_t>(1, (1 << 15) / K), [&](int64_t a, int64_t b) {
    for (int64_t n = a; n < b; ++n) {
      const int8_t* wr = wp + n * K;
      const float* sr = sp + n * G;
      for (int64_t m = 0; m < M; ++m) {
        const int8_t* xr = xq.data() + m * K;
        const float* xsr = xs.data() + m * G;
        float32x4_t acc = vdupq_n_f32(0);
        for (int64_t g = 0; g < G; g += 4) {
          int32x4_t d = vdupq_n_s32(0);
          // 4 groups: their sums in the 4 lanes
          int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + g * 32), vld1q_s8(xr + g * 32)),
                                   vld1q_s8(wr + g * 32 + 16), vld1q_s8(xr + g * 32 + 16));
          int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + g * 32 + 32), vld1q_s8(xr + g * 32 + 32)),
                                   vld1q_s8(wr + g * 32 + 48), vld1q_s8(xr + g * 32 + 48));
          int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + g * 32 + 64), vld1q_s8(xr + g * 32 + 64)),
                                   vld1q_s8(wr + g * 32 + 80), vld1q_s8(xr + g * 32 + 80));
          int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + g * 32 + 96), vld1q_s8(xr + g * 32 + 96)),
                                   vld1q_s8(wr + g * 32 + 112), vld1q_s8(xr + g * 32 + 112));
          d = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
          const float32x4_t sc = vmulq_f32(vld1q_f32(sr + g), vld1q_f32(xsr + g));
          acc = vfmaq_f32(acc, vcvtq_f32_s32(d), sc);
        }
        yp[m * N + n] = vaddvq_f32(acc);
      }
    }
  });
  return y;
}

// int8 weights wq [N, K] with float32 scales ws [N, K / 32] dequantized to BF16 [N, K] in one pass (as matmul_i8's
// PyTorch ops round them), for PyTorch's BF16 products.
at::Tensor dequant_i8_bf16(const at::Tensor& wq, const at::Tensor& ws) {
  const int64_t N = wq.size(0), K = wq.size(1), G = K / 32;
  TORCH_CHECK(K % 32 == 0 && ws.size(1) == G && wq.scalar_type() == at::kChar);
  const at::Tensor qc = wq.contiguous(), sc = ws.contiguous();
  at::Tensor w = at::empty({N, K}, at::TensorOptions().dtype(at::kBFloat16));
  const int8_t* qp = qc.const_data_ptr<int8_t>();
  const float* sp = sc.const_data_ptr<float>();
  auto* wp = reinterpret_cast<uint16_t*>(w.data_ptr());
  at::parallel_for(0, N * G, 256, [&](int64_t a, int64_t b) {
    for (int64_t i = a; i < b; ++i) {
      const float32x4_t s = vdupq_n_f32(sp[i]);
      for (int j = 0; j < 32; j += 8) {
        const int16x8_t q = vmovl_s8(vld1_s8(qp + i * 32 + j));
        const float32x4_t lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q))), s);
        const float32x4_t hi = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q))), s);
        vst1q_u16(wp + i * 32 + j, vreinterpretq_u16_bf16(vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(lo), hi)));
      }
    }
  });
  return w;
}

// The mix of a hyper-connection (GatedResidual of common/hyperconnection.py) with its low-rank projections in int8
// (matmul_i8): per stream RMSNorm (Gemma style, 1 + weight), gate = sigmoid(up(silu(down(normed) / hc))), mixed =
// mean over the streams of gate * normed, and the injection weights 2 * sigmoid(normed . inject / hc) (if given).
// x [T, hc * H] bf16; norm_weight [hc * H] bf16; down: rank x hc*H, up: hc*H x rank (int8 and scales); inject
// [hc, hc * H] float32 or empty. Returns mixed [T, H] bf16 and inject weights [T, hc] float32 (empty without inject).
std::tuple<at::Tensor, at::Tensor> hc_mix(const at::Tensor& x, const at::Tensor& norm_weight, const at::Tensor& down_q,
                                          const at::Tensor& down_s, const at::Tensor& up_q, const at::Tensor& up_s,
                                          const at::Tensor& inject, int64_t hc, double eps) {
  OpTimer timer("hc_mix", x.size(0));
  // FRAME_QWEN4_HC_TIMING=n: every n calls of more than 8 rows, the seconds per stage
  static const int64_t hc_timing = [] {
    const char* e = std::getenv("FRAME_QWEN4_HC_TIMING");
    return e ? std::atoll(e) : 0;
  }();
  static double hc_s[8] = {};
  static int64_t hc_calls = 0;
  auto h0 = std::chrono::steady_clock::now();
  auto hstage = [&](int i) {
    if (!hc_timing || x.size(0) <= 8) return;
    const auto now = std::chrono::steady_clock::now();
    hc_s[i] += std::chrono::duration<double>(now - h0).count();
    h0 = now;
  };
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && norm_weight.scalar_type() == at::kBFloat16);
  const at::Tensor xc = x.contiguous();
  const int64_t T = x.size(0), HH = x.size(1), H = HH / hc;
  // In BF16, as the PyTorch version rounds it (oneDNN then takes it as it is in prompts)
  at::Tensor normed = at::empty({T, HH}, x.options());
  const auto* xp = reinterpret_cast<const uint16_t*>(xc.const_data_ptr());
  const auto* wp = reinterpret_cast<const uint16_t*>(norm_weight.contiguous().const_data_ptr());
  auto* np_ = reinterpret_cast<uint16_t*>(normed.data_ptr());
  at::parallel_for(0, T * hc, 1, [&](int64_t a, int64_t b) {
    for (int64_t i = a; i < b; ++i) {
      const uint16_t* xr = xp + i * H;
      uint16_t* nr = np_ + i * H;
      float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
      for (int64_t d = 0; d < H; d += 8) {
        float32x4_t lo, hi;
        load_bf16x8(xr + d, lo, hi);
        s0 = vfmaq_f32(s0, lo, lo);
        s1 = vfmaq_f32(s1, hi, hi);
      }
      const float r = 1.f / std::sqrt(vaddvq_f32(vaddq_f32(s0, s1)) / float(H) + float(eps));
      const uint16_t* w = wp + (i % hc) * H;
      // As the PyTorch version: the normalized value is rounded to the input's dtype (BF16, to nearest even).
      const float32x4_t one = vdupq_n_f32(1.f);
      for (int64_t d = 0; d < H; d += 8) {
        float32x4_t lo, hi, wl, wh;
        load_bf16x8(xr + d, lo, hi);
        load_bf16x8(w + d, wl, wh);
        const bfloat16x8_t b = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vmulq_f32(vmulq_n_f32(lo, r), vaddq_f32(one, wl))),
                                                   vmulq_f32(vmulq_n_f32(hi, r), vaddq_f32(one, wh)));
        vst1q_u16(nr + d, vreinterpretq_u16_bf16(b));
      }
    }
  });
  // up(silu(down(normed) / hc)) [T, hc * H]. For prompts, PyTorch's BF16 products on the dequantized weights, their
  // BF16 outputs used as they are (matmul_i8 converted them to float32 and back, ~4 ms of a 1152-row call); the down
  // projection as W x normed^T, which oneDNN computes faster than normed x W^T (8.1 vs 10.2 ms).
  at::Tensor u;
  const float* up = nullptr;
  const uint16_t* ub = nullptr;
  hstage(0);
  // The injection weights [T, hc]: their dot products (a matmul with 4 outputs is slow in PyTorch)
  auto compute_inject = [&]() -> at::Tensor {
    if (!inject.numel()) return at::empty({0}, x.options().dtype(at::kFloat));
    at::Tensor inj = at::empty({T, hc}, x.options().dtype(at::kFloat));
    const at::Tensor ic = inject.contiguous();
    const float* ip = ic.const_data_ptr<float>();
    float* op = inj.data_ptr<float>();
    at::parallel_for(0, T * hc, 1, [&](int64_t a, int64_t b) {
      for (int64_t i = a; i < b; ++i) {
        const uint16_t* nr = np_ + (i / hc) * HH;
        const float* wr = ip + (i % hc) * HH;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        for (int64_t d = 0; d < HH; d += 8) {
          float32x4_t lo, hi;
          load_bf16x8(nr + d, lo, hi);
          acc0 = vfmaq_f32(acc0, lo, vld1q_f32(wr + d));
          acc1 = vfmaq_f32(acc1, hi, vld1q_f32(wr + d + 4));
        }
        const float v = vaddvq_f32(vaddq_f32(acc0, acc1)) / float(hc);
        op[i] = 2.f / (1.f + std::exp(-v));
      }
    });
    return inj;
  };
  at::Tensor inj;
  // On the GPU if the weights are there (frame_vk's q8_adopt, model.py: FRAME_QWEN4_GPU_HC), the injection weights
  // computed by the CPU meanwhile
  if (T > 8) {
    if (const VkHc* vk = vk_hc(); vk && vk->begin.call(normed, down_q, up_q, 1.0 / double(hc))) {
      inj = compute_inject();
      u = vk->end.call();
      hstage(4);
      ub = reinterpret_cast<const uint16_t*>(u.const_data_ptr());
    }
  }
  if (T > 8 && !u.defined()) {
    const at::Tensor dw = dequant_i8_bf16(down_q, down_s);
    hstage(1);
    const at::Tensor gt = at::mm(dw, normed.t());  // [rank, T]
    hstage(2);
    const int64_t R = gt.size(0);
    at::Tensor gs = at::empty({T, R}, normed.options());
    const auto* gp = reinterpret_cast<const uint16_t*>(gt.const_data_ptr());
    auto* sp = reinterpret_cast<uint16_t*>(gs.data_ptr());
    at::parallel_for(0, T, 16, [&](int64_t a, int64_t b) {
      for (int64_t t = a; t < b; ++t)
        for (int64_t r = 0; r < R; ++r) {
          const float v = from_bf16(gp[r * T + t]) / float(hc);
          sp[t * R + r] = to_bf16(v / (1.f + std::exp(-v)));  // SiLU
        }
    });
    hstage(3);
    const at::Tensor uw = dequant_i8_bf16(up_q, up_s);
    hstage(1);
    u = at::linear(gs, uw);
    hstage(4);
    ub = reinterpret_cast<const uint16_t*>(u.const_data_ptr());
  } else if (T <= 8) {
    at::Tensor g = matmul_i8(normed, down_q, down_s);
    float* gp = g.data_ptr<float>();
    for (int64_t i = 0; i < g.numel(); ++i) {
      const float v = gp[i] / float(hc);
      gp[i] = v / (1.f + std::exp(-v));  // SiLU
    }
    u = matmul_i8(g, up_q, up_s);
    up = u.const_data_ptr<float>();
  }
  at::Tensor mixed = at::empty({T, H}, x.options());
  auto* mp = reinterpret_cast<uint16_t*>(mixed.data_ptr());
  // the mean over the streams of sigmoid(u) * normed, in blocks of 8 values of a row
  using Vec = at::vec::Vectorized<float>;
  static_assert(8 % Vec::size() == 0);
  TORCH_CHECK(H % 8 == 0);
  // For BF16 u (prompts), the gates of all 65536 BF16 values, computed as below: the same results, without the
  // ~4.7 M exponentials of a 1152-row call
  static const std::vector<float> gate_table = [] {
    std::vector<float> g(65536);
    alignas(16) float in[Vec::size()];
    for (int64_t v = 0; v < 65536; v += Vec::size()) {
      for (int64_t o = 0; o < Vec::size(); ++o) in[o] = from_bf16(uint16_t(v + o));
      (Vec(1.f) / (Vec(1.f) + (Vec(0.f) - Vec::loadu(in)).exp_u20())).store(g.data() + v);
    }
    return g;
  }();
  const float* gt = gate_table.data();
  at::parallel_for(0, T * H / 8, 64, [&](int64_t a, int64_t b) {
    alignas(16) float acc[8];
    alignas(16) float nf[8];
    alignas(16) float uf[8];
    alignas(16) float gf[8];
    for (int64_t i = a; i < b; ++i) {
      const int64_t t = i * 8 / H, d = i * 8 % H;
      Vec sum[8 / Vec::size()];
      for (auto& v : sum) v = Vec(0.f);
      for (int64_t s = 0; s < hc; ++s) {
        const int64_t j = t * HH + s * H + d;
        float32x4_t lo, hi;
        load_bf16x8(np_ + j, lo, hi);
        vst1q_f32(nf, lo);
        vst1q_f32(nf + 4, hi);
        if (ub) {
          for (int64_t o = 0; o < 8; ++o) gf[o] = gt[ub[j + o]];
          for (int64_t o = 0; o < 8; o += Vec::size())
            sum[o / Vec::size()] = sum[o / Vec::size()] + Vec::loadu(nf + o) * Vec::loadu(gf + o);
          continue;
        }
        const float* uj = up + j;
        (void)uf;
        for (int64_t o = 0; o < 8; o += Vec::size()) {
          const Vec gate = Vec(1.f) / (Vec(1.f) + (Vec(0.f) - Vec::loadu(uj + o)).exp_u20());
          sum[o / Vec::size()] = sum[o / Vec::size()] + Vec::loadu(nf + o) * gate;
        }
      }
      for (int64_t o = 0; o < 8; o += Vec::size()) (sum[o / Vec::size()] * Vec(1.f / float(hc))).store(acc + o);
      const bfloat16x8_t v = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(acc)), vld1q_f32(acc + 4));
      vst1q_u16(mp + i * 8, vreinterpretq_u16_bf16(v));
    }
  });
  hstage(5);
  if (!inj.defined()) inj = compute_inject();
  hstage(6);
  if (hc_timing && T > 8 && ++hc_calls % hc_timing == 0)
    fprintf(stderr, "hc_mix: %lld calls; ms per call: norm %.2f, dequant %.2f, down %.2f, SiLU %.2f, up %.2f, mix %.2f, inject %.2f\n",
            (long long)hc_calls, hc_s[0] / hc_calls * 1e3, hc_s[1] / hc_calls * 1e3, hc_s[2] / hc_calls * 1e3,
            hc_s[3] / hc_calls * 1e3, hc_s[4] / hc_calls * 1e3, hc_s[5] / hc_calls * 1e3, hc_s[6] / hc_calls * 1e3);
  return {mixed, inj};
}

// hyper_input + block_output * inject weights, per stream: [T, hc * H] bf16
at::Tensor hc_combine(const at::Tensor& hyper_input, const at::Tensor& block_output, const at::Tensor& inj) {
  const int64_t T = hyper_input.size(0), H = block_output.size(1), hc = inj.size(1);
  at::Tensor w = inj.to(at::kBFloat16);
  return (hyper_input.view({T, hc, H}) + block_output.view({T, 1, H}) * w.view({T, hc, 1})).view({T, hc * H});
}


// x [M, K] (float32 or bf16) times weight [N, K] bf16; for up to 8 rows (decoding): NEON dot products, the rows of the
// weight split between the threads. Returns [M, N] in x's dtype. oneDNN took ~100 us for the router (256 x 2048).
at::Tensor gemv_bf16(const at::Tensor& x, const at::Tensor& weight) {
  TORCH_CHECK(weight.scalar_type() == at::kBFloat16 && weight.is_contiguous());
  const int64_t K = x.size(-1), N = weight.size(0);
  TORCH_CHECK(K % 8 == 0 && weight.size(1) == K);
  if (x.numel() / K > 8) return at::linear(x.to(at::kBFloat16), weight).to(x.scalar_type());
  const at::Tensor xf = x.reshape({-1, K}).to(at::kFloat).contiguous();
  const int64_t M = xf.size(0);
  at::Tensor y = at::empty({M, N}, xf.options());
  const float* xp = xf.const_data_ptr<float>();
  const auto* wp = reinterpret_cast<const uint16_t*>(weight.const_data_ptr());
  float* yp = y.data_ptr<float>();
  at::parallel_for(0, N, std::max<int64_t>(1, (1 << 15) / K), [&](int64_t a, int64_t b) {
    for (int64_t n = a; n < b; ++n) {
      const uint16_t* wr = wp + n * K;
      for (int64_t m = 0; m < M; ++m) {
        const float* xr = xp + m * K;
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
        for (int64_t k = 0; k < K; k += 8) {
          float32x4_t lo, hi;
          load_bf16x8(wr + k, lo, hi);
          a0 = vfmaq_f32(a0, lo, vld1q_f32(xr + k));
          a1 = vfmaq_f32(a1, hi, vld1q_f32(xr + k + 4));
        }
        yp[m * N + n] = vaddvq_f32(vaddq_f32(a0, a1));
      }
    }
  });
  auto shape = x.sizes().vec();
  shape.back() = N;
  return y.view(shape).to(x.scalar_type());
}

#include "decode_step.h"

}  // namespace

TORCH_LIBRARY(frame_qwen4, m) {
  m.def(
      "moe_experts(Tensor x, Tensor data, Tensor ids, Tensor weights, int expert_bytes, int gate_up_bytes, "
      "int intermediate) -> Tensor");
  m.def(
      "qsa_attention(Tensor q, Tensor key_cache, Tensor value_cache, Tensor block_table, Tensor token_to_req, "
      "Tensor selected, Tensor count, float scale) -> Tensor");
  m.def(
      "hc_mix(Tensor x, Tensor norm_weight, Tensor down_q, Tensor down_s, Tensor up_q, Tensor up_s, Tensor inject, "
      "int hc, float eps) -> (Tensor, Tensor)");
  m.def("matmul_i8(Tensor x, Tensor wq, Tensor ws) -> Tensor");
  m.def("expert_cache_add_layer(int layer, str path, int expert_bytes, int num_experts) -> ()",
        &expert_cache_add_layer);
  m.def("expert_cache_use_memory(Tensor memory) -> ()", &expert_cache_use_memory);
  m.def(
      "moe_experts_cached(Tensor x, Tensor ids, Tensor weights, int layer, int gate_up_bytes, int intermediate, "
      "Tensor prefetch) -> Tensor");
  m.def("hc_combine(Tensor hyper_input, Tensor block_output, Tensor inj) -> Tensor");
  m.def("gemv_bf16(Tensor x, Tensor weight) -> Tensor");
  m.def(
      "qsa_prepare(Tensor k, Tensor v, Tensor(a!) key_cache, Tensor(b!) value_cache, Tensor slot_mapping, "
      "Tensor projected_qk, Tensor positions, Tensor cos_sin, Tensor q_norm, Tensor k_norm, float eps, Tensor(c!) ring, "
      "Tensor raw_query_start_loc, Tensor raw_seq_lens, Tensor raw_block_table, Tensor raw_slot_mapping, int raw_tokens, "
      "Tensor(d!) compressed, Tensor comp_block_table, int ratio, int nh) -> Tensor");
  m.def(
      "qsa_scores_mmla(Tensor q, Tensor keys) -> Tensor");
  m.def(
      "qsa_select(Tensor scores, Tensor visible, Tensor positions, int block_topk, int ratio, int width) -> (Tensor, "
      "Tensor)");
  m.def(
      "gdn_prefill(Tensor query, Tensor key, Tensor value, Tensor g, Tensor beta, Tensor cu_seqlens, Tensor(a!) state, "
      "bool l2norm) -> Tensor");
  m.def(
      "gdn_prefill_norm(Tensor query, Tensor key, Tensor value, Tensor g, Tensor beta, Tensor cu_seqlens, "
      "Tensor(a!) state, bool l2norm, Tensor z, Tensor weight, float eps, bool sigmoid, Tensor(b!) out) -> ()");
  m.def(
      "decode_register_layer(int layer, Tensor[] hc, Tensor[] gdn, Tensor[] attn, Tensor[] moe, int gate_up_bytes, "
      "int intermediate, int top_k) -> ()");
  m.def("decode_layers(Tensor(a!) hyper, int first, int[] slots) -> ()");
  m.def(
      "decode_register_qsa(int layer, Tensor cos_sin, Tensor index_q_norm, Tensor index_k_norm, float eps_index, "
      "float eps_q, int ratio, int index_heads, int block_topk, int width, float scale) -> ()");
  m.def(
      "decode_attn(Tensor(a!) hyper, int layer, Tensor positions, Tensor(b!) kv_cache, Tensor(c!) ring, "
      "Tensor(d!) compressed, Tensor slot_mapping, Tensor block_table, Tensor raw_query_start_loc, "
      "Tensor raw_seq_lens, Tensor raw_block_table, Tensor raw_slot_mapping, int raw_tokens, Tensor token_to_req, "
      "Tensor comp_block_table, Tensor visible, Tensor logical_positions) -> ()");
  m.def(
      "decode_ple(Tensor(a!) hyper, Tensor embeddings, Tensor kv, Tensor norm_key, Tensor norm_query, Tensor "
      "norm_conv, Tensor conv, Tensor(b!) state, float eps) -> Tensor");
  m.def("decode_mixer(Tensor hyper, Tensor[] hc) -> Tensor");
  m.def("qsa_scores(Tensor q, Tensor compressed, Tensor block_table, int m) -> Tensor");
  m.def("decode_rollback(int keep) -> ()", &decode_rollback);
  m.def("decode_stats() -> float[]", &decode_stats);
  m.def("read_rows(int fd, Tensor offsets, int row_bytes) -> Tensor");
  m.def("read_rows_start(int fd, Tensor offsets, int row_bytes) -> (Tensor, int)");
  m.def("read_rows_wait(int ticket) -> ()", &read_rows_wait);
}

TORCH_LIBRARY_IMPL(frame_qwen4, CPU, m) {
  m.impl("moe_experts", &moe_experts);
  m.impl("qsa_attention", &qsa_attention);
  m.impl("hc_mix", &hc_mix);
  m.impl("matmul_i8", &matmul_i8);
  m.impl("moe_experts_cached", &moe_experts_cached);
  m.impl("hc_combine", &hc_combine);
  m.impl("gemv_bf16", &gemv_bf16);
  m.impl("gdn_prefill", &gdn_prefill);
  m.impl("gdn_prefill_norm", &gdn_prefill_norm);
  m.impl("qsa_select", &qsa_select);
  m.impl("qsa_scores_mmla", &qsa_scores_mmla);
  m.impl("qsa_prepare", &qsa_prepare);
  m.impl("read_rows", &read_rows);
  m.impl("read_rows_start", &read_rows_start);
  m.impl("decode_register_layer", &decode_register_layer);
  m.impl("decode_layers", &decode_layers);
  m.impl("decode_register_qsa", &decode_register_qsa);
  m.impl("decode_attn", &decode_attn);
  m.impl("decode_ple", &decode_ple);
  m.impl("decode_mixer", &decode_mixer);
  m.impl("qsa_scores", &qsa_scores);
}
