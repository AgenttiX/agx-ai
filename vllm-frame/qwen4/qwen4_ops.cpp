// CPU ops of Qwen4-35B-A3B on the Steam Frame (../../agx_ai/vllm/frame/qwen4), the extension _C_frame_qwen4.
//
// moe_experts: the routed experts of one MoE layer, packed for KleidiAI by convert_qwen4.py and memory-mapped from
// the SSD. The pages of all experts of the step are read and mapped first, in parallel (populate()).
#include <ATen/Parallel.h>
#include <arm_neon.h>
#include <sys/mman.h>
#include <torch/all.h>
#include <torch/library.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <unordered_map>
#include <deque>
#include <functional>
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

// A pool of I/O threads for populate(): the SSD needs many reads in flight for its bandwidth, more than the 5 compute
// threads (FRAME_QWEN4_IO_THREADS, default 16).
class IoPool {
 public:
  IoPool() {
    const char* v = std::getenv("FRAME_QWEN4_IO_THREADS");
    const int n = v ? std::atoi(v) : 16;
    for (int i = 0; i < n; ++i) threads_.emplace_back([this] { run(); });
  }
  // A set of queued jobs that can be waited for
  struct Group {
    std::mutex mutex;
    std::condition_variable cv;
    size_t remaining = 0;
    bool done() {
      std::lock_guard<std::mutex> lock(mutex);
      return remaining == 0;
    }
    void wait() {
      std::unique_lock<std::mutex> lock(mutex);
      cv.wait(lock, [this] { return remaining == 0; });
    }
  };
  // Queues jobs (after those of run_all()); the returned group's wait() waits for them.
  std::shared_ptr<Group> submit_group(std::vector<std::function<void()>>&& jobs) {
    auto group = std::make_shared<Group>();
    group->remaining = jobs.size();
    std::vector<std::function<void()>> wrapped;
    for (auto& j : jobs) {
      wrapped.emplace_back([group, job = std::move(j)] {
        job();
        std::lock_guard<std::mutex> lock(group->mutex);
        if (--group->remaining == 0) group->cv.notify_all();
      });
    }
    submit(std::move(wrapped));
    return group;
  }
  // Queues jobs that nobody waits for (prefetches); the pool runs them after the jobs of run_all().
  void submit(std::vector<std::function<void()>>&& jobs) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto& j : jobs) async_.push_back(std::move(j));
    }
    cv_.notify_all();
  }
  // Runs the jobs on the pool and waits for all of them
  void run_all(std::vector<std::function<void()>>& jobs) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      jobs_ = &jobs;
      next_ = 0;
      pending_ = jobs.size();
    }
    cv_.notify_all();
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [this] { return pending_ == 0; });
    jobs_ = nullptr;
  }

 private:
  void run() {
    for (;;) {
      std::function<void()>* job = nullptr;
      std::function<void()> async_job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return (jobs_ != nullptr && next_ < jobs_->size()) || !async_.empty(); });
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
  std::condition_variable cv_, done_cv_;
  std::vector<std::function<void()>>* jobs_ = nullptr;
  std::deque<std::function<void()>> async_;
  size_t next_ = 0, pending_ = 0;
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
      num_slots_ = std::max<int64_t>(mb * 1000000 / expert_bytes, 512);
      // Anonymous memory, touched only when a slot is first used (KleidiAI's weights need no more than 64-byte
      // alignment; O_DIRECT needs 4096)
      buffer_ = static_cast<uint8_t*>(mmap(nullptr, size_t(num_slots_ * expert_bytes), PROT_READ | PROT_WRITE,
                                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
      TORCH_CHECK(buffer_ != MAP_FAILED, "expert cache: mmap failed");
      slot_key_.assign(size_t(num_slots_), -1);
      slot_used_.assign(size_t(num_slots_), 0);
      slot_loading_.assign(size_t(num_slots_), nullptr);
    }
    TORCH_CHECK(expert_bytes == expert_bytes_ && expert_bytes % 4096 == 0);
    const int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    TORCH_CHECK(fd >= 0, "expert cache: cannot open ", path);
    if (int64_t(fds_.size()) <= layer) fds_.resize(size_t(layer + 1), -1);
    fds_[size_t(layer)] = fd;
    num_experts_ = num_experts;
  }
  bool enabled() const { return expert_bytes_ != 0; }
  int64_t expert_bytes() const { return expert_bytes_; }

  // The slots of the experts of a layer (all of them stay in place until the next call); the experts not in the
  // cache are read on the I/O threads. Their indices are in `missing`, and `wait` holds the loads to wait for
  // (also those of experts that a prefetch is still reading).
  std::vector<uint8_t*> acquire(int64_t layer, const std::vector<int64_t>& experts, std::vector<size_t>& missing,
                                std::vector<std::shared_ptr<IoPool::Group>>& wait) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++clock_;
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
        }
      } else {
        slot = load(layer, experts[i], key);
        missing.push_back(i);
        wait.push_back(slot_loading_[size_t(slot)]);
        ++misses_;
      }
      slot_used_[size_t(slot)] = clock_;
      ptrs[i] = buffer_ + slot * expert_bytes_;
      ++lookups_;
    }
    return ptrs;
  }

  // Starts reading the experts of a layer that are not in the cache (for the next layer, see moe.py)
  void prefetch(int64_t layer, const std::vector<int64_t>& experts) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const int64_t e : experts) {
      const int64_t key = layer * num_experts_ + e;
      if (slots_.count(key)) continue;
      // protected from eviction until the call after the next one
      slot_used_[size_t(load(layer, e, key))] = clock_;
      ++prefetches_;
    }
  }
  double hit_rate() const { return lookups_ ? 1.0 - double(misses_) / double(lookups_) : 0; }
  int64_t prefetches() const { return prefetches_; }

 private:
  // A slot for the expert (mutex_ held), its read queued on the I/O threads
  int64_t load(int64_t layer, int64_t expert, int64_t key) {
    const int64_t slot = victim();
    if (slot_key_[size_t(slot)] >= 0) slots_.erase(slot_key_[size_t(slot)]);
    slot_key_[size_t(slot)] = key;
    slots_[key] = slot;
    const int fd = fds_[size_t(layer)];
    const int64_t eb = expert_bytes_, part = (eb / 4 + 4095) / 4096 * 4096;
    uint8_t* dst = buffer_ + slot * eb;
    const int64_t src = expert * eb;
    std::vector<std::function<void()>> jobs;
    for (int64_t off = 0; off < eb; off += part) {
      const int64_t n = std::min(part, eb - off);
      jobs.emplace_back([=] {
        for (int64_t done = 0; done < n;) {
          const ssize_t r = pread(fd, dst + off + done, size_t(n - done), src + off + done);
          TORCH_CHECK(r > 0, "expert cache: read failed");
          done += r;
        }
      });
    }
    slot_loading_[size_t(slot)] = io_pool().submit_group(std::move(jobs));
    return slot;
  }
  // The least recently used slot not used in this call (a clock hand over the slots' last use)
  int64_t victim() {
    for (int64_t n = 0; n < 2 * num_slots_; ++n) {
      hand_ = (hand_ + 1) % num_slots_;
      if (slot_key_[size_t(hand_)] < 0) return hand_;
      // not one of this call's or the last call's experts, nor one being read
      const auto& loading = slot_loading_[size_t(hand_)];
      if (slot_used_[size_t(hand_)] < clock_ - 1 && (!loading || loading->done())) return hand_;
    }
    TORCH_CHECK(false, "expert cache: all slots in use; raise FRAME_QWEN4_EXPERT_CACHE_MB");
  }
  std::mutex mutex_;
  uint8_t* buffer_ = nullptr;
  int64_t expert_bytes_ = 0, num_slots_ = 0, num_experts_ = 0, hand_ = 0, clock_ = 0, lookups_ = 0, misses_ = 0;
  int64_t prefetches_ = 0;
  std::vector<std::shared_ptr<IoPool::Group>> slot_loading_;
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

// Reads the pages of [offset, offset + bytes) of the mapping that are not in the page cache and maps all of them
// (MADV_POPULATE_READ): one system call instead of a page fault per 4 KiB page, and, called from several threads, the
// SSD serves the reads in parallel (~3 GB/s with 4 or more instead of ~0.2 GB/s for faults one page at a time).
void populate(const uint8_t* base, int64_t offset, int64_t bytes) {
  static const int64_t page = sysconf(_SC_PAGESIZE);
  const auto start = reinterpret_cast<uintptr_t>(base + offset) & ~uintptr_t(page - 1);
  const auto end = reinterpret_cast<uintptr_t>(base + offset + bytes);
  madvise(reinterpret_cast<void*>(start), end - start, MADV_POPULATE_READ);
}


// The routed experts' products for the experts used[i] (weights at ptrs[i], packed by convert_qwen4.py), added into
// out: split into column blocks (whole packed blocks of 8 rows) for the threads, in two phases: gate and up
// projections, then down. Inside a parallel region, _dyn_quant_matmul_4bit runs on its thread.
void compute_experts(const at::Tensor& xc, const std::vector<std::vector<int64_t>>& rows, const std::vector<int64_t>& used,
                     const std::vector<const uint8_t*>& ptrs, const float* wp, int64_t k, int64_t expert_bytes,
                     int64_t gate_up_bytes, int64_t I, at::Tensor& out) {
  const int64_t E = int64_t(used.size());
  if (E == 0) return;
  const int64_t T = xc.size(0), H = xc.size(1), I2 = 2 * I;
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
  // The distinct experts and the rows (token, slot) of each
  std::unordered_map<int64_t, int64_t> index;
  std::vector<int64_t> experts;
  std::vector<std::vector<int64_t>> rows;
  const int64_t* id = idc.const_data_ptr<int64_t>();
  for (int64_t i = 0; i < T * k; ++i) {
    auto [it, fresh] = index.emplace(id[i], int64_t(experts.size()));
    if (fresh) {
      experts.push_back(id[i]);
      rows.emplace_back();
    }
    rows[size_t(it->second)].push_back(i);
  }
  std::vector<size_t> missing_idx;
  std::vector<std::shared_ptr<IoPool::Group>> loading;
  const std::vector<uint8_t*> slots = cache.acquire(layer, experts, missing_idx, loading);
  // The next layer's likely experts (after this layer's reads in the I/O queue)
  if (prefetch.numel()) {
    const at::Tensor u = std::get<0>(at::_unique(prefetch.reshape({-1}).to(at::kLong)));
    cache.prefetch(layer + 1, std::vector<int64_t>(u.data_ptr<int64_t>(), u.data_ptr<int64_t>() + u.numel()));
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
  const float* wp = wc.const_data_ptr<float>();
  const int64_t eb = cache.expert_bytes();
  const auto t1 = std::chrono::steady_clock::now();
  compute_experts(xc, rows, cached, cached_ptrs, wp, k, eb, gate_up_bytes, intermediate, out);
  const auto t2 = std::chrono::steady_clock::now();
  for (auto& group : loading) group->wait();
  const auto t3 = std::chrono::steady_clock::now();
  compute_experts(xc, rows, missing, missing_ptrs, wp, k, eb, gate_up_bytes, intermediate, out);
  if (timing) {
    static double prep_s = 0, cached_s = 0, wait_s = 0, missing_s = 0, nmiss = 0;
    static int64_t calls = 0;
    const auto t4 = std::chrono::steady_clock::now();
    auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    prep_s += sec(t0, t1), cached_s += sec(t1, t2), wait_s += sec(t2, t3), missing_s += sec(t3, t4);
    nmiss += double(missing.size());
    if (++calls % 400 == 0) {
      fprintf(stderr,
              "moe_experts_cached: %lld calls; per call: prep %.2f ms, cached %.2f ms, wait %.2f ms, missing %.2f ms, "
              "%.2f experts read; hit rate %.3f, %lld prefetched\n",
              (long long)calls, prep_s / calls * 1e3, cached_s / calls * 1e3, wait_s / calls * 1e3,
              missing_s / calls * 1e3, nmiss / calls, cache.hit_rate(), (long long)cache.prefetches());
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

// 8 bf16 values -> 2 x 4 float32
inline float bf16_to_float(uint16_t v) {
  uint32_t u = uint32_t(v) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Rounds to the nearest BF16 value (ties to even), as a float
inline float round_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000u;
  std::memcpy(&f, &u, 4);
  return f;
}

inline void load_bf16x8(const uint16_t* p, float32x4_t& lo, float32x4_t& hi) {
  const uint16x8_t v = vld1q_u16(p);
  lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16));
  hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v), 16));
}

// The query rows of one KV head (G x D) against keys rows[j0:j1]: partial softmax (max, sum) and the weighted sum of
// the values (acc, G x D, unnormalized) of these rows.
void attend_chunk(const float* qt, int64_t G, int64_t D, const int32_t* rows, int64_t j0, int64_t j1,
                  const int32_t* table, int64_t bs, const uint16_t* kp, int64_t ks0, int64_t ks1,
                  const uint16_t* vp, int64_t vs0, int64_t vs1, float sc, float* mx, float* sum, float* acc,
                  std::vector<float>& s) {
  const int64_t m = j1 - j0;
  s.resize(size_t(m * G));
  for (int64_t j = 0; j < m; ++j) {
    const int64_t pos = rows[j0 + j];
    const uint16_t* kr = kp + int64_t(table[pos / bs]) * ks0 + (pos % bs) * ks1;
    for (int64_t g = 0; g < G; ++g) {
      const float* qg = qt + g * D;
      float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
      for (int64_t d = 0; d < D; d += 8) {
        float32x4_t lo, hi;
        load_bf16x8(kr + d, lo, hi);
        a0 = vfmaq_f32(a0, lo, vld1q_f32(qg + d));
        a1 = vfmaq_f32(a1, hi, vld1q_f32(qg + d + 4));
      }
      s[g * m + j] = vaddvq_f32(vaddq_f32(a0, a1)) * sc;
    }
  }
  for (int64_t g = 0; g < G; ++g) {
    float* sg = s.data() + g * m;
    float x = -INFINITY;
    for (int64_t j = 0; j < m; ++j) x = std::max(x, sg[j]);
    float total = 0.f;
    for (int64_t j = 0; j < m; ++j) total += (sg[j] = std::exp(sg[j] - x));
    mx[g] = x;
    sum[g] = total;
  }
  std::fill(acc, acc + G * D, 0.f);
  for (int64_t j = 0; j < m; ++j) {
    const int64_t pos = rows[j0 + j];
    const uint16_t* vr = vp + int64_t(table[pos / bs]) * vs0 + (pos % bs) * vs1;
    for (int64_t d = 0; d < D; d += 8) {
      float32x4_t lo, hi;
      load_bf16x8(vr + d, lo, hi);
      for (int64_t g = 0; g < G; ++g) {
        const float32x4_t p = vdupq_n_f32(s[g * m + j]);
        float* ag = acc + g * D + d;
        vst1q_f32(ag, vfmaq_f32(vld1q_f32(ag), p, lo));
        vst1q_f32(ag + 4, vfmaq_f32(vld1q_f32(ag + 4), p, hi));
      }
    }
  }
}

// Sparse attention of QSA: each query row t attends to the tokens selected[t, :count[t]] (positions in its request,
// any order) of the paged K/V cache, all query heads of a KV head together. With few rows (decoding), the selected
// tokens of a row are split into chunks for the threads, whose partial softmaxes are merged.
// q [n, Hq, D] float32; key_cache, value_cache [blocks, block_size, Hkv, D] bf16 (strided views of vLLM's cache);
// block_table [requests, max_blocks] int32; token_to_req [n] int32; selected [n, W] int32; count [n] int32.
// Returns [n, Hq, D] float32.
at::Tensor qsa_attention(const at::Tensor& q, const at::Tensor& key_cache, const at::Tensor& value_cache,
                         const at::Tensor& block_table, const at::Tensor& token_to_req, const at::Tensor& selected,
                         const at::Tensor& count, double scale) {
  TORCH_CHECK(q.scalar_type() == at::kFloat && key_cache.scalar_type() == at::kBFloat16);
  TORCH_CHECK(key_cache.stride(3) == 1 && value_cache.stride(3) == 1 && q.size(2) % 8 == 0);
  const at::Tensor qc = q.contiguous(), bt = block_table.contiguous(), ttr = token_to_req.contiguous(),
                   sel = selected.contiguous(), cnt = count.contiguous();
  const int64_t n = q.size(0), Hq = q.size(1), D = q.size(2), bs = key_cache.size(1), Hkv = key_cache.size(2);
  const int64_t G = Hq / Hkv, W = sel.size(1), maxb = bt.size(1);
  const int64_t ks0 = key_cache.stride(0), ks1 = key_cache.stride(1), ks2 = key_cache.stride(2);
  const int64_t vs0 = value_cache.stride(0), vs1 = value_cache.stride(1), vs2 = value_cache.stride(2);
  const auto* kp = reinterpret_cast<const uint16_t*>(key_cache.const_data_ptr());
  const auto* vp = reinterpret_cast<const uint16_t*>(value_cache.const_data_ptr());
  at::Tensor out = at::empty({n, Hq, D}, q.options());
  const float* qp = qc.const_data_ptr<float>();
  float* op = out.data_ptr<float>();
  const int32_t* btp = bt.const_data_ptr<int32_t>();
  const int32_t* tp = ttr.const_data_ptr<int32_t>();
  const int32_t* sp = sel.const_data_ptr<int32_t>();
  const int32_t* cp = cnt.const_data_ptr<int32_t>();
  const float sc = float(scale);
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


// x [M, K] float32 times int8 weights wq [N, K] with float32 scales ws [N, K / 32] (groups of 32) -> [M, N] float32.
// Up to 8 rows (decoding): the rows of x are quantized to int8 in groups of 32 too (as llama.cpp's Q8_0) and the
// products are SDOT dot products. More rows: the weights are dequantized to BF16 for PyTorch's linear.
at::Tensor matmul_i8(const at::Tensor& x, const at::Tensor& wq, const at::Tensor& ws) {
  const int64_t K = x.size(-1), N = wq.size(0), G = K / 32;
  TORCH_CHECK(K % 32 == 0 && wq.size(1) == K && ws.size(1) == G && wq.scalar_type() == at::kChar);
  const at::Tensor xf = x.reshape({-1, K}).to(at::kFloat).contiguous();
  const int64_t M = xf.size(0);
  if (M > 8) {
    const at::Tensor w = (wq.to(at::kFloat).view({N, G, 32}) * ws.unsqueeze(-1)).view({N, K}).to(at::kBFloat16);
    return at::linear(xf.to(at::kBFloat16), w).to(at::kFloat);
  }
  std::vector<int8_t> xq(size_t(M * K));
  std::vector<float> xs(size_t(M * G));
  const float* xp = xf.const_data_ptr<float>();
  for (int64_t i = 0; i < M * G; ++i) {
    const float* v = xp + i * 32;
    float amax = 0.f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[j]));
    const float d = amax / 127.f, inv = d > 0 ? 1.f / d : 0.f;
    xs[size_t(i)] = d;
    for (int j = 0; j < 32; ++j) xq[size_t(i * 32 + j)] = int8_t(std::lrint(v[j] * inv));
  }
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

// The mix of a hyper-connection (GatedResidual of common/hyperconnection.py) with its low-rank projections in int8
// (matmul_i8): per stream RMSNorm (Gemma style, 1 + weight), gate = sigmoid(up(silu(down(normed) / hc))), mixed =
// mean over the streams of gate * normed, and the injection weights 2 * sigmoid(normed . inject / hc) (if given).
// x [T, hc * H] bf16; norm_weight [hc * H] bf16; down: rank x hc*H, up: hc*H x rank (int8 and scales); inject
// [hc, hc * H] float32 or empty. Returns mixed [T, H] bf16 and inject weights [T, hc] float32 (empty without inject).
std::tuple<at::Tensor, at::Tensor> hc_mix(const at::Tensor& x, const at::Tensor& norm_weight, const at::Tensor& down_q,
                                          const at::Tensor& down_s, const at::Tensor& up_q, const at::Tensor& up_s,
                                          const at::Tensor& inject, int64_t hc, double eps) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && norm_weight.scalar_type() == at::kBFloat16);
  const at::Tensor xc = x.contiguous();
  const int64_t T = x.size(0), HH = x.size(1), H = HH / hc;
  at::Tensor normed = at::empty({T, HH}, x.options().dtype(at::kFloat));
  const auto* xp = reinterpret_cast<const uint16_t*>(xc.const_data_ptr());
  const auto* wp = reinterpret_cast<const uint16_t*>(norm_weight.contiguous().const_data_ptr());
  float* np_ = normed.data_ptr<float>();
  at::parallel_for(0, T * hc, 1, [&](int64_t a, int64_t b) {
    for (int64_t i = a; i < b; ++i) {
      const uint16_t* xr = xp + i * H;
      float* nr = np_ + i * H;
      float ss = 0.f;
      for (int64_t d = 0; d < H; ++d) {
        nr[d] = bf16_to_float(xr[d]);
        ss += nr[d] * nr[d];
      }
      const float r = 1.f / std::sqrt(ss / float(H) + float(eps));
      const uint16_t* w = wp + (i % hc) * H;
      // As the PyTorch version: the normalized value is rounded to the input's dtype (BF16).
      for (int64_t d = 0; d < H; ++d) nr[d] = round_bf16(nr[d] * r * (1.f + bf16_to_float(w[d])));
    }
  });
  at::Tensor g = at::silu(matmul_i8(normed, down_q, down_s) / float(hc));
  g = at::sigmoid(matmul_i8(g, up_q, up_s));
  at::Tensor mixed = (g.view({T, hc, H}) * normed.view({T, hc, H})).mean(1).to(at::kBFloat16);
  if (!inject.numel()) return {mixed, at::empty({0}, x.options().dtype(at::kFloat))};
  // [T, hc] dot products (a matmul with 4 outputs is slow in PyTorch)
  at::Tensor inj = at::empty({T, hc}, x.options().dtype(at::kFloat));
  const at::Tensor ic = inject.contiguous();
  const float* ip = ic.const_data_ptr<float>();
  float* op = inj.data_ptr<float>();
  at::parallel_for(0, T * hc, 1, [&](int64_t a, int64_t b) {
    for (int64_t i = a; i < b; ++i) {
      const float* nr = np_ + (i / hc) * HH;
      const float* wr = ip + (i % hc) * HH;
      float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
      for (int64_t d = 0; d < HH; d += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(nr + d), vld1q_f32(wr + d));
        acc1 = vfmaq_f32(acc1, vld1q_f32(nr + d + 4), vld1q_f32(wr + d + 4));
      }
      const float v = vaddvq_f32(vaddq_f32(acc0, acc1)) / float(hc);
      op[i] = 2.f / (1.f + std::exp(-v));
    }
  });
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
  m.def(
      "moe_experts_cached(Tensor x, Tensor ids, Tensor weights, int layer, int gate_up_bytes, int intermediate, "
      "Tensor prefetch) -> Tensor");
  m.def("hc_combine(Tensor hyper_input, Tensor block_output, Tensor inj) -> Tensor");
  m.def("gemv_bf16(Tensor x, Tensor weight) -> Tensor");
}

TORCH_LIBRARY_IMPL(frame_qwen4, CPU, m) {
  m.impl("moe_experts", &moe_experts);
  m.impl("qsa_attention", &qsa_attention);
  m.impl("hc_mix", &hc_mix);
  m.impl("matmul_i8", &matmul_i8);
  m.impl("moe_experts_cached", &moe_experts_cached);
  m.impl("hc_combine", &hc_combine);
  m.impl("gemv_bf16", &gemv_bf16);
}
