// A cache of whole MoE experts in memory that the GPU reads in place, filled from the checkpoint's files on the SSD
// (agx-ai; set up by ../agx_ai/vllm/intel/expert_cache.py, used on the GPU's queue by xpu_experts.py).
// expert_cache_serve() runs as a host task between the kernels of a MoE layer (ocl.cpp): it takes the layer's routing,
// evicts the least recently used experts for the missing ones, has these read, and writes the experts' slots. In C++,
// as the host tasks run while Python launches the next kernels: waiting for the routing in Python made the launching,
// the GPU and the SSD take turns.
// The files are read by a pool of threads with direct I/O, each with a page-aligned buffer, as the kernel cannot read
// into the driver's memory directly. The scales are converted from BF16 to FP16 on the way.
// A plain C interface for ctypes. Build:
//   g++ -O2 -mavx2 -mf16c -shared -fPIC -pthread -o libexpert_cache.so expert_cache.cpp
#include <errno.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kPage = 4096;

// A contiguous part of a file: some tensors of one expert (the same layout as SPAN in expert_cache.py).
struct Span {
  int64_t expert, fd, start, size;
  // Per tensor of the slot (gate, up and down, and their scales): the offset in the part, or -1.
  int64_t offset[6];
};

void bf16_to_fp16(const uint16_t* src, uint16_t* dst, int64_t n) {
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256i x = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
    const __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(x, 16));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT));
  }
  for (; i < n; i++) {
    const uint32_t u = static_cast<uint32_t>(src[i]) << 16;
    float f;
    memcpy(&f, &u, 4);
    dst[i] = _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
  }
}

struct Cache {
  std::vector<Span> spans;
  std::vector<int64_t> first;  // the first span of each expert
  char* base[6];               // where each tensor of slot 0 is
  int64_t stride[6], bytes[6];
  bool bf16;
  int64_t buffer;
  std::vector<int32_t> pending;  // per slot: the spans that are still to be read (under the mutex)
  struct Job {
    int64_t span;
    int32_t slot;
    std::chrono::steady_clock::time_point queued;
  };
  std::deque<Job> jobs;
  std::mutex mutex;
  std::condition_variable work, done;
  bool stop = false;
  std::atomic<int> error{0};
  std::vector<std::thread> threads;

  // The policy, only used by serve(). The slot of each expert (numbered over all layers; -1: not in the cache), the
  // expert of each slot, and when it was used last: from 1 up by generated tokens, negative by prompts, 0 read ahead
  // for generated tokens and not used yet, kFree for an empty slot.
  static constexpr int64_t kFree = INT64_MIN, kNever = INT64_MAX;
  int64_t per_layer = 0;
  std::vector<int32_t> slot_of, in_use;
  std::vector<int64_t> owner, stamp;
  int64_t hot = 0, cold = INT64_MIN / 2;
  // Experts used, not in the cache, and read ahead; the microseconds spent waiting for the files.
  std::atomic<int64_t> stats[4] = {};
  // For profiling (expert_cache_timing): host tasks, microseconds in serve(), in pread(), in the copies and
  // conversions into the slots, and between queuing a span and a thread taking it, and the spans read.
  std::atomic<int64_t> timing[6] = {};
  using Clock = std::chrono::steady_clock;
  static int64_t us(const Clock::time_point a, const Clock::time_point b) {
    return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
  }

  int read(const Span& s, const int32_t slot, char* buf) {
    const int64_t lo = s.start / kPage * kPage, end = s.start + s.size;
    const int64_t length = (end - lo + kPage - 1) / kPage * kPage;
    const auto t0 = Clock::now();
    for (int64_t n = 0; lo + n < end;) {
      const ssize_t got = pread(static_cast<int>(s.fd), buf + n, length - n, lo + n);
      if (got < 0 && errno == EINTR) continue;
      if (got < 0) return errno;
      // Only the end of the file may be read in part: direct I/O cannot go on from an unaligned position.
      if (got == 0 || (got % kPage && lo + n + got < end)) return EIO;
      n += got;
    }
    const auto t1 = Clock::now();
    for (int t = 0; t < 6; t++) {
      if (s.offset[t] < 0) continue;
      const char* src = buf + (s.start - lo) + s.offset[t];
      char* dst = base[t] + slot * stride[t];
      if (t >= 3 && bf16) {
        bf16_to_fp16(reinterpret_cast<const uint16_t*>(src), reinterpret_cast<uint16_t*>(dst), bytes[t] / 2);
      } else {
        memcpy(dst, src, bytes[t]);
      }
    }
    timing[2] += us(t0, t1);
    timing[3] += us(t1, Clock::now());
    timing[5]++;
    return 0;
  }

  void run() {
    char* buf = static_cast<char*>(aligned_alloc(kPage, buffer));
    std::unique_lock<std::mutex> lock(mutex);
    while (true) {
      work.wait(lock, [&] { return stop || !jobs.empty(); });
      if (stop) break;
      const Job job = jobs.front();
      jobs.pop_front();
      lock.unlock();
      timing[4] += us(job.queued, Clock::now());
      const int e = buf == nullptr ? ENOMEM : read(spans[job.span], job.slot, buf);
      if (e) error = e;
      lock.lock();
      if (--pending[job.slot] == 0) done.notify_all();
    }
    free(buf);
  }

  // The different experts of a routing (global numbers), without -1.
  std::vector<int64_t> distinct(const int64_t layer, const int32_t* routing, const int64_t n) const {
    std::vector<char> seen(per_layer, 0);
    for (int64_t i = 0; i < n; i++)
      if (routing[i] >= 0 && routing[i] < per_layer) seen[routing[i]] = 1;
    std::vector<int64_t> out;
    for (int64_t e = 0; e < per_layer; e++)
      if (seen[e]) out.push_back(layer * per_layer + e);
    return out;
  }

  // Evict the oldest experts for the missing ones, except those in use, in keep or being read, and start reading.
  // Returns false if there are not enough.
  bool insert(const std::vector<int64_t>& missing, const std::vector<int64_t>& keep, const bool is_cold,
              const bool urgent) {
    const size_t n = missing.size();
    std::vector<std::pair<int64_t, int32_t>> order(stamp.size());
    for (size_t s = 0; s < stamp.size(); s++) order[s] = {stamp[s], static_cast<int32_t>(s)};
    for (const int32_t s : in_use) order[s].first = kNever;
    for (const int64_t e : keep)
      if (slot_of[e] >= 0) order[slot_of[e]].first = kNever;
    const std::lock_guard<std::mutex> lock(mutex);
    for (size_t s = 0; s < pending.size(); s++)
      if (pending[s]) order[s].first = kNever;
    if (n > order.size()) return false;
    std::nth_element(order.begin(), order.begin() + static_cast<int64_t>(n) - 1, order.end());
    if (order[n - 1].first == kNever) return false;
    cold++;
    for (size_t k = 0; k < n; k++) {
      const size_t i = urgent ? n - 1 - k : k;
      const int64_t e = missing[i];
      const int32_t s = order[i].second;
      if (owner[s] >= 0) slot_of[owner[s]] = -1;
      owner[s] = e;
      slot_of[e] = s;
      // Until it is used, an expert that was read ahead is older than those of the generated tokens.
      stamp[s] = is_cold ? cold : 0;
      pending[s] = static_cast<int32_t>(first[e + 1] - first[e]);
      for (int64_t span = first[e]; span < first[e + 1]; span++) {
        if (urgent) {
          jobs.push_front({span, s, Clock::now()});
        } else {
          jobs.push_back({span, s, Clock::now()});
        }
      }
    }
    work.notify_all();
    return true;
  }

  std::vector<int64_t> absent(const std::vector<int64_t>& experts) const {
    std::vector<int64_t> out;
    for (const int64_t e : experts)
      if (slot_of[e] < 0) out.push_back(e);
    return out;
  }

  int serve(const int64_t layer, const int32_t* routing, const int64_t n, int32_t* slots, const bool is_cold,
            const int32_t* ahead, const int64_t n_ahead) {
    const auto start = Clock::now();
    const int e = serve_timed(layer, routing, n, slots, is_cold, ahead, n_ahead);
    timing[0]++;
    timing[1] += us(start, Clock::now());
    return e;
  }

  int serve_timed(const int64_t layer, const int32_t* routing, const int64_t n, int32_t* slots, const bool is_cold,
                  const int32_t* ahead, const int64_t n_ahead) {
    const std::vector<int64_t> experts = distinct(layer, routing, n);
    const std::vector<int64_t> missing = absent(experts);
    stats[0] += static_cast<int64_t>(experts.size());
    stats[1] += static_cast<int64_t>(missing.size());
    if (!missing.empty() && !insert(missing, experts, is_cold, true)) return ENOBUFS;
    is_cold ? cold++ : hot++;
    in_use.clear();
    for (const int64_t e : experts) {
      const int32_t s = slot_of[e];
      in_use.push_back(s);
      // An expert of a prompt that generated tokens used keeps its place.
      if (!is_cold) {
        stamp[s] = hot;
      } else if (stamp[s] <= 0) {
        stamp[s] = cold;
      }
    }
    {
      const auto start = std::chrono::steady_clock::now();
      std::unique_lock<std::mutex> lock(mutex);
      done.wait(lock, [&] { return std::none_of(in_use.begin(), in_use.end(), [&](int32_t s) { return pending[s]; }); });
      stats[3] += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    }
    for (int64_t i = 0; i < n; i++) {
      const bool valid = routing[i] >= 0 && routing[i] < per_layer;
      slots[i] = valid ? slot_of[layer * per_layer + routing[i]] : 0;
    }
    if (n_ahead) {
      const std::vector<int64_t> next = distinct(layer + 1, ahead, n_ahead);
      std::vector<int64_t> more = absent(next);
      // The experts that the next layer needs must still find a place next to the ones that cannot be evicted.
      int64_t room = static_cast<int64_t>(stamp.size() - in_use.size()) - per_layer;
      {
        const std::lock_guard<std::mutex> lock(mutex);
        room -= std::count_if(pending.begin(), pending.end(), [](int32_t p) { return p != 0; });
      }
      if (static_cast<int64_t>(more.size()) > room) more.resize(std::max<int64_t>(0, room));
      stats[2] += static_cast<int64_t>(more.size());
      if (!more.empty() && !insert(more, next, is_cold, false)) return ENOBUFS;
    }
    return error;
  }
};

}  // namespace

extern "C" {

// spans: sorted by expert (numbered over all layers); base, stride and bytes: the six tensors of a slot.
void* expert_cache_new(const int64_t* spans, int64_t n_spans, int64_t layers, int64_t per_layer, int64_t slots,
                       void* const* base, const int64_t* stride, const int64_t* bytes, int bf16, int threads) {
  const int64_t n_experts = layers * per_layer;
  auto* r = new Cache;
  r->spans.resize(n_spans);
  memcpy(r->spans.data(), spans, n_spans * sizeof(Span));
  r->first.assign(n_experts + 1, 0);
  int64_t largest = 0;
  for (const Span& s : r->spans) {
    r->first[s.expert + 1]++;
    largest = s.size > largest ? s.size : largest;
  }
  for (int64_t e = 0; e < n_experts; e++) r->first[e + 1] += r->first[e];
  for (int t = 0; t < 6; t++) {
    r->base[t] = static_cast<char*>(base[t]);
    r->stride[t] = stride[t];
    r->bytes[t] = bytes[t];
  }
  r->bf16 = bf16 != 0;
  r->buffer = (largest / kPage + 2) * kPage;
  r->pending.assign(slots, 0);
  r->per_layer = per_layer;
  r->slot_of.assign(n_experts, -1);
  r->owner.assign(slots, -1);
  r->stamp.assign(slots, Cache::kFree);
  for (int i = 0; i < threads; i++) r->threads.emplace_back([r] { r->run(); });
  return r;
}

// Put the experts that a layer uses into the cache, wait for them, and write their slots.
// routing [n]: the numbers of the layer's experts (-1: none, which gets slot 0). cold: of a prompt, whose experts are
// inserted as the oldest ones, as a chunk uses nearly all experts of every layer: they replace each other, and those of
// the generated tokens stay. ahead [n_ahead]: experts of the next layer, to be read while the GPU computes this one.
// Returns 0 or an errno. The kernels of the layers before must be done, and this layer's must not have started.
int expert_cache_serve(void* h, int64_t layer, const int32_t* routing, int64_t n, int32_t* slots, int cold,
                       const int32_t* ahead, int64_t n_ahead) {
  return static_cast<Cache*>(h)->serve(layer, routing, n, slots, cold != 0, ahead, n_ahead);
}

// The slot of each expert, for tests: -1 if it is not in the cache.
const int32_t* expert_cache_slots(void* h) { return static_cast<Cache*>(h)->slot_of.data(); }

// Experts used, not in the cache and read ahead, and the microseconds waited since the last call.
void expert_cache_stats(void* h, int64_t* out) {
  for (int i = 0; i < 4; i++) out[i] = static_cast<Cache*>(h)->stats[i].exchange(0);
}

// For profiling: host tasks, microseconds in expert_cache_serve(), in reading the files (summed over the threads), in
// copying and converting into the slots, and between queuing a read and a thread taking it, and the parts of files read,
// since the last call.
void expert_cache_timing(void* h, int64_t* out) {
  for (int i = 0; i < 6; i++) out[i] = static_cast<Cache*>(h)->timing[i].exchange(0);
}

void expert_cache_free(void* h) {
  auto* r = static_cast<Cache*>(h);
  {
    const std::lock_guard<std::mutex> lock(r->mutex);
    r->stop = true;
  }
  r->work.notify_all();
  for (auto& t : r->threads) t.join();
  delete r;
}

}  // extern "C"
