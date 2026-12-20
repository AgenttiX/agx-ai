// Keeps the experts that the current conversation uses most on the RTX 3090, and the next ones on the Radeon VII
// (placement.h: the scores). The GPU counts the pairs of the decode steps (submit_kernel of bridge.cu).
//
// A thread of its own chooses the replacements and copies the new experts from the RAM to two raw buffers on its own
// stream. Between two steps, nemo_place_step() launches the kernel that converts the arrived ones and changes the slot
// table, so the main thread and the GPU never wait, and every kernel sees a consistent table. The Radeon VII's worker
// reads its new experts from the checkpoint (rvii.h).
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "bridge.h"
#include "placement.h"

using namespace nemo;

extern "C" {
int nemo_rvii_slots(void* server, int* out);
int nemo_rvii_replace(void* server, const int* swaps, int n);
int nemo_promote(const void* raw, const void* table, const void* scale_table, const long long* places, int experts,
                 void* stream);
int nemo_copy(void* dst, const void* const* src, int n, void* stream);
size_t nemo_expert_bytes();
}

namespace {

constexpr int BATCH = 12, BUFFERS = 2, RVII_BATCH = 16;

// A number from the environment, if it is set
template <typename T>
void setting(const char* name, T& value) {
  if (const char* v = std::getenv(name)) value = static_cast<T>(std::atof(v));
}

struct Block {
  char *w1, *s1, *second;  // the hot experts' places: Humming's w1 and its scales, w2 with its scales (hot.cu)
  int* slots;              // the GPU's table [EXPERTS]
};

class Placement {
 public:
  Placement(void* server, const void* const* address, int* host_slots, const float* prior, const Block* blocks,
            const void* usage, const void* table, const void* scale_table, size_t w1_bytes, size_t s1_bytes)
      : server_(server), address_(address), slots_(host_slots), scores_(prior), usage_(usage), table_(table),
        scale_table_(scale_table), w1_bytes_(w1_bytes), s1_bytes_(s1_bytes) {
    std::copy(blocks, blocks + BLOCKS, blocks_);
    setting("NEMOCHONK_ADAPT_HALF_LIFE", scores_.half_life);
    setting("NEMOCHONK_ADAPT_CARRY", scores_.carry);
    setting("NEMOCHONK_ADAPT_PRIOR", scores_.prior_pairs);
    setting("NEMOCHONK_ADAPT_PROMPT", scores_.prompt_pairs);
    setting("NEMOCHONK_ADAPT_FACTOR", factor_);
    setting("NEMOCHONK_ADAPT_MARGIN", margin_);
    setting("NEMOCHONK_ADAPT_INTERVAL", interval_);
    cudaGetDevice(&device_);
    cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    cudaHostAlloc(&counts_, sizeof(int) * BLOCKS * EXPERTS, 0);
    std::memset(counts_, 0, sizeof(int) * BLOCKS * EXPERTS);
    last_.assign(BLOCKS * EXPERTS, 0);
    cudaEventCreateWithFlags(&counted_, cudaEventDisableTiming);
    for (auto& b : buffers_) {
      if (cudaMalloc(&b.raw, BATCH * nemo_expert_bytes())) failed_ = true;
      cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming);
      cudaEventCreateWithFlags(&b.converted, cudaEventDisableTiming);
    }
    if (!failed_) std::thread([this] { run(); }).detach();
  }

  bool failed() const { return failed_; }

  // The pairs of a block in a prompt chunk. Until the answer starts, nothing is replaced: the copies would compete with
  // those of the prompt, and the next chunk would choose other experts.
  //
  // gap: the most steps without a chunk before the prompt's next one (1 for a prompt alone; more while other requests
  // generate between its chunks).
  void chunk(int block, const int64_t* pairs, int gap) {
    std::lock_guard<std::mutex> lock(mutex_);
    prompt_ = chunk_ = true;
    gap_ = gap;
    scores_.add_prompt(block, pairs);
  }

  // After each step, on the model's stream. Returns the CUDA error.
  int step(cudaStream_t stream) {
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (!lock) return 0;  // the thread is choosing: at the next step (a prompt's end is then noticed a step later)
    if (chunk_) {
      chunk_ = false;  // the chunk's own step: another chunk may follow
      since_chunk_ = 0;
    } else if (prompt_ && ++since_chunk_ >= gap_) {
      prompt_ = false;
      scores_.start_answer();
      choose_ = true;
    }
    // In the order of the copies: choose() takes the earlier batches as in place
    for (int i; (i = oldest(number_, BUFFERS)) >= 0 && buffers_[i].state == ARRIVED;) {
      number_[i] = 0;
      if (const int e = promote(buffers_[i], stream)) return e;
    }
    if (++steps_ - counted_at_ >= interval_ && !counting_) {
      cudaMemcpyAsync(counts_, usage_, sizeof(int) * BLOCKS * EXPERTS, cudaMemcpyDeviceToHost, stream);
      cudaEventRecord(counted_, stream);
      counted_steps_ = steps_ - counted_at_;
      counted_at_ = steps_;
      counting_ = true;
    }
    return cudaGetLastError();
  }

 private:
  enum State { FREE, COPYING, ARRIVED, CONVERTING };
  struct Buffer {
    void* raw = nullptr;
    State state = FREE;
    std::vector<Replacement> experts;
    cudaEvent_t copied, converted;
  };

  int promote(Buffer& b, cudaStream_t stream) {
    if (!fits(slots_, b.experts)) {
      std::fprintf(stderr, "nemo placement: a batch of replacements does not fit the experts in the VRAM\n");
      return cudaErrorUnknown;  // never write outside the slots
    }
    long long places[BATCH][7];
    for (size_t i = 0; i < b.experts.size(); ++i) {
      const Replacement& r = b.experts[i];
      int& old = slots_[r.block * EXPERTS + r.out];
      const int slot = old;
      const Block& at = blocks_[r.block];
      const long long place[7] = {reinterpret_cast<long long>(at.w1 + slot * w1_bytes_),
                                  reinterpret_cast<long long>(at.s1 + slot * s1_bytes_),
                                  reinterpret_cast<long long>(at.second + slot * (nemo_expert_bytes() / 2)),
                                  reinterpret_cast<long long>(at.slots), slot, r.in, r.out};
      std::copy(place, place + 7, places[i]);
      old = -1;
      slots_[r.block * EXPERTS + r.in] = slot;
    }
    const int e = nemo_promote(b.raw, table_, scale_table_, places[0], static_cast<int>(b.experts.size()), stream);
    cudaEventRecord(b.converted, stream);
    replaced_ += b.experts.size();
    b.state = CONVERTING;
    return e;
  }

  // Choose the replacements (with the lock)
  void choose() {
    std::vector<char> in(BLOCKS * EXPERTS);
    for (int i = 0; i < BLOCKS * EXPERTS; ++i) in[i] = slots_[i] >= 0;
    const auto apply = [&in](const std::vector<Replacement>& all) {
      for (const auto& r : all) { in[r.block * EXPERTS + r.in] = 1; in[r.block * EXPERTS + r.out] = 0; }
    };
    uint64_t waiting[BUFFERS];
    std::copy(number_, number_ + BUFFERS, waiting);
    for (int i; (i = oldest(waiting, BUFFERS)) >= 0; waiting[i] = 0) apply(buffers_[i].experts);
    const auto score = [this](int b, int e) { return scores_.at(b, e); };
    queue_ = Scores::replacements([&in](int b, int e) { return in[b * EXPERTS + e]; },
                                  [this](int b, int e) { return scores_.owned(b, e); }, score, factor_, margin_);
    apply(queue_);
    next_ = 0;
    // The Radeon VII: the experts in the RTX 3090's VRAM are of no use there
    std::vector<int> there(BLOCKS * EXPERTS);
    if (!nemo_rvii_slots(server_, there.data())) return;
    rvii_queue_ = Scores::replacements(
        [&there](int b, int e) { return there[b * EXPERTS + e] >= 0; },
        [this, &in](int b, int e) { return !in[b * EXPERTS + e] && scores_.owned(b, e); },
        [this, &in](int b, int e) { return in[b * EXPERTS + e] ? 0.f : scores_.at(b, e); }, 1.5f, 4.f);
    rvii_next_ = 0;
  }

  void copy(Buffer& b) {
    b.experts.clear();
    while (next_ < queue_.size() && b.experts.size() < BATCH) b.experts.push_back(queue_[next_++]);
    std::vector<const void*> sources;
    for (const auto& r : b.experts) sources.push_back(address_[r.block * EXPERTS + r.in]);
    nemo_copy(b.raw, sources.data(), static_cast<int>(sources.size()), stream_);
    cudaEventRecord(b.copied, stream_);
    b.state = COPYING;
    number_[&b - buffers_] = ++copies_;
  }

  void run() {
    cudaSetDevice(device_);
    const char* stats = std::getenv("NEMOCHONK_STATS");
    uint64_t reported = 0, seen_steps = 0;
    auto last = std::chrono::steady_clock::now();
    for (;;) {
      bool busy = false;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (counting_ && cudaEventQuery(counted_) == cudaSuccess) {
          std::vector<int> pairs(BLOCKS * EXPERTS);
          for (int i = 0; i < BLOCKS * EXPERTS; ++i) { pairs[i] = counts_[i] - last_[i]; last_[i] = counts_[i]; }
          scores_.add_steps(pairs.data(), counted_steps_);
          counting_ = false;
          choose_ = true;
        }
        if (choose_ && !prompt_) {
          choose();
          choose_ = false;
        }
        for (auto& b : buffers_) {
          if (b.state == CONVERTING && cudaEventQuery(b.converted) == cudaSuccess) b.state = FREE;
          if (b.state == COPYING && cudaEventQuery(b.copied) == cudaSuccess) b.state = ARRIVED;
          if (b.state == FREE && next_ < queue_.size() && !prompt_) copy(b);
          busy |= b.state != FREE;
        }
        std::vector<int> there(BLOCKS * EXPERTS);
        if (rvii_next_ < rvii_queue_.size() && nemo_rvii_slots(server_, there.data())) {
          int swaps[RVII_BATCH][3], n = 0;
          for (size_t i = rvii_next_; i < rvii_queue_.size() && n < RVII_BATCH; ++i, ++n) {
            const Replacement& r = rvii_queue_[i];
            swaps[n][0] = r.block; swaps[n][1] = r.in; swaps[n][2] = r.out;
          }
          if (nemo_rvii_replace(server_, swaps[0], n)) { rvii_next_ += n; rvii_replaced_ += n; }
        }
        if (stats && steps_ >= reported + 100) {
          std::fprintf(stderr, "nemo placement: %zu experts replaced on the RTX 3090, %zu on the Radeon VII, in %lu steps\n",
                       replaced_, rvii_replaced_, static_cast<unsigned long>(steps_.load() - reported));
          reported = steps_;
          replaced_ = rvii_replaced_ = 0;
        }
      }
      // Without steps for a while, an idle server should not wake up often
      const auto now = std::chrono::steady_clock::now();
      if (steps_ != seen_steps) { seen_steps = steps_; last = now; }
      const bool idle = !busy && now - last > std::chrono::seconds(1);
      std::this_thread::sleep_for(std::chrono::microseconds(busy ? 300 : idle ? 20000 : 1000));
    }
  }

  void* server_;
  const void* const* address_;
  int* slots_;  // the host's table [BLOCKS][EXPERTS], changed only by step()
  Scores scores_;
  const void *usage_, *table_, *scale_table_;
  size_t w1_bytes_, s1_bytes_;
  Block blocks_[BLOCKS];
  int device_ = 0;
  bool failed_ = false;
  cudaStream_t stream_;
  std::mutex mutex_;
  Buffer buffers_[BUFFERS];
  uint64_t number_[BUFFERS] = {}, copies_ = 0;  // the batches that are not in their places yet, in the order of the copies
  std::vector<Replacement> queue_, rvii_queue_;
  size_t next_ = 0, rvii_next_ = 0, replaced_ = 0, rvii_replaced_ = 0;
  bool prompt_ = false, chunk_ = false;  // a prompt is being computed; its last step was a chunk
  int gap_ = 1, since_chunk_ = 0;
  bool choose_ = false, counting_ = false;
  int* counts_ = nullptr;
  std::vector<int> last_;
  cudaEvent_t counted_;
  std::atomic<uint64_t> steps_{0};
  uint64_t counted_at_ = 0, interval_ = 8;  // the pairs are counted every interval_ steps
  float factor_ = 1.3f, margin_ = 2.f;
  int counted_steps_ = 0;
};

}  // namespace

extern "C" {

// address [BLOCKS][EXPERTS]: the experts in the pinned RAM; host_slots: the host's copy of the slot table; prior: the
// ranking's usage (0: not this GPU's); blocks: 4 addresses each (w1, s1, w2 and the GPU's slot table); usage: the GPU's
// counts. w1_bytes, s1_bytes: per expert in Humming's layout. All have to stay. Returns null without enough VRAM.
void* nemo_place_start(void* server, const void* const* address, int* host_slots, const float* prior, const void* blocks,
                       const void* usage, const void* table, const void* scale_table, size_t w1_bytes, size_t s1_bytes) {
  auto* p = new Placement(server, address, host_slots, prior, static_cast<const Block*>(blocks), usage, table, scale_table,
                          w1_bytes, s1_bytes);
  return p->failed() ? nullptr : p;
}
void nemo_place_chunk(void* placement, int block, const int64_t* pairs, int gap) {
  static_cast<Placement*>(placement)->chunk(block, pairs, gap);
}
int nemo_place_step(void* placement, void* stream) {
  return static_cast<Placement*>(placement)->step(static_cast<cudaStream_t>(stream));
}
}
