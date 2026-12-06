// MoE experts on the CPU for decode steps, for experts in pinned host memory (UVA offloading) behind a narrow PCIe
// link: the CPU reads RAM several times as fast as e.g. PCIe 4.0 x4 carries it (T550 laptop: 35-40 vs 6.2 GB/s), so
// computing the few selected experts of a decode step on the CPU is faster than copying them to the GPU (llama.cpp's
// scheme for generation). Same weight layout as the GPU kernels of dp4a_w4a8.cu (llama.cpp's q4_0 blocks of 32
// values, 16 bytes, value + 8; fp16 scales per block), activations quantized to int8 per block of 32 (q8_0); the
// products with AVX-VNNI (vpdpbusd) or AVX2 (vpmaddubsw).
//
// Per MoE layer: the hidden states and the router's choice are copied to pinned host buffers (one stream sync), the
// experts are computed by a pool of threads that spin between layers, and the weighted sum is copied back.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <immintrin.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <pthread.h>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
#define AGX_CPU_MOE_SIMD 1
#else
#define AGX_CPU_MOE_SIMD 0
#endif

namespace {

constexpr int QK = 32;

// Waiting for a word to change: with WAITPKG (e.g. Alder Lake), umonitor/umwait in the C0.2 power state until the
// word's cache line is written (by another core or the GPU) or ~10 us have passed, instead of spinning with pause:
// the waiting threads then leave the power budget to the computing ones (on a laptop, the cores share it with
// each other and the cooling with the GPU). VLLM_DP4A_CPU_MOE_UMWAIT=0 spins instead.
#if defined(__WAITPKG__)
const bool g_umwait = [] { const char* v = std::getenv("VLLM_DP4A_CPU_MOE_UMWAIT"); return !(v && v[0] == '0'); }();
#endif
template <typename T>
inline void wait_while_equal(const volatile T* addr, T old) {
#if defined(__WAITPKG__)
  if (g_umwait) {
    _umonitor(const_cast<T*>(addr));
    if (*addr == old) _umwait(0, __rdtsc() + 30000);
    return;
  }
#endif
  (void)addr, (void)old;
  _mm_pause();
}

// ---------------------------------------------------------------------------------------------------------------
// Thread pool: run(n, fn) calls fn(i) for i < n on the workers and the calling thread and returns when all are done.
// The workers spin between calls (a decode step calls it 3 times per layer, ~1 ms apart) and sleep after AGX_CPU_MOE_
// SPIN_US without work. The claim counter packs the generation, the item count and the next index, so that a worker
// never takes an item of a finished call.
class Pool {
 public:
  explicit Pool(int threads, std::vector<int> cpus, int64_t spin_us) : spin_ns_(spin_us * 1000) {
    for (int i = 0; i < threads - 1; ++i) {
      workers_.emplace_back([this, i, cpus] {
        if (!cpus.empty()) pin(cpus[(i + 1) % cpus.size()]);
        loop();
      });
    }
    if (!cpus.empty()) pin_caller_ = cpus[0];
  }

  void run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    if (pin_caller_ >= 0 && !caller_pinned_) {
      // The caller is vLLM's model thread: pin it once (it then stays on that CPU).
      pin(pin_caller_);
      caller_pinned_ = true;
    }
    fn_ = &fn;
    done_.store(0, std::memory_order_relaxed);
    gen_ = (gen_ + 1) & 0xffff;
    ticket_.store((uint64_t(gen_) << 48) | (uint64_t(n) << 32), std::memory_order_release);
    if (sleepers_.load(std::memory_order_acquire) > 0) {
      std::lock_guard<std::mutex> lk(m_);
      cv_.notify_all();
    }
    work();
    while (done_.load(std::memory_order_acquire) < n) _mm_pause();
  }

  int threads() const { return (int)workers_.size() + 1; }

 private:
  static void pin(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
  }

  // Claims and runs items of the current call until none are left.
  void work() {
    while (true) {
      const uint64_t t = ticket_.fetch_add(1, std::memory_order_acq_rel);
      const int n = int((t >> 32) & 0xffff), i = int(t & 0xffffffff);
      if (i >= n) return;
      (*fn_)(i);
      done_.fetch_add(1, std::memory_order_acq_rel);
    }
  }

  void loop() {
    uint32_t seen = 0;
    auto idle_since = std::chrono::steady_clock::now();
    while (true) {
      const uint64_t t = ticket_.load(std::memory_order_acquire);
      const uint32_t g = uint32_t(t >> 48);
      if (g != seen) {
        seen = g;
        work();
        idle_since = std::chrono::steady_clock::now();
        continue;
      }
      wait_while_equal(reinterpret_cast<const volatile uint64_t*>(&ticket_), t);
      if (std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - idle_since).count() >
          spin_ns_) {
        std::unique_lock<std::mutex> lk(m_);
        sleepers_.fetch_add(1, std::memory_order_acq_rel);
        cv_.wait(lk, [&] { return uint32_t(ticket_.load(std::memory_order_acquire) >> 48) != seen; });
        sleepers_.fetch_sub(1, std::memory_order_acq_rel);
        idle_since = std::chrono::steady_clock::now();
      }
    }
  }

  std::vector<std::thread> workers_;
  std::atomic<uint64_t> ticket_{0};
  std::atomic<int> done_{0};
  std::atomic<int> sleepers_{0};
  const std::function<void(int)>* fn_ = nullptr;
  uint32_t gen_ = 0;
  std::mutex m_;
  std::condition_variable cv_;
  int64_t spin_ns_;
  int pin_caller_ = -1;
  bool caller_pinned_ = false;
};

std::vector<int> parse_cpus(const char* s) {
  std::vector<int> v;
  if (!s) return v;
  std::string str(s);
  size_t p = 0;
  while (p < str.size()) {
    size_t q = str.find(',', p);
    std::string tok = str.substr(p, q == std::string::npos ? std::string::npos : q - p);
    size_t d = tok.find('-');
    if (!tok.empty()) {
      if (d == std::string::npos) v.push_back(std::stoi(tok));
      else for (int i = std::stoi(tok.substr(0, d)); i <= std::stoi(tok.substr(d + 1)); ++i) v.push_back(i);
    }
    if (q == std::string::npos) break;
    p = q + 1;
  }
  return v;
}

Pool& pool() {
  static Pool* p = [] {
    const char* t = std::getenv("VLLM_DP4A_CPU_MOE_THREADS");
    const char* spin = std::getenv("VLLM_DP4A_CPU_MOE_SPIN_US");
    std::vector<int> cpus = parse_cpus(std::getenv("VLLM_DP4A_CPU_MOE_CPUS"));
    int n = t ? std::atoi(t) : (cpus.empty() ? 4 : (int)cpus.size());
    return new Pool(std::max(n, 1), cpus, spin ? std::atoll(spin) : 20000);
  }();
  return *p;
}

// ---------------------------------------------------------------------------------------------------------------
// Kernels

inline float h2f(uint16_t h) {
#if AGX_CPU_MOE_SIMD
  return _cvtsh_ss(h);
#else
  return __half2float(*reinterpret_cast<const __half*>(&h));
#endif
}

// Activation layout, chosen so that a 32-byte load of two weight blocks needs no shuffles: the int8 values of blocks
// 2p and 2p + 1 are stored as 64 bytes [2p: 0-15 | 2p+1: 0-15 | 2p: 16-31 | 2p+1: 16-31], matching the low and the high
// nibbles of the two blocks. The scales d and sums s (of the int8 values) are stored per group of 8 blocks in the order
// in which the dot products come out of the reduction: 0, 2, 4, 6, 1, 3, 5, 7. Rows need an even number of blocks.
inline int perm_pos(int b) {
  const int k = b & 7;
  return (b & ~7) + ((k & 1) ? 4 + (k >> 1) : (k >> 1));
}

inline int padded_blocks(int nb) { return (nb + 7) / 8 * 8; }

// One block of 32 values x -> its int8 values in the layout above, its scale and sum at their positions.
inline void quantize_block(const float* x, int b, int8_t* q, float* d, int32_t* s) {
  float m = 0.f;
  for (int k = 0; k < QK; ++k) m = std::max(m, std::fabs(x[k]));
  const float inv = m > 0.f ? 127.f / m : 0.f;
  int8_t* lo = q + (b >> 1) * 64 + (b & 1) * 16;
  int32_t sum = 0;
  for (int k = 0; k < QK; ++k) {
    const int v = (int)std::nearbyintf(x[k] * inv);
    (k < 16 ? lo[k] : lo[32 + k - 16]) = (int8_t)v;
    sum += v;
  }
  d[perm_pos(b)] = m / 127.f;
  s[perm_pos(b)] = sum;
}

// x fp32 [K] -> q, d, s in the layout above (d and s padded with zeros to a multiple of 8 blocks).
void quantize_row(const float* x, int K, int8_t* q, float* d, int32_t* s) {
  const int nb = K / QK;
  for (int b = nb; b < padded_blocks(nb); ++b) d[b] = 0.f, s[b] = 0;
  for (int b = 0; b < nb; ++b) quantize_block(x + b * QK, b, q, d, s);
}

#if AGX_CPU_MOE_SIMD
inline float hsum_ps(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

// Dot products of two weight blocks (one 32-byte load) with their activations: [block 2p: 4 partial sums | 2p+1: 4].
inline __m256i pair_dot(const uint8_t* w, const int8_t* q) {
  const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i lo = _mm256_and_si256(raw, m4), hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
  const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
  const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32));
#if defined(__AVXVNNI__)
  return _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), lo, x0), hi, x1);
#else
  const __m256i one = _mm256_set1_epi16(1);
  return _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), one),
                          _mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), one));
#endif
}
#endif

// Dot product of one weight row (nb blocks, nb even) with one quantized activation row (layout above):
// sum_b dw_b * d_b * (dot_b - 8 s_b). 8 blocks at a time: four pair dot products, reduced with three hadds into the
// 8 block sums (in the order 0, 2, 4, 6, 1, 3, 5, 7), scaled as one vector.
inline float row_dot(const uint8_t* w, const uint16_t* wd, const int8_t* q, const float* d, const int32_t* s, int nb) {
#if AGX_CPU_MOE_SIMD
  const __m256i order = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
  __m256 acc = _mm256_setzero_ps();
  for (int b = 0; b < nb; b += 8) {
    const int m = std::min(8, nb - b);
    __m256i v[4];
    for (int j = 0; j < 4; ++j) {
      v[j] = 2 * j < m ? pair_dot(w + (b + 2 * j) * 16, q + (b / 2 + j) * 64) : _mm256_setzero_si256();
    }
    __m256i sum = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
    sum = _mm256_sub_epi32(sum, _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + b)), 3));
    __m128i wdv;
    if (m == 8) {
      wdv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wd + b));
    } else {  // do not read past the row's scales (garbage could be inf or NaN)
      alignas(16) uint16_t tmp[8] = {};
      std::memcpy(tmp, wd + b, m * sizeof(uint16_t));
      wdv = _mm_load_si128(reinterpret_cast<const __m128i*>(tmp));
    }
    const __m256 sc = _mm256_mul_ps(_mm256_permutevar8x32_ps(_mm256_cvtph_ps(wdv), order), _mm256_loadu_ps(d + b));
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), sc, acc);
  }
  return hsum_ps(acc);
#else
  float acc = 0.f;
  for (int b = 0; b < nb; ++b) {
    const int8_t* lo = q + (b >> 1) * 64 + (b & 1) * 16;
    int dot = 0;
    for (int j = 0; j < 16; ++j) dot += (w[b * 16 + j] & 15) * lo[j] + (w[b * 16 + j] >> 4) * lo[32 + j];
    acc += h2f(wd[b]) * d[perm_pos(b)] * float(dot - 8 * s[perm_pos(b)]);
  }
  return acc;
#endif
}

// Dot products of one weight row with T quantized activation rows (prefill-sized batches: the weights are unpacked once
// for all T rows). Rows in the layout above; q[t] must be readable 64 bytes past the row's last pair of blocks.
template <int T>
inline void rows_dot(const uint8_t* w, const uint16_t* wd, const int8_t* const* q, const float* const* d,
                     const int32_t* const* s, int nb, float* out) {
#if AGX_CPU_MOE_SIMD
  const __m256i order = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  auto unpack = [&](const uint8_t* p, bool present, __m256i& lo, __m256i& hi) {
    if (!present) {  // past the row: zero weights (the activations there are then irrelevant)
      lo = hi = _mm256_setzero_si256();
      return;
    }
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    lo = _mm256_and_si256(raw, m4);
    hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
  };
  auto dot = [](__m256i lo, __m256i hi, const int8_t* x) {
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32));
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), lo, x0), hi, x1);
#else
    const __m256i one = _mm256_set1_epi16(1);
    return _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), one),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), one));
#endif
  };
  __m256 acc[T];
  for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();
  for (int b = 0; b < nb; b += 8) {
    const int m = std::min(8, nb - b);
    __m128i wdv;
    if (m == 8) {
      wdv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wd + b));
    } else {
      alignas(16) uint16_t tmp[8] = {};
      std::memcpy(tmp, wd + b, m * sizeof(uint16_t));
      wdv = _mm_load_si128(reinterpret_cast<const __m128i*>(tmp));
    }
    const __m256 wsc = _mm256_permutevar8x32_ps(_mm256_cvtph_ps(wdv), order);
    // Pairs 0 and 1 of the 8 blocks, then pairs 2 and 3 (fewer live registers than all four at once).
    __m256i h01[T];
    {
      __m256i lo0, hi0, lo1, hi1;
      unpack(w + b * 16, true, lo0, hi0);
      unpack(w + (b + 2) * 16, m > 2, lo1, hi1);
      for (int t = 0; t < T; ++t) {
        const int8_t* x = q[t] + (b / 2) * 64;
        h01[t] = _mm256_hadd_epi32(dot(lo0, hi0, x), dot(lo1, hi1, x + 64));
      }
    }
    __m256i lo2, hi2, lo3, hi3;
    unpack(w + (b + 4) * 16, m > 4, lo2, hi2);
    unpack(w + (b + 6) * 16, m > 6, lo3, hi3);
    for (int t = 0; t < T; ++t) {
      const int8_t* x = q[t] + (b / 2) * 64;
      __m256i sum = _mm256_hadd_epi32(h01[t], _mm256_hadd_epi32(dot(lo2, hi2, x + 128), dot(lo3, hi3, x + 192)));
      sum = _mm256_sub_epi32(sum, _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[t] + b)), 3));
      acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_mul_ps(wsc, _mm256_loadu_ps(d[t] + b)), acc[t]);
    }
  }
  for (int t = 0; t < T; ++t) out[t] = hsum_ps(acc[t]);
#else
  for (int t = 0; t < T; ++t) out[t] = row_dot(w, wd, q[t], d[t], s[t], nb);
#endif
}

// Calls f(std::integral_constant<int, n>) for 1 <= n <= 4.
template <typename F>
inline void with_tile(int n, F&& f) {
  switch (n) {
    case 4: f(std::integral_constant<int, 4>{}); break;
    case 3: f(std::integral_constant<int, 3>{}); break;
    case 2: f(std::integral_constant<int, 2>{}); break;
    default: f(std::integral_constant<int, 1>{}); break;
  }
}

inline float act_fn(float g, int act) {
  if (act == 0) return g / (1.0f + std::exp(-g));
  if (act == 1) return 0.5f * g * (1.0f + std::erf(g * 0.70710678f));
  return 0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
}


// ---------------------------------------------------------------------------------------------------------------
// The op is asynchronous, without host syncs: a kernel (dp4a_w4a8.cu) writes the inputs into a mailbox in mapped
// pinned memory and raises a flag, a CPU thread spinning on the flag computes the experts with the thread pool and
// raises another flag, and a second kernel waits for it and copies the result to the GPU. vLLM's Python thread
// launches the following layers meanwhile, and a decode step can be captured in a CUDA graph as a whole.

constexpr int kMaxTokens = 4;  // decode steps up to this size: the kernel of compute()
// Larger batches (prefills, e.g. a chat's follow-up turn or the uncached tail of a cached prompt): compute_batched().
// The GPU path copies all experts over PCIe for any batch of more than 16 tokens (11.2 GiB, ~1.9 s for Gemma 4 26B-A4B
// on the T550), at a fixed time per expert; the CPU reads them from RAM several times as fast, but its compute grows
// with the batch. So the experts are split (VLLM_DP4A_CPU_MOE_SPLIT=1, the default): the GPU copies and computes
// experts [0, n_g) while the CPU computes [n_g, E) at the same time, and n_g balances the two (Balance below).
// Without the split, batches of up to VLLM_DP4A_CPU_MOE_MAX_TOKENS run wholly on the CPU (default 96, the batch size up
// to which the T550's CPU is faster than the copy); with it, this is the largest batch with a CPU share (default 512:
// on the T550, larger split batches had faster MoE layers but slower steps, ~3-5 % for 1000-2048 tokens, as the CPU's
// load slowed the rest of the step). The pinned buffers are sized for it.
const bool g_split = [] { const char* v = std::getenv("VLLM_DP4A_CPU_MOE_SPLIT"); return !(v && v[0] == '0'); }();
const int g_max_tokens = [] {
  const char* v = std::getenv("VLLM_DP4A_CPU_MOE_MAX_TOKENS");
  return std::max(kMaxTokens, v ? std::atoi(v) : g_split ? 512 : 96);
}();

// The split's balance: models of the time of each share, scaled by rates learned from the measured times (the CPU's
// speed varies 2x with its power and thermal state). CPU: rate_c per unit, a unit being one slot (token x expert) plus
// half a slot per expert used (reading its weights). GPU: a fixed part (the copies of the inputs and outputs, the
// launches) plus rate_g per expert (mostly the copy of its weights), times 1 + the expert's slots / 512 (its GEMM,
// mostly hidden behind the copies: on the T550 0.57, 0.62 and 0.69 ms per expert for 8, 64 and 128 slots).
struct Balance {
  std::atomic<double> rate_c{0.065}, rate_g{0.56};  // ms, the T550 at its sustained power
  static constexpr double kAlpha = 0.1, kGemmSlots = 512;
  static void learn(std::atomic<double>& r, double sample) {
    const double old = r.load(std::memory_order_relaxed);
    r.store(old + kAlpha * (std::min(std::max(sample, 0.2 * old), 5.0 * old) - old), std::memory_order_relaxed);
  }
  static double gpu_fixed(int M) { return 0.5 + 0.002 * M; }
  static double gpu_scale(double slots_per_expert) { return 1.0 + slots_per_expert / kGemmSlots; }
};
Balance g_balance;

// The load of each layer's experts: the share of its slots that each expert got in the recent batches, an EMA over the
// batches of more than kMaxTokens tokens (written by the CPU thread, read by the split's choice). Routing is far from
// uniform, and the CPU's share is a range of expert ids: its time follows the slots in that range.
struct Loads {
  std::mutex m;
  std::unordered_map<const void*, std::vector<double>> share;  // by the layer's w13 (its GPU address)
  static constexpr double kBeta = 0.3;
  void add(const void* key, const int32_t* ids, int slots, int E) {
    std::vector<double> cnt(E, 0.0);
    int n = 0;
    for (int i = 0; i < slots; ++i) {
      if (ids[i] >= 0 && ids[i] < E) cnt[ids[i]] += 1, ++n;
    }
    if (n == 0) return;
    std::lock_guard<std::mutex> lk(m);
    auto it = share.find(key);
    if (it == share.end()) {
      for (double& v : cnt) v /= n;
      share.emplace(key, std::move(cnt));
      return;
    }
    for (int e = 0; e < E; ++e) it->second[e] += kBeta * (cnt[e] / n - it->second[e]);
  }
  // suffix[n] = the share of the experts from n on (uniform for a layer not seen yet).
  void suffix(const void* key, int E, std::vector<double>& out) {
    out.assign(E + 1, 0.0);
    std::lock_guard<std::mutex> lk(m);
    auto it = share.find(key);
    for (int e = E - 1; e >= 0; --e) {
      out[e] = out[e + 1] + (it != share.end() && (int)it->second.size() == E ? it->second[e] : 1.0 / E);
    }
  }
};
Loads g_loads;

// Pinned buffers and work arrays, shared by all layers: the layers run one after another in stream order.
struct Mailbox {  // as CpuMoeMailbox in dp4a_w4a8.cu
  volatile unsigned int posted;
  volatile unsigned int done;
  volatile unsigned long long call;
  volatile unsigned int gpu_ready;
  volatile unsigned int gpu_fin;
  volatile unsigned long long spin_ns;
};

struct Buffers {
  Mailbox* mb = nullptr;              // mapped pinned memory
  unsigned int* seq = nullptr;        // GPU: the sequence number of the last post
  half* x = nullptr;       // [g_max_tokens, K]
  int32_t* ids = nullptr;  // [g_max_tokens, top_k]
  float* tw = nullptr;     // [g_max_tokens, top_k]
  half* out = nullptr;     // [g_max_tokens, K]
  int K = 0, top_k = 0;
  std::vector<int8_t> xq, aq;
  std::vector<float> xd, ad;
  std::vector<int32_t> xs, as;
  // compute_batched(): the slots of each expert (offsets into slot_list), the used experts, the FP32 output sums
  std::vector<int> slot_off, slot_list, used;
  std::vector<float> acc;
};

// One call's parameters, read by the host function.
struct Call {
  Buffers* b;
  const uint8_t *w13, *d13, *w2, *d2;  // host pointers
  int M, K, N13, I, top_k, E, act;
  int e_lo = 0;        // the CPU computes the experts from e_lo on (the GPU the others)
  bool split = false;  // the GPU computes experts [0, e_lo) meanwhile: both are timed for the balance
  const void* key = nullptr;  // the layer (w13's GPU address), for Loads
};

std::mutex g_mutex;
std::unordered_map<const void*, const uint8_t*> g_host_ptr;
Buffers* g_buffers = nullptr;
// Calls of eager steps reuse a ring of parameter blocks (far more than can be in flight: vLLM waits for the sampled
// tokens of each step); calls captured in a graph keep theirs for the lifetime of the graph.
// The post kernel passes the address of its Call to the CPU thread.
constexpr int kRing = 4096;
Call g_ring[kRing];
int g_ring_pos = 0;

// VLLM_DP4A_CPU_MOE_PROFILE=N: every N calls, the mean time of the computation and its phases, and the interval
// between the starts of two computations (one MoE layer plus the GPU work until the next one).
struct Prof {
  int every = [] { const char* v = std::getenv("VLLM_DP4A_CPU_MOE_PROFILE"); return v ? std::atoi(v) : 0; }();
  int n = 0;
  double t[5] = {};
  std::chrono::steady_clock::time_point last{};
  void add(int i, std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    t[i] += std::chrono::duration<double, std::milli>(b - a).count();
  }
  void tick() {
    if (++n < every) return;
    std::fprintf(stderr, "[dp4a cpu moe] per call (ms): interval %.3f, gate_up+act %.3f, -- %.3f, down %.3f, total %.3f\n",
                 t[0] / n, t[1] / n, t[2] / n, t[3] / n, t[4] / n);
    n = 0;
    for (double& v : t) v = 0;
  }
};
Prof g_prof;

// VLLM_DP4A_CPU_MOE_STATS=FILE: counts how often each expert of each layer is selected in decode steps, written to FILE
// every 3000 calls (one line per layer, in the order of the first calls; for deciding whether caching frequent experts
// in VRAM would pay off).
struct Stats {
  const char* path = std::getenv("VLLM_DP4A_CPU_MOE_STATS");
  std::unordered_map<const void*, int> layer;
  std::vector<std::vector<uint64_t>> count;
  uint64_t calls = 0;
  void add(const void* w13, const int32_t* ids, int slots, int E) {
    auto it = layer.find(w13);
    if (it == layer.end()) {
      it = layer.emplace(w13, (int)count.size()).first;
      count.emplace_back(E, 0);
    }
    for (int i = 0; i < slots; ++i) {
      if (ids[i] >= 0 && ids[i] < E) ++count[it->second][ids[i]];
    }
    if (++calls % 3000 != 0) return;
    if (FILE* f = std::fopen(path, "w")) {
      for (const auto& l : count) {
        for (size_t e = 0; e < l.size(); ++e) std::fprintf(f, e ? " %llu" : "%llu", (unsigned long long)l[e]);
        std::fputc('\n', f);
      }
      std::fclose(f);
    }
  }
};
Stats g_stats;

const uint8_t* host_pointer(const torch::Tensor& t) {
  // Pageable host memory (past VLLM_UVA_PIN_MAX_GB, offloader/uva.py of vllm.patch): a plain CPU tensor
  if (t.is_cpu()) return static_cast<const uint8_t*>(t.data_ptr());
  const void* p = t.data_ptr();
  auto it = g_host_ptr.find(p);
  if (it != g_host_ptr.end()) return it->second;
  cudaPointerAttributes attr{};
  TORCH_CHECK(cudaPointerGetAttributes(&attr, p) == cudaSuccess && attr.type == cudaMemoryTypeHost &&
                  attr.hostPointer != nullptr,
              "dp4a CPU MoE: the experts must be in host memory (UVA offloading)");
  const uint8_t* h = static_cast<const uint8_t*>(attr.hostPointer);
  g_host_ptr.emplace(p, h);
  return h;
}

void compute(const Call& c);

// Debugging: VLLM_DP4A_CPU_MOE_FAKE=1 skips the computation (wrong outputs), to time the rest of the step.
const bool g_fake = [] { const char* v = std::getenv("VLLM_DP4A_CPU_MOE_FAKE"); return v && v[0] == '1'; }();

// The CPU thread that serves the mailbox: spins on `posted` while decoding, polls every 50 us after 20 ms without a
// post.
void waiter(Buffers* b) {
  pool();
  const int64_t spin_ns = 20000000;
  unsigned int seen = 0;
  auto idle_since = std::chrono::steady_clock::now();
  while (true) {
    const unsigned int s = b->mb->posted;
    if (s == seen) {
      wait_while_equal(&b->mb->posted, s);
      if (std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - idle_since).count() >
          spin_ns) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
      continue;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const auto t_post = std::chrono::steady_clock::now();
    const Call* c = reinterpret_cast<const Call*>(b->mb->call);
    if (g_fake) {
      const auto now = std::chrono::steady_clock::now();
      if (g_prof.every) {
        if (g_prof.last.time_since_epoch().count()) g_prof.add(0, g_prof.last, now);
        g_prof.last = now;
        g_prof.tick();
      }
    } else {
      compute(*c);
    }
    const auto t_cpu = std::chrono::steady_clock::now();
    std::atomic_thread_fence(std::memory_order_release);
    b->mb->done = s;
    seen = s;
    if (c->split && !g_fake) {
      // The GPU's share took t_gpu - t_post (its end, if after the CPU's) - spin_ns (its wait for the CPU).
      unsigned int v;
      while ((v = b->mb->gpu_ready) != s) wait_while_equal(&b->mb->gpu_ready, v);
      const auto t_gpu = std::chrono::steady_clock::now();
      while ((v = b->mb->gpu_fin) != s) wait_while_equal(&b->mb->gpu_fin, v);
      std::atomic_thread_fence(std::memory_order_acquire);
      const double ms = std::chrono::duration<double, std::milli>(t_gpu - t_post).count() - b->mb->spin_ns * 1e-6;
      if (c->e_lo > 0) {
        const double spe = (double)c->M * c->top_k / c->E;
        Balance::learn(g_balance.rate_g, (ms - Balance::gpu_fixed(c->M)) / (c->e_lo * Balance::gpu_scale(spe)));
      }
      if (g_prof.every) {
        std::fprintf(stderr, "[dp4a cpu moe] split of %d tokens: GPU %d experts %.3f ms, CPU %d experts %.3f ms\n",
                     c->M, c->e_lo, ms, c->E - c->e_lo,
                     std::chrono::duration<double, std::milli>(t_cpu - t_post).count());
      }
    }
    idle_since = std::chrono::steady_clock::now();
  }
}

Buffers* buffers(int K, int top_k) {
  if (g_buffers) {
    TORCH_CHECK(g_buffers->K == K && g_buffers->top_k == top_k, "dp4a CPU MoE: one model shape per process");
    return g_buffers;
  }
  Buffers* b = new Buffers;
  b->K = K, b->top_k = top_k;
  const size_t nx = (size_t)g_max_tokens * K * sizeof(half), nids = (size_t)g_max_tokens * top_k;
  auto up = [](size_t n) { return (n + 63) / 64 * 64; };
  const size_t off_x = 64, off_ids = off_x + up(nx), off_tw = off_ids + up(nids * 4), off_out = off_tw + up(nids * 4);
  uint8_t* base = nullptr;
  TORCH_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&base), off_out + up(nx), cudaHostAllocMapped) == cudaSuccess);
  std::memset(base, 0, off_out + up(nx));
  b->mb = reinterpret_cast<Mailbox*>(base);
  b->x = reinterpret_cast<half*>(base + off_x);
  b->ids = reinterpret_cast<int32_t*>(base + off_ids);
  b->tw = reinterpret_cast<float*>(base + off_tw);
  b->out = reinterpret_cast<half*>(base + off_out);
  TORCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&b->seq), sizeof(unsigned int)) == cudaSuccess);
  TORCH_CHECK(cudaMemset(b->seq, 0, sizeof(unsigned int)) == cudaSuccess);
  std::thread([b] { waiter(b); }).detach();
  g_buffers = b;
  return b;
}

// Batches of more than kMaxTokens tokens (prefill, not in CUDA graphs). Unlike compute(), each expert's weights are
// read from RAM once per call and used for all of its slots, T = 4 slots at a time in registers (rows_dot), and the
// down projection accumulates in FP32 per token.
void compute_batched(const Call& c) {
  using clk = std::chrono::steady_clock;
  const auto c0 = clk::now();
  Buffers& s = *c.b;
  Pool& p = pool();
  const int M = c.M, K = c.K, N13 = c.N13, I = c.I, top_k = c.top_k, E = c.E;
  const int G13 = K / QK, G2 = I / QK, G13p = (G13 + 7) / 8 * 8, G2p = (G2 + 7) / 8 * 8;
  const size_t w13_row = (size_t)G13 * 16, w2_row = (size_t)G2 * 16;
  const size_t w13_exp = (size_t)N13 * w13_row, w2_exp = (size_t)K * w2_row;
  const size_t d13_exp = (size_t)N13 * G13, d2_exp = (size_t)K * G2;  // in fp16 elements
  const int slots = M * top_k;
  constexpr int kPad = 256;  // rows_dot reads up to 64 bytes past an activation row
  s.xq.resize((size_t)M * K + kPad);
  s.xd.resize((size_t)M * G13p);
  s.xs.resize((size_t)M * G13p);
  s.aq.resize((size_t)slots * I + kPad);
  s.ad.resize((size_t)slots * G2p);
  s.as.resize((size_t)slots * G2p);
  s.acc.resize((size_t)M * K);

  // The slots of each expert (slot = token * top_k + k), in token order.
  s.slot_off.assign(E + 1, 0);
  const int e_lo = std::max(0, c.e_lo);
  for (int sl = 0; sl < slots; ++sl) {
    const int e = s.ids[sl];
    if (e >= e_lo && e < E) ++s.slot_off[e + 1];
  }
  s.used.clear();
  for (int e = 0; e < E; ++e) {
    if (s.slot_off[e + 1]) s.used.push_back(e);
    s.slot_off[e + 1] += s.slot_off[e];
  }
  s.slot_list.resize(slots);
  {
    std::vector<int> pos(s.slot_off.begin(), s.slot_off.end() - 1);
    for (int sl = 0; sl < slots; ++sl) {
      const int e = s.ids[sl];
      if (e >= e_lo && e < E) s.slot_list[pos[e]++] = sl;
    }
  }
  const int U = (int)s.used.size();
  if (c.key) g_loads.add(c.key, s.ids, slots, E);

  p.run(M, [&](int t) {
    float xf[8192];
    for (int k = 0; k < K; ++k) xf[k] = __half2float(s.x[(size_t)t * K + k]);
    quantize_row(xf, K, &s.xq[(size_t)t * K], &s.xd[(size_t)t * G13p], &s.xs[(size_t)t * G13p]);
    for (int k = 0; k < top_k; ++k) {  // the padding of the activation scales of the down projection
      const size_t sl = (size_t)t * top_k + k;
      for (int b = G2; b < G2p; ++b) s.ad[sl * G2p + b] = 0.f, s.as[sl * G2p + b] = 0;
    }
  });
  const auto c1 = clk::now();

  // 1. gate_up and act(gate) * up: items of 32 gate rows and the 32 matching up rows of one expert, for all of its
  // slots; their 32 outputs per slot are one block of the down projection's input, quantized right away. Row by row,
  // so that the row stays in L1 while it meets the slots' activations (L1 or L2).
  const int chunks1 = I / QK;
  p.run(U * chunks1, [&](int item) {
    const int e = s.used[item / chunks1], blk = item % chunks1, r0 = blk * QK;
    const int* sl = &s.slot_list[s.slot_off[e]];
    const int n = s.slot_off[e + 1] - s.slot_off[e];
    const uint8_t* we = c.w13 + (size_t)e * w13_exp;
    const uint16_t* de = reinterpret_cast<const uint16_t*>(c.d13) + (size_t)e * d13_exp;
    std::vector<float> a((size_t)n * QK);  // [slot of the expert, row]
    for (int j0 = 0; j0 < n; j0 += 4) {
      const int nt = std::min(4, n - j0);
      const int8_t* q[4];
      const float* d[4];
      const int32_t* sm[4];
      for (int j = 0; j < nt; ++j) {
        const int t = sl[j0 + j] / top_k;
        q[j] = &s.xq[(size_t)t * K], d[j] = &s.xd[(size_t)t * G13p], sm[j] = &s.xs[(size_t)t * G13p];
      }
      with_tile(nt, [&](auto T) {
        for (int r = 0; r < QK; ++r) {
          const int g = r0 + r, up = I + r0 + r;
          float gv[4], uv[4];
          rows_dot<T>(we + g * w13_row, de + (size_t)g * G13, q, d, sm, G13, gv);
          rows_dot<T>(we + up * w13_row, de + (size_t)up * G13, q, d, sm, G13, uv);
          for (int j = 0; j < T; ++j) a[(size_t)(j0 + j) * QK + r] = act_fn(gv[j], c.act) * uv[j];
        }
      });
    }
    for (int j = 0; j < n; ++j) {
      const size_t slot = sl[j];
      quantize_block(&a[(size_t)j * QK], blk, &s.aq[slot * I], &s.ad[slot * G2p], &s.as[slot * G2p]);
    }
  });
  const auto c2 = clk::now();

  // 2. down: items of 32 output rows, each over all experts (each expert's rows read once) and their slots, summed
  // with the router weights in FP32 per token.
  constexpr int R2 = 32;
  const int chunks2 = (K + R2 - 1) / R2;
  p.run(chunks2, [&](int item) {
    const int r0 = item * R2, r1 = std::min(K, r0 + R2);
    for (int t = 0; t < M; ++t) std::fill(&s.acc[(size_t)t * K + r0], &s.acc[(size_t)t * K + r1], 0.f);
    for (int u = 0; u < U; ++u) {
      const int e = s.used[u];
      const int* sl = &s.slot_list[s.slot_off[e]];
      const int n = s.slot_off[e + 1] - s.slot_off[e];
      const uint8_t* we = c.w2 + (size_t)e * w2_exp;
      const uint16_t* de = reinterpret_cast<const uint16_t*>(c.d2) + (size_t)e * d2_exp;
      for (int j0 = 0; j0 < n; j0 += 4) {
        const int nt = std::min(4, n - j0);
        const int8_t* q[4];
        const float* d[4];
        const int32_t* sm[4];
        float wgt[4];
        float* dst[4];
        for (int j = 0; j < nt; ++j) {
          const size_t slot = sl[j0 + j];
          q[j] = &s.aq[slot * I], d[j] = &s.ad[slot * G2p], sm[j] = &s.as[slot * G2p];
          wgt[j] = s.tw[slot];
          dst[j] = &s.acc[(slot / top_k) * K];
        }
        with_tile(nt, [&](auto T) {
          for (int r = r0; r < r1; ++r) {
            float v[4];
            rows_dot<T>(we + r * w2_row, de + (size_t)r * G2, q, d, sm, G2, v);
            for (int j = 0; j < T; ++j) dst[j][r] += wgt[j] * v[j];
          }
        });
      }
    }
    for (int t = 0; t < M; ++t) {
      for (int r = r0; r < r1; ++r) s.out[(size_t)t * K + r] = __float2half(s.acc[(size_t)t * K + r]);
    }
  });
  const auto c3 = clk::now();
  if (U > 0) {
    Balance::learn(g_balance.rate_c,
                   std::chrono::duration<double, std::milli>(c3 - c0).count() / (s.slot_off[E] + 0.5 * U));
  }
  if (g_prof.every) {
    std::fprintf(stderr, "[dp4a cpu moe] batch of %d tokens, %d experts (ms): quantize %.3f, gate_up+act %.3f, "
                 "down %.3f, total %.3f\n", M, U, std::chrono::duration<double, std::milli>(c1 - c0).count(),
                 std::chrono::duration<double, std::milli>(c2 - c1).count(),
                 std::chrono::duration<double, std::milli>(c3 - c2).count(),
                 std::chrono::duration<double, std::milli>(c3 - c0).count());
  }
}

void compute(const Call& c) {
  if (c.M > kMaxTokens || c.split) {
    compute_batched(c);
    return;
  }
  using clk = std::chrono::steady_clock;
  const auto c0 = clk::now();
  Buffers& s = *c.b;
  Pool& p = pool();
  const int M = c.M, K = c.K, N13 = c.N13, I = c.I, top_k = c.top_k, E = c.E;
  const int G13 = K / QK, G2 = I / QK, G13p = (G13 + 7) / 8 * 8, G2p = (G2 + 7) / 8 * 8;
  const size_t w13_row = (size_t)G13 * 16, w2_row = (size_t)G2 * 16;
  const size_t w13_exp = (size_t)N13 * w13_row, w2_exp = (size_t)K * w2_row;
  const size_t d13_exp = (size_t)N13 * G13, d2_exp = (size_t)K * G2;  // in fp16 elements
  const int slots = M * top_k;
  if (g_stats.path) g_stats.add(c.w13, s.ids, slots, E);
  s.xq.resize((size_t)M * K);
  s.xd.resize((size_t)M * G13p);
  s.xs.resize((size_t)M * G13p);
  s.aq.resize((size_t)slots * I);
  s.ad.resize((size_t)slots * G2p);
  s.as.resize((size_t)slots * G2p);

  // Unique experts with their slots (slot = token * top_k + k).
  int uniq[kMaxTokens * 64], nslot[kMaxTokens * 64], uslot[kMaxTokens * 64][kMaxTokens];
  int U = 0;
  for (int sl = 0; sl < slots; ++sl) {
    const int e = s.ids[sl];
    if (e < 0 || e >= E) continue;
    int u = 0;
    while (u < U && uniq[u] != e) ++u;
    if (u == U) uniq[U] = e, nslot[U] = 0, ++U;
    uslot[u][nslot[u]++] = sl;
  }

  for (int t = 0; t < M; ++t) {
    float xf[8192];
    for (int k = 0; k < K; ++k) xf[k] = __half2float(s.x[(size_t)t * K + k]);
    quantize_row(xf, K, &s.xq[(size_t)t * K], &s.xd[(size_t)t * G13p], &s.xs[(size_t)t * G13p]);
  }
  for (int sl = 0; sl < slots; ++sl) {  // the padding of the activation scales of the down projection
    for (int b = G2; b < G2p; ++b) s.ad[(size_t)sl * G2p + b] = 0.f, s.as[(size_t)sl * G2p + b] = 0;
  }

  // 1. gate_up and act(gate) * up: items of 32 gate rows and the 32 matching up rows of one expert, for all slots of
  // the expert; their 32 outputs are one block of the down projection's input, quantized right away.
  const int chunks1 = I / QK;
  p.run(U * chunks1, [&](int item) {
    const int u = item / chunks1, blk = item % chunks1, r0 = blk * QK;
    const uint8_t* we = c.w13 + (size_t)uniq[u] * w13_exp;
    const uint16_t* de = reinterpret_cast<const uint16_t*>(c.d13) + (size_t)uniq[u] * d13_exp;
    for (int j = 0; j < nslot[u]; ++j) {
      const int sl = uslot[u][j], t = sl / top_k;
      const int8_t* xq = &s.xq[(size_t)t * K];
      const float* xd = &s.xd[(size_t)t * G13p];
      const int32_t* xs = &s.xs[(size_t)t * G13p];
      float a[QK];
      for (int r = 0; r < QK; ++r) {
        const int g = r0 + r, up = I + r0 + r;
        const float gv = row_dot(we + g * w13_row, de + (size_t)g * G13, xq, xd, xs, G13);
        const float uv = row_dot(we + up * w13_row, de + (size_t)up * G13, xq, xd, xs, G13);
        a[r] = act_fn(gv, c.act) * uv;
      }
      quantize_block(a, blk, &s.aq[(size_t)sl * I], &s.ad[(size_t)sl * G2p], &s.as[(size_t)sl * G2p]);
    }
  });
  const auto c1 = clk::now();
  const auto c2 = c1;

  // 3. down: output rows in chunks, each the weighted sum over the slots of its token.
  constexpr int R2 = 32;
  const int chunks2 = (K + R2 - 1) / R2;
  p.run(chunks2, [&](int item) {
    const int r0 = item * R2, r1 = std::min(K, r0 + R2);
    for (int t = 0; t < M; ++t) {
      float accum[R2] = {};
      for (int k = 0; k < top_k; ++k) {
        const int sl = t * top_k + k, e = s.ids[sl];
        if (e < 0 || e >= E) continue;
        const float wgt = s.tw[sl];
        const uint8_t* we = c.w2 + (size_t)e * w2_exp;
        const uint16_t* de = reinterpret_cast<const uint16_t*>(c.d2) + (size_t)e * d2_exp;
        for (int r = r0; r < r1; ++r) {
          accum[r - r0] += wgt * row_dot(we + r * w2_row, de + (size_t)r * G2, &s.aq[(size_t)sl * I],
                                         &s.ad[(size_t)sl * G2p], &s.as[(size_t)sl * G2p], G2);
        }
      }
      for (int r = r0; r < r1; ++r) s.out[(size_t)t * K + r] = __float2half(accum[r - r0]);
    }
  });
  if (g_prof.every) {
    const auto c3 = clk::now();
    if (g_prof.last.time_since_epoch().count()) g_prof.add(0, g_prof.last, c0);
    g_prof.add(1, c0, c1), g_prof.add(2, c1, c2), g_prof.add(3, c2, c3), g_prof.add(4, c0, c3);
    g_prof.last = c0;
    g_prof.tick();
  }
}

}  // namespace

// dp4a_w4a8.cu
void cpu_moe_post(const void* x, const void* ids, const void* tw, void* hx, void* hids, void* htw, int nx_bytes,
                  int nids, unsigned long long call, void* mb, unsigned int* seq, cudaStream_t st);
void cpu_moe_wait(void* out, const void* hout, int nx_bytes, void* mb, const unsigned int* seq, cudaStream_t st,
                  int report = 0);

namespace {

// The checks and the parameter block of a call.
Call* make_call(const torch::Tensor& x, const torch::Tensor& w13q, const torch::Tensor& w13d, const torch::Tensor& w2q,
                const torch::Tensor& w2d, const torch::Tensor& topk_ids, const torch::Tensor& topk_weights,
                const torch::Tensor& out, int64_t act, bool captured) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.is_contiguous());
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat && topk_weights.is_contiguous());
  const int M = x.size(0), K = x.size(1), N13 = w13q.size(1), I = N13 / 2, top_k = topk_ids.size(1);
  TORCH_CHECK(w13q.size(2) == K / 8 && w2q.size(1) == K && w2q.size(2) == I / 8 && K % 64 == 0 && I % 64 == 0);  // even block counts
  TORCH_CHECK(M <= g_max_tokens && I <= 4096 && K <= 8192 && top_k <= 64);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  (!out.defined() || reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0),
              "dp4a CPU MoE: x and out must be 16-byte aligned");
  std::lock_guard<std::mutex> lk(g_mutex);
  Buffers* b = buffers(K, top_k);
  Call* c = captured ? new Call : &g_ring[g_ring_pos++ % kRing];
  *c = Call{b, host_pointer(w13q), host_pointer(w13d), host_pointer(w2q), host_pointer(w2d),
            M, K, N13, I, top_k, (int)w13q.size(0), (int)act};
  c->key = w13q.data_ptr();
  return c;
}

}  // namespace

// x [M, K] fp16 (GPU); w13q [E, 2 I, K / 8], w13d [E, 2 I, K / 32]; w2q [E, K, I / 8], w2d [E, K, I / 32] (pinned host
// memory, UVA views); topk_ids [M, top_k] int32, topk_weights [M, top_k] fp32 (GPU); out [M, K] fp16 (GPU) =
// sum_k topk_weights * expert_k(x), written asynchronously on the current stream. act: 0 silu, 1 gelu, 2 gelu_tanh.
void w4a8_moe_cpu(torch::Tensor x, torch::Tensor w13q, torch::Tensor w13d, torch::Tensor w2q, torch::Tensor w2d,
                  torch::Tensor topk_ids, torch::Tensor topk_weights, torch::Tensor out, int64_t act) {
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kHalf);
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  const int M = x.size(0), K = x.size(1), top_k = topk_ids.size(1);
  if (M == 0) return;
  cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(st, &capture);
  Call* c = make_call(x, w13q, w13d, w2q, w2d, topk_ids, topk_weights, out, act,
                      capture != cudaStreamCaptureStatusNone);
  Buffers* b = c->b;
  const int nx = M * K * (int)sizeof(half);
  if (M > kMaxTokens && capture == cudaStreamCaptureStatusNone) {
    // Batches: the inputs and the result copied by the copy engines (6 GB/s) instead of the single-block kernels.
    TORCH_CHECK(cudaMemcpyAsync(b->x, x.data_ptr(), nx, cudaMemcpyDeviceToHost, st) == cudaSuccess);
    TORCH_CHECK(cudaMemcpyAsync(b->ids, topk_ids.data_ptr(), M * top_k * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess);
    TORCH_CHECK(cudaMemcpyAsync(b->tw, topk_weights.data_ptr(), M * top_k * 4, cudaMemcpyDeviceToHost, st) ==
                cudaSuccess);
    cpu_moe_post(nullptr, nullptr, nullptr, b->x, b->ids, b->tw, 0, 0, reinterpret_cast<unsigned long long>(c), b->mb,
                 b->seq, st);
    cpu_moe_wait(nullptr, b->out, 0, b->mb, b->seq, st);
    TORCH_CHECK(cudaMemcpyAsync(out.data_ptr(), b->out, nx, cudaMemcpyHostToDevice, st) == cudaSuccess);
    return;
  }
  cpu_moe_post(x.data_ptr(), topk_ids.data_ptr(), topk_weights.data_ptr(), b->x, b->ids, b->tw, nx, M * top_k,
               reinterpret_cast<unsigned long long>(c), b->mb, b->seq, st);
  cpu_moe_wait(out.data_ptr(), b->out, nx, b->mb, b->seq, st);
}

// The GPU/CPU split of a prefill (eager only): w4a8_moe_cpu_split_post starts the CPU's share, the experts from e_lo
// on, and returns at once; the caller then launches the GPU's share (the experts below e_lo, w4a8_moe's e_hi), and
// w4a8_moe_cpu_split_wait(out) waits for the CPU and writes its share into out [M, K] fp16, both on the current stream.
void w4a8_moe_cpu_split_post(torch::Tensor x, torch::Tensor w13q, torch::Tensor w13d, torch::Tensor w2q,
                             torch::Tensor w2d, torch::Tensor topk_ids, torch::Tensor topk_weights, int64_t act,
                             int64_t e_lo) {
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  const int M = x.size(0), K = x.size(1), top_k = topk_ids.size(1);
  TORCH_CHECK(M > 0 && e_lo >= 0 && e_lo < w13q.size(0));
  cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(st, &capture);
  TORCH_CHECK(capture == cudaStreamCaptureStatusNone, "dp4a CPU MoE: the split cannot be captured in a CUDA graph");
  Call* c = make_call(x, w13q, w13d, w2q, w2d, topk_ids, topk_weights, torch::Tensor(), act, false);
  c->e_lo = (int)e_lo, c->split = true;
  Buffers* b = c->b;
  TORCH_CHECK(cudaMemcpyAsync(b->x, x.data_ptr(), (size_t)M * K * sizeof(half), cudaMemcpyDeviceToHost, st) ==
              cudaSuccess);
  TORCH_CHECK(cudaMemcpyAsync(b->ids, topk_ids.data_ptr(), M * top_k * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess);
  TORCH_CHECK(cudaMemcpyAsync(b->tw, topk_weights.data_ptr(), M * top_k * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess);
  cpu_moe_post(nullptr, nullptr, nullptr, b->x, b->ids, b->tw, 0, 0, reinterpret_cast<unsigned long long>(c), b->mb,
               b->seq, st);
}

void w4a8_moe_cpu_split_wait(torch::Tensor out) {
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::kHalf && g_buffers != nullptr);
  const c10::cuda::OptionalCUDAGuard guard(out.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
  Buffers* b = g_buffers;
  cpu_moe_wait(nullptr, b->out, 0, b->mb, b->seq, st, 1);
  TORCH_CHECK(cudaMemcpyAsync(out.data_ptr(), b->out, out.numel() * sizeof(half), cudaMemcpyHostToDevice, st) ==
              cudaSuccess);
}

// The number of experts n_g (from expert 0) of the GPU's share of a batch of M tokens and E experts (top_k 8), so that
// both shares take about as long by the models of Balance: 0 = all on the CPU, E = all on the GPU.
int64_t w4a8_cpu_moe_split(int64_t M, int64_t E, int64_t layer) {
  if (M > g_max_tokens) return E;
  if (M <= kMaxTokens || !g_split) return 0;
  const int top_k = g_buffers ? g_buffers->top_k : 8;
  const double slots = (double)M * top_k;
  const double rc = g_balance.rate_c.load(std::memory_order_relaxed), rg = g_balance.rate_g.load(std::memory_order_relaxed);
  thread_local std::vector<double> suf;
  g_loads.suffix(reinterpret_cast<const void*>(layer), (int)E, suf);
  // The time of the slower share for each n_g (the GPU's experts below n_g); a split must beat the GPU alone by 5 %.
  auto cost = [&](int n) {
    const double cpu_slots = slots * suf[n];
    const double cpu = n < E ? rc * (cpu_slots + 0.5 * std::min<double>(E - n, cpu_slots)) : 0.0;
    const double gpu = n > 0 ? Balance::gpu_fixed((int)M) + n * rg * Balance::gpu_scale((slots - cpu_slots) / n) : 0.0;
    return std::max(cpu, gpu);
  };
  int best = 0;
  double best_cost = cost(0);
  for (int n = 4; n <= E - 4; ++n) {
    const double t = cost(n);
    if (t < best_cost) best = n, best_cost = t;
  }
  return best_cost < 0.95 * cost((int)E) ? best : E;
}

int64_t w4a8_cpu_moe_threads() { return pool().threads(); }

int64_t w4a8_cpu_moe_max_tokens() { return g_max_tokens; }
