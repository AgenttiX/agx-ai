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

#include <algorithm>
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
#include <sys/mman.h>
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

// FP32 -> FP16 bits, rounding to nearest even.
inline uint16_t f2h_bits(float f) {
#if AGX_CPU_MOE_SIMD
  return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#else
  const __half h = __float2half_rn(f);
  return *reinterpret_cast<const uint16_t*>(&h);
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

// R weight rows (each nb blocks, nb even) with one quantized activation row, for decode: as row_dot (out[i] is
// bit-identical to row_dot(w[i], wd[i], ...)), but the activation's loads and the loop are shared and R rows of weights
// are loaded at once, optionally with software prefetches g_prefetch bytes ahead in each row (and its scales). The
// weights stream from RAM, and on the T480 (i7-8550U, Kaby Lake R, DDR4-2400) the L2 prefetcher stops at every 4 KiB
// boundary (also on huge pages): a MoE layer of Qwen4-35B-A3B's 8 experts took 0.51 instead of 0.63 ms with 4 threads
// (row pairs and VLLM_DP4A_CPU_MOE_PREFETCH=1024, 28 instead of 23 GB/s). Off by default (0), as on the T550's
// i7-1260P software prefetches 2-8 rows ahead were slower (not measured with this kernel).
const int g_prefetch = [] {
  const char* v = std::getenv("VLLM_DP4A_CPU_MOE_PREFETCH");
  return v ? std::max(0, std::atoi(v)) / 64 * 64 : 0;
}();
//
// SG = 4: compact scales, one per 4 blocks (wd[i] has nb / 4 of them; nb a multiple of 8), for checkpoints whose
// scales repeat 4 times (e.g. GPTQ's group 128 regrouped to 32, compact_scales below); the same products in the same
// order, so bit-identical to SG = 1 over the repeated scales, from 8 % fewer bytes.
template <int R, int SG = 1>
inline void multi_row_dot(const uint8_t* const* w, const uint16_t* const* wd, const int8_t* q, const float* d,
                          const int32_t* s, int nb, float* out) {
  static_assert(SG == 1 || SG == 4);
#if AGX_CPU_MOE_SIMD
  // The 8 blocks' scales in the order of the block sums (0, 2, 4, 6, 1, 3, 5, 7); with SG = 4, blocks 0-3 have the
  // first scale and 4-7 the second.
  const __m256i order = SG == 1 ? _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7) : _mm256_setr_epi32(0, 0, 1, 1, 0, 0, 1, 1);
  const __m256i m4 = _mm256_set1_epi8(0x0f);
  const __m256i one = _mm256_set1_epi16(1);
  // hadd_epi32 for sums that fit in int16, with fewer micro-operations (a pack and a madd instead of two shuffles and an
  // addition, and hadd is far slower on Intel's efficiency cores). Each value of v is a sum of 8 products of at most
  // 15 x 128, a pair of them at most 30720.
  auto hadd = [&](__m256i a, __m256i c) { return _mm256_madd_epi16(_mm256_packs_epi32(a, c), one); };
  __m256 acc[R];
  for (int i = 0; i < R; ++i) acc[i] = _mm256_setzero_ps();
  const int pf = g_prefetch;
  for (int b = 0; b < nb; b += 8) {
    const int m = std::min(8, nb - b);
    if (pf > 0) {
      for (int i = 0; i < R; ++i) {  // prefetches past the row's end are harmless (no faults)
        _mm_prefetch(reinterpret_cast<const char*>(w[i] + b * 16 + pf), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w[i] + b * 16 + pf + 64), _MM_HINT_T0);
        if ((b & (32 * SG - 1)) == 0) {
          _mm_prefetch(reinterpret_cast<const char*>(wd[i] + (b + pf / 8) / SG), _MM_HINT_T0);
        }
      }
    }
    const __m256i sb = _mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + b)), 3);
    const __m256 db = _mm256_loadu_ps(d + b);
    __m256i v[R][4];
    for (int j = 0; j < 4; ++j) {
      if (2 * j >= m) {
        for (int i = 0; i < R; ++i) v[i][j] = _mm256_setzero_si256();
        continue;
      }
      const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + (b / 2 + j) * 64));
      const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + (b / 2 + j) * 64 + 32));
      for (int i = 0; i < R; ++i) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[i] + (b + 2 * j) * 16));
        const __m256i lo = _mm256_and_si256(raw, m4), hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
#if defined(__AVXVNNI__)
        v[i][j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), lo, x0), hi, x1);
#else
        v[i][j] = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), one),
                                   _mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), one));
#endif
      }
    }
    for (int i = 0; i < R; ++i) {
      const __m256i sum = _mm256_sub_epi32(hadd(hadd(v[i][0], v[i][1]), hadd(v[i][2], v[i][3])), sb);
      __m128i wdv;
      if constexpr (SG == 4) {
        int32_t two;
        std::memcpy(&two, wd[i] + b / 4, 4);
        wdv = _mm_cvtsi32_si128(two);
      } else if (m == 8) {
        wdv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wd[i] + b));
      } else {  // do not read past the row's scales
        alignas(16) uint16_t tmp[8] = {};
        std::memcpy(tmp, wd[i] + b, m * sizeof(uint16_t));
        wdv = _mm_load_si128(reinterpret_cast<const __m128i*>(tmp));
      }
      const __m256 sc = _mm256_mul_ps(_mm256_permutevar8x32_ps(_mm256_cvtph_ps(wdv), order), db);
      acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), sc, acc[i]);
    }
  }
  for (int i = 0; i < R; ++i) out[i] = hsum_ps(acc[i]);
#else
  for (int i = 0; i < R; ++i) {
    if constexpr (SG == 1) {
      out[i] = row_dot(w[i], wd[i], q, d, s, nb);
    } else {
      std::vector<uint16_t> full(nb);
      for (int b = 0; b < nb; ++b) full[b] = wd[i][b / SG];
      out[i] = row_dot(w[i], full.data(), q, d, s, nb);
    }
  }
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
  unsigned int* route_count = nullptr;  // GPU, w4a8_moe_cpu_routed: the finished blocks (0 between calls)
  half* route_logits = nullptr;         // and the router's logits [kRouteLogits]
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
  std::vector<float> part;  // compute_pipelined(): the down output of each slot [slots, K]
  std::vector<int> order;   // compute_pipelined(): the items in claim order
};

// One call's parameters, read by the host function.
struct Call {
  Buffers* b;
  const uint8_t *w13, *d13, *w2, *d2;  // host pointers
  int M, K, N13, I, top_k, E, act;
  int e_lo = 0;        // the CPU computes the experts from e_lo on (the GPU the others)
  bool split = false;  // the GPU computes experts [0, e_lo) meanwhile: both are timed for the balance
  int slot_lo = 0;     // decode: the CPU computes the slots k >= slot_lo of each token (the GPU the others)
  const void* key = nullptr;  // the layer (w13's GPU address), for Loads
  const struct AttnCall* attn = nullptr;  // not null: a QSA decode attention (qsa_decode_cpu below), not an MoE layer
  const uint16_t *c13 = nullptr, *c2 = nullptr;  // compact scales (compact_scales), or null
};

void attn_compute(const AttnCall& a);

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
  // Pageable host memory (past VLLM_UVA_PIN_MAX_GB, offloader/uva.py of v0.34.patch): a plain CPU tensor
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

// The scales of a weight tensor (rows of G per-block FP16 scales) with one scale per 4 blocks, if every 4 consecutive
// scales of each row are equal (e.g. GPTQ's group 128 regrouped to 32 by convert_qwen4_gptq_dp4a.py), else null:
// decode then reads 8 % fewer bytes per expert with bit-identical results (multi_row_dot<R, 4>). Built once per
// tensor on the first call (a copy of a quarter of the scales in RAM, e.g. 0.47 GiB for Qwen4-35B-A3B);
// VLLM_DP4A_CPU_MOE_COMPACT_SCALES=0 turns it off.
const bool g_compact = [] {
  const char* v = std::getenv("VLLM_DP4A_CPU_MOE_COMPACT_SCALES");
  return !(v && v[0] == '0');
}();
std::unordered_map<const uint8_t*, const uint16_t*> g_compact_scales;

const uint16_t* compact_scales(const uint8_t* h, size_t rows, int G) {
  if (!g_compact || G % 8 != 0) return nullptr;
  auto it = g_compact_scales.find(h);
  if (it != g_compact_scales.end()) return it->second;
  const uint16_t* d = reinterpret_cast<const uint16_t*>(h);
  const size_t n = rows * (size_t)G / 4;
  bool same = true;
  for (size_t i = 0; i < n && same; ++i) {
    same = d[4 * i] == d[4 * i + 1] && d[4 * i] == d[4 * i + 2] && d[4 * i] == d[4 * i + 3];
  }
  uint16_t* out = nullptr;
  if (same) {
    const size_t bytes = (n * sizeof(uint16_t) + (2 << 20) - 1) / (2 << 20) * (2 << 20);
    out = static_cast<uint16_t*>(std::aligned_alloc(2 << 20, bytes));
    TORCH_CHECK(out != nullptr, "dp4a CPU MoE: no memory for the compact scales");
    madvise(out, bytes, MADV_HUGEPAGE);
    for (size_t i = 0; i < n; ++i) out[i] = d[4 * i];
    static bool logged = false;
    if (!logged) {
      logged = true;
      std::fprintf(stderr,
                   "[dp4a cpu moe] compact scales: one per 4 blocks (VLLM_DP4A_CPU_MOE_COMPACT_SCALES=0: off)\n");
    }
  }
  g_compact_scales.emplace(h, out);
  return out;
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
    } else if (c->attn) {
      attn_compute(*c->attn);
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

// The mailbox and its CPU thread, shared by the MoE layers and the QSA decode attention (created by the first call
// of either).
Buffers* mailbox_buffers() {
  if (g_buffers) return g_buffers;
  Buffers* b = new Buffers;
  TORCH_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&b->mb), 64, cudaHostAllocMapped) == cudaSuccess);
  std::memset(reinterpret_cast<void*>(b->mb), 0, 64);
  constexpr size_t kRouteLogits = 1024;
  constexpr size_t gpu_bytes = 128 + kRouteLogits * sizeof(half);
  TORCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&b->seq), gpu_bytes) == cudaSuccess);
  TORCH_CHECK(cudaMemset(b->seq, 0, gpu_bytes) == cudaSuccess);
  b->route_count = b->seq + 16;
  b->route_logits = reinterpret_cast<half*>(b->seq + 32);
  std::thread([b] { waiter(b); }).detach();
  g_buffers = b;
  return b;
}

// The MoE's pinned buffers, sized by the first MoE call.
Buffers* buffers(int K, int top_k) {
  Buffers* b = mailbox_buffers();
  if (b->K) {
    TORCH_CHECK(b->K == K && b->top_k == top_k, "dp4a CPU MoE: one model shape per process");
    return b;
  }
  const size_t nx = (size_t)g_max_tokens * K * sizeof(half), nids = (size_t)g_max_tokens * top_k;
  auto up = [](size_t n) { return (n + 63) / 64 * 64; };
  const size_t off_ids = up(nx), off_tw = off_ids + up(nids * 4), off_out = off_tw + up(nids * 4);
  uint8_t* base = nullptr;
  TORCH_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&base), off_out + up(nx), cudaHostAllocMapped) == cudaSuccess);
  std::memset(base, 0, off_out + up(nx));
  b->x = reinterpret_cast<half*>(base);
  b->ids = reinterpret_cast<int32_t*>(base + off_ids);
  b->tw = reinterpret_cast<float*>(base + off_tw);
  b->out = reinterpret_cast<half*>(base + off_out);
  b->top_k = top_k;
  b->K = K;  // last: K != 0 marks the buffers as ready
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

// By default (VLLM_DP4A_CPU_MOE_PIPELINE=0: the two calls of compute() instead), a decode step's experts in one call of
// the pool, without the barrier between the gate_up and the down projections. Expert u's gate_up items (32 gate and up
// rows each) are followed L experts later (VLLM_DP4A_CPU_MOE_PIPELINE_LAG, default 6) by its down items (kDownRows
// contiguous output rows each of the one expert): G0 .. G(L-1), then G(L) D0, G(L+1) D1, ..., and the last L experts'
// down items at the end. A down item waits for its expert's gate_up items, claimed at least L experts' items earlier.
// Each slot's down output goes to its own FP32 row; the thread that ends the last down item of a chunk of rows weights
// and sums them over the slots in the order of compute(): bit-identical. On the T550 (8 threads), a MoE layer of
// Qwen4-35B-A3B took 7-9 % less time offline (lag 1: 3 % more, lags 4-8: 6-9 % less) and decoded 3 % faster.
const bool g_pipeline = [] { const char* v = std::getenv("VLLM_DP4A_CPU_MOE_PIPELINE"); return !(v && v[0] == '0'); }();
constexpr int kDownRows = 128;
const int g_pipe_lag = [] {
  const char* v = std::getenv("VLLM_DP4A_CPU_MOE_PIPELINE_LAG");
  return v ? std::max(1, std::atoi(v)) : 6;
}();

template <typename GateUp>
void compute_pipelined(const Call& c, int U, const int* uniq, const int* nslot, const int (*uslot)[kMaxTokens],
                       GateUp& gate_up) {
  Buffers& s = *c.b;
  const int M = c.M, K = c.K, I = c.I, top_k = c.top_k, E = c.E;
  const int G2 = I / QK, G2p = (G2 + 7) / 8 * 8;
  const size_t w2_row = (size_t)G2 * 16, w2_exp = (size_t)K * w2_row, d2_exp = (size_t)K * G2;
  const int chunks1 = I / QK, chunks2 = (K + kDownRows - 1) / kDownRows;
  if (U == 0) {
    for (size_t i = 0; i < (size_t)M * K; ++i) s.out[i] = __float2half(0.f);
    return;
  }
  s.part.resize((size_t)M * top_k * K);
  std::atomic<int> ready[kMaxTokens * 64], ended[(8192 + kDownRows - 1) / kDownRows];
  for (int u = 0; u < U; ++u) ready[u].store(0, std::memory_order_relaxed);
  for (int ch = 0; ch < chunks2; ++ch) ended[ch].store(0, std::memory_order_relaxed);
  // The items in claim order: >= 0 a gate_up item (u * chunks1 + block), < 0 a down item -(1 + u * chunks2 + chunk).
  std::vector<int>& order = s.order;
  order.resize((size_t)U * (chunks1 + chunks2));
  const int L = std::min(g_pipe_lag, U);
  int n = 0;
  for (int j = 0; j < U + L; ++j) {
    if (j < U) for (int b = 0; b < chunks1; ++b) order[n++] = j * chunks1 + b;
    if (j >= L) for (int ch = 0; ch < chunks2; ++ch) order[n++] = -(1 + (j - L) * chunks2 + ch);
  }
  // The rows [r0, r1) of every token: sum over its slots of weight * down output, as compute()'s accum.
  auto reduce = [&](int r0, int r1) {
    for (int t = 0; t < M; ++t) {
#if AGX_CPU_MOE_SIMD
      for (int r = r0; r < r1; r += 8) {  // r1 - r0 is a multiple of QK
        __m256 acc = _mm256_setzero_ps();
        for (int k = c.slot_lo; k < top_k; ++k) {
          const int sl = t * top_k + k, e = s.ids[sl];
          if (e < 0 || e >= E) continue;
          acc = _mm256_fmadd_ps(_mm256_set1_ps(s.tw[sl]), _mm256_loadu_ps(&s.part[(size_t)sl * K + r]), acc);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(&s.out[(size_t)t * K + r]),
                         _mm256_cvtps_ph(acc, _MM_FROUND_TO_NEAREST_INT));
      }
#else
      for (int r = r0; r < r1; ++r) {
        float acc = 0.f;
        for (int k = c.slot_lo; k < top_k; ++k) {
          const int sl = t * top_k + k, e = s.ids[sl];
          if (e >= 0 && e < E) acc = std::fma(s.tw[sl], s.part[(size_t)sl * K + r], acc);
        }
        s.out[(size_t)t * K + r] = __float2half(acc);
      }
#endif
    }
  };
  auto down = [&](int u, int ch) {
    const int r0 = ch * kDownRows, r1 = std::min(K, r0 + kDownRows);
    while (ready[u].load(std::memory_order_acquire) < chunks1) _mm_pause();
    const uint8_t* we = c.w2 + (size_t)uniq[u] * w2_exp;
    const uint16_t* de = reinterpret_cast<const uint16_t*>(c.d2) + (size_t)uniq[u] * d2_exp;
    const uint16_t* ce = c.c2 ? c.c2 + (size_t)uniq[u] * d2_exp / 4 : nullptr;  // compact scales, as compute()
    for (int r = r0; r < r1; r += 2) {  // two rows at a time, for each slot of the expert (the rows then in L1)
      const uint8_t* wr[2] = {we + r * w2_row, we + (r + 1) * w2_row};
      for (int j = 0; j < nslot[u]; ++j) {
        const int sl = uslot[u][j];
        const int8_t* aq = &s.aq[(size_t)sl * I];
        const float* ad = &s.ad[(size_t)sl * G2p];
        const int32_t* as = &s.as[(size_t)sl * G2p];
        float* o = &s.part[(size_t)sl * K + r];
        if (ce) {
          const uint16_t* cr[2] = {ce + (size_t)r * G2 / 4, ce + (size_t)(r + 1) * G2 / 4};
          multi_row_dot<2, 4>(wr, cr, aq, ad, as, G2, o);
        } else {
          const uint16_t* dr[2] = {de + (size_t)r * G2, de + (size_t)(r + 1) * G2};
          multi_row_dot<2>(wr, dr, aq, ad, as, G2, o);
        }
      }
    }
    if (ended[ch].fetch_add(1, std::memory_order_acq_rel) == U - 1) reduce(r0, r1);
  };
  pool().run(n, [&](int i) {
    const int it = order[i];
    if (it < 0) {
      down((-it - 1) / chunks2, (-it - 1) % chunks2);
      return;
    }
    gate_up(it / chunks1, it % chunks1);
    ready[it / chunks1].fetch_add(1, std::memory_order_release);
  });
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
    if (e < 0 || e >= E || sl % top_k < c.slot_lo) continue;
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
  auto gate_up = [&](int u, int blk) {
    const int r0 = blk * QK;
    const uint8_t* we = c.w13 + (size_t)uniq[u] * w13_exp;
    const uint16_t* de = reinterpret_cast<const uint16_t*>(c.d13) + (size_t)uniq[u] * d13_exp;
    const uint16_t* ce = c.c13 ? c.c13 + (size_t)uniq[u] * d13_exp / 4 : nullptr;
    for (int j = 0; j < nslot[u]; ++j) {
      const int sl = uslot[u][j], t = sl / top_k;
      const int8_t* xq = &s.xq[(size_t)t * K];
      const float* xd = &s.xd[(size_t)t * G13p];
      const int32_t* xs = &s.xs[(size_t)t * G13p];
      float a[QK];
      for (int r = 0; r < QK; ++r) {  // the gate and the up row in one loop
        const int g = r0 + r, up = I + r0 + r;
        const uint8_t* wr[2] = {we + g * w13_row, we + up * w13_row};
        float gu[2];
        if (ce) {
          const uint16_t* cr[2] = {ce + (size_t)g * G13 / 4, ce + (size_t)up * G13 / 4};
          multi_row_dot<2, 4>(wr, cr, xq, xd, xs, G13, gu);
        } else {
          const uint16_t* dr[2] = {de + (size_t)g * G13, de + (size_t)up * G13};
          multi_row_dot<2>(wr, dr, xq, xd, xs, G13, gu);
        }
        a[r] = act_fn(gu[0], c.act) * gu[1];
      }
      quantize_block(a, blk, &s.aq[(size_t)sl * I], &s.ad[(size_t)sl * G2p], &s.as[(size_t)sl * G2p]);
    }
  };
  if (g_pipeline) {
    compute_pipelined(c, U, uniq, nslot, uslot, gate_up);
    if (g_prof.every) {
      const auto c3 = clk::now();
      if (g_prof.last.time_since_epoch().count()) g_prof.add(0, g_prof.last, c0);
      g_prof.add(4, c0, c3);
      g_prof.last = c0;
      g_prof.tick();
    }
    return;
  }
  p.run(U * chunks1, [&](int item) { gate_up(item / chunks1, item % chunks1); });
  const auto c1 = clk::now();
  const auto c2 = c1;

  // 3. down: output rows in chunks, each the weighted sum over the slots of its token.
  constexpr int R2 = 32;
  const int chunks2 = (K + R2 - 1) / R2;
  p.run(chunks2, [&](int item) {
    const int r0 = item * R2, r1 = std::min(K, r0 + R2);
    for (int t = 0; t < M; ++t) {
      float accum[R2] = {};
      for (int k = c.slot_lo; k < top_k; ++k) {
        const int sl = t * top_k + k, e = s.ids[sl];
        if (e < 0 || e >= E) continue;
        const float wgt = s.tw[sl];
        const uint8_t* we = c.w2 + (size_t)e * w2_exp;
        const uint16_t* de = reinterpret_cast<const uint16_t*>(c.d2) + (size_t)e * d2_exp;
        const uint16_t* ce = c.c2 ? c.c2 + (size_t)e * d2_exp / 4 : nullptr;
        const int8_t* aq = &s.aq[(size_t)sl * I];
        const float* ad = &s.ad[(size_t)sl * G2p];
        const int32_t* as = &s.as[(size_t)sl * G2p];
        int r = r0;
        for (; r + 2 <= r1; r += 2) {  // two rows at a time
          const uint8_t* wr[2] = {we + r * w2_row, we + (r + 1) * w2_row};
          float o[2];
          if (ce) {
            const uint16_t* cr[2] = {ce + (size_t)r * G2 / 4, ce + (size_t)(r + 1) * G2 / 4};
            multi_row_dot<2, 4>(wr, cr, aq, ad, as, G2, o);
          } else {
            const uint16_t* dr[2] = {de + (size_t)r * G2, de + (size_t)(r + 1) * G2};
            multi_row_dot<2>(wr, dr, aq, ad, as, G2, o);
          }
          accum[r - r0] += wgt * o[0];
          accum[r + 1 - r0] += wgt * o[1];
        }
        for (; r < r1; ++r) {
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
void cpu_moe_route(const void* x, const void* w, int N, int K, int top_k, bool renorm, void* hx, void* hids, void* htw,
                   unsigned long long call, void* mb, unsigned int* seq, unsigned int* count, void* logits,
                   cudaStream_t st);

namespace {

// The checks of a routing on the GPU; returns top_k.
int routing_top_k(const torch::Tensor& topk_ids, const torch::Tensor& topk_weights) {
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.is_contiguous());
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat && topk_weights.is_contiguous());
  return topk_ids.size(1);
}

// The checks and the parameter block of a call.
Call* make_call(const torch::Tensor& x, const torch::Tensor& w13q, const torch::Tensor& w13d, const torch::Tensor& w2q,
                const torch::Tensor& w2d, int top_k, const torch::Tensor& out, int64_t act, bool captured) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 && x.is_contiguous());
  const int M = x.size(0), K = x.size(1), N13 = w13q.size(1), I = N13 / 2;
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
  c->c13 = compact_scales(c->d13, (size_t)w13d.size(0) * N13, K / QK);
  c->c2 = compact_scales(c->d2, (size_t)w2d.size(0) * K, I / QK);
  if (!c->c13 || !c->c2) c->c13 = c->c2 = nullptr;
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
  Call* c = make_call(x, w13q, w13d, w2q, w2d, routing_top_k(topk_ids, topk_weights), out, act,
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

// One decode token (x [1, K]) with its routing: the router's GEMV (router [E, K] fp16 on the GPU), softmax and top-k in
// the kernel that posts the call, then as w4a8_moe_cpu. Capturable.
void w4a8_moe_cpu_routed(torch::Tensor x, torch::Tensor router, torch::Tensor w13q, torch::Tensor w13d,
                         torch::Tensor w2q, torch::Tensor w2d, torch::Tensor out, int64_t top_k, bool renorm,
                         int64_t act) {
  TORCH_CHECK(x.dim() == 2 && x.size(0) == 1 && out.is_contiguous() && out.scalar_type() == at::kHalf);
  TORCH_CHECK(router.is_cuda() && router.scalar_type() == at::kHalf && router.dim() == 2 && router.is_contiguous() &&
              router.size(0) == w13q.size(0) && router.size(1) == x.size(1) &&
              reinterpret_cast<uintptr_t>(router.data_ptr()) % 16 == 0);
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(st, &capture);
  Call* c = make_call(x, w13q, w13d, w2q, w2d, (int)top_k, out, act, capture != cudaStreamCaptureStatusNone);
  Buffers* b = c->b;
  const int K = x.size(1);
  cpu_moe_route(x.data_ptr(), router.data_ptr(), router.size(0), K, (int)top_k, renorm, b->x, b->ids, b->tw,
                reinterpret_cast<unsigned long long>(c), b->mb, b->seq, b->route_count, b->route_logits, st);
  cpu_moe_wait(out.data_ptr(), b->out, K * (int)sizeof(half), b->mb, b->seq, st);
}

// The GPU/CPU split of a decode step (VLLM_DP4A_CPU_MOE_GPU_SLOTS; capturable): w4a8_moe_cpu_post starts the CPU's
// share, the slots k >= slot_lo of each token, and returns at once; the caller then computes the slots below slot_lo
// on the GPU (from the pinned RAM over PCIe), and w4a8_moe_cpu_wait(out) waits for the CPU and writes its share into
// out [M, K] fp16, both on the current stream.
void w4a8_moe_cpu_post(torch::Tensor x, torch::Tensor w13q, torch::Tensor w13d, torch::Tensor w2q, torch::Tensor w2d,
                       torch::Tensor topk_ids, torch::Tensor topk_weights, int64_t act, int64_t slot_lo) {
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  const int M = x.size(0), K = x.size(1), top_k = topk_ids.size(1);
  TORCH_CHECK(M > 0 && M <= kMaxTokens && slot_lo >= 0 && slot_lo < top_k);
  cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(st, &capture);
  Call* c = make_call(x, w13q, w13d, w2q, w2d, routing_top_k(topk_ids, topk_weights), torch::Tensor(), act,
                      capture != cudaStreamCaptureStatusNone);
  c->slot_lo = (int)slot_lo;
  Buffers* b = c->b;
  cpu_moe_post(x.data_ptr(), topk_ids.data_ptr(), topk_weights.data_ptr(), b->x, b->ids, b->tw,
               M * K * (int)sizeof(half), M * top_k, reinterpret_cast<unsigned long long>(c), b->mb, b->seq, st);
}

void w4a8_moe_cpu_wait(torch::Tensor out) {
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::kHalf && g_buffers != nullptr);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "dp4a CPU MoE: out must be 16-byte aligned");
  const c10::cuda::OptionalCUDAGuard guard(out.device());
  Buffers* b = g_buffers;
  cpu_moe_wait(out.data_ptr(), b->out, (int)(out.numel() * sizeof(half)), b->mb, b->seq,
               c10::cuda::getCurrentCUDAStream().stream());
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
  Call* c = make_call(x, w13q, w13d, w2q, w2d, routing_top_k(topk_ids, topk_weights), torch::Tensor(), act, false);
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
  const int top_k = g_buffers && g_buffers->top_k ? g_buffers->top_k : 8;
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

// ---------------------------------------------------------------------------------------------------------------
// The QSA decode attention of Qwen4Exp on the CPU, for a KV cache in pinned host memory (kv_cache_host of v0.34.patch).
//
// With the cache in RAM, a decode step's QSA layer reads it over PCIe (~3 GB/s on the T480's PCIe 3.0 x4): the
// indexer's compressed keys (256 bytes per 4 tokens, ~6.4 MB per layer at 100k tokens) and the 2048 selected tokens'
// K/V (2 MB). The CPU reads the same RAM at ~15-20 GB/s and is idle during the attention (its MoE comes after), so the
// step posts the layer's queries to the mailbox and the CPU computes, as the GPU kernels would for one query row:
// - the indexer's scores of the visible compressed blocks: the sum over its heads of relu(q_h . k), FP16 keys, or
//   FP8 E4M3 keys (indexer_kv_dtype "fp8", 2026-12-21: half the bytes to read), decoded as the K/V below;
// - the top-k blocks (all of them if there are no more), expanded to their tokens plus the open group's tail
//   (expand_qsa_block_indices);
// - the sparse attention over those tokens per KV head with its 8 query heads, FP8 e4m3 K/V decoded as qsa_cc.cu does
//   (x 2^-8, folded into the scales), softmax in exp2 units, the output rounded to FP16 and multiplied by
//   sigmoid(gate) in FP32. Or an NVFP4 K/V cache (Qwen4's QAT format, 2026-12-20: rows of 128 bytes of E2M1 pairs and
//   16 E4M3 scales, one per 16 values), its nibbles mapped to signed bytes with one shuffle (decode16_nv).
// Ties in the top-k may pick other blocks than the GPU's radix select among equal scores.

namespace {

constexpr int kAttnHeadsMax = 64, kAttnDimMax = 256, kAttnGroup = 8;
// The top-k's histogram: the scores are >= 0, so their float bits sort like them; bins of their top 12 bits.
constexpr int kHistShift = 20, kHistBins = 1 << (31 - kHistShift);

// The pinned inputs and output of one call (one query row), shared by all layers like the MoE's.
struct AttnBuffers {
  uint8_t* base = nullptr;
  half *qi = nullptr, *q = nullptr, *gate = nullptr, *out = nullptr;
  int32_t *ctab = nullptr, *mtab = nullptr, *scal = nullptr;
  int qi_n = 0, q_n = 0, cw = 0, mw = 0;
};
AttnBuffers* g_attn_buffers = nullptr;

struct AttnCall {
  AttnBuffers* ab;
  const uint8_t *kc, *vc;   // main K/V cache (FP8 bytes) host pointers
  long s_block, s_token, s_head;  // their strides in bytes (the same for K and V)
  int page, kv_heads, heads, dim;
  const uint16_t* ckc;      // the indexer's compressed key cache (FP16) host pointer
  long cs_block, cs_token;  // its strides in elements
  int ck8;                  // its keys as FP8 E4M3 bytes instead (ckc then points to bytes)
  int cpage, iheads, idim, topk_blocks, ratio, cw, mw;
  float score_scale, output_scale;  // the softmax scale x log2(e) and the K scale; V's scale
  int blocks, cblocks;  // the caches' block counts (out-of-range block ids, e.g. of a dummy batch, read nothing)
  int nv;               // an NVFP4 cache (rows of dim / 2 + dim / 16 bytes) instead of FP8
};
constexpr int kAttnRing = 1024;
AttnCall g_attn_ring[kAttnRing];
int g_attn_ring_pos = 0;

// The CPU side's work arrays (used by one call at a time: the mailbox serves the calls in order).
struct AttnWork {
  std::vector<float> logits, part;  // part: per item, G x (2 + dim) floats (m, l, acc)
  std::vector<int> order, tokens, cand;  // cand: the blocks of the threshold's bin of the top-k
  std::vector<long> offs;           // the selected tokens' row offsets
  std::vector<float> scores, tmp;   // scores: per item, tokens x 8 heads
  std::vector<int> hist;            // per item of the score pass, kHistBins counts of the scores' top bits
  std::vector<int> hmax;            // per item, its highest non-empty bin (the scan of the bins starts there)
};
AttnWork g_attn_work;

// VLLM_QSA_CPU_PROFILE=N: every N calls, the mean time of the phases (ms).
struct AttnProf {
  int every = [] { const char* v = std::getenv("VLLM_QSA_CPU_PROFILE"); return v ? std::atoi(v) : 0; }();
  int n = 0;
  double t[4] = {};
  void tick() {
    if (++n < every) return;
    std::fprintf(stderr, "[qsa cpu decode] per call (ms): scores %.3f, top-k %.3f, attention %.3f, merge %.3f\n",
                 t[0] / n, t[1] / n, t[2] / n, t[3] / n);
    n = 0;
    for (double& v : t) v = 0;
  }
};
AttnProf g_attn_prof;


#if AGX_CPU_MOE_SIMD
inline __m256 load8h(const uint16_t* p) { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }
// 16 FP8 e4m3 bytes -> 16 floats x 2^-8: the e4m3 bits shifted into FP16's (exponent bias 7 read as 15). With the
// byte in the high half of a 16-bit lane, an arithmetic shift right by 1 puts the sign at bits 15 and 14 and the rest
// at 13..7; clearing bit 14 gives (b & 0x80) << 8 | (b & 0x7F) << 7 in 3 integer operations instead of 5.
inline void decode16_fp8(const uint8_t* p, __m256& lo, __m256& hi) {
  const __m256i x = _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 8);
  const __m256i h = _mm256_and_si256(_mm256_srai_epi16(x, 1), _mm256_set1_epi16((short)0xBFFF));
  lo = _mm256_cvtph_ps(_mm256_castsi256_si128(h));
  hi = _mm256_cvtph_ps(_mm256_extracti128_si256(h, 1));
}
// The scales of an NVFP4 row as floats (see decode16_nv), once per row: decode16_nv reads its group's scale with a
// broadcast load instead of converting it per 16 values (a scalar F16C conversion, a multiply and a broadcast: the
// attention 9 % faster, bit-identical). Head size 256: the 16 scale bytes in one vector.
inline void nv_row_scales(const uint8_t* row, int dim, float* s) {
  if (dim == 256) {
    __m256 lo, hi;
    decode16_fp8(row + 128, lo, hi);  // the scales are >= 0 (the store's E4M3 of a group's maximum)
    _mm256_store_ps(s, _mm256_mul_ps(lo, _mm256_set1_ps(128.f)));
    _mm256_store_ps(s + 8, _mm256_mul_ps(hi, _mm256_set1_ps(128.f)));
  } else {
    for (int j = 0; j < dim / 16; ++j) s[j] = h2f((uint16_t)((row[dim / 2 + j] & 0x7F) << 7)) * 128.f;
  }
}
// 16 values of an NVFP4 row from dimension d (a multiple of 16): 8 bytes of E2M1 pairs (dimension 2j in the low,
// 2j + 1 in the high nibble of byte j) and the group's E4M3 scale at half_dim + d / 16. The nibbles in dimension
// order index a table of their values x 2 as signed bytes; the scale s[d / 16] of nv_row_scales (x 2^-8 from
// fp8_scalar's decode, times 2^7) undoes both factors.
inline void decode16_nv(const uint8_t* row, int d, const float* s, __m256& lo, __m256& hi) {
  const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i x = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + d / 2));
  const __m128i m = _mm_set1_epi8(0x0F);
  const __m128i nib = _mm_unpacklo_epi8(_mm_and_si128(x, m), _mm_and_si128(_mm_srli_epi16(x, 4), m));
  const __m128i v = _mm_shuffle_epi8(lut, nib);
  const __m256 sc = _mm256_broadcast_ss(s + d / 16);
  lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)), sc);
  hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8))), sc);
}
#endif
#if AGX_CPU_MOE_SIMD
// The sums of 8 vectors: lane g of the result is the sum of the lanes of s[g].
inline __m256 hsum8_ps(const __m256* s) {
  const __m256 t0 = _mm256_hadd_ps(s[0], s[1]), t1 = _mm256_hadd_ps(s[2], s[3]);
  const __m256 t2 = _mm256_hadd_ps(s[4], s[5]), t3 = _mm256_hadd_ps(s[6], s[7]);
  const __m256 u0 = _mm256_hadd_ps(t0, t1), u1 = _mm256_hadd_ps(t2, t3);
  return _mm256_add_ps(_mm256_permute2f128_ps(u0, u1, 0x20), _mm256_permute2f128_ps(u0, u1, 0x31));
}

// 2^x for x <= 0 (relative error ~2e-7; 0 below -126): 2^round(x) times a minimax polynomial of 2^f, |f| <= 0.5.
inline __m256 exp2_ps(__m256 x) {
  const __m256 live = _mm256_cmp_ps(x, _mm256_set1_ps(-126.f), _CMP_GE_OQ);
  x = _mm256_max_ps(x, _mm256_set1_ps(-126.f));
  const __m256 r = _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 f = _mm256_sub_ps(x, r);
  __m256 p = _mm256_set1_ps(1.535336188319500e-4f);
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.339887440266574e-3f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.618437357674640e-3f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(5.550332471162809e-2f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.402264791363012e-1f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.931472028550421e-1f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
  const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(r), _mm256_set1_epi32(127)), 23);
  return _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(e)), live);
}
#endif
inline float fp8_scalar(uint8_t b) { return h2f((uint16_t)(((b & 0x80) << 8) | ((b & 0x7F) << 7))); }
// Dimension d of an NVFP4 row (see decode16_nv).
inline float nv_scalar(const uint8_t* row, int d, int half_dim) {
  static constexpr float kE2m1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  const uint8_t b = row[d / 2];
  return kE2m1[d & 1 ? b >> 4 : b & 15] * h2f((uint16_t)((row[half_dim + d / 16] & 0x7F) << 7)) * 256.f;
}

void attn_compute(const AttnCall& a) {
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  auto t1 = t0, t2 = t0, t3 = t0;
  AttnBuffers& ab = *a.ab;
  AttnWork& w = g_attn_work;
  Pool& p = pool();
  const int nt = p.threads();
  // Clamped to the block tables: a dummy batch (CUDA graph capture) may carry anything.
  const int pos = std::min(std::max(ab.scal[1], -1), a.mw * a.page - 1);
  const int V = std::min(std::max(ab.scal[0], 0), std::min(a.cw * a.cpage, (pos + 1) / a.ratio));
  const int G = a.heads / a.kv_heads, D = a.dim, IH = a.iheads, ID = a.idim;

  // The indexer's scores of the visible compressed blocks.
  // FP8 keys decode to their values x 2^-8 (decode16_fp8): the 2^8 goes into the query (exact).
  float qi[4 * 128];
  const float qs = a.ck8 ? 256.f : 1.f;
  for (int i = 0; i < IH * ID; ++i) qi[i] = h2f(reinterpret_cast<const uint16_t*>(ab.qi)[i]) * qs;
  if ((int)w.logits.size() < V) w.logits.resize(V);
  const int nb = std::min(V, a.topk_blocks);
  if (V > a.topk_blocks) {
    const int items = std::min(nt * 4, (V + 255) / 256);
    w.hist.assign((size_t)items * kHistBins, 0);
    w.hmax.assign(items, 0);
    p.run(items, [&](int it) {
      const int c0 = (int)((int64_t)V * it / items), c1 = (int)((int64_t)V * (it + 1) / items);
      int* hist = w.hist.data() + (size_t)it * kHistBins;
      int top = 0;
      auto bin = [&top](float x) {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        const int b = (int)(u >> kHistShift);
        top = std::max(top, b);
        return b;
      };
      // Page by page (one block-table lookup per page), two keys per pass: each of the query's vectors is loaded once
      // for both, into 8 independent FMA chains, and the 2 x 4 dot products reduced together. (One key per pass with
      // 4 chains of 16 dependent FMAs, its 72 loads and 4 horizontal sums took ~0.43 ms per layer at 100k tokens for
      // FP16 and FP8 keys alike, bound by the core, not by the RAM.)
      for (int c = c0; c < c1;) {
        const int pg = c / a.cpage, r0 = c % a.cpage, n = std::min(c1 - c, a.cpage - r0);
        const int blk = ab.ctab[pg];
        if (blk < 0 || blk >= a.cblocks) {
          for (int i = 0; i < n; ++i) w.logits[c + i] = 0.f;
          hist[0] += n;
          c += n;
          continue;
        }
        const long off = (long)blk * a.cs_block + (long)r0 * a.cs_token;
#if AGX_CPU_MOE_SIMD
        if (IH == 4 && ID % 16 == 0) {
          auto key16 = [&a](long o, __m256& k0, __m256& k1) {
            if (a.ck8) {
              decode16_fp8(reinterpret_cast<const uint8_t*>(a.ckc) + o, k0, k1);
            } else {
              k0 = load8h(a.ckc + o);
              k1 = load8h(a.ckc + o + 8);
            }
          };
          int i = 0;
          for (; i + 2 <= n; i += 2) {
            const long oa = off + (long)i * a.cs_token, ob = oa + a.cs_token;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
            for (int d = 0; d < ID; d += 16) {
              __m256 ka0, ka1, kb0, kb1, qv;
              key16(oa + d, ka0, ka1);
              key16(ob + d, kb0, kb1);
              qv = _mm256_loadu_ps(qi + d);
              a0 = _mm256_fmadd_ps(ka0, qv, a0), b0 = _mm256_fmadd_ps(kb0, qv, b0);
              qv = _mm256_loadu_ps(qi + ID + d);
              a1 = _mm256_fmadd_ps(ka0, qv, a1), b1 = _mm256_fmadd_ps(kb0, qv, b1);
              qv = _mm256_loadu_ps(qi + 2 * ID + d);
              a2 = _mm256_fmadd_ps(ka0, qv, a2), b2 = _mm256_fmadd_ps(kb0, qv, b2);
              qv = _mm256_loadu_ps(qi + 3 * ID + d);
              a3 = _mm256_fmadd_ps(ka0, qv, a3), b3 = _mm256_fmadd_ps(kb0, qv, b3);
              qv = _mm256_loadu_ps(qi + d + 8);
              a0 = _mm256_fmadd_ps(ka1, qv, a0), b0 = _mm256_fmadd_ps(kb1, qv, b0);
              qv = _mm256_loadu_ps(qi + ID + d + 8);
              a1 = _mm256_fmadd_ps(ka1, qv, a1), b1 = _mm256_fmadd_ps(kb1, qv, b1);
              qv = _mm256_loadu_ps(qi + 2 * ID + d + 8);
              a2 = _mm256_fmadd_ps(ka1, qv, a2), b2 = _mm256_fmadd_ps(kb1, qv, b2);
              qv = _mm256_loadu_ps(qi + 3 * ID + d + 8);
              a3 = _mm256_fmadd_ps(ka1, qv, a3), b3 = _mm256_fmadd_ps(kb1, qv, b3);
            }
            // Per key [h0 h1 h2 h3] in each 128-bit half; then [key a: 4 heads | key b: 4 heads], relu, the sums.
            const __m256 ta = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
            const __m256 tb = _mm256_hadd_ps(_mm256_hadd_ps(b0, b1), _mm256_hadd_ps(b2, b3));
            __m256 u = _mm256_max_ps(_mm256_add_ps(_mm256_permute2f128_ps(ta, tb, 0x20),
                                                   _mm256_permute2f128_ps(ta, tb, 0x31)),
                                     _mm256_setzero_ps());
            u = _mm256_hadd_ps(u, u);
            u = _mm256_hadd_ps(u, u);
            const float sa = _mm_cvtss_f32(_mm256_castps256_ps128(u)), sb = _mm_cvtss_f32(_mm256_extractf128_ps(u, 1));
            w.logits[c + i] = sa;
            ++hist[bin(sa)];
            w.logits[c + i + 1] = sb;
            ++hist[bin(sb)];
          }
          for (; i < n; ++i) {
            const long o = off + (long)i * a.cs_token;
            __m256 s00 = _mm256_setzero_ps(), s10 = s00, s20 = s00, s30 = s00;
            // The pair's arithmetic for one key (the same sums in the same order).
            for (int d = 0; d < ID; d += 16) {
              __m256 k0, k1;
              key16(o + d, k0, k1);
              s00 = _mm256_fmadd_ps(k0, _mm256_loadu_ps(qi + d), s00);
              s10 = _mm256_fmadd_ps(k0, _mm256_loadu_ps(qi + ID + d), s10);
              s20 = _mm256_fmadd_ps(k0, _mm256_loadu_ps(qi + 2 * ID + d), s20);
              s30 = _mm256_fmadd_ps(k0, _mm256_loadu_ps(qi + 3 * ID + d), s30);
              s00 = _mm256_fmadd_ps(k1, _mm256_loadu_ps(qi + d + 8), s00);
              s10 = _mm256_fmadd_ps(k1, _mm256_loadu_ps(qi + ID + d + 8), s10);
              s20 = _mm256_fmadd_ps(k1, _mm256_loadu_ps(qi + 2 * ID + d + 8), s20);
              s30 = _mm256_fmadd_ps(k1, _mm256_loadu_ps(qi + 3 * ID + d + 8), s30);
            }
            const __m256 t = _mm256_hadd_ps(_mm256_hadd_ps(s00, s10), _mm256_hadd_ps(s20, s30));
            __m128 h = _mm_max_ps(_mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1)),
                                  _mm_setzero_ps());
            h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            h = _mm_add_ss(h, _mm_movehdup_ps(h));
            const float score = _mm_cvtss_f32(h);
            w.logits[c + i] = score;
            ++hist[bin(score)];
          }
          c += n;
          continue;
        }
#endif
        for (int i = 0; i < n; ++i) {
          const long o = off + (long)i * a.cs_token;
          float score = 0.f;
          for (int h = 0; h < IH; ++h) {
            float sum = 0.f;
            for (int d = 0; d < ID; ++d) {
              const uint8_t b = reinterpret_cast<const uint8_t*>(a.ckc)[o + d];
              const uint16_t k = a.ck8 ? (uint16_t)(((b & 0x80) << 8) | ((b & 0x7F) << 7)) : a.ckc[o + d];
              sum += h2f(k) * qi[h * ID + d];
            }
            score += std::max(sum, 0.f);
          }
          w.logits[c + i] = score;
          ++hist[bin(score)];
        }
        c += n;
      }
      w.hmax[it] = top;
    });
    t1 = clk::now();
    // The top blocks: the histogram's bin of the nb-th highest score, then the nb-th highest score among that bin's
    // (nth_element) as the threshold; the blocks above it and, of those equal to it, the latest ones (recent context;
    // the GPU's radix select may pick other ones among equal scores).
    // (The bins above the highest score are empty: the scan starts at it, not at the top of the histograms, whose
    // ~1000 empty bins cost ~0.1 ms with 16 items.)
    int above = 0, tb = *std::max_element(w.hmax.begin(), w.hmax.end());
    for (; tb > 0; --tb) {
      int cnt = 0;
      for (int it = 0; it < items; ++it) cnt += w.hist[(size_t)it * kHistBins + tb];
      if (above + cnt >= nb) break;
      above += cnt;
    }
    // One pass over the scores (8 at a time; nearly all are below the bin): the blocks of the bins above tb, and
    // those of bin tb as candidates. The scores are >= 0, so their bits compare like them as signed integers.
    w.order.clear();
    w.cand.clear();
    const int lo = tb << kHistShift, hi = (tb + 1) << kHistShift;  // bits >= lo: bin >= tb; >= hi: bin > tb
    int c = 0;
#if AGX_CPU_MOE_SIMD
    const __m256i lo1 = _mm256_set1_epi32(lo - 1);
    for (; c + 8 <= V; c += 8) {
      const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.logits.data() + c));
      int mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(u, lo1)));
      while (mask) {
        const int j = c + __builtin_ctz(mask);
        mask &= mask - 1;
        int u1;
        std::memcpy(&u1, &w.logits[j], 4);
        (u1 >= hi ? w.order : w.cand).push_back(j);
      }
    }
#endif
    for (; c < V; ++c) {
      int u1;
      std::memcpy(&u1, &w.logits[c], 4);
      if (u1 >= lo) (u1 >= hi ? w.order : w.cand).push_back(c);
    }
    w.tmp.resize(w.cand.size());
    for (size_t i = 0; i < w.cand.size(); ++i) w.tmp[i] = w.logits[w.cand[i]];
    const int need = nb - above;  // 1 <= need <= the bin's count
    std::nth_element(w.tmp.begin(), w.tmp.begin() + (need - 1), w.tmp.end(), std::greater<float>());
    const float thr = w.tmp[need - 1];
    // The blocks above the threshold (bins above tb included, NaN not), then of those equal to it the latest ones.
    size_t kept = 0;
    for (const int j : w.order) {
      if (w.logits[j] > thr) w.order[kept++] = j;
    }
    w.order.resize(kept);
    for (const int j : w.cand) {
      if (w.logits[j] > thr) w.order.push_back(j);
    }
    for (int i = (int)w.cand.size() - 1; i >= 0 && (int)w.order.size() < nb; --i) {
      if (w.logits[w.cand[i]] == thr) w.order.push_back(w.cand[i]);
    }
    std::sort(w.order.begin(), w.order.end());  // in address order within the pages
  } else {
    w.order.resize(nb);
    for (int c = 0; c < nb; ++c) w.order[c] = c;
  }
  if (V <= a.topk_blocks) t1 = clk::now();
  t2 = clk::now();
  // The selected tokens: the blocks' tokens, then the open group's (expand_qsa_block_indices), with the byte offsets
  // of their rows (without the KV head's).
  w.tokens.clear();
  for (int i = 0; i < nb; ++i) {
    for (int o = 0; o < a.ratio; ++o) w.tokens.push_back(w.order[i] * a.ratio + o);
  }
  for (int t = (pos + 1) / a.ratio * a.ratio; t <= pos; ++t) w.tokens.push_back(t);
  const int n = (int)w.tokens.size();
  w.offs.resize(n);
  for (int t = 0; t < n; ++t) {
    const int token = w.tokens[t], pg = token / a.page;
    const int blk = std::min(std::max(ab.mtab[pg], 0), a.blocks - 1);
    w.offs[t] = (long)blk * a.s_block + (long)(token - pg * a.page) * a.s_token;
  }

  // The attention: items of (KV head, token range), each with its own softmax state, merged at the end. The scores
  // and probabilities of an item are stored [token][head].
  const int splits = std::max(1, std::min(nt * 2 / std::max(a.kv_heads, 1), (n + 127) / 128));
  const int items = a.kv_heads * splits;
  const int pstride = G * (2 + D);
  if ((int)w.part.size() < items * pstride) w.part.resize(items * pstride);
  const int max_chunk = (n + splits - 1) / splits;
  if ((int)w.scores.size() < items * kAttnGroup * max_chunk + 8) w.scores.resize(items * kAttnGroup * max_chunk + 8);
  const uint16_t* qh = reinterpret_cast<const uint16_t*>(ab.q);
  p.run(items, [&](int it) {
    // Denormals flushed to zero (their arithmetic is ~100 times slower), restored for the thread's other work.
    const unsigned int csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040);
    struct Restore {
      unsigned int c;
      ~Restore() { _mm_setcsr(c); }
    } restore{csr};
    const int kvh = it / splits, sp = it % splits;
    const int t0 = (int)((int64_t)n * sp / splits), t1 = (int)((int64_t)n * (sp + 1) / splits);
    float* part = w.part.data() + (size_t)it * pstride;
    float* sc = w.scores.data() + (size_t)it * kAttnGroup * max_chunk;  // [token][kAttnGroup]
    float* m = part;
    float* l = part + G;
    float* acc = part + 2 * G;
    const long* offs = w.offs.data();
    const uint8_t* kb = a.kc + (long)kvh * a.s_head;
    const uint8_t* vb = a.vc + (long)kvh * a.s_head;
    // The group's queries in FP32, pre-scaled.
    alignas(32) float qf[kAttnGroup * kAttnDimMax];
    for (int g = 0; g < G; ++g) {
      for (int d = 0; d < D; ++d) qf[g * D + d] = h2f(qh[(kvh * G + g) * D + d]) * a.score_scale;
    }
    for (int g = 0; g < G; ++g) m[g] = -INFINITY, l[g] = 0.f;
    std::memset(acc, 0, sizeof(float) * G * D);
    if (t1 <= t0) return;
    const int nl = t1 - t0;
#if AGX_CPU_MOE_SIMD
    if (G == kAttnGroup && D % 16 == 0) {
      const int row_bytes = a.nv ? D / 2 + D / 16 : D;
      auto prefetch_row = [&](const uint8_t* r) {
        for (int o = 0; o < row_bytes; o += 64) _mm_prefetch(reinterpret_cast<const char*>(r + o), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(r + row_bytes - 1), _MM_HINT_T0);
      };
      const bool nv = a.nv;
      alignas(32) float rs[4][kAttnDimMax / 16];  // NVFP4: the scales of the current rows (nv_row_scales)
      auto decode16 = [&rs, nv](const uint8_t* r, int d, int slot, __m256& lo, __m256& hi) {
        if (nv) {
          decode16_nv(r, d, rs[slot], lo, hi);
        } else {
          decode16_fp8(r + d, lo, hi);
        }
      };
      for (int t = t0; t < std::min(t0 + 4, t1); ++t) prefetch_row(kb + offs[t]);
      // Q K^T, one token at a time (8 accumulators, the queries as memory operands)
      for (int t = t0; t < t1; ++t) {
        if (t + 4 < t1) prefetch_row(kb + offs[t + 4]);
        const uint8_t* k = kb + offs[t];
        if (nv) nv_row_scales(k, D, rs[0]);
        __m256 s[kAttnGroup];
        for (int g = 0; g < kAttnGroup; ++g) s[g] = _mm256_setzero_ps();
        for (int d = 0; d < D; d += 16) {
          __m256 k0, k1;
          decode16(k, d, 0, k0, k1);
          for (int g = 0; g < kAttnGroup; ++g) {
            s[g] = _mm256_fmadd_ps(k0, _mm256_load_ps(qf + g * D + d), s[g]);
            s[g] = _mm256_fmadd_ps(k1, _mm256_load_ps(qf + g * D + d + 8), s[g]);
          }
        }
        _mm256_storeu_ps(sc + (t - t0) * kAttnGroup, hsum8_ps(s));
      }
      for (int t = t0; t < std::min(t0 + 8, t1); ++t) prefetch_row(vb + offs[t]);
      // Softmax (exp2) of all 8 heads at once
      __m256 mx = _mm256_set1_ps(-INFINITY);
      for (int t = 0; t < nl; ++t) mx = _mm256_max_ps(mx, _mm256_loadu_ps(sc + t * kAttnGroup));
      __m256 sum = _mm256_setzero_ps();
      for (int t = 0; t < nl; ++t) {
        const __m256 e = exp2_ps(_mm256_sub_ps(_mm256_loadu_ps(sc + t * kAttnGroup), mx));
        _mm256_storeu_ps(sc + t * kAttnGroup, e);
        sum = _mm256_add_ps(sum, e);
      }
      _mm256_storeu_ps(m, mx);
      _mm256_storeu_ps(l, sum);
      // P V, four tokens at a time (the accumulators read and written once per four tokens)
      int t = t0;
      for (; t + 4 <= t1; t += 4) {
        for (int j = 8; j < 12 && t + j < t1; ++j) prefetch_row(vb + offs[t + j]);
        const uint8_t* v0 = vb + offs[t];
        const uint8_t* v1 = vb + offs[t + 1];
        const uint8_t* v2 = vb + offs[t + 2];
        const uint8_t* v3 = vb + offs[t + 3];
        if (nv) nv_row_scales(v0, D, rs[0]), nv_row_scales(v1, D, rs[1]), nv_row_scales(v2, D, rs[2]),
                nv_row_scales(v3, D, rs[3]);
        const float* P = sc + (t - t0) * kAttnGroup;
        for (int d = 0; d < D; d += 16) {
          __m256 a0, b0, a1, b1, a2, b2, a3, b3;
          decode16(v0, d, 0, a0, b0);
          decode16(v1, d, 1, a1, b1);
          decode16(v2, d, 2, a2, b2);
          decode16(v3, d, 3, a3, b3);
          for (int g = 0; g < kAttnGroup; ++g) {
            float* ag = acc + g * D + d;
            __m256 x = _mm256_loadu_ps(ag), y = _mm256_loadu_ps(ag + 8);
            __m256 pb = _mm256_broadcast_ss(P + g);
            x = _mm256_fmadd_ps(pb, a0, x), y = _mm256_fmadd_ps(pb, b0, y);
            pb = _mm256_broadcast_ss(P + kAttnGroup + g);
            x = _mm256_fmadd_ps(pb, a1, x), y = _mm256_fmadd_ps(pb, b1, y);
            pb = _mm256_broadcast_ss(P + 2 * kAttnGroup + g);
            x = _mm256_fmadd_ps(pb, a2, x), y = _mm256_fmadd_ps(pb, b2, y);
            pb = _mm256_broadcast_ss(P + 3 * kAttnGroup + g);
            x = _mm256_fmadd_ps(pb, a3, x), y = _mm256_fmadd_ps(pb, b3, y);
            _mm256_storeu_ps(ag, x);
            _mm256_storeu_ps(ag + 8, y);
          }
        }
      }
      for (; t < t1; ++t) {
        const uint8_t* v = vb + offs[t];
        if (nv) nv_row_scales(v, D, rs[0]);
        const float* P = sc + (t - t0) * kAttnGroup;
        for (int d = 0; d < D; d += 16) {
          __m256 a0, b0;
          decode16(v, d, 0, a0, b0);
          for (int g = 0; g < kAttnGroup; ++g) {
            float* ag = acc + g * D + d;
            const __m256 pb = _mm256_broadcast_ss(P + g);
            _mm256_storeu_ps(ag, _mm256_fmadd_ps(pb, a0, _mm256_loadu_ps(ag)));
            _mm256_storeu_ps(ag + 8, _mm256_fmadd_ps(pb, b0, _mm256_loadu_ps(ag + 8)));
          }
        }
      }
      return;
    }
#endif
    for (int t = t0; t < t1; ++t) {
      const uint8_t* k = kb + offs[t];
      for (int g = 0; g < G; ++g) {
        float s = 0.f;
        for (int d = 0; d < D; ++d) s += (a.nv ? nv_scalar(k, d, D / 2) : fp8_scalar(k[d])) * qf[g * D + d];
        sc[(t - t0) * kAttnGroup + g] = s;
      }
    }
    for (int g = 0; g < G; ++g) {
      float mx = -INFINITY, sum = 0.f;
      for (int t = 0; t < nl; ++t) mx = std::max(mx, sc[t * kAttnGroup + g]);
      for (int t = 0; t < nl; ++t) sum += (sc[t * kAttnGroup + g] = std::exp2(sc[t * kAttnGroup + g] - mx));
      m[g] = mx, l[g] = sum;
    }
    for (int t = t0; t < t1; ++t) {
      const uint8_t* v = vb + offs[t];
      for (int g = 0; g < G; ++g) {
        const float pv = sc[(t - t0) * kAttnGroup + g];
        for (int d = 0; d < D; ++d) acc[g * D + d] += pv * (a.nv ? nv_scalar(v, d, D / 2) : fp8_scalar(v[d]));
      }
    }
  });
  t3 = clk::now();
  // Merge the ranges of each head; round to FP16, then times sigmoid(gate) in FP32 (as qsa_cc.cu).
  const uint16_t* gt = reinterpret_cast<const uint16_t*>(ab.gate);
  uint16_t* out = reinterpret_cast<uint16_t*>(ab.out);
  p.run(a.heads, [&](int h) {
    const int kvh = h / G, g = h % G;
    float mx = -INFINITY;
    for (int sp = 0; sp < splits; ++sp) mx = std::max(mx, w.part[(size_t)(kvh * splits + sp) * pstride + g]);
    float l = 0.f;
    float o[kAttnDimMax] = {};
    for (int sp = 0; sp < splits; ++sp) {
      const float* part = w.part.data() + (size_t)(kvh * splits + sp) * pstride;
      if (part[G + g] == 0.f) continue;
      const float f = std::exp2(part[g] - mx);
      l += part[G + g] * f;
      const float* acc = part + 2 * G + g * D;
      for (int d = 0; d < D; ++d) o[d] += acc[d] * f;
    }
    const float inv = l > 0.f ? a.output_scale / std::max(l, 1.0e-20f) : 0.f;
    for (int d = 0; d < D; ++d) {
      const float r = h2f(f2h_bits(o[d] * inv));
      const float gv = h2f(gt[h * D + d]);
      out[h * D + d] = f2h_bits(r / (1.f + std::exp(-gv)));
    }
  });
  if (g_attn_prof.every) {
    const auto t4 = clk::now();
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    g_attn_prof.t[0] += ms(t0, t1), g_attn_prof.t[1] += ms(t1, t2), g_attn_prof.t[2] += ms(t2, t3);
    g_attn_prof.t[3] += ms(t3, t4);
    g_attn_prof.tick();
  }
}

}  // namespace

// dp4a_w4a8.cu: copies n segments (4-byte multiples) GPU -> pinned host, then posts call to the mailbox.
void cpu_call_post(const void* const* src, void* const* dst, const int* bytes, int n, unsigned long long call, void* mb,
                   unsigned int* seq, cudaStream_t st);

namespace {

// A host pointer and the byte offset of a view into the same pinned allocation.
const uint8_t* host_view(const torch::Tensor& t) {
  TORCH_CHECK(t.is_cuda(), "QSA CPU decode: the caches must be UVA views of pinned host memory");
  cudaPointerAttributes attr{};
  const void* p = t.data_ptr();
  TORCH_CHECK(cudaPointerGetAttributes(&attr, p) == cudaSuccess && attr.type == cudaMemoryTypeHost &&
                  attr.hostPointer != nullptr && attr.devicePointer != nullptr,
              "QSA CPU decode: the caches must be in pinned host memory (kv_cache_host)");
  return static_cast<const uint8_t*>(attr.hostPointer) +
         (static_cast<const uint8_t*>(p) - static_cast<const uint8_t*>(attr.devicePointer));
}

AttnBuffers* attn_buffers(int qi_n, int q_n, int cw, int mw) {
  if (g_attn_buffers) {
    AttnBuffers* ab = g_attn_buffers;
    TORCH_CHECK(ab->qi_n == qi_n && ab->q_n == q_n && ab->cw >= cw && ab->mw >= mw,
                "QSA CPU decode: one model shape per process");
    return ab;
  }
  auto up = [](size_t n) { return (n + 63) / 64 * 64; };
  const size_t o_q = up(qi_n * 2), o_gate = o_q + up(q_n * 2), o_out = o_gate + up(q_n * 2), o_ctab = o_out + up(q_n * 2),
               o_mtab = o_ctab + up(cw * 4), o_scal = o_mtab + up(mw * 4), total = o_scal + 64;
  AttnBuffers* ab = new AttnBuffers;
  TORCH_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ab->base), total, cudaHostAllocMapped) == cudaSuccess);
  std::memset(ab->base, 0, total);
  ab->qi = reinterpret_cast<half*>(ab->base);
  ab->q = reinterpret_cast<half*>(ab->base + o_q);
  ab->gate = reinterpret_cast<half*>(ab->base + o_gate);
  ab->out = reinterpret_cast<half*>(ab->base + o_out);
  ab->ctab = reinterpret_cast<int32_t*>(ab->base + o_ctab);
  ab->mtab = reinterpret_cast<int32_t*>(ab->base + o_mtab);
  ab->scal = reinterpret_cast<int32_t*>(ab->base + o_scal);
  ab->qi_n = qi_n, ab->q_n = q_n, ab->cw = cw, ab->mw = mw;
  g_attn_buffers = ab;
  return ab;
}

}  // namespace

// One query row's QSA attention on the CPU, written to out asynchronously on the current stream (capturable).
// qi [1, IH, ID] fp16: the indexer's query (RMSNorm and RoPE applied); ckc [blocks, cpage, 1, ID] fp16 or uint8 (FP8
// E4M3 bytes): its compressed key cache; ctab [>= 1, cw] int32: its block table (row 0); visible [>= 1] int32: the complete
// compressed blocks visible to the row; pos [>= 1] int32 or int64: the row's position. q, gate [1, H, D] fp16; kc, vc
// [blocks, page, KVH, D] uint8 (FP8 e4m3 bytes; or [blocks, page, KVH, D / 2 + D / 16], NVFP4 rows) with equal strides; mtab [>= 1, mw] int32: their block table (row 0);
// out [1, H, D] fp16. score_scale: softmax scale x log2(e) x K scale x 256; output_scale: V scale x 256.
void qsa_decode_cpu(torch::Tensor qi, torch::Tensor ckc, torch::Tensor ctab, torch::Tensor visible, torch::Tensor pos,
                    torch::Tensor q, torch::Tensor gate, torch::Tensor kc, torch::Tensor vc, torch::Tensor mtab,
                    torch::Tensor out, double score_scale, double output_scale, int64_t topk_blocks, int64_t ratio) {
  TORCH_CHECK(qi.is_cuda() && qi.scalar_type() == at::kHalf && qi.is_contiguous() && qi.dim() == 3 && qi.size(0) == 1);
  TORCH_CHECK(q.scalar_type() == at::kHalf && q.is_contiguous() && q.dim() == 3 && q.size(0) == 1);
  TORCH_CHECK(gate.scalar_type() == at::kHalf && gate.is_contiguous() && gate.numel() == q.numel());
  TORCH_CHECK(out.scalar_type() == at::kHalf && out.is_contiguous() && out.numel() == q.numel());
  TORCH_CHECK((ckc.scalar_type() == at::kHalf || ckc.scalar_type() == at::kByte) && ckc.dim() == 4 && ckc.size(2) == 1 && ckc.stride(3) == 1 &&
              ckc.size(3) == qi.size(2));
  TORCH_CHECK(kc.scalar_type() == at::kByte && vc.scalar_type() == at::kByte && kc.dim() == 4 &&
              kc.strides() == vc.strides() && kc.stride(3) == 1 &&
              (kc.size(3) == q.size(2) || kc.size(3) == q.size(2) / 2 + q.size(2) / 16));
  TORCH_CHECK(ctab.scalar_type() == at::kInt && mtab.scalar_type() == at::kInt && ctab.stride(1) == 1 &&
              mtab.stride(1) == 1);
  TORCH_CHECK(visible.scalar_type() == at::kInt && (pos.scalar_type() == at::kInt || pos.scalar_type() == at::kLong));  // int64: its low word
  const int IH = qi.size(1), ID = qi.size(2), H = q.size(1), D = q.size(2), KVH = kc.size(2);
  TORCH_CHECK((kc.size(3) == D || D % 16 == 0) && IH * ID <= 4 * 128 && D <= kAttnDimMax && H <= kAttnHeadsMax && H % KVH == 0 &&
                  H / KVH <= kAttnGroup && topk_blocks > 0 && ratio > 0,
              "QSA CPU decode: unsupported shape");
  for (const torch::Tensor* t : {&qi, &q, &gate, &out}) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0, "QSA CPU decode: unaligned tensor");
  }
  const c10::cuda::OptionalCUDAGuard guard(q.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(st, &capture);
  const bool captured = capture != cudaStreamCaptureStatusNone;
  const int cw = ctab.size(1), mw = mtab.size(1);

  std::lock_guard<std::mutex> lk(g_mutex);
  Buffers* b = mailbox_buffers();
  AttnBuffers* ab = attn_buffers(IH * ID, H * D, cw, mw);
  AttnCall* a = captured ? new AttnCall : &g_attn_ring[g_attn_ring_pos++ % kAttnRing];
  const uint8_t* kh = host_view(kc);
  *a = AttnCall{ab,
                kh,
                kh + (static_cast<const uint8_t*>(vc.data_ptr()) - static_cast<const uint8_t*>(kc.data_ptr())),
                (long)kc.stride(0), (long)kc.stride(1), (long)kc.stride(2),
                (int)kc.size(1), KVH, H, D,
                reinterpret_cast<const uint16_t*>(host_view(ckc)), (long)ckc.stride(0), (long)ckc.stride(1),
                (int)(ckc.scalar_type() == at::kByte),
                (int)ckc.size(1), IH, ID, (int)topk_blocks, (int)ratio, cw, mw,
                (float)score_scale, (float)output_scale, (int)kc.size(0), (int)ckc.size(0),
                (int)(kc.size(3) != D)};
  Call* c = captured ? new Call : &g_ring[g_ring_pos++ % kRing];
  *c = Call{};
  c->b = b;
  c->attn = a;
  const void* src[6] = {qi.data_ptr(), q.data_ptr(), gate.data_ptr(), ctab.data_ptr(), mtab.data_ptr(),
                        visible.data_ptr()};
  void* dst[7] = {ab->qi, ab->q, ab->gate, ab->ctab, ab->mtab, ab->scal, ab->scal + 1};
  const void* src7[7] = {src[0], src[1], src[2], src[3], src[4], src[5], pos.data_ptr()};
  const int bytes[7] = {IH * ID * 2, H * D * 2, H * D * 2, cw * 4, mw * 4, 4, 4};
  cpu_call_post(src7, dst, bytes, 7, reinterpret_cast<unsigned long long>(c), b->mb, b->seq, st);
  cpu_moe_wait(out.data_ptr(), ab->out, H * D * 2, b->mb, b->seq, st);
}
