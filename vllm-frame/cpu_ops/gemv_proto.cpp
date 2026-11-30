// Prototype: how fast can an int4 x int8 GEMV (group size 32, bf16 scales) read its weights from DRAM on the
// Snapdragon 8 Gen 3, with software prefetching and an uneven split of the rows between the X4 and the A720s?
// Not KleidiAI's layout: blocks of 4 rows, per group of 32 values the 4 rows' 16 bytes of int4 and their 4 bf16 scales.
// usage: gemv_proto  (OMP_NUM_THREADS, GOMP_CPU_AFFINITY; env SHARES=a,b,c,... per thread, DISTS=0,512,...)
#include <arm_neon.h>
#include <omp.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

constexpr int N = 10240, K = 2560, G = 32, COPIES = 48;
constexpr int GROUPS = K / G;
constexpr int BLOCK_BYTES = 4 * 16 + 4 * 2;  // per block of 4 rows and one group
constexpr size_t MAT_BYTES = size_t(N / 4) * GROUPS * BLOCK_BYTES;

static void gemv(const uint8_t* w, const int8_t* x, float x_scale, float* y, int b0, int b1, int dist) {
  for (int b = b0; b < b1; ++b) {
    const uint8_t* p = w + size_t(b) * GROUPS * BLOCK_BYTES;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int g = 0; g < GROUPS; ++g, p += BLOCK_BYTES) {
      if (dist) __builtin_prefetch(p + dist, 0, 0);
      const int8x16_t x0 = vld1q_s8(x + g * G), x1 = vld1q_s8(x + g * G + 16);
      int32x4_t r[4];
      for (int i = 0; i < 4; ++i) {
        const int8x16_t v = vreinterpretq_s8_u8(vld1q_u8(p + i * 16));
        const int8x16_t lo = vshrq_n_s8(vshlq_n_s8(v, 4), 4);
        const int8x16_t hi = vshrq_n_s8(v, 4);
        r[i] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, x0), hi, x1);
      }
      // the 4 row sums as one vector
      const int32x4_t s = vpaddq_s32(vpaddq_s32(r[0], r[1]), vpaddq_s32(r[2], r[3]));
      const uint16x4_t sb = vld1_u16(reinterpret_cast<const uint16_t*>(p + 64));
      const float32x4_t sc = vreinterpretq_f32_u32(vshll_n_u16(sb, 16));
      acc = vfmaq_f32(acc, vcvtq_f32_s32(s), sc);
    }
    vst1q_f32(y + b * 4, vmulq_n_f32(acc, x_scale));
  }
}

int main() {
  std::vector<uint8_t*> mats(COPIES);
  for (auto& m : mats) {
    m = static_cast<uint8_t*>(aligned_alloc(64, MAT_BYTES));
    for (size_t i = 0; i < MAT_BYTES; ++i) m[i] = uint8_t(rand());
    // sane bf16 scales
    for (size_t b = 0; b < MAT_BYTES / BLOCK_BYTES; ++b) {
      uint16_t* s = reinterpret_cast<uint16_t*>(m + b * BLOCK_BYTES + 64);
      for (int i = 0; i < 4; ++i) s[i] = 0x3c00;
    }
  }
  std::vector<int8_t> x(K);
  for (auto& v : x) v = int8_t(rand() % 255 - 127);
  std::vector<float> y(N);
  const int nt = omp_get_max_threads();
  std::vector<double> shares(nt, 1.0);
  if (const char* s = getenv("SHARES")) {
    std::string str(s);
    size_t pos = 0;
    for (int i = 0; i < nt && pos != std::string::npos; ++i) {
      shares[i] = atof(str.c_str() + pos);
      pos = str.find(',', pos);
      if (pos != std::string::npos) ++pos;
    }
  }
  double total = 0;
  for (double s : shares) total += s;
  std::vector<int> bounds(nt + 1, 0);
  double accum = 0;
  for (int i = 0; i < nt; ++i) {
    accum += shares[i];
    bounds[i + 1] = int(accum / total * (N / 4) + 0.5);
  }
  std::vector<int> dists = {0, 256, 512, 1024, 2048};
  if (const char* d = getenv("DISTS")) {
    dists.clear();
    for (char* t = strtok(strdup(d), ","); t; t = strtok(nullptr, ",")) dists.push_back(atoi(t));
  }
  for (int dist : dists) {
    for (int hot = 0; hot < 2; ++hot) {
      const int iters = 480;
      double best = 1e9;
      for (int rep = 0; rep < 3; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
          const uint8_t* w = mats[hot ? 0 : it % COPIES];
#pragma omp parallel
          {
            const int t = omp_get_thread_num();
            gemv(w, x.data(), 0.01f, y.data(), bounds[t], bounds[t + 1], dist);
          }
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
        if (dt < best) best = dt;
      }
      printf("threads %d, prefetch %4d B, %s: %6.0f us, %5.1f GB/s (shares %s)\n", nt, dist,
             hot ? "same matrix" : "48 matrices", best * 1e6, MAT_BYTES / best / 1e9,
             getenv("SHARES") ? getenv("SHARES") : "equal");
    }
  }
  printf("checksum %f\n", y[0] + y[N - 1]);
}
