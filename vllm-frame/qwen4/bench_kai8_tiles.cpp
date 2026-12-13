// Development benchmark (2026-12-13, README.md): build and run in the image, with ../vulkan_gemm/kai8.h next to it:
//   g++ -O3 -fopenmp -march=armv8.2-a+dotprod+i8mm+bf16 -std=c++20 -I ../vulkan_gemm bench_kai8_tiles.cpp -o bench
//   OMP_NUM_THREADS=5 OMP_PROC_BIND=true OMP_PLACES='{3},{4},{5},{6},{7}' ./bench ROWS K N
// Throughput of kai8::tile over the prompt experts' shapes: E experts x R rows, K x N int4 weights, 32-column blocks
// over OpenMP threads, with row tiles of 4 * S rows (S = 1, 2, 3, 4).
#include <omp.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kai8.h"

constexpr int64_t kGroup = 32, kCols = 32;
int64_t block_stride(int64_t K) { return 8 * (16 + 2) * (K / kGroup) + 8 * 4 * 2; }

template <int S>
void cols32(const uint8_t* lhs, int64_t rows, int64_t K, const uint8_t* w, int64_t n0, float* dst, int64_t ldd) {
  const int64_t tiles = (rows + 3) / 4, wstride = block_stride(K), lhs_tile = 4 * K + 32;
  for (int64_t n = n0; n < n0 + kCols; n += 8)
    for (int h = 0; h < 2; ++h)
      for (int64_t t = 0; t < tiles;) {
        const int left = int(tiles - t);
        const int r = int(std::min<int64_t>(4 * S, rows - 4 * t));
        float* d = dst + 4 * t * ldd + (n - n0) + 4 * h;
        const uint8_t* l = lhs + t * lhs_tile;
        const uint8_t* ww = w + n / 8 * wstride;
        if (left >= S) {
          kai8::tile<S>(l, K, ww, h, d, ldd, r);
          t += S;
        } else if (left >= 2) {
          kai8::tile<2>(l, K, ww, h, d, ldd, r);
          t += 2;
        } else {
          kai8::tile<1>(l, K, ww, h, d, ldd, r);
          t += 1;
        }
      }
}

int main(int argc, char** argv) {
  const int64_t E = 32, R = argc > 1 ? atoll(argv[1]) : 36, K = argc > 2 ? atoll(argv[2]) : 2048,
                N = argc > 3 ? atoll(argv[3]) : 1024;
  const int64_t tiles = (R + 3) / 4, lt = 4 * K + 32, wb = N / 8 * block_stride(K);
  std::mt19937 rng(1);
  std::vector<uint8_t> lhs(size_t(E * tiles * lt)), w(size_t(E * wb));
  for (auto& b : lhs) b = uint8_t(rng());
  for (auto& b : w) b = uint8_t(rng());
  // finite scales: the lhs tiles' 4 offsets and 4 float scales, the weights' bf16 scales
  for (int64_t i = 0; i < E * tiles; ++i) {
    uint8_t* e = lhs.data() + i * lt + 4 * K;
    for (int j = 0; j < 4; ++j) reinterpret_cast<int32_t*>(e)[j] = 3, reinterpret_cast<float*>(e + 16)[j] = 0.01f;
  }
  for (int64_t e = 0; e < E; ++e)
    for (int64_t b = 0; b < N / 8; ++b) {
      uint8_t* blk = w.data() + e * wb + b * block_stride(K);
      for (int64_t g = 0; g < K / kGroup; ++g)
        for (int j = 0; j < 8; ++j) reinterpret_cast<uint16_t*>(blk + g * 144 + 128)[j] = 0x3c00;
      float* tail = reinterpret_cast<float*>(blk + (K / kGroup) * 144);
      for (int j = 0; j < 16; ++j) tail[j] = 0.5f;
    }
  std::vector<float> out(size_t(E * R * N));
  const double macs = double(E) * R * K * N;
  for (int S : {2, 3, 2, 3, 4}) {
    double best = 1e9;
    for (int it = 0; it < 6; ++it) {
      const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 1)
      for (int64_t b = 0; b < E * (N / kCols); ++b) {
        const int64_t e = b / (N / kCols), n0 = b % (N / kCols) * kCols;
        const uint8_t* l = lhs.data() + e * tiles * lt;
        const uint8_t* ww = w.data() + e * wb;
        float* d = out.data() + e * R * N + n0;
        if (S == 2) cols32<2>(l, R, K, ww, n0, d, N);
        if (S == 3) cols32<3>(l, R, K, ww, n0, d, N);
        if (S == 4) cols32<4>(l, R, K, ww, n0, d, N);
      }
      best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    double sum = 0;
    for (float v : out) sum += v;
    printf("tile rows %2d: %.2f ms, %.0f GMAC/s (checksum %.3e)\n", 4 * S, best * 1e3, macs / best / 1e9, sum);
  }
}
