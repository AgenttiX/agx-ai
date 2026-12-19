// The routed experts of Mistral 5 Nano on the CPU (AVX2), from MXFP4 weights.
//
//   y = w2 @ relu(16 * tanh(w1 @ x / 16))^2        x, y: 768, w1: 4096 x 768, w2: 768 x 4096
//
// MXFP4 values (E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 with a sign) are integers when doubled (0, 1, 2, 3, 4, 6, 8, 12), with a
// power-of-two scale per 32 inputs of an output row. The activations are quantized to 8 bits with one scale per 32 values
// (the model was trained with FP8 activations in the same blocks), and the products are summed exactly in integers.
//
// Layouts of an expert in RAM:
// - w1 [4096][384], s1 [4096][24]: as in the checkpoint (rows of outputs, the even input in the low nibble).
// - w2 [4096][384], s2 [128][768]: transposed, i.e. one row of 768 output weights per neuron, so that the rows of the
//   neurons with a zero activation are not read from the RAM.
#pragma once
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace nemo {

constexpr int H = 768;    // latent size of the experts' input and output
constexpr int I = 4096;   // neurons
constexpr int BLOCK = 32; // values per scale
constexpr int HB = H / BLOCK, IB = I / BLOCK;
constexpr int MAX_TOKENS = 4;  // per call of the kernels
constexpr size_t W_BYTES = static_cast<size_t>(I) * H / 2;  // of w1 and w2 each
constexpr size_t S_BYTES = static_cast<size_t>(I) * HB;     // of s1 and s2 each
constexpr size_t EXPERT_BYTES = 2 * (W_BYTES + S_BYTES);    // 3342336

// The float 2^(e - 127 - 1) of an E8M0 scale: halved, as the weights are doubled. e >= 2 in practice.
static inline float scale_value(uint8_t e) {
  const int32_t bits = static_cast<int32_t>(e - 1) << 23;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

static const __m256i kMagnitudes = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12,
                                                    0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12);
static const __m256i kValues = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                                0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);

static inline float hsum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}

// Quantize signed values to int8 (-127..127) with one scale per block.
static inline void quantize_signed(const float* x, int n, int8_t* q, float* scale) {
  for (int b = 0; b < n / BLOCK; ++b) {
    float m = 0.f;
    for (int i = 0; i < BLOCK; ++i) m = std::max(m, std::fabs(x[b * BLOCK + i]));
    const float inv = m > 0.f ? 127.f / m : 0.f;
    for (int i = 0; i < BLOCK; ++i) q[b * BLOCK + i] = static_cast<int8_t>(std::lrintf(x[b * BLOCK + i] * inv));
    scale[b] = m / 127.f;
  }
}

// x of a token in the order of w1's nibbles (permute_x): for each pair of blocks, the even inputs of both blocks (16 + 16
// values), then the odd ones; and the scales of both blocks, 4 times each.
static inline void permute_x(const int8_t* qx, const float* xs, int8_t* px, float* pxs) {
  for (int pb = 0; pb < HB / 2; ++pb) {
    for (int half = 0; half < 2; ++half)
      for (int j = 0; j < 16; ++j) {
        px[pb * 64 + half * 16 + j] = qx[(2 * pb + half) * BLOCK + 2 * j];
        px[pb * 64 + 32 + half * 16 + j] = qx[(2 * pb + half) * BLOCK + 2 * j + 1];
      }
    for (int i = 0; i < 8; ++i) pxs[pb * 8 + i] = xs[2 * pb + i / 4];
  }
}

// h[t][r] = w1[r] @ x[t] for the neurons r0 <= r < r1 of T tokens, with px and pxs from permute_x (H and HB / 2 * 8
// values per token). Two blocks of 32 inputs per load: the low nibbles are their even inputs, the high ones the odd.
template <int T>
static void gemv_w1(const uint8_t* __restrict w, const uint8_t* __restrict s, const int8_t* __restrict px,
                    const float* __restrict pxs, float* __restrict h, int r0, int r1) {
  const __m256i ones = _mm256_set1_epi16(1), low = _mm256_set1_epi8(15), one32 = _mm256_set1_epi32(1);
  const __m256i spread = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
  for (int r = r0; r < r1; ++r) {
    const uint8_t* row = w + static_cast<size_t>(r) * (H / 2);
    const uint8_t* sr = s + static_cast<size_t>(r) * HB;
    _mm_prefetch(reinterpret_cast<const char*>(row + 2048), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(row + 2048 + 64), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(row + 2048 + 128), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(row + 2048 + 192), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(row + 2048 + 256), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(row + 2048 + 320), _MM_HINT_T0);
    __m256 acc[T];
    for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();
    for (int pb = 0; pb < HB / 2; ++pb) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + pb * 32));
      const __m256i lo = _mm256_and_si256(v, low), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low);
      const __m256i mlo = _mm256_shuffle_epi8(kMagnitudes, lo), slo = _mm256_shuffle_epi8(kValues, lo);
      const __m256i mhi = _mm256_shuffle_epi8(kMagnitudes, hi), shi = _mm256_shuffle_epi8(kValues, hi);
      uint16_t e2;
      std::memcpy(&e2, sr + 2 * pb, 2);
      const __m256i e = _mm256_permutevar8x32_epi32(_mm256_cvtepu8_epi32(_mm_cvtsi32_si128(e2)), spread);
      const __m256 sw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(e, one32), 23));
      for (int t = 0; t < T; ++t) {
        // |w| * (x with w's sign): at most 2 * 12 * 127 per int16 of each product, the sum of both below 2^15
        const int8_t* xt = px + t * H + pb * 64;
        const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt));
        const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt + 32));
        const __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(mlo, _mm256_sign_epi8(xl, slo)),
                                           _mm256_maddubs_epi16(mhi, _mm256_sign_epi8(xh, shi)));
        // lanes 0-3: block 2 pb, lanes 4-7: block 2 pb + 1
        acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones)),
                                 _mm256_mul_ps(sw, _mm256_loadu_ps(pxs + t * (HB / 2 * 8) + pb * 8)), acc[t]);
      }
    }
    for (int t = 0; t < T; ++t) h[t * I + r] = hsum(acc[t]);
  }
}

// exp(x) for 0 <= x < 80 (Cephes' polynomial, relative error ~1e-7)
static inline __m256 exp_ps(__m256 x) {
  const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
  x = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), x);
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.3981999507e-3f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(8.3334519073e-3f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(4.1665795894e-2f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.6666665459e-1f));
  p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(5.0000001201e-1f));
  p = _mm256_fmadd_ps(_mm256_mul_ps(p, x), x, _mm256_add_ps(x, _mm256_set1_ps(1.f)));
  return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23)));
}

// relu(16 * tanh(h / 16))^2 of the neurons in blocks b0 <= b < b1 of one token, quantized to uint8 per block. Returns the
// number of nonzero values.
static int activate(const float* h, uint8_t* q, float* scale, int b0, int b1) {
  const __m256 one = _mm256_set1_ps(1.f), two = _mm256_set1_ps(2.f), c16 = _mm256_set1_ps(16.f);
  int nonzero = 0;
  for (int b = b0; b < b1; ++b) {
    __m256 a[4], m = _mm256_setzero_ps();
    for (int v = 0; v < 4; ++v) {
      // tanh(x) = 1 - 2 / (exp(2x) + 1), for x = h / 16 in [0, 30]
      const __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(h + b * BLOCK + v * 8), _mm256_setzero_ps()),
                                     _mm256_set1_ps(480.f));
      const __m256 e = exp_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.125f)));
      const __m256 t = _mm256_mul_ps(c16, _mm256_sub_ps(one, _mm256_div_ps(two, _mm256_add_ps(e, one))));
      a[v] = _mm256_mul_ps(t, t);
      m = _mm256_max_ps(m, a[v]);
    }
    alignas(32) float ms[8];
    _mm256_store_ps(ms, m);
    const float top = *std::max_element(ms, ms + 8);
    scale[b] = top / 255.f;
    const __m256 inv = _mm256_set1_ps(top > 0.f ? 255.f / top : 0.f);
    __m256i i[4];
    for (int v = 0; v < 4; ++v) i[v] = _mm256_cvtps_epi32(_mm256_mul_ps(a[v], inv));
    const __m256i packed = _mm256_permutevar8x32_epi32(
        _mm256_packus_epi16(_mm256_packus_epi32(i[0], i[1]), _mm256_packus_epi32(i[2], i[3])),
        _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + b * BLOCK), packed);
    nonzero += BLOCK - _mm_popcnt_u32(_mm256_movemask_epi8(_mm256_cmpeq_epi8(packed, _mm256_setzero_si256())));
  }
  return nonzero;
}

// sum[t] += the products of P pairs of neurons (rows w[0..2P-1] of w2) with the activations a[t][p] (both of a pair in the
// bytes of each int16), for all outputs. 64 outputs per load: the low nibbles are the even ones, the high ones the odd, and
// each is in the order of the unpacked pairs (kW2Order). A pair's products are at most 2 * 255 * 12, so the sums of up to
// 4 pairs fit in int16 before they are widened.
template <int T, int P>
static inline void w2_pairs(const uint8_t* const* __restrict w, const __m256i (*__restrict a)[4],
                            int32_t (*__restrict sum)[H]) {
  const __m256i low = _mm256_set1_epi8(15);
  for (int c = 0; c < H / 2; c += 32) {
    __m256i acc[T][4];
    for (int p = 0; p < P; ++p) {
      const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[2 * p] + c));
      const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[2 * p + 1] + c));
      const __m256i e0 = _mm256_shuffle_epi8(kValues, _mm256_and_si256(v0, low));
      const __m256i e1 = _mm256_shuffle_epi8(kValues, _mm256_and_si256(v1, low));
      const __m256i o0 = _mm256_shuffle_epi8(kValues, _mm256_and_si256(_mm256_srli_epi16(v0, 4), low));
      const __m256i o1 = _mm256_shuffle_epi8(kValues, _mm256_and_si256(_mm256_srli_epi16(v1, 4), low));
      const __m256i u[4] = {_mm256_unpacklo_epi8(e0, e1), _mm256_unpackhi_epi8(e0, e1), _mm256_unpacklo_epi8(o0, o1),
                            _mm256_unpackhi_epi8(o0, o1)};
      for (int t = 0; t < T; ++t)
        for (int q = 0; q < 4; ++q) {
          const __m256i m = _mm256_maddubs_epi16(a[t][p], u[q]);
          acc[t][q] = p ? _mm256_add_epi16(acc[t][q], m) : m;
        }
    }
    for (int t = 0; t < T; ++t)
      for (int q = 0; q < 4; ++q) {
        __m256i* d = reinterpret_cast<__m256i*>(sum[t] + c * 2 + q * 16);
        _mm256_store_si256(d, _mm256_add_epi32(_mm256_load_si256(d),
                                               _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc[t][q]))));
        _mm256_store_si256(d + 1, _mm256_add_epi32(_mm256_load_si256(d + 1),
                                                   _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc[t][q], 1))));
      }
  }
}

// The output (of 64) at each place of w2_pairs' sums: 16 int32 for each of the four unpacked vectors
struct W2Order {
  uint8_t at[64];
  constexpr W2Order() : at() {
    for (int q = 0; q < 4; ++q)
      for (int i = 0; i < 16; ++i)
        // unpacklo / unpackhi: the bytes 0-7 / 8-15 of each 128-bit lane; byte j of the even half is output 2 j
        at[q * 16 + i] = static_cast<uint8_t>(2 * ((i / 8) * 16 + (q & 1) * 8 + i % 8) + q / 2);
  }
};
static constexpr W2Order kW2Order;

// y[t] += weight[t] * w2 @ a[t] for the neurons in blocks b0 <= b < b1 of T tokens, with qa and as from activate. The
// outputs of y are in the order of kW2Order (in each 64), which expert_forward undoes.
template <int T>
static void gemv_w2(const uint8_t* __restrict w, const uint8_t* __restrict s, const uint8_t* __restrict qa,
                    const float* __restrict as, const float* weight, float* __restrict y, int b0, int b1) {
  alignas(32) int32_t sum[T][H];
  // Scales in the order of the sums: the even (then the odd) outputs of 32 bytes, and those of two lanes of 16 bytes
  const __m256i evens = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
                                         0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
  for (int b = b0; b < b1; ++b) {
    // The neurons of the block that any token needs, and those of the next blocks for the prefetch
    int idx[BLOCK], n = 0;
    for (int i = 0; i < BLOCK; ++i) {
      int any = 0;
      for (int t = 0; t < T; ++t) any |= qa[t * I + b * BLOCK + i];
      if (any) idx[n++] = b * BLOCK + i;
    }
    if (b + 2 < b1)
      for (int i = 0; i < BLOCK; ++i) {
        int any = 0;
        for (int t = 0; t < T; ++t) any |= qa[t * I + (b + 2) * BLOCK + i];
        if (any)
          for (int c = 0; c < H / 2; c += 64)
            _mm_prefetch(reinterpret_cast<const char*>(w + ((b + 2) * BLOCK + i) * static_cast<size_t>(H / 2) + c),
                         _MM_HINT_T0);
      }
    if (!n) continue;
    std::memset(sum, 0, sizeof(sum));
    for (int k = 0; k < n; k += 8) {
      const int pairs = std::min(4, (n - k + 1) / 2);
      const uint8_t* rows[8];
      __m256i a[T][4];
      for (int p = 0; p < pairs; ++p) {
        const int i0 = idx[k + 2 * p];
        const bool both = k + 2 * p + 1 < n;
        const int i1 = both ? idx[k + 2 * p + 1] : i0;
        rows[2 * p] = w + i0 * static_cast<size_t>(H / 2);
        rows[2 * p + 1] = w + i1 * static_cast<size_t>(H / 2);
        for (int t = 0; t < T; ++t)
          a[t][p] = _mm256_set1_epi16(static_cast<int16_t>(qa[t * I + i0] | (both ? qa[t * I + i1] << 8 : 0)));
      }
      switch (pairs) {
        case 1: w2_pairs<T, 1>(rows, a, sum); break;
        case 2: w2_pairs<T, 2>(rows, a, sum); break;
        case 3: w2_pairs<T, 3>(rows, a, sum); break;
        default: w2_pairs<T, 4>(rows, a, sum); break;
      }
    }
    const uint8_t* sb = s + static_cast<size_t>(b) * H;
    for (int j = 0; j < H; j += 64) {
      const __m256i s0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + j)), evens);
      const __m256i s1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + j + 32)), evens);
      // 8-byte groups: s0 = [even 0-7, odd 0-7, even 8-15, odd 8-15] of outputs 0-31 (in halves), s1 of outputs 32-63
      const __m256i even = _mm256_unpacklo_epi64(s0, s1), odd = _mm256_unpackhi_epi64(s0, s1);
      // even = [e 0-7, e 16-23, e 8-15, e 24-31]: the order of the sums is e 0-7, 16-23 (unpacklo), 8-15, 24-31
      alignas(32) uint8_t sc[64];
      _mm256_store_si256(reinterpret_cast<__m256i*>(sc), even);
      _mm256_store_si256(reinterpret_cast<__m256i*>(sc + 32), odd);
      for (int i = 0; i < 64; i += 8) {
        const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc + i)));
        const __m256 sw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23));
        for (int t = 0; t < T; ++t) {
          const __m256 f = _mm256_mul_ps(sw, _mm256_set1_ps(as[t * IB + b] * weight[t]));
          float* o = y + t * H + j + i;
          _mm256_storeu_ps(o, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(
                                                  reinterpret_cast<__m256i*>(sum[t] + j + i))), f, _mm256_loadu_ps(o)));
        }
      }
    }
  }
}

// One expert in RAM: w1, s1, w2 (transposed), s2 (transposed), one after another.
struct Expert {
  const uint8_t* base;
  const uint8_t* w1() const { return base; }
  const uint8_t* s1() const { return base + W_BYTES; }
  const uint8_t* w2() const { return base + W_BYTES + S_BYTES; }
  const uint8_t* s2() const { return base + 2 * W_BYTES + S_BYTES; }
};

// Scratch of one thread
struct Scratch {
  alignas(64) float h[MAX_TOKENS * I];
  alignas(64) uint8_t qa[MAX_TOKENS * I];
  alignas(64) float as[MAX_TOKENS * IB];
  alignas(64) int8_t qx[MAX_TOKENS * H];  // in the order of permute_x
  alignas(64) float xs[MAX_TOKENS * HB / 2 * 8];
  alignas(64) float y[MAX_TOKENS * H];  // in the order of kW2Order
};

template <int T>
static void expert_tokens(const Expert& e, const float* weight, Scratch& s, int r0, int r1) {
  gemv_w1<T>(e.w1(), e.s1(), s.qx, s.xs, s.h, r0, r1);
  for (int t = 0; t < T; ++t) activate(s.h + t * I, s.qa + t * I, s.as + t * IB, r0 / BLOCK, r1 / BLOCK);
  gemv_w2<T>(e.w2(), e.s2(), s.qa, s.as, weight, s.y, r0 / BLOCK, r1 / BLOCK);
}

// out[tokens[i]] += weight[i] * expert(x[tokens[i]]) for n tokens, with x quantized before (qx, xs of all tokens), for
// the neurons r0 <= r < r1 (multiples of 32).
static void expert_forward(const Expert& e, const int* tokens, const float* weight, int n, const int8_t* qx,
                           const float* xs, float* out, Scratch& s, int r0 = 0, int r1 = I) {
  for (int at = 0; at < n; at += MAX_TOKENS) {
    const int T = std::min(MAX_TOKENS, n - at);
    for (int t = 0; t < T; ++t) {
      permute_x(qx + static_cast<size_t>(tokens[at + t]) * H, xs + static_cast<size_t>(tokens[at + t]) * HB,
                s.qx + t * H, s.xs + t * (HB / 2 * 8));
    }
    std::memset(s.y, 0, sizeof(float) * T * H);
    switch (T) {
      case 1: expert_tokens<1>(e, weight + at, s, r0, r1); break;
      case 2: expert_tokens<2>(e, weight + at, s, r0, r1); break;
      case 3: expert_tokens<3>(e, weight + at, s, r0, r1); break;
      default: expert_tokens<4>(e, weight + at, s, r0, r1); break;
    }
    for (int t = 0; t < T; ++t) {
      float* o = out + static_cast<size_t>(tokens[at + t]) * H;
      const float* y = s.y + t * H;
      for (int j = 0; j < H; j += 64)
        for (int i = 0; i < 64; ++i) o[j + kW2Order.at[i]] += y[j + i];
    }
  }
}

}  // namespace nemo
