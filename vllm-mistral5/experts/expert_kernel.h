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
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>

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

static const __m256i kValues = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                                0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);

static inline float hsum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}

// x of a token as w1 needs it: quantized to int8 (-127..127) with one scale per block, in the order of w1's nibbles (for
// each pair of blocks, the even inputs of both blocks (16 + 16 values), then the odd ones); their absolute values; and the
// scales of both blocks, 4 times each, as the bits of a float to which the exponent of a weight's scale is added (so that
// it needs no multiplication).
struct Input {
  alignas(32) int8_t x[H], abs[H];
  alignas(32) uint32_t scale[HB / 2 * 8];
};

static inline void prepare_input(const float* x, Input& in) {
  const __m256 sign = _mm256_set1_ps(-0.f);
  // The even, then the odd values of each 16, after packing
  const __m256i evens = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
                                         0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
  for (int pb = 0; pb < HB / 2; ++pb) {
    __m256i q[2];
    for (int k = 0; k < 2; ++k) {
      const float* block = x + (2 * pb + k) * BLOCK;
      __m256 m = _mm256_setzero_ps();
      for (int v = 0; v < 4; ++v) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(block + v * 8)));
      alignas(32) float ms[8];
      _mm256_store_ps(ms, m);
      const float top = *std::max_element(ms, ms + 8);
      // Blocks of (nearly) zeros count as zeros, so that the sum of the exponents cannot get below that of a float: the
      // smallest scales of the checkpoint's weights are 2^-38 (e = 90)
      const bool nonzero = top > 0x1p-64f;
      const __m256 inv = _mm256_set1_ps(nonzero ? 127.f / top : 0.f);
      __m256i i[4];
      for (int v = 0; v < 4; ++v) i[v] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(block + v * 8), inv));
      const __m256i packed = _mm256_permutevar8x32_epi32(
          _mm256_packs_epi16(_mm256_packs_epi32(i[0], i[1]), _mm256_packs_epi32(i[2], i[3])),
          _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
      q[k] = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(packed, evens), 0xd8);  // 16 even ones, 16 odd ones
      const float scale = nonzero ? top / 127.f : 1.f;
      uint32_t bits;
      std::memcpy(&bits, &scale, 4);
      for (int j = 0; j < 4; ++j) in.scale[pb * 8 + k * 4 + j] = bits - (128u << 23);  // 2^(e - 128): see scale_value
    }
    const __m256i even = _mm256_permute2x128_si256(q[0], q[1], 0x20), odd = _mm256_permute2x128_si256(q[0], q[1], 0x31);
    _mm256_store_si256(reinterpret_cast<__m256i*>(in.x + pb * 64), even);
    _mm256_store_si256(reinterpret_cast<__m256i*>(in.x + pb * 64 + 32), odd);
    _mm256_store_si256(reinterpret_cast<__m256i*>(in.abs + pb * 64), _mm256_abs_epi8(even));
    _mm256_store_si256(reinterpret_cast<__m256i*>(in.abs + pb * 64 + 32), _mm256_abs_epi8(odd));
  }
}

// h[t][r] = w1[r] @ x[t] for the neurons r0 <= r < r1 (even numbers) of T tokens. Two blocks of 32 inputs per load: the
// low nibbles are their even inputs, the high ones the odd. Two rows at a time, as each row's sum is a chain of
// dependent additions.
template <int T>
static void gemv_w1(const uint8_t* __restrict w, const uint8_t* __restrict s, const Input* const* __restrict in,
                    float* __restrict h, int r0, int r1) {
  const __m256i ones = _mm256_set1_epi16(1), low = _mm256_set1_epi8(15);
  // The scale bytes of two blocks to the bits 24-31 of the lanes 0-3 and 4-7
  const __m256i spread = _mm256_setr_epi8(-1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0,
                                          -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1, 1);
  for (int r = r0; r < r1; r += 2) {
    const uint8_t* rows = w + static_cast<size_t>(r) * (H / 2);
    const uint8_t* sr = s + static_cast<size_t>(r) * HB;
    for (int c = 0; c < H; c += 64) _mm_prefetch(reinterpret_cast<const char*>(rows + 2048 + c), _MM_HINT_T0);
    __m256 acc[2][T];
    for (int k = 0; k < 2; ++k)
      for (int t = 0; t < T; ++t) acc[k][t] = _mm256_setzero_ps();
    for (int pb = 0; pb < HB / 2; ++pb)
      for (int k = 0; k < 2; ++k) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + k * (H / 2) + pb * 32));
        const __m256i wl = _mm256_shuffle_epi8(kValues, _mm256_and_si256(v, low));
        const __m256i wh = _mm256_shuffle_epi8(kValues, _mm256_and_si256(_mm256_srli_epi16(v, 4), low));
        const __m256i e = _mm256_srli_epi32(
            _mm256_shuffle_epi8(_mm256_broadcastw_epi16(_mm_loadu_si16(sr + k * HB + 2 * pb)), spread), 1);
        for (int t = 0; t < T; ++t) {
          // |x| * (w with x's sign): at most 2 * 12 * 127 per int16 of each product, the sum of both below 2^15
          const __m256i* x = reinterpret_cast<const __m256i*>(in[t]->x + pb * 64);
          const __m256i* ax = reinterpret_cast<const __m256i*>(in[t]->abs + pb * 64);
          const __m256i p =
              _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_load_si256(ax), _mm256_sign_epi8(wl, _mm256_load_si256(x))),
                               _mm256_maddubs_epi16(_mm256_load_si256(ax + 1),
                                                    _mm256_sign_epi8(wh, _mm256_load_si256(x + 1))));
          // lanes 0-3: block 2 pb, lanes 4-7: block 2 pb + 1
          const __m256 scale = _mm256_castsi256_ps(
              _mm256_add_epi32(e, _mm256_load_si256(reinterpret_cast<const __m256i*>(in[t]->scale + pb * 8))));
          acc[k][t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones)), scale, acc[k][t]);
        }
      }
    for (int k = 0; k < 2; ++k)
      for (int t = 0; t < T; ++t) h[t * I + r + k] = hsum(acc[k][t]);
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

// relu(16 * tanh(h / 16))^2 of the neurons in blocks b0 <= b < b1 of one token, quantized to uint8 per block.
static void activate(const float* h, uint8_t* q, float* scale, int b0, int b1) {
  const __m256 one = _mm256_set1_ps(1.f), two = _mm256_set1_ps(2.f), c16 = _mm256_set1_ps(16.f);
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
  }
}

// The neurons of a block with a nonzero activation, as bits
static inline uint32_t active(const uint8_t* qa) {
  const __m256i zero = _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qa)), _mm256_setzero_si256());
  return ~static_cast<uint32_t>(_mm256_movemask_epi8(zero));
}

// The sums of the products of N <= 4 pairs of neurons (rows of w2) with their activations (both of a pair in the bytes of
// each int16) for 64 outputs: the low nibbles are the even ones, the high ones the odd, and each is in the order of the
// unpacked pairs (kW2Order). A pair's products are at most 2 * 255 * 12, so the sums of 4 pairs fit in int16.
template <int N>
__attribute__((always_inline)) static inline void w2_four(const uint8_t* const* row, const int32_t* pair, int c,
                                                          __m256i* out) {
  const __m256i low = _mm256_set1_epi8(15);
  __m256i acc[4];
#pragma GCC unroll 4
  for (int p = 0; p < N; ++p) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[2 * p] + c));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[2 * p + 1] + c));
    const __m256i e0 = _mm256_shuffle_epi8(kValues, _mm256_and_si256(v0, low));
    const __m256i e1 = _mm256_shuffle_epi8(kValues, _mm256_and_si256(v1, low));
    const __m256i o0 = _mm256_shuffle_epi8(kValues, _mm256_and_si256(_mm256_srli_epi16(v0, 4), low));
    const __m256i o1 = _mm256_shuffle_epi8(kValues, _mm256_and_si256(_mm256_srli_epi16(v1, 4), low));
    const __m256i a = _mm256_set1_epi32(pair[p]);
    const __m256i m[4] = {_mm256_maddubs_epi16(a, _mm256_unpacklo_epi8(e0, e1)),
                          _mm256_maddubs_epi16(a, _mm256_unpackhi_epi8(e0, e1)),
                          _mm256_maddubs_epi16(a, _mm256_unpacklo_epi8(o0, o1)),
                          _mm256_maddubs_epi16(a, _mm256_unpackhi_epi8(o0, o1))};
#pragma GCC unroll 4
    for (int q = 0; q < 4; ++q) acc[q] = p ? _mm256_add_epi16(acc[q], m[q]) : m[q];
  }
#pragma GCC unroll 4
  for (int q = 0; q < 4; ++q) out[q] = acc[q];
}

// The output (of 64) at each place of w2_block's results: the order of the bytes after unpacking the pairs, and then of
// the int16 after unpacking them to int32
struct W2Order {
  uint8_t at[64];
  constexpr W2Order() : at() {
    for (int q = 0; q < 4; ++q)        // even outputs (unpacklo, unpackhi), then the odd ones
      for (int v = 0; v < 2; ++v)      // unpacklo, unpackhi
        for (int i = 0; i < 8; ++i) {  // the 128-bit lanes, i.e. outputs 0-31 and 32-63
          const int byte = (i / 4) * 16 + (q & 1) * 8 + v * 4 + i % 4;
          at[q * 16 + v * 8 + i] = static_cast<uint8_t>(2 * byte + q / 2);
        }
  }
};
static constexpr W2Order kW2Order;

// y += f * w2 @ a for one block of 32 neurons with P pairs of active ones and the block's scales sb, for one token. The
// outputs of y are in the order of kW2Order (in each 64), which add_outputs undoes. Compiled for each P, as loops of
// varying lengths cost more in mispredicted branches than the arithmetic.
template <int P>
static void w2_block(const uint8_t* const* __restrict row, const int32_t* __restrict pair, const uint8_t* __restrict sb,
                     float f, float* __restrict y) {
  const __m256i ones = _mm256_set1_epi16(1), zero = _mm256_setzero_si256(), half = _mm256_set1_epi32(1 << 23);
  const __m256i evens = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
                                         0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
  // The scale bytes 0-3 (4-7) of each half to the bits 24-31 of the int32
  const __m256i first = _mm256_setr_epi8(-1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 2, -1, -1, -1, 3,
                                         -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 2, -1, -1, -1, 3);
  const __m256i second = _mm256_setr_epi8(-1, -1, -1, 4, -1, -1, -1, 5, -1, -1, -1, 6, -1, -1, -1, 7,
                                          -1, -1, -1, 4, -1, -1, -1, 5, -1, -1, -1, 6, -1, -1, -1, 7);
  for (int j = 0; j < H; j += 64) {
    __m256i sum[4][4];
    w2_four<std::min(4, P)>(row, pair, j / 2, sum[0]);
    if constexpr (P > 4) w2_four<std::min(4, P - 4)>(row + 8, pair + 4, j / 2, sum[1]);
    if constexpr (P > 8) w2_four<std::min(4, P - 8)>(row + 16, pair + 8, j / 2, sum[2]);
    if constexpr (P > 12) w2_four<std::min(4, P - 12)>(row + 24, pair + 12, j / 2, sum[3]);
    const __m256i s0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + j)), evens);
    const __m256i s1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + j + 32)), evens);
    const __m256i scales[2] = {_mm256_unpacklo_epi64(s0, s1), _mm256_unpackhi_epi64(s0, s1)};  // even, odd outputs
    for (int q = 0; q < 4; ++q) {
      // Two int16 sums at a time to int32
      const __m256i s1q = P > 4 ? sum[1][q] : zero;
      __m256i lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(sum[0][q], s1q), ones);
      __m256i hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(sum[0][q], s1q), ones);
      if constexpr (P > 8) {
        const __m256i s3q = P > 12 ? sum[3][q] : zero;
        lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(sum[2][q], s3q), ones));
        hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(sum[2][q], s3q), ones));
      }
      const __m128i sq = q & 1 ? _mm256_extracti128_si256(scales[q / 2], 1) : _mm256_castsi256_si128(scales[q / 2]);
      const __m256i both = _mm256_permute4x64_epi64(_mm256_castsi128_si256(sq), 0x50);  // 8 bytes for each lane
      const auto scaled = [&](__m256i value, __m256i place, float* out) {
        const __m256i e = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_shuffle_epi8(both, place), 1), half);
        const __m256 scale = _mm256_mul_ps(_mm256_castsi256_ps(e), _mm256_set1_ps(f));
        _mm256_storeu_ps(out, _mm256_fmadd_ps(_mm256_cvtepi32_ps(value), scale, _mm256_loadu_ps(out)));
      };
      scaled(lo, first, y + j + q * 16);
      scaled(hi, second, y + j + q * 16 + 8);
    }
  }
}

static constexpr auto kW2Blocks = []<int... P>(std::integer_sequence<int, P...>) {
  return std::array{w2_block<P + 1>...};
}(std::make_integer_sequence<int, BLOCK / 2>{});

// y[t] += weight[t] * w2 @ a[t] for the neurons in blocks b0 <= b < b1 of T tokens, with qa and as from activate
template <int T>
static void gemv_w2(const uint8_t* __restrict w, const uint8_t* __restrict s, const uint8_t* __restrict qa,
                    const float* __restrict as, const float* weight, float* __restrict y, int b0, int b1) {
  for (int b = b0; b < b1; ++b) {
    if (b + 2 < b1) {  // prefetch the rows that any token needs
      uint32_t any = 0;
      for (int t = 0; t < T; ++t) any |= active(qa + t * I + (b + 2) * BLOCK);
      for (; any; any &= any - 1) {
        const uint8_t* row = w + ((b + 2) * BLOCK + __builtin_ctz(any)) * static_cast<size_t>(H / 2);
        for (int c = 0; c < H / 2; c += 64) _mm_prefetch(reinterpret_cast<const char*>(row + c), _MM_HINT_T0);
      }
    }
    for (int t = 0; t < T; ++t) {
      const uint8_t* q = qa + t * I + b * BLOCK;
      const uint8_t* row[BLOCK + 1];
      uint8_t a[BLOCK + 1];
      int32_t pair[BLOCK / 2];
      int n = 0;
      for (uint32_t m = active(q); m; m &= m - 1) {
        const int i = __builtin_ctz(m);
        a[n] = q[i];
        row[n++] = w + (b * BLOCK + i) * static_cast<size_t>(H / 2);
      }
      if (!n) continue;
      a[n] = 0;  // the second one of the last pair, if n is odd
      row[n] = row[n - 1];
      const int pairs = (n + 1) / 2;
      for (int p = 0; p < pairs; ++p) pair[p] = (a[2 * p] | a[2 * p + 1] << 8) * 0x10001;
      kW2Blocks[pairs - 1](row, pair, s + static_cast<size_t>(b) * H, as[t * IB + b] * weight[t], y + t * H);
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
  alignas(64) float y[MAX_TOKENS * H];  // in the order of kW2Order
};

template <int T>
static void expert_tokens(const Expert& e, const Input* const* in, const float* weight, Scratch& s, int r0, int r1) {
  gemv_w1<T>(e.w1(), e.s1(), in, s.h, r0, r1);
  for (int t = 0; t < T; ++t) activate(s.h + t * I, s.qa + t * I, s.as + t * IB, r0 / BLOCK, r1 / BLOCK);
  gemv_w2<T>(e.w2(), e.s2(), s.qa, s.as, weight, s.y, r0 / BLOCK, r1 / BLOCK);
}

// out[tokens[i]] += weight[i] * expert(x[tokens[i]]) for n tokens and the neurons r0 <= r < r1 (multiples of 32), with the
// outputs in the order of kW2Order
static void expert_forward(const Expert& e, const int* tokens, const float* weight, int n, const Input* x, float* out,
                           Scratch& s, int r0 = 0, int r1 = I) {
  for (int at = 0; at < n; at += MAX_TOKENS) {
    const int T = std::min(MAX_TOKENS, n - at);
    const Input* in[MAX_TOKENS];
    for (int t = 0; t < T; ++t) in[t] = x + tokens[at + t];
    std::memset(s.y, 0, sizeof(float) * T * H);
    switch (T) {
      case 1: expert_tokens<1>(e, in, weight + at, s, r0, r1); break;
      case 2: expert_tokens<2>(e, in, weight + at, s, r0, r1); break;
      case 3: expert_tokens<3>(e, in, weight + at, s, r0, r1); break;
      default: expert_tokens<4>(e, in, weight + at, s, r0, r1); break;
    }
    for (int t = 0; t < T; ++t) {
      float* o = out + static_cast<size_t>(tokens[at + t]) * H;
      for (int j = 0; j < H; ++j) o[j] += s.y[t * H + j];
    }
  }
}

// y += outputs of expert_forward, for n values (a multiple of 64)
static inline void add_outputs(const float* out, float* y, size_t n) {
  for (size_t j = 0; j < n; j += 64)
    for (int i = 0; i < 64; ++i) y[j + kW2Order.at[i]] += out[j + i];
}

}  // namespace nemo
