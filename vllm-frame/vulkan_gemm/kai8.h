// An int4 x int8 GEMM micro-kernel for tiles of 8 rows x 4 columns over the packed formats of KleidiAI's
// matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm (frame_vk.cpp's kai_rows(), README.md), with the same
// results: the same int32 sums per group, converted and scaled by the same instructions in the same order. KleidiAI's
// tiles of 4 x 8 unpack the int4 weights for every 4 rows and reorder smmla's 2 x 2 outputs before scaling them; here
// the weights of 4 columns are unpacked once for 8 rows and scaled in smmla's layout, which issues 68 instead of 82
// vector instructions per 1024 multiply-adds. The loops must be unrolled (GCC kept the weights and accumulators on
// the stack otherwise and was 20 % slower than KleidiAI).
#pragma once

#include <arm_neon.h>
#include <cfloat>
#include <cstdint>

namespace kai8 {

// lhs: T packed LHS tiles of 4 rows (stride 4 * K + 32 bytes: per group of 32 k 128 bytes, then 4 int32 offsets and
// 4 float scales); rhs: one block of 8 columns (per group 128 bytes and 8 bf16 scales, then 8 float row sums and 8
// float biases); writes the columns 4 h .. 4 h + 3 of the rows < rows of dst (row stride ldd floats).
template <int T>
inline void tile(const uint8_t* lhs, int64_t K, const uint8_t* rhs, int h, float* dst, int64_t ldd, int rows) {
  const int64_t groups = K / 32, lhs_stride = 4 * K + 32;
  const uint8x16_t hi_mask = vdupq_n_u8(0xf0);
  float32x4_t f[T][2][2];  // [tile][row pair][column pair]: smmla's 2 x 2 layout
  #pragma GCC unroll 4
  for (int t = 0; t < T; ++t)
    #pragma GCC unroll 4
    for (int p = 0; p < 2; ++p) f[t][p][0] = f[t][p][1] = vdupq_n_f32(0.0f);
  for (int64_t g = 0; g < groups; ++g) {
    const uint8_t* r = rhs + g * 144;
    const int8x16_t qa = vld1q_s8(reinterpret_cast<const int8_t*>(r + 32 * h));
    const int8x16_t qb = vld1q_s8(reinterpret_cast<const int8_t*>(r + 32 * h + 16));
    const int8x16_t qc = vld1q_s8(reinterpret_cast<const int8_t*>(r + 64 + 32 * h));
    const int8x16_t qd = vld1q_s8(reinterpret_cast<const int8_t*>(r + 64 + 32 * h + 16));
    // the low nibbles (shifted up) and high nibbles of each byte: values x 16
    const int8x16_t w[4][2] = {
        {vshlq_n_s8(qa, 4), vshlq_n_s8(qb, 4)},
        {vshlq_n_s8(qc, 4), vshlq_n_s8(qd, 4)},
        {vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(qa), hi_mask)),
         vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(qb), hi_mask))},
        {vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(qc), hi_mask)),
         vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(qd), hi_mask))},
    };
    const float32x4_t s = vreinterpretq_f32_u32(
        vshll_n_u16(vld1_u16(reinterpret_cast<const uint16_t*>(r + 128) + 4 * h), 16));
    const float32x4_t s01 = vcombine_f32(vget_low_f32(s), vget_low_f32(s));
    const float32x4_t s23 = vcombine_f32(vget_high_f32(s), vget_high_f32(s));
    #pragma GCC unroll 4
    for (int t = 0; t < T; ++t) {
      const int8_t* l = reinterpret_cast<const int8_t*>(lhs + t * lhs_stride + g * 128);
      int32x4_t a[2][2] = {{vdupq_n_s32(0), vdupq_n_s32(0)}, {vdupq_n_s32(0), vdupq_n_s32(0)}};
      #pragma GCC unroll 4
      for (int c = 0; c < 4; ++c) {  // the 4 chunks of 8 k
        const int8x16_t x01 = vld1q_s8(l + 32 * c), x23 = vld1q_s8(l + 32 * c + 16);
        a[0][0] = vmmlaq_s32(a[0][0], x01, w[c][0]);
        a[0][1] = vmmlaq_s32(a[0][1], x01, w[c][1]);
        a[1][0] = vmmlaq_s32(a[1][0], x23, w[c][0]);
        a[1][1] = vmmlaq_s32(a[1][1], x23, w[c][1]);
      }
      #pragma GCC unroll 4
      for (int p = 0; p < 2; ++p) {
        f[t][p][0] = vfmaq_f32(f[t][p][0], vcvtq_n_f32_s32(a[p][0], 4), s01);
        f[t][p][1] = vfmaq_f32(f[t][p][1], vcvtq_n_f32_s32(a[p][1], 4), s23);
      }
    }
  }
  const float* tail = reinterpret_cast<const float*>(rhs + groups * 144);
  const float32x4_t rsum = vld1q_f32(tail + 4 * h), bias = vld1q_f32(tail + 8 + 4 * h);
  const float32x4_t lo = vdupq_n_f32(-FLT_MAX), hi = vdupq_n_f32(FLT_MAX);
  #pragma GCC unroll 4
  for (int t = 0; t < T; ++t) {
    const uint8_t* e = lhs + t * lhs_stride + 4 * K;
    const float32x4_t off = vcvtq_f32_s32(vld1q_s32(reinterpret_cast<const int32_t*>(e)));
    const float32x4_t sc = vld1q_f32(reinterpret_cast<const float*>(e + 16));
    float32x4_t row[4];
    #pragma GCC unroll 4
    for (int p = 0; p < 2; ++p) {
      row[2 * p] = vcombine_f32(vget_low_f32(f[t][p][0]), vget_low_f32(f[t][p][1]));
      row[2 * p + 1] = vcombine_f32(vget_high_f32(f[t][p][0]), vget_high_f32(f[t][p][1]));
    }
#define KAI8_ROW(i)                                                                     \
    if (t * 4 + i < rows) {                                                             \
      float32x4_t v = vfmaq_laneq_f32(row[i], rsum, off, i);                            \
      v = vaddq_f32(vmulq_laneq_f32(v, sc, i), bias);                                   \
      vst1q_f32(dst + (t * 4 + i) * ldd, vminq_f32(vmaxq_f32(v, lo), hi));              \
    }
    KAI8_ROW(0) KAI8_ROW(1) KAI8_ROW(2) KAI8_ROW(3)
#undef KAI8_ROW
  }
}

}  // namespace kai8
