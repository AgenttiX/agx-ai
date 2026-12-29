// agx-ai patch: the sparse QSA attention of Qwen4Exp (Qwen4-35B-A3B) on CUDA cores, for prefill on GPUs without
// tensor cores (qsa_cc.py next to this file).
//
// QSA attends each query to the up to 2048 keys that its indexer selected, gathered from the paged KV cache. vLLM's
// Triton kernel (_qsa_sparse_paged_gqa_splitk_kernel) computes Q K^T and P V with tl.dot, which Triton lowers to FMA
// loops on Pascal: ~90 GFLOPS on the MX150 (0.38 s per layer for a 1024-token prefill chunk, a third of the prefill).
// This kernel does the same in FP32 on CUDA cores:
//
// - One warp per (query row, KV head): the 8 query heads of the group share each key and value. Each lane holds 8 of
//   the 256 dimensions: the 8 x 8 query values (pre-scaled by the softmax scale in log2 units) and the 8 x 8 output
//   accumulators in registers.
// - Keys in tiles of 8: each lane reads 8 bytes of each key row (a coalesced 256-byte row per warp), decodes the FP8
//   e4m3 bytes through FP16 bit operations (Pascal has no FP8 conversion; the scale 2^-8 of that decode is folded into
//   the caller's scales, as in the Triton kernel's byte decode), and computes its partial dot products for the 8 heads
//   x 8 keys. A reduce-scatter over the warp's lanes (5 shuffle rounds) leaves each lane with 2 complete scores.
// - Online softmax per head (exp2), then P V with the values decoded the same way.
// - The output is rounded to FP16 and multiplied by sigmoid(gate) in FP32, as the Triton kernel's single-split path.
// - Variants (qsa_cc.py's VLLM_QSA_CC_VARIANT; the kernel used 255 registers, 8 warps per SM on Turing):
//   - half2 (bit 0): the products of Q K^T and their sums over a lane's 8 dimensions, and of P V and their sums over a
//     tile's 8 keys, in FP16 with half2 FMAs (the FP8 bytes decode to FP16 anyway); the scores, the softmax and the
//     accumulators in FP32. Turing's FP16 units run at twice the FP32 rate.
//   - 4 heads per warp (bit 1): two warps per row and KV head, which halves the registers of the queries,
//     accumulators and partial scores (168 registers), but loads each key twice.
//   - prefetch (bit 2): the next tile's keys and values are loaded before the current tile is computed.
//   On the T550, for a 2176-token chunk over 2048 randomly selected keys of 8192 (all of the 2176 before each row),
//   per layer: 62 (31) ms for the original (0), 63 (30) half2, 66 (38) 4 heads, 55.5 (29.5) both (3, the default on
//   sm_70+), and 59-96 (33-53) with prefetch (spills). The same outputs within 1e-4 (Triton's: 410 (223) ms).
//
// - Split keys (2026-12-22, SP) for a few rows (decode): one warp per head group walks the 2048 keys in sequence, 0.58-
//   0.95 ms for one row on the T550 however idle the GPU is. So `splits` warps each take every splits-th tile of the
//   keys, and qsa_merge_kernel adds their sums, as Triton's split-K. One row on the T550 with 32 splits: 0.044 ms with
//   FP8 or NVFP4 rows (Triton with FP8: 0.167 ms); 2 rows 0.078 (16 splits), 4 rows 0.12-0.13 ms (8 splits). Always
//   with FP32 products and 4 heads per warp, the fastest or within 0.005 ms of it.
//
// - NVFP4 (2026-12-20): the K/V cache in Qwen4's QAT NVFP4 format instead of FP8 (rows of 144 instead of 256 bytes,
//   so 1.7 times the tokens in the same memory), decoded with integer bit moves (decode_nv, scale_nv: Pascal has no
//   FP4/FP8 conversion) and FP32 products; qsa_store_nvfp4 below writes it.
//
// Inputs: q [rows, Hq, 256] fp16, k/v cache [blocks, page, Hkv, 256] uint8 (FP8 e4m3 bytes, strides given; or
// [blocks, page, Hkv, 144] NVFP4 rows), the
// packed selection [rows, topk + 1] int32 (logical token indices, the last column the count of valid entries; or since
// vLLM v0.36.0 the selected blocks, see qsa_cc),
// block_table [requests, width] int32, token_to_req [rows] int32, gate [rows, Hq, 256] fp16. Output: out like q.

#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

namespace {

constexpr int D = 256;        // head size
constexpr int G = 8;          // query heads per KV head
constexpr int DPL = D / 32;   // dimensions per lane
constexpr int KT = 8;         // keys per tile
constexpr int WPB = 4;        // warps per block
constexpr unsigned FULL = 0xffffffffu;

// 8 FP8 e4m3 bytes -> 8 floats scaled by 2^-8 (the e4m3 exponent bias 7 read as FP16's 15).
__device__ __forceinline__ void decode8(uint2 w, float (&f)[DPL]) {
  const uint32_t xs[2] = {w.x, w.y};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t x = xs[i];
    uint32_t a = ((x & 0x00800080u) << 8) | ((x & 0x007F007Fu) << 7);  // bytes 0 and 2
    uint32_t b = (x & 0x80008000u) | ((x & 0x7F007F00u) >> 1);         // bytes 1 and 3
    const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
    const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
    f[i * 4 + 0] = fa.x;
    f[i * 4 + 1] = fb.x;
    f[i * 4 + 2] = fa.y;
    f[i * 4 + 3] = fb.y;
  }
}

// 8 FP8 e4m3 bytes -> 4 half2 scaled by 2^-8, as decode8 but unconverted: the pairs of dimensions (0, 2), (1, 3),
// (4, 6), (5, 7).
__device__ __forceinline__ void decode8h(uint2 w, half2 (&h)[DPL / 2]) {
  const uint32_t xs[2] = {w.x, w.y};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t x = xs[i];
    const uint32_t a = ((x & 0x00800080u) << 8) | ((x & 0x007F007Fu) << 7);
    const uint32_t b = (x & 0x80008000u) | ((x & 0x7F007F00u) >> 1);
    h[2 * i] = *reinterpret_cast<const half2*>(&a);
    h[2 * i + 1] = *reinterpret_cast<const half2*>(&b);
  }
}

// NVFP4 (QAT, the format Qwen4 was trained with; nv variants): a row of 256 values is 128 bytes of E2M1 pairs (byte j
// holds dimension 2j in its low and 2j+1 in its high nibble, so nibble k of a 32-bit word is dimension k) and 16 E4M3
// scales, one per 16 values; no global scale. A lane's 8 dimensions are one 32-bit word and half a scale group.
constexpr int NVW = D / 2 + D / 16;  // bytes per row

// 8 E2M1 nibbles -> 8 floats x 2^-14: each nibble's magnitude bits go to FP16 bits 11..9 (0.5 lands on the subnormal
// 2^-15) and its sign to bit 15, two nibbles (k, k + 4) per half2, then converted exactly to FP32.
__device__ __forceinline__ void decode_nv(uint32_t x, float (&f)[DPL]) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t y = x >> (4 * k);
    const uint32_t w = ((y & 0x00070007u) << 9) | ((y & 0x00080008u) << 12);
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w));
    f[k] = v.x;
    f[k + 4] = v.y;
  }
}

// A positive E4M3 scale byte -> float x 2^-8 (exact: its bits shifted into FP16's, subnormals included).
__device__ __forceinline__ float scale_nv(uint32_t b) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>((b & 0x7Fu) << 7)));
}

// The same 8 values times their scale -> 4 half2 x 2^-8, as decode8h's, but in the pairs of dimensions (k, k + 4). The
// scale x 2^6 is at most 28672, and the products are exact (at most 6 significant bits, multiples of 2^-18).
__device__ __forceinline__ void decode_nvh(uint2 w, half2 (&h)[DPL / 2]) {
  const half2 s = __float2half2_rn(scale_nv(w.y) * 16384.f);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t y = w.x >> (4 * k);
    const uint32_t v = ((y & 0x00070007u) << 9) | ((y & 0x00080008u) << 12);
    h[k] = __hmul2(*reinterpret_cast<const half2*>(&v), s);
  }
}

// The dimensions of a lane in pair i of the half2 path: those of decode8h, or of decode_nvh with NV.
template <bool NV>
__device__ __forceinline__ constexpr int pair_x(int i) {
  return NV ? i : (i & 1) + (i & 2) * 2;
}
template <bool NV>
__device__ __forceinline__ constexpr int pair_y(int i) {
  return pair_x<NV>(i) + (NV ? 4 : 2);
}

// One round of the reduce-scatter: lanes with the bit OFF keep the upper half of their HALF partial sums, the others
// the lower half, and each adds its partner's copy of the half it keeps.
template <int OFF, int HALF, int N>
__device__ __forceinline__ void reduce_scatter_step(float (&p)[N], int lane) {
  const bool up = lane & OFF;
#pragma unroll
  for (int i = 0; i < HALF; ++i) {
    const float lo = p[i], hi = p[i + HALF];
    p[i] = (up ? hi : lo) + __shfl_xor_sync(FULL, up ? lo : hi, OFF);
  }
}

// H2: half2 products (see the top). GH: query heads per warp, 8 (the whole group) or 4 (two warps per group, which
// halves the registers of the queries, accumulators and partial scores: twice the warps per SM). PF: the next tile's
// keys and values are loaded before the current tile is computed.
// NV: an NVFP4 cache; its values decode to x 2^-22 with FP32 products and to x 2^-8 with half2 ones, which the host folds
// into score_scale and output_scale.
// SP: split keys for a few rows (decode): `splits` warps per row and head group, each over every splits-th tile, which
// write their unnormalized sums to `partial` for qsa_merge_kernel.
template <bool H2, int GH, bool PF, bool NV = false, bool SP = false>
__global__ void __launch_bounds__(WPB * 32) qsa_cc_kernel(
    const half* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ indices, const int* __restrict__ block_table, const int* __restrict__ token_to_req,
    const half* __restrict__ gate, half* __restrict__ out, const int* __restrict__ stage_map, int rows, int kv_heads,
    int topk, int page_size, int table_width, int num_blocks, int num_requests, long sq_row, long sq_head, long s_block,
    long s_token, long s_map, long staged_delta, long s_sblock, long s_stoken, long s_shead,
    long s_head, long s_ind, long s_table, long so_row, long so_head, long sg_row, long sg_head, float score_scale,
    float output_scale, float* __restrict__ partial, int splits, const long* __restrict__ positions, int ratio_shift) {
  constexpr int NP = GH * KT;   // partial scores per lane and tile
  constexpr int SPL = NP / 32;  // complete scores per lane after the reduce-scatter
  constexpr int SPLIT = G / GH;  // warps per (row, KV head)
  __shared__ float4 smem[WPB][2][NP / 4];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  int unit = blockIdx.x * WPB + warp;
  if (unit >= rows * kv_heads * SPLIT * (SP ? splits : 1)) return;
  const int split_id = SP ? unit % splits : 0;
  if constexpr (SP) unit /= splits;
  const int j_first = split_id * KT;
  const int j_step = SP ? splits * KT : KT;
  const int row = unit / (kv_heads * SPLIT);
  const int kvh = (unit / SPLIT) % kv_heads;
  const int head0 = kvh * G + (unit % SPLIT) * GH;
  const float4* scv = smem[warp][0];
  float* sc = reinterpret_cast<float*>(smem[warp][0]);
  const float4* ptv = smem[warp][1];
  float* pt = reinterpret_cast<float*>(smem[warp][1]);

  // This lane's 8 dimensions of the warp's query heads, in log2 units of the scores: FP32 (qr), or for the half2 path
  // in the pairs of decode8h (qh).
  float qr[H2 ? 1 : GH][DPL];
  half2 qh[H2 ? GH : 1][DPL / 2];
#pragma unroll
  for (int h = 0; h < GH; ++h) {
    const uint4 raw = *reinterpret_cast<const uint4*>(q + row * sq_row + (head0 + h) * sq_head + lane * DPL);
    const half2* hv = reinterpret_cast<const half2*>(&raw);
    float f[DPL];
#pragma unroll
    for (int i = 0; i < DPL / 2; ++i) {
      const float2 x = __half22float2(hv[i]);
      f[2 * i] = x.x * score_scale;
      f[2 * i + 1] = x.y * score_scale;
    }
    if constexpr (H2) {
#pragma unroll
      for (int i = 0; i < DPL / 2; ++i) qh[h][i] = __floats2half2_rn(f[pair_x<NV>(i)], f[pair_y<NV>(i)]);
    } else {
#pragma unroll
      for (int d = 0; d < DPL; ++d) qr[h][d] = f[d];
    }
  }
  float acc[GH][DPL];
  float m[GH], l[GH];
#pragma unroll
  for (int h = 0; h < GH; ++h) {
    m[h] = -1.0e20f;
    l[h] = 0.f;
#pragma unroll
    for (int d = 0; d < DPL; ++d) acc[h][d] = 0.f;
  }

  const int request = token_to_req[row];
  const bool request_ok = request >= 0 && request < num_requests;
  const int* row_indices = indices + row * s_ind;
  // The selected tokens: packed (positions null), or as blocks of 1 << ratio_shift tokens followed by the tokens of the
  // query's own incomplete block up to itself.
  int count, expanded = 0, tail = 0;
  if (positions) {
    const int seq_len = max(static_cast<int>(positions[row]) + 1, 0);
    const int visible = seq_len >> ratio_shift;
    expanded = min(visible, topk) << ratio_shift;
    tail = visible << ratio_shift;
    count = expanded + seq_len - tail;
  } else {
    count = min(row_indices[topk], topk);
  }
  const long safe_request = max(min(request, num_requests - 1), 0);
  const int* table = block_table + safe_request * s_table;
  const int* map_row = stage_map ? stage_map + safe_request * s_map : nullptr;
  const long lane_offset = NV ? lane * 4 : lane * DPL;
  const long scale_offset = D / 2 + (lane >> 1);  // NV: this lane's scale byte

  // Lanes 0-7 resolve the 8 keys of the tile at j0 to byte offsets in the cache; all lanes then load their 8 bytes of
  // each key and value row (a coalesced 256-byte row per warp).
  uint2 kraw[KT], vraw[KT];
  unsigned valid_mask = 0;
  auto load_tile = [&](int j0) {
    long offset = 0;
    bool valid = false;
    if (lane < KT) {
      const int j = j0 + lane;
      int token = -1;
      if (positions) {
        if (j < expanded) {
          const int block = row_indices[j >> ratio_shift];
          if (block >= 0) token = (block << ratio_shift) + (j & ((1 << ratio_shift) - 1));
        } else if (j < count) {
          token = tail + j - expanded;
        }
      } else if (j < count) {
        token = row_indices[j];
      }
      if (token >= 0 && request_ok) {
        const int page = token / page_size;
        if (page < table_width) {
          const int phys = table[page];
          if (phys >= 0 && phys < num_blocks) {
            valid = true;
            const int staged = map_row ? map_row[page] : -1;
            const long in_page = token - page * page_size;
            // The page's copy on the GPU if it has one, else the cache (e.g. in pinned host memory).
            offset = staged >= 0 ? staged_delta + (long)staged * s_sblock + in_page * s_stoken + kvh * s_shead
                                 : (long)phys * s_block + in_page * s_token + kvh * s_head;
          }
        }
      }
    }
    valid_mask = __ballot_sync(FULL, valid) & ((1u << KT) - 1);
#pragma unroll
    for (int t = 0; t < KT; ++t) {
      const long base = __shfl_sync(FULL, offset, t);
      if constexpr (NV) {
        // The 4 bytes of this lane's 8 dimensions (a coalesced 128-byte row per warp) and its scale byte.
        kraw[t] = make_uint2(*reinterpret_cast<const uint32_t*>(kc + base + lane_offset), kc[base + scale_offset]);
        vraw[t] = make_uint2(*reinterpret_cast<const uint32_t*>(vc + base + lane_offset), vc[base + scale_offset]);
      } else {
        kraw[t] = *reinterpret_cast<const uint2*>(kc + base + lane_offset);
        vraw[t] = *reinterpret_cast<const uint2*>(vc + base + lane_offset);
      }
    }
  };
  if constexpr (PF) {
    if (j_first < count) load_tile(j_first);
  }

  for (int j0 = j_first; j0 < count; j0 += j_step) {
    uint2 kcur[KT], vcur[KT];
    unsigned mask;
    if constexpr (PF) {
#pragma unroll
      for (int t = 0; t < KT; ++t) kcur[t] = kraw[t], vcur[t] = vraw[t];
      mask = valid_mask;
      if (j0 + j_step < count) load_tile(j0 + j_step);
    } else {
      load_tile(j0);
#pragma unroll
      for (int t = 0; t < KT; ++t) kcur[t] = kraw[t], vcur[t] = vraw[t];
      mask = valid_mask;
    }

    // Partial scores of this lane's dimensions: p[h * KT + t].
    float p[NP];
#pragma unroll
    for (int t = 0; t < KT; ++t) {
      if constexpr (H2) {
        half2 kh[DPL / 2];
        if constexpr (NV) decode_nvh(kcur[t], kh);
        else decode8h(kcur[t], kh);
#pragma unroll
        for (int h = 0; h < GH; ++h) {
          half2 s2 = __hmul2(qh[h][0], kh[0]);
#pragma unroll
          for (int i = 1; i < DPL / 2; ++i) s2 = __hfma2(qh[h][i], kh[i], s2);
          const float2 f = __half22float2(s2);
          p[h * KT + t] = f.x + f.y;
        }
      } else {
        float kf[DPL];
        float ks = 1.f;
        if constexpr (NV) {
          decode_nv(kcur[t].x, kf);
          ks = scale_nv(kcur[t].y);  // the lane's 8 dimensions share one scale: applied to its partial sums
        } else {
          decode8(kcur[t], kf);
        }
#pragma unroll
        for (int h = 0; h < GH; ++h) {
          float s = 0.f;
#pragma unroll
          for (int d = 0; d < DPL; ++d) s = fmaf(qr[h][d], kf[d], s);
          p[h * KT + t] = NV ? s * ks : s;
        }
      }
    }
    // Reduce-scatter over the lanes: lane l ends with the complete scores SPL * l + i.
    reduce_scatter_step<16, NP / 2>(p, lane);
    reduce_scatter_step<8, NP / 4>(p, lane);
    reduce_scatter_step<4, NP / 8>(p, lane);
    reduce_scatter_step<2, NP / 16>(p, lane);
    reduce_scatter_step<1, NP / 32>(p, lane);
    const int t0 = (SPL * lane) % KT;
    const int hl = (SPL * lane) / KT;
    float s[SPL];
#pragma unroll
    for (int i = 0; i < SPL; ++i) {
      s[i] = (mask >> (t0 + i)) & 1 ? p[i] : -1.0e30f;
      sc[SPL * lane + i] = s[i];  // scores by head ([h][t]) for the maxima
    }
    __syncwarp();
    float alpha[GH];
    float m_own = 0.f;
#pragma unroll
    for (int h = 0; h < GH; ++h) {
      const float4 a = scv[h * 2], b = scv[h * 2 + 1];
      const float tile_max = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
      const float next = fmaxf(m[h], tile_max);
      alpha[h] = exp2f(m[h] - next);
      m[h] = next;
      if (h == hl) m_own = next;
    }
    // Probabilities by key ([t][h]) for P V.
#pragma unroll
    for (int i = 0; i < SPL; ++i) pt[(t0 + i) * GH + hl] = (mask >> (t0 + i)) & 1 ? exp2f(s[i] - m_own) : 0.f;
    __syncwarp();
#pragma unroll
    for (int h = 0; h < GH; ++h) {
      l[h] *= alpha[h];
#pragma unroll
      for (int d = 0; d < DPL; ++d) acc[h][d] *= alpha[h];
    }
    if constexpr (H2) {
      half2 vh[KT][DPL / 2];
#pragma unroll
      for (int t = 0; t < KT; ++t) {
        if constexpr (NV) decode_nvh(vcur[t], vh[t]);
        else decode8h(vcur[t], vh[t]);
      }
#pragma unroll
      for (int h = 0; h < GH; ++h) {
        // The tile's 8 keys summed in FP16 (probabilities in [0, 1]), then added to the FP32 accumulators.
        half2 s2[DPL / 2];
        float lsum = 0.f;
#pragma unroll
        for (int t = 0; t < KT; ++t) {
          const float w = pt[t * GH + h];
          lsum += w;
          const half2 w2 = __float2half2_rn(w);
#pragma unroll
          for (int i = 0; i < DPL / 2; ++i) s2[i] = t == 0 ? __hmul2(w2, vh[t][i]) : __hfma2(w2, vh[t][i], s2[i]);
        }
        l[h] += lsum;
#pragma unroll
        for (int i = 0; i < DPL / 2; ++i) {
          const float2 a = __half22float2(s2[i]);
          acc[h][pair_x<NV>(i)] += a.x;
          acc[h][pair_y<NV>(i)] += a.y;
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < KT; ++t) {
        float vf[DPL];
        float vs = 1.f;
        if constexpr (NV) {
          decode_nv(vcur[t].x, vf);
          vs = scale_nv(vcur[t].y);
        } else {
          decode8(vcur[t], vf);
        }
        float w[GH];
#pragma unroll
        for (int h4 = 0; h4 < GH / 4; ++h4) {
          const float4 x = ptv[(t * GH) / 4 + h4];
          w[4 * h4] = x.x, w[4 * h4 + 1] = x.y, w[4 * h4 + 2] = x.z, w[4 * h4 + 3] = x.w;
        }
#pragma unroll
        for (int h = 0; h < GH; ++h) {
          l[h] += w[h];
          const float wv = NV ? w[h] * vs : w[h];
#pragma unroll
          for (int d = 0; d < DPL; ++d) acc[h][d] = fmaf(wv, vf[d], acc[h][d]);
        }
      }
    }
    __syncwarp();
  }

  if constexpr (SP) {
    // partial: [rows, heads, splits, 256] the sums, then [rows, heads, splits, 2] the maxima and normalizers.
    const long heads = (long)kv_heads * G;
#pragma unroll
    for (int h = 0; h < GH; ++h) {
      const long i = (row * heads + head0 + h) * splits + split_id;
      float4* o = reinterpret_cast<float4*>(partial + i * D + lane * DPL);
      o[0] = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
      o[1] = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
      if (lane == 0) reinterpret_cast<float2*>(partial + rows * heads * splits * D)[i] = make_float2(m[h], l[h]);
    }
    return;
  }

#pragma unroll
  for (int h = 0; h < GH; ++h) {
    const float inv = l[h] > 0.f ? output_scale / fmaxf(l[h], 1.0e-20f) : 0.f;
    const int head = head0 + h;
    const uint4 graw = *reinterpret_cast<const uint4*>(gate + row * sg_row + head * sg_head + lane * DPL);
    const half2* g2 = reinterpret_cast<const half2*>(&graw);
    uint4 oraw;
    half2* o2 = reinterpret_cast<half2*>(&oraw);
#pragma unroll
    for (int i = 0; i < DPL / 2; ++i) {
      // The attention output rounded to FP16, then gated in FP32 (the Triton kernel's single-split path).
      const float2 a = __half22float2(__floats2half2_rn(acc[h][2 * i] * inv, acc[h][2 * i + 1] * inv));
      const float2 gv = __half22float2(g2[i]);
      o2[i] = __floats2half2_rn(a.x / (1.f + __expf(-gv.x)), a.y / (1.f + __expf(-gv.y)));
    }
    *reinterpret_cast<uint4*>(out + row * so_row + head * so_head + lane * DPL) = oraw;
  }
}

// The splits of qsa_cc_kernel<..., SP> merged into the gated output: a warp per (row, head), lane s weights split s.
__global__ void __launch_bounds__(WPB * 32) qsa_merge_kernel(const float* __restrict__ partial,
                                                             const half* __restrict__ gate, half* __restrict__ out,
                                                             int rows, int heads, int splits, long so_row, long so_head,
                                                             long sg_row, long sg_head, float output_scale) {
  const int lane = threadIdx.x & 31;
  const int unit = blockIdx.x * WPB + (threadIdx.x >> 5);
  if (unit >= rows * heads) return;
  const int row = unit / heads, head = unit % heads;
  const float2* ml = reinterpret_cast<const float2*>(partial + (long)rows * heads * splits * D) + (long)unit * splits;
  const float2 own = lane < splits ? ml[lane] : make_float2(-1.0e20f, 0.f);
  float top = own.x;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(FULL, top, o));
  const float w = exp2f(own.x - top);
  float norm = w * own.y;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) norm += __shfl_xor_sync(FULL, norm, o);
  float acc[DPL] = {};
  for (int s = 0; s < splits; ++s) {
    const float ws = __shfl_sync(FULL, w, s);
    const float4* p = reinterpret_cast<const float4*>(partial + ((long)unit * splits + s) * D + lane * DPL);
    const float4 a = p[0], b = p[1];
    acc[0] = fmaf(ws, a.x, acc[0]), acc[1] = fmaf(ws, a.y, acc[1]);
    acc[2] = fmaf(ws, a.z, acc[2]), acc[3] = fmaf(ws, a.w, acc[3]);
    acc[4] = fmaf(ws, b.x, acc[4]), acc[5] = fmaf(ws, b.y, acc[5]);
    acc[6] = fmaf(ws, b.z, acc[6]), acc[7] = fmaf(ws, b.w, acc[7]);
  }
  const float inv = norm > 0.f ? output_scale / fmaxf(norm, 1.0e-20f) : 0.f;
  const uint4 graw = *reinterpret_cast<const uint4*>(gate + row * sg_row + head * sg_head + lane * DPL);
  const half2* g2 = reinterpret_cast<const half2*>(&graw);
  uint4 oraw;
  half2* o2 = reinterpret_cast<half2*>(&oraw);
#pragma unroll
  for (int i = 0; i < DPL / 2; ++i) {
    // As qsa_cc_kernel: rounded to FP16, then gated in FP32.
    const float2 a = __half22float2(__floats2half2_rn(acc[2 * i] * inv, acc[2 * i + 1] * inv));
    const float2 gv = __half22float2(g2[i]);
    o2[i] = __floats2half2_rn(a.x / (1.f + __expf(-gv.x)), a.y / (1.f + __expf(-gv.y)));
  }
  *reinterpret_cast<uint4*>(out + row * so_row + head * so_head + lane * DPL) = oraw;
}

}  // namespace

// staged_k [n, page, Hkv, 256] (optional): copies of some pages on the GPU, V at the same distance from K as in the
// cache; stage_map [requests, width] int32: the copy of each logical
// page, or -1 to read the cache.
// indices: with positions (int64, one per row), the selected blocks [rows, blocks] of compress_ratio tokens each
// (valid ones first, then -1), as vLLM v0.36.0 passes them; without, the packed token indices of v0.35.0.
void qsa_cc(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor indices,
            torch::Tensor block_table, torch::Tensor token_to_req, torch::Tensor gate, torch::Tensor out,
            double score_scale, double output_scale, std::optional<torch::Tensor> staged_k,
            std::optional<torch::Tensor> staged_v, std::optional<torch::Tensor> stage_map, int64_t variant,
            int64_t splits, std::optional<torch::Tensor> positions, int64_t compress_ratio) {
  TORCH_CHECK(q.dim() == 3 && q.size(2) == D && q.scalar_type() == at::kHalf && q.stride(2) == 1);
  TORCH_CHECK(k_cache.dim() == 4 && (k_cache.size(3) == D || k_cache.size(3) == NVW) &&
              k_cache.scalar_type() == at::kByte);
  TORCH_CHECK(variant >= 0 && variant < 8);
  // An NVFP4 cache (rows of NVW bytes): its values decode to x 2^-22 (decode_nv, scale_nv), or with half2 products
  // (nv_kernels) to x 2^-8 (decode_nvh).
  const bool nv = k_cache.size(3) == NVW;
  if (nv) {
    const double fold = splits == 1 && (variant & 5) == 1 ? 256.0 : 4194304.0;
    score_scale *= fold;
    output_scale *= fold;
  }
  const int align = nv ? 4 : 8;  // 4- or 8-byte loads of the cache rows
  TORCH_CHECK(v_cache.sizes() == k_cache.sizes() && v_cache.strides() == k_cache.strides());
  TORCH_CHECK(k_cache.stride(3) == 1 && v_cache.stride(3) == 1);
  TORCH_CHECK(q.size(1) == k_cache.size(2) * G, "QSA CUDA-core kernel: 8 query heads per KV head");
  TORCH_CHECK(indices.scalar_type() == at::kInt && indices.stride(1) == 1);
  TORCH_CHECK(block_table.scalar_type() == at::kInt && block_table.stride(1) == 1);
  TORCH_CHECK(token_to_req.scalar_type() == at::kInt && token_to_req.stride(0) == 1);
  TORCH_CHECK(gate.sizes() == q.sizes() && gate.stride(2) == 1 && out.sizes() == q.sizes() && out.stride(2) == 1);
  // 16-byte loads of q, the gate and out, 8-byte loads of the cache rows.
  TORCH_CHECK(q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0 && gate.stride(1) % 8 == 0 && gate.stride(0) % 8 == 0);
  TORCH_CHECK(out.stride(1) % 8 == 0 && out.stride(0) % 8 == 0);
  TORCH_CHECK(k_cache.stride(0) % align == 0 && k_cache.stride(1) % align == 0 && k_cache.stride(2) % align == 0);
  const int rows = q.size(0);
  const int kv_heads = k_cache.size(2);
  if (rows == 0) return;
  const long* positions_ptr = nullptr;
  int ratio_shift = 0;
  if (positions.has_value()) {
    TORCH_CHECK(positions->scalar_type() == at::kLong && positions->dim() == 1 && positions->size(0) == rows &&
                (rows == 1 || positions->stride(0) == 1));
    TORCH_CHECK(compress_ratio > 0 && (compress_ratio & (compress_ratio - 1)) == 0,
                "QSA CUDA-core kernel: the compression ratio must be a power of two");
    while ((int64_t{1} << ratio_shift) < compress_ratio) ++ratio_shift;
    positions_ptr = reinterpret_cast<const long*>(positions->data_ptr<int64_t>());
  }
  const int* map_ptr = nullptr;
  long s_map = 0, staged_delta = 0, s_sblock = 0, s_stoken = 0, s_shead = 0;
  if (stage_map.has_value()) {
    TORCH_CHECK(staged_k.has_value() && staged_v.has_value());
    const auto& sk = *staged_k;
    const auto& sv = *staged_v;
    const auto& sm = *stage_map;
    TORCH_CHECK(sk.scalar_type() == at::kByte && sk.dim() == 4 && sk.sizes().slice(1) == k_cache.sizes().slice(1));
    TORCH_CHECK(sk.stride(3) == 1 && sk.stride(0) % align == 0 && sk.stride(1) % align == 0 &&
                sk.stride(2) % align == 0);
    TORCH_CHECK(sv.strides() == sk.strides());
    TORCH_CHECK(static_cast<const uint8_t*>(sv.data_ptr()) - static_cast<const uint8_t*>(sk.data_ptr()) ==
                    static_cast<const uint8_t*>(v_cache.data_ptr()) - static_cast<const uint8_t*>(k_cache.data_ptr()),
                "QSA CUDA-core kernel: V must follow K as in the cache");
    TORCH_CHECK(sm.scalar_type() == at::kInt && sm.dim() == 2 && sm.stride(1) == 1);
    TORCH_CHECK(sm.size(0) == block_table.size(0) && sm.size(1) >= block_table.size(1));
    map_ptr = sm.data_ptr<int>();
    s_map = sm.stride(0);
    staged_delta = static_cast<const uint8_t*>(sk.data_ptr()) - k_cache.data_ptr<uint8_t>();
    s_sblock = sk.stride(0);
    s_stoken = sk.stride(1);
    s_shead = sk.stride(2);
  }
  const c10::cuda::OptionalCUDAGuard guard(device_of(q));
  // variant: bit 0 half2, bit 1 four heads per warp, bit 2 prefetch (qsa_cc_kernel).
  using Kernel = decltype(&qsa_cc_kernel<false, G, false>);
  static constexpr Kernel kernels[8] = {
      qsa_cc_kernel<false, G, false>, qsa_cc_kernel<true, G, false>, qsa_cc_kernel<false, 4, false>,
      qsa_cc_kernel<true, 4, false>,  qsa_cc_kernel<false, G, true>, qsa_cc_kernel<true, G, true>,
      qsa_cc_kernel<false, 4, true>,  qsa_cc_kernel<true, 4, true>};
  // NVFP4: with prefetch only FP32 products (bit 0 ignored).
  static constexpr Kernel nv_kernels[8] = {
      qsa_cc_kernel<false, G, false, true>, qsa_cc_kernel<true, G, false, true>,
      qsa_cc_kernel<false, 4, false, true>, qsa_cc_kernel<true, 4, false, true>,
      qsa_cc_kernel<false, G, true, true>,  qsa_cc_kernel<false, G, true, true>,
      qsa_cc_kernel<false, 4, true, true>,  qsa_cc_kernel<false, 4, true, true>};
  const int split = splits > 1 || (variant & 2) ? G / 4 : 1;
  // Split keys (decode): warps per row and head group, merged by qsa_merge_kernel.
  static constexpr Kernel split_kernels[2] = {qsa_cc_kernel<false, 4, false, false, true>,
                                              qsa_cc_kernel<false, 4, false, true, true>};
  TORCH_CHECK(splits >= 1 && splits <= 32, "QSA CUDA-core kernel: 1 to 32 splits");
  const int heads = kv_heads * G;
  torch::Tensor partial;  // freed on return: the caching allocator keeps it valid in stream order (also in graphs)
  if (splits > 1) partial = torch::empty({rows * heads * splits * (D + 2)}, q.options().dtype(at::kFloat));
  const int blocks = (rows * kv_heads * split * static_cast<int>(splits) + WPB - 1) / WPB;
  auto kernel = splits > 1 ? split_kernels[nv] : nv ? nv_kernels[variant] : kernels[variant];
  const auto stream = c10::cuda::getCurrentCUDAStream();
  kernel<<<blocks, WPB * 32, 0, stream>>>(
      reinterpret_cast<const half*>(q.data_ptr()), k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
      indices.data_ptr<int>(), block_table.data_ptr<int>(), token_to_req.data_ptr<int>(),
      reinterpret_cast<const half*>(gate.data_ptr()), reinterpret_cast<half*>(out.data_ptr()), map_ptr, rows, kv_heads,
      positions_ptr ? indices.size(1) : indices.size(1) - 1, k_cache.size(1), block_table.size(1), k_cache.size(0), block_table.size(0), q.stride(0),
      q.stride(1), k_cache.stride(0), k_cache.stride(1), s_map, staged_delta, s_sblock, s_stoken, s_shead,
      k_cache.stride(2),
      indices.stride(0), block_table.stride(0),
      out.stride(0), out.stride(1), gate.stride(0), gate.stride(1), static_cast<float>(score_scale),
      static_cast<float>(output_scale), splits > 1 ? partial.data_ptr<float>() : nullptr, static_cast<int>(splits),
      positions_ptr, ratio_shift);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (splits == 1) return;
  qsa_merge_kernel<<<(rows * heads + WPB - 1) / WPB, WPB * 32, 0, stream>>>(
      partial.data_ptr<float>(), reinterpret_cast<const half*>(gate.data_ptr()), reinterpret_cast<half*>(out.data_ptr()),
      rows, heads, static_cast<int>(splits), out.stride(0), out.stride(1), gate.stride(0), gate.stride(1),
      static_cast<float>(output_scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------------------------------------------------
// The QSA indexer's prefill scores on CUDA cores: logits[row, c] = sum over its 4 heads of relu(q[row, h] . key[c]),
// for the columns c below the row's visible blocks, as vLLM's Triton kernel (_qsa_mqa_paged_prefill_kernel), whose
// tl.dot runs as FMA loops on Pascal (~145 GFLOPS on the MX150) and whose 8-row tiles there read every key again for
// every 8 rows. Here a block computes 64 rows x 64 columns in FP32 from the keys of its request, copied to the GPU
// first (contiguous, by qsa_cc.py): each thread 4 rows (x 4 heads) x 4 columns, the dimensions in chunks of 16 staged
// in shared memory as FP32, Q transposed so that a thread's 16 query values of one dimension are 4 float4 loads.

namespace {

constexpr int IR = 64, IC = 64, IH = 4, ID = 128, IDC = 16, ITH = 256;

// F8: the keys as E4M3 bytes (indexer_kv_dtype "fp8"), each decoded to FP16 bits x 2^-8 with integer bit moves (sign
// to bit 15, exponent and mantissa to bits 13-7; exact, subnormals included) and the 2^8 applied to the sums.
template <bool F8>
__global__ void __launch_bounds__(ITH) qsa_idx_kernel(
    const half* __restrict__ q, const void* __restrict__ keys, const int* __restrict__ qsl,
    const int* __restrict__ visible, float* __restrict__ logits, int query_offset, int num_rows, int cols,
    long sq_row, long sq_head, long sk_req, long sl_row) {
  __shared__ __align__(16) float Qs[IDC][IR * IH];
  __shared__ __align__(16) float Ks[IDC][IC];
  const int req = blockIdx.x;
  const int base = qsl[0];
  const int query_end = query_offset + num_rows;
  const int req_start = max(qsl[req] - base, query_offset);
  const int req_end = min(qsl[req + 1] - base, query_end);
  const int row0 = req_start + blockIdx.y * IR;
  if (row0 >= req_end) return;
  const int col0 = blockIdx.z * IC;
  // The tile's largest visible count (the last row's, as rows see more of their request's past).
  const int last = min(row0 + IR, req_end) - 1;
  int max_vis = 0;
  for (int r = row0; r <= last; ++r) max_vis = max(max_vis, visible[r]);
  if (col0 >= min(max_vis, cols)) return;
  const int t = threadIdx.x;
  const int tx = t % 16, ty = t / 16;  // columns tx*4.., rows ty*4..
  const half* kreq = static_cast<const half*>(keys) + req * sk_req;
  const uint8_t* kreq8 = static_cast<const uint8_t*>(keys) + req * sk_req;
  float acc[4][IH][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int h = 0; h < IH; ++h)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][h][j] = 0.f;

  for (int d0 = 0; d0 < ID; d0 += IDC) {
    // Q: thread t loads query vector t (row t / 4, head t % 4), 16 dimensions.
    {
      const int r = row0 + t / IH, h = t % IH;
      float v[IDC];
      if (r < req_end) {
        const uint4* p = reinterpret_cast<const uint4*>(q + r * sq_row + h * sq_head + d0);
        const uint4 a = p[0], b = p[1];
        const half2* ha = reinterpret_cast<const half2*>(&a);
        const half2* hb = reinterpret_cast<const half2*>(&b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 fa = __half22float2(ha[i]), fb = __half22float2(hb[i]);
          v[2 * i] = fa.x, v[2 * i + 1] = fa.y, v[8 + 2 * i] = fb.x, v[8 + 2 * i + 1] = fb.y;
        }
      } else {
#pragma unroll
        for (int i = 0; i < IDC; ++i) v[i] = 0.f;
      }
#pragma unroll
      for (int i = 0; i < IDC; ++i) Qs[i][t] = v[i];
    }
    // K: thread t loads 4 dimensions of column t / 4.
    {
      const int c = col0 + t / 4, dd = (t % 4) * 4;
      float v[4] = {0.f, 0.f, 0.f, 0.f};
      if (c < cols) {
        if constexpr (F8) {
          const uint32_t x = *reinterpret_cast<const uint32_t*>(kreq8 + (long)c * ID + d0 + dd);
          const uint32_t lo = ((x & 0x00800080u) << 8) | ((x & 0x007F007Fu) << 7);  // bytes 0 and 2
          const uint32_t hi = (x & 0x80008000u) | ((x & 0x7F007F00u) >> 1);        // bytes 1 and 3
          const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&lo));
          const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&hi));
          v[0] = f0.x, v[1] = f1.x, v[2] = f0.y, v[3] = f1.y;
        } else {
          const uint2 a = *reinterpret_cast<const uint2*>(kreq + (long)c * ID + d0 + dd);
          const half2* ha = reinterpret_cast<const half2*>(&a);
          const float2 f0 = __half22float2(ha[0]), f1 = __half22float2(ha[1]);
          v[0] = f0.x, v[1] = f0.y, v[2] = f1.x, v[3] = f1.y;
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) Ks[dd + i][t / 4] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int d = 0; d < IDC; ++d) {
      const float4 kv = *reinterpret_cast<const float4*>(&Ks[d][tx * 4]);
      const float kk[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 qv = *reinterpret_cast<const float4*>(&Qs[d][(ty * 4 + i) * IH]);
        const float qq[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int h = 0; h < IH; ++h)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[i][h][j] = fmaf(qq[h], kk[j], acc[i][h][j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = row0 + ty * 4 + i;
    if (r >= req_end) continue;
    const int vis = min(visible[r], cols);
    float* out = logits + (long)(r - query_offset) * sl_row;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = col0 + tx * 4 + j;
      if (c >= vis) continue;
      float s = 0.f;
#pragma unroll
      for (int h = 0; h < IH; ++h) s += fmaxf(acc[i][h][j], 0.f);
      out[c] = F8 ? s * 256.f : s;
    }
  }
}

}  // namespace

// q [rows, 4, 128] fp16 (the indexer's queries of all prefill rows); keys [requests, cols, 128] fp16 or uint8 (E4M3
// bytes) contiguous (each request's compressed keys in logical order); query_start_loc [requests + 1] int32; visible [rows] int32; logits
// [num_rows, >= cols] fp32 for the rows [query_offset, query_offset + num_rows). Columns at or past a row's visible
// count are not written.
void qsa_idx_logits(torch::Tensor q, torch::Tensor keys, torch::Tensor query_start_loc, torch::Tensor visible,
                    torch::Tensor logits, int64_t query_offset, int64_t num_rows, int64_t max_query_len) {
  TORCH_CHECK(q.dim() == 3 && q.size(1) == IH && q.size(2) == ID && q.scalar_type() == at::kHalf && q.stride(2) == 1);
  TORCH_CHECK(q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0, "QSA indexer CUDA-core kernel: 16-byte rows of q");
  TORCH_CHECK(keys.dim() == 3 && keys.size(2) == ID && keys.is_contiguous() &&
              (keys.scalar_type() == at::kHalf || keys.scalar_type() == at::kByte));
  TORCH_CHECK(query_start_loc.scalar_type() == at::kInt && query_start_loc.is_contiguous());
  TORCH_CHECK(query_start_loc.size(0) == keys.size(0) + 1);
  TORCH_CHECK(visible.scalar_type() == at::kInt && visible.is_contiguous() && visible.size(0) >= q.size(0));
  TORCH_CHECK(logits.scalar_type() == at::kFloat && logits.dim() == 2 && logits.stride(1) == 1);
  TORCH_CHECK(logits.size(0) >= num_rows && query_offset >= 0 && query_offset + num_rows <= q.size(0));
  const int cols = std::min<int64_t>(keys.size(1), logits.size(1));
  if (num_rows == 0 || cols == 0) return;
  const c10::cuda::OptionalCUDAGuard guard(device_of(q));
  const dim3 grid(keys.size(0), (std::min(max_query_len, num_rows) + IR - 1) / IR, (cols + IC - 1) / IC);
  auto* kernel = keys.scalar_type() == at::kByte ? qsa_idx_kernel<true> : qsa_idx_kernel<false>;
  kernel<<<grid, ITH, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(q.data_ptr()), keys.data_ptr(),
      query_start_loc.data_ptr<int>(), visible.data_ptr<int>(), logits.data_ptr<float>(), (int)query_offset,
      (int)num_rows, cols, q.stride(0), q.stride(1), keys.stride(0), logits.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------------------------------------------------
// The NVFP4 K or V cache write (Qwen4's QAT format, as vLLM's _store_qat_row of models/qwen4_exp/nvidia/ops/qsa_nvfp4.py
// in later versions, with the E4M3 scale rounded in integer arithmetic as HyperQwen's qsa-nvfp4-sm86 for GPUs without
// FP8 conversions): per 16 values, the scale clamp(amax / 6, 2^-9, 448) rounded to the nearest even E4M3 (0x7F for a
// group with a NaN or an infinity), and each value's E2M1 code rounded to the nearest even through scaled midpoints.
// One warp per (row, head): lane l holds dimensions 8l..8l+7, half of scale group l / 2.

namespace {

// The E4M3 code of a positive float in [2^-9, 448], rounded to the nearest even.
__device__ __forceinline__ uint32_t e4m3_rne_code(float v) {
  const uint32_t bits = __float_as_uint(v);
  const int exp = (bits >> 23) & 0xFF;
  const uint32_t mant = bits & 0x7FFFFFu;
  uint32_t r = mant >> 20;
  const uint32_t rem = mant & 0xFFFFFu;
  r += (rem > 0x80000u) || (rem == 0x80000u && (r & 1u));
  if (exp >= 121) return ((static_cast<uint32_t>(exp - 120) + (r >> 3)) << 3) | (r & 7u);
  // Subnormal E4M3 (below 2^-6): multiples of 2^-9.
  const float t = v * 512.f;
  const float m = floorf(t);
  const float f = t - m;
  uint32_t mi = static_cast<uint32_t>(m);
  mi += (f > 0.5f) || (f == 0.5f && (mi & 1u));
  return mi;
}

// The float value of a positive E4M3 code.
__device__ __forceinline__ float e4m3_value(uint32_t code) {
  const uint32_t c = code & 0x7Fu, e = c >> 3, m = c & 7u;
  return e == 0 ? static_cast<float>(m) * (1.f / 512.f) : __uint_as_float(((e + 120u) << 23) | (m << 20));
}

template <typename SlotT>
__global__ void __launch_bounds__(WPB * 32) qsa_store_nvfp4_kernel(
    const half* __restrict__ x, const SlotT* __restrict__ slots, uint8_t* __restrict__ cache, int rows, int heads,
    long sx_row, long sx_head, int page_size, int num_blocks, long s_block, long s_token, long s_head) {
  const int lane = threadIdx.x & 31;
  const int unit = blockIdx.x * WPB + (threadIdx.x >> 5);
  if (unit >= rows * heads) return;
  const int row = unit / heads, head = unit % heads;
  const long slot = static_cast<long>(slots[row]);
  const long page = slot / page_size;
  if (slot < 0 || page >= num_blocks) return;
  const half* src = x + row * sx_row + head * sx_head + lane * DPL;
  float v[DPL];
  float amax = 0.f;
#pragma unroll
  for (int d = 0; d < DPL; ++d) {
    v[d] = __half2float(src[d]);
    const float a = fabsf(v[d]);
    amax = fmaxf(amax, a == a ? a : INFINITY);  // NaN counts as infinite (fmaxf would drop it)
  }
  amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 1));
  const uint32_t code = e4m3_rne_code(fminf(fmaxf(amax * (1.0f / 6.0f), 0.001953125f), 448.f));
  const float sc = e4m3_value(code);
  uint32_t packed = 0;
#pragma unroll
  for (int d = 0; d < DPL; ++d) {
    const float a = fabsf(v[d]);
    const uint32_t c = (a > 0.25f * sc) + (a >= 0.75f * sc) + (a > 1.25f * sc) + (a >= 1.75f * sc) + (a > 2.5f * sc) +
                       (a >= 3.5f * sc) + (a > 5.f * sc);
    packed |= (c | ((__float_as_uint(v[d]) >> 31) << 3)) << (4 * d);
  }
  uint8_t* dst = cache + page * s_block + (slot - page * page_size) * s_token + head * s_head;
  *reinterpret_cast<uint32_t*>(dst + lane * 4) = packed;
  if ((lane & 1) == 0) dst[D / 2 + (lane >> 1)] = static_cast<uint8_t>(amax < INFINITY ? code : 0x7Fu);
}

}  // namespace

// x [rows, heads, 256] fp16 (K or V, dimension stride 1); slots [>= rows] int32 or int64 (negative: skipped); cache
// [blocks, page, heads, 144] uint8 (the K or V half of the NVFP4 cache, 4-byte aligned rows).
void qsa_store_nvfp4(torch::Tensor x, torch::Tensor slots, torch::Tensor cache) {
  TORCH_CHECK(x.dim() == 3 && x.size(2) == D && x.scalar_type() == at::kHalf && x.stride(2) == 1);
  TORCH_CHECK(cache.dim() == 4 && cache.size(3) == NVW && cache.scalar_type() == at::kByte && cache.stride(3) == 1);
  TORCH_CHECK(cache.size(2) == x.size(1), "NVFP4 store: one cache head per K/V head");
  TORCH_CHECK(cache.stride(0) % 4 == 0 && cache.stride(1) % 4 == 0 && cache.stride(2) % 4 == 0);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(cache.data_ptr()) % 4 == 0);
  TORCH_CHECK(slots.dim() == 1 && slots.size(0) >= x.size(0) && slots.is_contiguous() &&
              (slots.scalar_type() == at::kLong || slots.scalar_type() == at::kInt));
  const int rows = x.size(0), heads = x.size(1);
  if (rows == 0) return;
  const c10::cuda::OptionalCUDAGuard guard(device_of(x));
  const int blocks = (rows * heads + WPB - 1) / WPB;
  auto st = c10::cuda::getCurrentCUDAStream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr());
  if (slots.scalar_type() == at::kLong) {
    qsa_store_nvfp4_kernel<int64_t><<<blocks, WPB * 32, 0, st>>>(
        xp, slots.data_ptr<int64_t>(), cache.data_ptr<uint8_t>(), rows, heads, x.stride(0), x.stride(1),
        cache.size(1), cache.size(0), cache.stride(0), cache.stride(1), cache.stride(2));
  } else {
    qsa_store_nvfp4_kernel<int32_t><<<blocks, WPB * 32, 0, st>>>(
        xp, slots.data_ptr<int32_t>(), cache.data_ptr<uint8_t>(), rows, heads, x.stride(0), x.stride(1),
        cache.size(1), cache.size(0), cache.stride(0), cache.stride(1), cache.stride(2));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qsa_store_nvfp4", &qsa_store_nvfp4, "QSA NVFP4 K/V cache write");
  m.def("qsa_cc", &qsa_cc, "QSA sparse attention on CUDA cores");
  m.def("qsa_idx_logits", &qsa_idx_logits, "QSA indexer prefill scores on CUDA cores");
}
