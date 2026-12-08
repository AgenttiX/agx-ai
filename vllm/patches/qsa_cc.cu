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
//
// Inputs: q [rows, Hq, 256] fp16, k/v cache [blocks, page, Hkv, 256] uint8 (FP8 e4m3 bytes, strides given), the
// packed selection [rows, topk + 1] int32 (logical token indices, the last column the count of valid entries),
// block_table [requests, width] int32, token_to_req [rows] int32, gate [rows, Hq, 256] fp16. Output: out like q.

#include <ATen/cuda/CUDAContext.h>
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

// One round of the reduce-scatter: lanes with the bit OFF keep the upper half of their HALF partial sums, the others
// the lower half, and each adds its partner's copy of the half it keeps.
template <int OFF, int HALF>
__device__ __forceinline__ void reduce_scatter_step(float (&p)[G * KT], int lane) {
  const bool up = lane & OFF;
#pragma unroll
  for (int i = 0; i < HALF; ++i) {
    const float lo = p[i], hi = p[i + HALF];
    p[i] = (up ? hi : lo) + __shfl_xor_sync(FULL, up ? lo : hi, OFF);
  }
}

__global__ void __launch_bounds__(WPB * 32) qsa_cc_kernel(
    const half* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ indices, const int* __restrict__ block_table, const int* __restrict__ token_to_req,
    const half* __restrict__ gate, half* __restrict__ out, const int* __restrict__ stage_map, int rows, int kv_heads,
    int topk, int page_size, int table_width, int num_blocks, int num_requests, long sq_row, long sq_head, long s_block,
    long s_token, long s_map, long staged_delta, long s_sblock, long s_stoken, long s_shead,
    long s_head, long s_ind, long s_table, long so_row, long so_head, long sg_row, long sg_head, float score_scale,
    float output_scale) {
  __shared__ float4 smem[WPB][2][G * KT / 4];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int pair = blockIdx.x * WPB + warp;
  if (pair >= rows * kv_heads) return;
  const int row = pair / kv_heads;
  const int kvh = pair % kv_heads;
  const float4* scv = smem[warp][0];
  float* sc = reinterpret_cast<float*>(smem[warp][0]);
  const float4* ptv = smem[warp][1];
  float* pt = reinterpret_cast<float*>(smem[warp][1]);

  // This lane's 8 dimensions of the 8 query heads, in log2 units of the scores.
  float qr[G][DPL];
#pragma unroll
  for (int h = 0; h < G; ++h) {
    const uint4 raw = *reinterpret_cast<const uint4*>(q + row * sq_row + (kvh * G + h) * sq_head + lane * DPL);
    const half2* hv = reinterpret_cast<const half2*>(&raw);
#pragma unroll
    for (int i = 0; i < DPL / 2; ++i) {
      const float2 f = __half22float2(hv[i]);
      qr[h][2 * i] = f.x * score_scale;
      qr[h][2 * i + 1] = f.y * score_scale;
    }
  }
  float acc[G][DPL];
  float m[G], l[G];
#pragma unroll
  for (int h = 0; h < G; ++h) {
    m[h] = -1.0e20f;
    l[h] = 0.f;
#pragma unroll
    for (int d = 0; d < DPL; ++d) acc[h][d] = 0.f;
  }

  const int request = token_to_req[row];
  const bool request_ok = request >= 0 && request < num_requests;
  const int* row_indices = indices + row * s_ind;
  const int count = min(row_indices[topk], topk);
  const long safe_request = max(min(request, num_requests - 1), 0);
  const int* table = block_table + safe_request * s_table;
  const int* map_row = stage_map ? stage_map + safe_request * s_map : nullptr;
  const long lane_offset = lane * DPL;

  for (int j0 = 0; j0 < count; j0 += KT) {
    // Lanes 0-7 resolve the tile's 8 keys to byte offsets in the cache.
    long offset = 0;
    bool valid = false;
    if (lane < KT) {
      const int j = j0 + lane;
      const int token = j < count ? row_indices[j] : -1;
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
    const unsigned valid_mask = __ballot_sync(FULL, valid) & ((1u << KT) - 1);
    uint2 kraw[KT], vraw[KT];
#pragma unroll
    for (int t = 0; t < KT; ++t) {
      const long o = __shfl_sync(FULL, offset, t) + lane_offset;
      kraw[t] = *reinterpret_cast<const uint2*>(kc + o);
      vraw[t] = *reinterpret_cast<const uint2*>(vc + o);
    }

    // Partial scores of this lane's dimensions: p[h * KT + t].
    float p[G * KT];
#pragma unroll
    for (int t = 0; t < KT; ++t) {
      float kf[DPL];
      decode8(kraw[t], kf);
#pragma unroll
      for (int h = 0; h < G; ++h) {
        float s = 0.f;
#pragma unroll
        for (int d = 0; d < DPL; ++d) s = fmaf(qr[h][d], kf[d], s);
        p[h * KT + t] = s;
      }
    }
    // Reduce-scatter over the lanes: lane l ends with the complete scores 2l and 2l + 1 (head l / 4).
    reduce_scatter_step<16, 32>(p, lane);
    reduce_scatter_step<8, 16>(p, lane);
    reduce_scatter_step<4, 8>(p, lane);
    reduce_scatter_step<2, 4>(p, lane);
    reduce_scatter_step<1, 2>(p, lane);
    const int t0 = (2 * lane) % KT;
    const int hl = lane / 4;
    const bool v0 = (valid_mask >> t0) & 1, v1 = (valid_mask >> (t0 + 1)) & 1;
    const float s0 = v0 ? p[0] : -1.0e30f;
    const float s1 = v1 ? p[1] : -1.0e30f;
    // Scores by head ([h][t]) for the maxima.
    reinterpret_cast<float2*>(sc)[lane] = make_float2(s0, s1);
    __syncwarp();
    float alpha[G];
    float m_own = 0.f;
#pragma unroll
    for (int h = 0; h < G; ++h) {
      const float4 a = scv[h * 2], b = scv[h * 2 + 1];
      const float tile_max = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
      const float next = fmaxf(m[h], tile_max);
      alpha[h] = exp2f(m[h] - next);
      m[h] = next;
      if (h == hl) m_own = next;
    }
    // Probabilities by key ([t][h]) for P V.
    pt[t0 * G + hl] = v0 ? exp2f(s0 - m_own) : 0.f;
    pt[(t0 + 1) * G + hl] = v1 ? exp2f(s1 - m_own) : 0.f;
    __syncwarp();
#pragma unroll
    for (int h = 0; h < G; ++h) {
      l[h] *= alpha[h];
#pragma unroll
      for (int d = 0; d < DPL; ++d) acc[h][d] *= alpha[h];
    }
#pragma unroll
    for (int t = 0; t < KT; ++t) {
      float vf[DPL];
      decode8(vraw[t], vf);
      const float4 wa = ptv[t * 2], wb = ptv[t * 2 + 1];
      const float w[G] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
      for (int h = 0; h < G; ++h) {
        l[h] += w[h];
#pragma unroll
        for (int d = 0; d < DPL; ++d) acc[h][d] = fmaf(w[h], vf[d], acc[h][d]);
      }
    }
    __syncwarp();
  }

#pragma unroll
  for (int h = 0; h < G; ++h) {
    const float inv = l[h] > 0.f ? output_scale / fmaxf(l[h], 1.0e-20f) : 0.f;
    const int head = kvh * G + h;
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

}  // namespace

// staged_k [n, page, Hkv, 256] (optional): copies of some pages on the GPU, V at the same distance from K as in the
// cache; stage_map [requests, width] int32: the copy of each logical
// page, or -1 to read the cache.
void qsa_cc(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor indices,
            torch::Tensor block_table, torch::Tensor token_to_req, torch::Tensor gate, torch::Tensor out,
            double score_scale, double output_scale, std::optional<torch::Tensor> staged_k,
            std::optional<torch::Tensor> staged_v, std::optional<torch::Tensor> stage_map) {
  TORCH_CHECK(q.dim() == 3 && q.size(2) == D && q.scalar_type() == at::kHalf && q.stride(2) == 1);
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(3) == D && k_cache.scalar_type() == at::kByte);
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
  TORCH_CHECK(k_cache.stride(0) % 8 == 0 && k_cache.stride(1) % 8 == 0 && k_cache.stride(2) % 8 == 0);
  const int rows = q.size(0);
  const int kv_heads = k_cache.size(2);
  if (rows == 0) return;
  const int* map_ptr = nullptr;
  long s_map = 0, staged_delta = 0, s_sblock = 0, s_stoken = 0, s_shead = 0;
  if (stage_map.has_value()) {
    TORCH_CHECK(staged_k.has_value() && staged_v.has_value());
    const auto& sk = *staged_k;
    const auto& sv = *staged_v;
    const auto& sm = *stage_map;
    TORCH_CHECK(sk.scalar_type() == at::kByte && sk.dim() == 4 && sk.sizes().slice(1) == k_cache.sizes().slice(1));
    TORCH_CHECK(sk.stride(3) == 1 && sk.stride(0) % 8 == 0 && sk.stride(1) % 8 == 0 && sk.stride(2) % 8 == 0);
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
  const at::cuda::OptionalCUDAGuard guard(device_of(q));
  const int blocks = (rows * kv_heads + WPB - 1) / WPB;
  qsa_cc_kernel<<<blocks, WPB * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(q.data_ptr()), k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
      indices.data_ptr<int>(), block_table.data_ptr<int>(), token_to_req.data_ptr<int>(),
      reinterpret_cast<const half*>(gate.data_ptr()), reinterpret_cast<half*>(out.data_ptr()), map_ptr, rows, kv_heads,
      indices.size(1) - 1, k_cache.size(1), block_table.size(1), k_cache.size(0), block_table.size(0), q.stride(0),
      q.stride(1), k_cache.stride(0), k_cache.stride(1), s_map, staged_delta, s_sblock, s_stoken, s_shead,
      k_cache.stride(2),
      indices.stride(0), block_table.stride(0),
      out.stride(0), out.stride(1), gate.stride(0), gate.stride(1), static_cast<float>(score_scale),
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

__global__ void __launch_bounds__(ITH) qsa_idx_kernel(
    const half* __restrict__ q, const half* __restrict__ keys, const int* __restrict__ qsl,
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
  const half* kreq = keys + req * sk_req;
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
        const uint2 a = *reinterpret_cast<const uint2*>(kreq + (long)c * ID + d0 + dd);
        const half2* ha = reinterpret_cast<const half2*>(&a);
        const float2 f0 = __half22float2(ha[0]), f1 = __half22float2(ha[1]);
        v[0] = f0.x, v[1] = f0.y, v[2] = f1.x, v[3] = f1.y;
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
      out[c] = s;
    }
  }
}

}  // namespace

// q [rows, 4, 128] fp16 (the indexer's queries of all prefill rows); keys [requests, cols, 128] fp16 contiguous (each
// request's compressed keys in logical order); query_start_loc [requests + 1] int32; visible [rows] int32; logits
// [num_rows, >= cols] fp32 for the rows [query_offset, query_offset + num_rows). Columns at or past a row's visible
// count are not written.
void qsa_idx_logits(torch::Tensor q, torch::Tensor keys, torch::Tensor query_start_loc, torch::Tensor visible,
                    torch::Tensor logits, int64_t query_offset, int64_t num_rows, int64_t max_query_len) {
  TORCH_CHECK(q.dim() == 3 && q.size(1) == IH && q.size(2) == ID && q.scalar_type() == at::kHalf && q.stride(2) == 1);
  TORCH_CHECK(q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0, "QSA indexer CUDA-core kernel: 16-byte rows of q");
  TORCH_CHECK(keys.dim() == 3 && keys.size(2) == ID && keys.scalar_type() == at::kHalf && keys.is_contiguous());
  TORCH_CHECK(query_start_loc.scalar_type() == at::kInt && query_start_loc.is_contiguous());
  TORCH_CHECK(query_start_loc.size(0) == keys.size(0) + 1);
  TORCH_CHECK(visible.scalar_type() == at::kInt && visible.is_contiguous() && visible.size(0) >= q.size(0));
  TORCH_CHECK(logits.scalar_type() == at::kFloat && logits.dim() == 2 && logits.stride(1) == 1);
  TORCH_CHECK(logits.size(0) >= num_rows && query_offset >= 0 && query_offset + num_rows <= q.size(0));
  const int cols = std::min<int64_t>(keys.size(1), logits.size(1));
  if (num_rows == 0 || cols == 0) return;
  const at::cuda::OptionalCUDAGuard guard(device_of(q));
  const dim3 grid(keys.size(0), (std::min(max_query_len, num_rows) + IR - 1) / IR, (cols + IC - 1) / IC);
  qsa_idx_kernel<<<grid, ITH, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(q.data_ptr()), reinterpret_cast<const half*>(keys.data_ptr()),
      query_start_loc.data_ptr<int>(), visible.data_ptr<int>(), logits.data_ptr<float>(), (int)query_offset,
      (int)num_rows, cols, q.stride(0), q.stride(1), keys.stride(0), logits.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qsa_cc", &qsa_cc, "QSA sparse attention on CUDA cores");
  m.def("qsa_idx_logits", &qsa_idx_logits, "QSA indexer prefill scores on CUDA cores");
}
