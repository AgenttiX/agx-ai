// Qwen4's QSA sparse attention for Intel GPUs without XMX (agx-ai, ../README.md): the attention of each query row
// over the K/V rows that the QSA indexer selected (logical token positions, -1 for none) in a paged BF16 cache, as
// _qsa_sparse_paged_gqa_splitk_kernel of vLLM's models/qwen4_exp/amd/ops/qsa.py. Its Triton version ran tl.dot as
// slow loops on Meteor Lake's iGPU: 82 % of a prefill step of Qwen4-35B-A3B.
//
// One work-group per (query row, KV head), SP parts of NSG subgroups of 16. Per tile of NSG * 16 selected keys: each lane
// scores one key against the G query heads of the KV head (the queries in local memory), the scores go to local memory,
// and then each subgroup accumulates P x V for its HD / NSG dimensions of the G heads with an online softmax. Tiles
// without valid keys (the causal part of a prefill selection that is not yet filled) are skipped.
//
// -DSP=n: a work-group of n parts of NSG subgroups, which share the queries and take the tiles in turns, each with its
// own online softmax; the parts are added up at the end. With one part, the 2-6 work-groups of a decoding step had only
// 16-48 of the GPU's 512 threads busy (3 rows: 0.97 instead of 0.30 ms per layer), and prompts were slower too.
//
// -DBLOCKS: the selection as upstream's XPU path (models/qwen4_exp/xpu) gives it, the IDs of the selected compressed
// blocks of `ratio` tokens (valid ones first) and the query's position: those blocks' tokens, then the causal tail of
// the open block (qsa_selected_tokens() of ops/qsa_indexer.py), and the output multiplied by the sigmoid of the gate.
// Without it, the tokens themselves and no gate.
//
// -DFP8: the cache holds FP8 e4m3 bytes (kv-cache-dtype fp8, unit scales, as the ROCm path requires) instead of BF16.
// -DNVFP4: rows of packed E2M1 values and an E4M3 scale per 16 (kv-cache-dtype nvfp4, 144 bytes per row of 256).

#define SG 16
#ifndef NSG
#define NSG 4
#endif
#ifndef G
#define G 8  // query heads per KV head
#endif
#ifndef HD
#define HD 256  // head dimension
#endif
#ifndef SP
#define SP 1  // parts of a work-group
#endif
#define TILE (NSG * SG)
#if SP > 1 && SP * TILE < HD
#error "the scores of the parts must have room for a row of the output per head"
#endif
#define DPL (HD / NSG / SG)  // V dimensions per lane

inline float bf16(const ushort u) { return as_float((uint)u << 16); }
// FP8 e4m3 (no NaNs from vLLM's saturating cast) to float, with its subnormals (exponent 0).
inline float fp8(const uint b) {
  const uint e = (b >> 3) & 15u, mnt = b & 7u;
  const float v = e ? as_float(((e + 120u) << 23) | (mnt << 20)) : (float)mnt * 0.001953125f;
  return (b & 0x80u) ? -v : v;
}
#ifdef FP8_HALF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
// Two FP8 e4m3 bytes (the low 16 bits of w) as the halves of a half2 with the same bits, 2^-8 times their value: the
// keys only (the queries are scaled by 2^8 instead); V is converted by the table.
inline float2 fp8x2(const uint w) {
  return convert_float2(
      as_half2(((w & 0x7Fu) << 7) | ((w & 0x80u) << 8) | ((w & 0x7F00u) << 15) | ((w & 0x8000u) << 16)));
}
#define FP8
#endif
#ifdef NVFP4
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
// Each row: HD / 2 bytes of E2M1 pairs (element 2j in the low nibble of byte j, 2j + 1 in the high one), then an E4M3
// scale per 16 elements (kv-cache-dtype nvfp4, upstream's qsa_nvfp4.qsa_store_nvfp4_cache). Both are read as halves
// with the same bits: E2M1 as 2^-14 times its value, E4M3 as 2^-8 times (NaN for 0x7F, as upstream's reader), so the
// scores and the output are multiplied by 2^22 at the end.
typedef uchar kv_t;
#define KV_PER_LOAD 32
#define NV_SCALE 4194304.0f
#if DPL % 2 || 16 % DPL
#error "NVFP4 needs an even number of V dimensions per lane within a group of 16"
#endif
inline float e4m3h(const uint b) {
  // 0x7F: the exponent all ones, a NaN (((b & 0x7F) + 1) >> 7 is 1 only for it). A comparison and a select instead
  // made the attention 25 % slower (2048 rows: 104 instead of 83 ms per layer; without NaNs: 81.5 ms).
  return (float)as_half((ushort)(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8) | ((((b & 0x7Fu) + 1u) >> 7) * 0x7C00u)));
}
// The two nibbles of byte b (bits 0-7) as a half2: (low, high).
inline float2 e2m1x2(const uint b) {
  return convert_float2(as_half2(((b & 7u) << 9) | ((b & 8u) << 12) | ((b & 0x70u) << 21) | ((b & 0x80u) << 24)));
}
// Of the 4 bytes of w (elements 0-7): elements (0, 4), (2, 6), (1, 5) and (3, 7).
#define E2M1_04(w) convert_float2(as_half2((((w) & 0x00070007u) << 9) | (((w) & 0x00080008u) << 12)))
#define E2M1_26(w) convert_float2(as_half2((((w) & 0x07000700u) << 1) | (((w) & 0x08000800u) << 4)))
#define E2M1_15(w) convert_float2(as_half2((((w) & 0x00700070u) << 5) | (((w) & 0x00800080u) << 8)))
#define E2M1_37(w) convert_float2(as_half2((((w) & 0x70007000u) >> 3) | ((w) & 0x80008000u)))
#elif defined(FP8)
typedef uchar kv_t;
#define KV(x) lut[x]  // the conversion by a table in local memory
#define KV_PER_LOAD 16
#else
typedef ushort kv_t;
#define KV(x) bf16(x)
#define KV_PER_LOAD 8
#endif
inline ushort to_bf16(const float f) {
  const uint u = as_uint(f);
  return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void qsa_sparse(const __global ushort* q, const __global kv_t* kc, const __global kv_t* vc,
                         const __global int* indices, const __global int* block_table,
                         const __global int* token_to_req, __global ushort* out, int q_row, int q_head,
                         int k_block, int k_token, int k_head, int v_block, int v_token, int v_head,
                         int ind_row, int bt_req, int o_row, int o_head, int topk, int page_size,
                         int table_width, int num_blocks, int num_reqs, float scale_log2
#ifdef BLOCKS
                         , const __global long* positions, const __global ushort* gate, int g_row, int g_head,
                         int ratio
#endif
                         ) {
  const int row = get_group_id(0), kvh = get_group_id(1);
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id() % NSG;
  const int part = get_sub_group_id() / NSG, lid = get_local_id(0) % TILE, wid = get_local_id(0);
  __local float qs[G][HD];      // the queries of the head group
  __local float S_[SP][G][TILE];  // scores, then probabilities
  __local long vrow_[SP][TILE];   // the V row of each key of the tile (-1: invalid)
  __local int any_valid[SP * NSG];
  __local float(*S)[TILE] = S_[part];
  __local long* vrow = vrow_[part];
#if SP > 1
  __local float pm[SP][G], pl[SP][G];  // the parts' maxima and sums
  // The sum of the parts' outputs, in the memory of the scores, which are no longer needed then: below 32 KiB in all,
  // two work-groups fit into the 64 KiB of an Xe core.
  __local float(*sum)[HD] = (__local float(*)[HD])S_;
#endif
#ifdef FP8
  __local float lut[256];
  for (int i = wid; i < 256; i += SP * TILE) lut[i] = fp8(i);
#endif

  const int req = token_to_req[row];
  const bool req_ok = req >= 0 && req < num_reqs;
#ifdef BLOCKS
  // topk is the number of block IDs per row; only the tiles with valid tokens are visited.
  const int seq_len = max((int)positions[row] + 1, 0);
  const int visible = seq_len / ratio;
  const int expanded = min(visible, topk) * ratio;
  const int tail_start = visible * ratio;
  const int columns = expanded + seq_len - tail_start;
#else
  const int columns = topk;
#endif
  for (int i = wid; i < G * HD; i += SP * TILE) {
    const int h = i / HD, d = i % HD;
    qs[h][d] = bf16(q[(long)row * q_row + (kvh * G + h) * q_head + d])
#ifdef FP8_HALF
               * 256.0f
#endif
        ;
  }
  float m[G], l[G], acc[G][DPL];
  __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) {
    m[h] = -1.0e20f;
    l[h] = 0.0f;
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < DPL; j++) acc[h][j] = 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const int d0 = sg * (HD / NSG) + lane * DPL;  // this lane's V dimensions
  for (int t0 = 0; t0 < columns; t0 += SP * TILE) {
    // 1. Score one key per lane.
    const int col = t0 + wid;
#ifdef BLOCKS
    int tok = -1;
    if (col < expanded) {
      const int block = indices[(long)row * ind_row + col / ratio];
      tok = block >= 0 ? block * ratio + col % ratio : -1;
    } else if (col < columns) {
      tok = tail_start + col - expanded;
    }
#else
    const int tok = col < columns ? indices[(long)row * ind_row + col] : -1;
#endif
    const int page = tok >= 0 ? tok / page_size : 0;
    int phys = -1;
    if (req_ok && tok >= 0 && page < table_width) phys = block_table[req * bt_req + page];
    const bool valid = phys >= 0 && phys < num_blocks;
    float s[G];
    __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) s[h] = 0.0f;
    if (valid) {
      const long off = tok % page_size;
      const __global uint4* kp = (const __global uint4*)(kc + (long)phys * k_block + off * k_token + (long)kvh * k_head);
#ifdef NVFP4
      // 32 elements per load: two groups of 16, each dot product times its scale (a group per load: 2048 rows 5 %
      // slower; 64 elements per step with the 4 scales in one load: the same).
      const __global ushort* ks = (const __global ushort*)((const __global uchar*)kp + HD / 2);
      for (int c = 0; c < HD / KV_PER_LOAD; c++) {
        const uint4 v = kp[c];
        const uint sb = ks[c];
        const float sc0 = e4m3h(sb & 0xFFu), sc1 = e4m3h(sb >> 8);
        const uint w[4] = {v.x, v.y, v.z, v.w};
        float k8[32];
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < 4; i++) {
          const float2 a = E2M1_04(w[i]), b = E2M1_26(w[i]), e = E2M1_15(w[i]), f = E2M1_37(w[i]);
          k8[8 * i] = a.x;
          k8[8 * i + 4] = a.y;
          k8[8 * i + 2] = b.x;
          k8[8 * i + 6] = b.y;
          k8[8 * i + 1] = e.x;
          k8[8 * i + 5] = e.y;
          k8[8 * i + 3] = f.x;
          k8[8 * i + 7] = f.y;
        }
        __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) {
          const __local float* qp = &qs[h][c * KV_PER_LOAD];
          float d0 = 0.0f, d1 = 0.0f;
          __attribute__((opencl_unroll_hint)) for (int i = 0; i < 16; i++) {
            d0 += qp[i] * k8[i];
            d1 += qp[16 + i] * k8[16 + i];
          }
          s[h] += sc0 * d0 + sc1 * d1;
        }
      }
#else
      for (int c = 0; c < HD / KV_PER_LOAD; c++) {
        const uint4 v = kp[c];
#ifdef FP8
        const uint w[4] = {v.x, v.y, v.z, v.w};
        float k8[16];
#ifdef FP8_HALF
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) {
          const float2 f = fp8x2(w[i / 2] >> (16 * (i % 2)));
          k8[2 * i] = f.x;
          k8[2 * i + 1] = f.y;
        }
#else
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < 16; i++) k8[i] = lut[(w[i / 4] >> (8 * (i % 4))) & 0xFFu];
#endif
#else
        const float k8[8] = {as_float(v.x << 16), as_float(v.x & 0xFFFF0000u), as_float(v.y << 16),
                             as_float(v.y & 0xFFFF0000u), as_float(v.z << 16), as_float(v.z & 0xFFFF0000u),
                             as_float(v.w << 16), as_float(v.w & 0xFFFF0000u)};
#endif
        __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) {
          const __local float* qp = &qs[h][c * KV_PER_LOAD];
          float d = 0.0f;
          __attribute__((opencl_unroll_hint)) for (int i = 0; i < KV_PER_LOAD; i++) d += qp[i] * k8[i];
          s[h] += d;
        }
      }
#endif
      vrow[lid] = (long)phys * v_block + off * v_token + (long)kvh * v_head;
    } else {
      vrow[lid] = -1;
    }
#ifdef NVFP4
    const float k_scale = scale_log2 * NV_SCALE;
#else
    const float k_scale = scale_log2;
#endif
    __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) S[h][lid] = valid ? s[h] * k_scale : -1.0e20f;
    const int sg_any = sub_group_any(valid);
    if (lane == 0) any_valid[part * NSG + sg] = sg_any;
    barrier(CLK_LOCAL_MEM_FENCE);
    int tile_any = 0;
    for (int i = 0; i < SP * NSG; i++) tile_any |= any_valid[i];
    if (tile_any) {
      // 2. The tile's maximum per head (every subgroup the same), the rescaling, and this lane's probabilities.
      float mt[G], alpha[G];
      __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) {
        float x = -1.0e20f;
        for (int i = lane; i < TILE; i += SG) x = fmax(x, S[h][i]);
        x = sub_group_reduce_max(x);
        mt[h] = fmax(m[h], x);
        alpha[h] = exp2(m[h] - mt[h]);
        m[h] = mt[h];
      }
      barrier(CLK_LOCAL_MEM_FENCE);  // all maxima read before the scores are overwritten
      __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) S[h][lid] = valid ? exp2(S[h][lid] - mt[h]) : 0.0f;
      barrier(CLK_LOCAL_MEM_FENCE);
      // 3. P x V for this lane's dimensions.
      __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) {
        l[h] *= alpha[h];
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < DPL; j++) acc[h][j] *= alpha[h];
      }
      for (int i = 0; i < TILE; i++) {
        const long vr = vrow[i];
        if (vr < 0) continue;
        float v[DPL];
#ifdef NVFP4
        const float vs = e4m3h(vc[vr + HD / 2 + d0 / 16]);
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < DPL / 2; j++) {
          const float2 f = e2m1x2(vc[vr + d0 / 2 + j]) * vs;
          v[2 * j] = f.x;
          v[2 * j + 1] = f.y;
        }
#else
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < DPL; j++) v[j] = KV(vc[vr + d0 + j]);
#endif
        __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) {
          const float p = S[h][i];
          l[h] += p;
          __attribute__((opencl_unroll_hint)) for (int j = 0; j < DPL; j++) acc[h][j] += p * v[j];
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);  // the tile's local memory is reused
  }
#if SP > 1
  // Add up the parts: each one's sums relative to the largest maximum, one part after another into the same memory.
  if (lid == 0) {
    for (int h = 0; h < G; h++) {
      pm[part][h] = m[h];
      pl[part][h] = l[h];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float f[G];
  __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) {
    float mm = -1.0e20f;
    for (int p = 0; p < SP; p++) mm = fmax(mm, pm[p][h]);
    f[h] = exp2(m[h] - mm);
    l[h] = 0.0f;
    for (int p = 0; p < SP; p++) l[h] += pl[p][h] * exp2(pm[p][h] - mm);
  }
  for (int p = 0; p < SP; p++) {
    if (part == p) {
      __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) {
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < DPL; j++) {
          acc[h][j] = acc[h][j] * f[h] + (p ? sum[h][d0 + j] : 0.0f);
          sum[h][d0 + j] = acc[h][j];
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (part != SP - 1) return;  // the last part has the whole sum
#endif
  __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) {
    float inv = l[h] > 0.0f ? 1.0f / fmax(l[h], 1.0e-20f) : 0.0f;
#ifdef NVFP4
    inv *= NV_SCALE;
#endif
#ifdef BLOCKS
    const __global ushort* gp = gate + (long)row * g_row + (long)(kvh * G + h) * g_head + d0;
#endif
    __global ushort* op = out + (long)row * o_row + (long)(kvh * G + h) * o_head + d0;
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < DPL; j++) {
      float y = acc[h][j] * inv;
#ifdef BLOCKS
      y *= native_recip(1.0f + native_exp(-bf16(gp[j])));
#endif
      op[j] = to_bf16(y);
    }
  }
}
