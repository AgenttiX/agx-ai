// Qwen4's QSA sparse attention for Intel GPUs without XMX (agx-ai, ../README.md): the attention of each query row
// over the K/V rows that the QSA indexer selected (logical token positions, -1 for none) in a paged BF16 cache, as
// _qsa_sparse_paged_gqa_splitk_kernel of vLLM's models/qwen4_exp/amd/ops/qsa.py. Its Triton version ran tl.dot as
// slow loops on Meteor Lake's iGPU: 82 % of a prefill step of Qwen4-35B-A3B.
//
// One work-group per (query row, KV head), NSG subgroups of 16. Per tile of NSG * 16 selected keys: each lane scores
// one key against the G query heads of the KV head (the queries in local memory), the scores go to local memory,
// and then each subgroup accumulates P x V for its HD / NSG dimensions of the G heads with an online softmax. Tiles
// without valid keys (the causal part of a prefill selection that is not yet filled) are skipped.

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
#define TILE (NSG * SG)
#define DPL (HD / NSG / SG)  // V dimensions per lane

inline float bf16(const ushort u) { return as_float((uint)u << 16); }
inline ushort to_bf16(const float f) {
  const uint u = as_uint(f);
  return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void qsa_sparse(const __global ushort* q, const __global ushort* kc, const __global ushort* vc,
                         const __global int* indices, const __global int* block_table,
                         const __global int* token_to_req, __global ushort* out, int q_row, int q_head,
                         int k_block, int k_token, int k_head, int v_block, int v_token, int v_head,
                         int ind_row, int bt_req, int o_row, int o_head, int topk, int page_size,
                         int table_width, int num_blocks, int num_reqs, float scale_log2) {
  const int row = get_group_id(0), kvh = get_group_id(1);
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id(), lid = get_local_id(0);
  __local float qs[G][HD];      // the queries of the head group
  __local float S[G][TILE];     // scores, then probabilities
  __local long vrow[TILE];      // the V row of each key of the tile (-1: invalid)
  __local int any_valid[NSG];

  const int req = token_to_req[row];
  const bool req_ok = req >= 0 && req < num_reqs;
  for (int i = lid; i < G * HD; i += TILE) {
    const int h = i / HD, d = i % HD;
    qs[h][d] = bf16(q[(long)row * q_row + (kvh * G + h) * q_head + d]);
  }
  float m[G], l[G], acc[G][DPL];
  __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) {
    m[h] = -1.0e20f;
    l[h] = 0.0f;
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < DPL; j++) acc[h][j] = 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const int d0 = sg * (HD / NSG) + lane * DPL;  // this lane's V dimensions
  for (int t0 = 0; t0 < topk; t0 += TILE) {
    // 1. Score one key per lane.
    const int col = t0 + lid;
    const int tok = col < topk ? indices[(long)row * ind_row + col] : -1;
    const int page = tok >= 0 ? tok / page_size : 0;
    int phys = -1;
    if (req_ok && tok >= 0 && page < table_width) phys = block_table[req * bt_req + page];
    const bool valid = phys >= 0 && phys < num_blocks;
    float s[G];
    __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) s[h] = 0.0f;
    if (valid) {
      const long off = tok % page_size;
      const __global uint4* kp = (const __global uint4*)(kc + (long)phys * k_block + off * k_token + (long)kvh * k_head);
      for (int c = 0; c < HD / 8; c++) {
        const uint4 v = kp[c];
        const float k8[8] = {as_float(v.x << 16), as_float(v.x & 0xFFFF0000u), as_float(v.y << 16),
                             as_float(v.y & 0xFFFF0000u), as_float(v.z << 16), as_float(v.z & 0xFFFF0000u),
                             as_float(v.w << 16), as_float(v.w & 0xFFFF0000u)};
        __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) {
          const __local float* qp = &qs[h][c * 8];
          s[h] += qp[0] * k8[0] + qp[1] * k8[1] + qp[2] * k8[2] + qp[3] * k8[3] + qp[4] * k8[4] + qp[5] * k8[5] +
                  qp[6] * k8[6] + qp[7] * k8[7];
        }
      }
      vrow[lid] = (long)phys * v_block + off * v_token + (long)kvh * v_head;
    } else {
      vrow[lid] = -1;
    }
    __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) S[h][lid] = valid ? s[h] * scale_log2 : -1.0e20f;
    const int sg_any = sub_group_any(valid);
    if (lane == 0) any_valid[sg] = sg_any;
    barrier(CLK_LOCAL_MEM_FENCE);
    int tile_any = 0;
    for (int i = 0; i < NSG; i++) tile_any |= any_valid[i];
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
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < DPL; j++) v[j] = bf16(vc[vr + d0 + j]);
        __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) {
          const float p = S[h][i];
          l[h] += p;
          __attribute__((opencl_unroll_hint)) for (int j = 0; j < DPL; j++) acc[h][j] += p * v[j];
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);  // the tile's local memory is reused
  }
  __attribute__((opencl_unroll_hint)) for (int h = 0; h < G; h++) {
    const float inv = l[h] > 0.0f ? 1.0f / fmax(l[h], 1.0e-20f) : 0.0f;
    __global ushort* op = out + (long)row * o_row + (long)(kvh * G + h) * o_head + d0;
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < DPL; j++) op[j] = to_bf16(acc[h][j] * inv);
  }
}
