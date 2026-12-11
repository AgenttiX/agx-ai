// The scores of Qwen4's QSA indexer for Intel GPUs without XMX (agx-ai, ../README.md): for each query row, the sum over
// its heads of max(q . k, 0) with each visible compressed key of its request, as _qsa_mqa_paged_{uniform,prefill}_kernel
// of vLLM's models/qwen4_exp/xpu/ops/qsa_indexer.py. The prefill one needs 160 KiB of shared local memory (Meteor Lake
// has 64), and tl.dot runs as slow loops there.
//
// One work-group per (NSG * 16 columns, R rows, request): each lane scores one key against the R * H queries in local
// memory. Only the visible columns are written: the top-k does not read the others.

#define SG 16
#ifndef NSG
#define NSG 8
#endif
#ifndef R
#define R 4  // rows per work-group
#endif
#ifndef H
#define H 4  // query heads
#endif
#ifndef HD
#define HD 128  // head dimension
#endif
#define Q (R * H)
#define WG (NSG * SG)

inline float bf16(const ushort u) { return as_float((uint)u << 16); }

// start_loc: the first row of each request and the end (relative to its first value), or null: each request has
// query_len rows. The rows [row_offset, row_offset + num_rows) are scored into logits from its first row.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void qsa_scores(const __global ushort* q, const __global ushort* kc, const __global int* page_table,
                         const __global int* start_loc, const __global int* visible_blocks, __global float* logits,
                         int q_row, int q_head, int k_block, int k_token, int pt_req, int l_row, int num_rows,
                         int row_offset, int query_len, int page_size, int table_width, int width) {
  __local float qs[Q][HD];
  const int req = get_group_id(2), lid = get_local_id(0), col = get_global_id(0);
  int first = req * query_len, end = first + query_len;
  if (start_loc) {
    first = start_loc[req] - start_loc[0];
    end = start_loc[req + 1] - start_loc[0];
  }
  first = max(first, row_offset) + (int)get_group_id(1) * R;
  end = min(end, row_offset + num_rows);
  if (first >= end) return;
  int vis[R], max_vis = 0;
  __attribute__((opencl_unroll_hint)) for (int r = 0; r < R; r++) {
    vis[r] = first + r < end ? min(visible_blocks[first + r], width) : 0;
    max_vis = max(max_vis, vis[r]);
  }
  max_vis = min(max_vis, table_width * page_size);
  if ((int)get_group_id(0) * WG >= max_vis) return;
  for (int i = lid; i < Q * HD; i += WG) {
    const int n = i / HD, row = first + n / H;
    qs[n][i % HD] = row < end ? bf16(q[(long)row * q_row + (n % H) * q_head + i % HD]) : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (col >= max_vis) return;

  const int page = page_table[req * pt_req + col / page_size];
  const __global uint4* kp = (const __global uint4*)(kc + (long)page * k_block + (long)(col % page_size) * k_token);
  float s[Q];
  __attribute__((opencl_unroll_hint)) for (int n = 0; n < Q; n++) s[n] = 0.0f;
  for (int c = 0; c < HD / 8; c++) {
    const uint4 v = kp[c];
    const float k8[8] = {as_float(v.x << 16), as_float(v.x & 0xFFFF0000u), as_float(v.y << 16),
                         as_float(v.y & 0xFFFF0000u), as_float(v.z << 16), as_float(v.z & 0xFFFF0000u),
                         as_float(v.w << 16), as_float(v.w & 0xFFFF0000u)};
    __attribute__((opencl_unroll_hint)) for (int n = 0; n < Q; n++) {
      __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) s[n] += qs[n][c * 8 + i] * k8[i];
    }
  }
  __attribute__((opencl_unroll_hint)) for (int r = 0; r < R; r++) {
    float sum = 0.0f;
    __attribute__((opencl_unroll_hint)) for (int h = 0; h < H; h++) sum += fmax(s[r * H + h], 0.0f);
    if (col < vis[r]) logits[(long)(first + r - row_offset) * l_row + col] = sum;
  }
}
