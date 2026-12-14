// Qwen4's QSA indexer and rotary embedding without Triton (agx-ai, ../README.md; xpu_qsa_ops.py): the OpenCL C
// counterparts of _store_qsa_rows_kernel and _compress_qsa_groups_kernel (vLLM's models/qwen4_exp/xpu/ops/qsa.py) and
// of _triton_mrope_forward (model_executor/layers/rotary_embedding/mrope.py), with the same roundings. Decoding on
// Meteor Lake's iGPU is limited by the host's time per kernel, and a Triton launch costs several times an OpenCL C
// one: these are ~66 Triton launches per step of Qwen4-35B-A3B with MTP 2 (and the mrope's gather of cos and sin and
// its two copies, which are read from the cache here).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Activations: FP16, or BF16 with -DBF16, computed in FP32.
#ifdef BF16
typedef ushort io_t;
#define TOF(x) as_float((uint)(x) << 16)
inline ushort TOIO(const float f) {  // round to nearest even
  const uint u = as_uint(f);
  return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
#else
typedef half io_t;
#define TOF(x) ((float)(x))
#define TOIO(f) convert_half_rte(f)
#endif

#ifndef ELEM_T
#define ELEM_T ushort
#endif
// Integer types of the metadata tensors (int or long, from their dtypes)
#ifndef SLOT_T
#define SLOT_T long
#endif
#ifndef TABLE_T
#define TABLE_T int
#endif
#ifndef TREQ_T
#define TREQ_T int
#endif
#ifndef QSL_T
#define QSL_T int
#endif
#ifndef LPOS_T
#define LPOS_T long
#endif

// cache[block, token, 0, :width] = rows[r, :width] for slot = slots[r] = block * page + token (skipped if out of
// range). Elements of ELEM_T (any type of the same size); rows with strides srow, sdim. Grid: (rows x WG); a work-group per row.
__kernel void qsa_store_rows(__global ELEM_T* cache, int sblock, int stoken, const __global SLOT_T* slots,
                             const __global ELEM_T* rows, int srow, int sdim, int num_rows, int num_blocks, int page,
                             int width) {
  const int r = get_group_id(0);
  const long slot = (long)slots[r];
  if (r >= num_rows || slot < 0 || slot >= (long)num_blocks * page) return;
  __global ELEM_T* dst = cache + (slot / page) * (long)sblock + (slot % page) * (long)stoken;
  const __global ELEM_T* src = rows + (size_t)r * srow;
  for (int i = get_local_id(0); i < width; i += get_local_size(0)) dst[i] = src[(size_t)i * sdim];
}

#ifdef RATIO
// The mean of each completed group of RATIO raw keys (ending at the row's position) from this step's rows and the
// per-request ring of earlier keys (RING rows), and the positions of the group's first token. Keys: io_t, rows of
// HEAD_DIM; positions: int64 [rows, 3] (the ring's packed positions with -DROPE_POS). Grid: (rows x WG).
__kernel void qsa_compress(const __global io_t* raw, int sraw, const __global long* raw_pos, int sraw_pos, int sraw_pos_d,
                           const __global io_t* ring, int sring_block, int sring_tok,
                           const __global long* rope, int srope_block, int srope_tok,
                           const __global TABLE_T* ring_table, int stable, const __global TREQ_T* token_to_req,
                           const __global QSL_T* qsl, const __global LPOS_T* logical_pos,
                           const __global SLOT_T* compressed_slots, __global io_t* pooled, __global long* first_pos,
                           int num_rows, int num_ring_blocks, int num_requests) {
  const int row = get_group_id(0);
  const int request = (int)token_to_req[row];
  const long end = (long)logical_pos[row];
  const long cslot = (long)compressed_slots[row];
  const bool valid_req = request >= 0 && request < num_requests;
  const int sreq = min(max(request, 0), num_requests - 1);
  const int q0 = valid_req ? (int)qsl[sreq] : 0;
  const int q1 = valid_req ? (int)qsl[sreq + 1] : 0;
  const long chunk_start = end - (row - q0);
  const int blk = valid_req ? (int)ring_table[(size_t)sreq * stable] : -1;
  const bool valid_blk = blk >= 0 && blk < num_ring_blocks;
  const bool valid_row = valid_req && row >= q0 && row < q1 && end >= RATIO - 1 && cslot >= 0;
  for (int d = get_local_id(0); d < HEAD_DIM; d += get_local_size(0)) {
    float acc = 0.0f;
    for (int g = 0; g < RATIO; ++g) {
      const long p = end - (RATIO - 1 - g);
      float v = 0.0f;
      if (valid_row) {
        if (p >= chunk_start) {
          const long rr = q0 + p - chunk_start;
          if (rr >= q0 && rr < q1 && rr < num_rows) v = TOF(raw[rr * sraw + d]);
        } else if (valid_blk) {
          v = TOF(ring[(long)blk * (long)sring_block + (p % RING) * sring_tok + d]);
        }
      }
      acc += v;
    }
    pooled[(size_t)row * HEAD_DIM + d] = TOIO(acc / RATIO);
  }
  if (get_local_id(0) < 3) {
    const int j = get_local_id(0);
    const long first = end - RATIO + 1;
    long v = 0;
#ifdef ROPE_POS
    if (valid_row) {
      if (first >= chunk_start) {
        const long rr = q0 + first - chunk_start;
        if (rr >= q0 && rr < q1 && rr < num_rows) v = raw_pos[rr * sraw_pos + (long)j * sraw_pos_d];
      } else if (valid_blk) {
        v = rope[(long)blk * (long)srope_block + (first % RING) * srope_tok + j];
      }
    }
#else
    v = valid_row ? first : 0;
#endif
    first_pos[(size_t)row * 3 + j] = v;
  }
}
#endif

#ifdef RD
// The multimodal rotary embedding in place: q [T, NQ heads of HD] (token stride sq), k [T, NK heads] (stride sk,
// NK may be 0), positions [3, T] int64 (strides spos, stpos), cos_sin [max_pos, RD] io_t (cos, then
// sin). Section of pair i: interleaved (-DINTERLEAVED: h if i % 3 == 1 and i <= 3 SEC_H, w if i % 3 == 2 and
// i <= 3 SEC_W, else t) or concatenated (t below SEC_T, h below SEC_T + SEC_H, then w). Pairs (i, i + RD / 2) with
// -DNEOX, else (2 i, 2 i + 1). Grid: (T x WG).
__kernel void mrope(__global io_t* q, int sq, int nq, __global io_t* k, int sk, int nk, const __global long* pos,
                    int spos, int stpos, const __global io_t* cos_sin) {
  const int t = get_group_id(0);
  const int hr = RD / 2;
  for (int w = get_local_id(0); w < (nq + nk) * hr; w += get_local_size(0)) {
    const int h = w / hr;
    const int i = w % hr;
#ifdef INTERLEAVED
    const int sec = (i % 3 == 1 && i <= 3 * SEC_H) ? 1 : (i % 3 == 2 && i <= 3 * SEC_W) ? 2 : 0;
#else
    const int sec = i < SEC_T ? 0 : i < SEC_T + SEC_H ? 1 : 2;
#endif
    const long p = pos[(long)sec * spos + (long)t * stpos];
    const float c = TOF(cos_sin[p * RD + i]);
    const float s = TOF(cos_sin[p * RD + hr + i]);
    __global io_t* x = h < nq ? q + (size_t)t * sq + h * HD : k + (size_t)t * sk + (h - nq) * HD;
#ifdef NEOX
    const int i1 = i, i2 = i + hr;
#else
    const int i1 = 2 * i, i2 = 2 * i + 1;
#endif
    const float x1 = TOF(x[i1]), x2 = TOF(x[i2]);
// In FP32, rounded once (as Triton's code here; the products of 16-bit values are exact in FP32).
    x[i1] = TOIO(x1 * c - x2 * s);
    x[i2] = TOIO(x2 * c + x1 * s);
  }
}
#endif
