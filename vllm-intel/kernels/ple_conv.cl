// The dilated short convolution of Qwen4's PLE layer for Intel GPUs (agx-ai, ../README.md), as _ple_conv_kernel and
// _ple_conv_writeback_kernel of vLLM's models/qwen4_exp/common/ops/ple.py. Triton's Intel backend miscompiled the
// former for prompts: from the 7th token of each request, the second of the 4 taps read the saved state past its end
// instead of the input (test_ple_conv.py).
//
// Each channel c of token j of a request: conv = sum_k w[c][k] * history[j + k * DIL], where the history is the STATE
// saved inputs of the request (zeros without an initial state) and then its tokens. The output is
// outer + (residual + silu(conv)), each rounded to BF16 as by the eager code.

#define SG 16
#define STATE ((K - 1) * DIL)

inline float bf16(const ushort u) { return as_float((uint)u << 16); }
inline ushort to_bf16(const float f) {
  const uint u = as_uint(f);
  return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// start: the first token of each request and the end, or null if each token is a request (decoding). accepted: the
// accepted tokens of the last step (verifying drafted tokens), or null. init: whether the request has a state, or null
// (all have). map: the row of each token, or null. A request with the state slot 0 is inactive.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ple_conv(const __global ushort* x, const __global ushort* state, const __global ushort* w,
                       __global ushort* residual, const __global ushort* outer, const __global int* slots,
                       const __global int* start, const __global int* accepted, const __global uchar* init,
                       const __global int* map, int num_reqs, int slot_stride, int state_slot, int state_token,
                       int state_channel, int spec_len, int channels) {
  const int c = get_global_id(0), t = get_global_id(1);
  if (c >= channels) return;
  int r = t, first = t;
  bool in_range = true;
  if (start) {
    r = 0;
    while (r + 1 < num_reqs && start[r + 1] <= t) r++;
    first = start[r];
    in_range = t < start[num_reqs];
  }
  const int slot = slots[(long)r * slot_stride];
  const bool active = slot != 0;
  const bool has_state = active && (accepted || !init || init[r]);
  const bool run = in_range && (accepted || active);
  const int offset = accepted ? clamp(accepted[r] - 1, 0, spec_len - 1) : 0;
  const __global ushort* s = state + (long)slot * state_slot + (long)c * state_channel;
  const long row = map ? map[t] : t;
  float conv = 0.0f;
  if (run) {
    __attribute__((opencl_unroll_hint)) for (int k = 0; k < K; k++) {
      const int h = t - first + k * DIL;
      float tap = 0.0f;
      if (h >= STATE) {
        const int src = first + h - STATE;
        tap = bf16(x[(long)(map ? map[src] : src) * channels + c]);
      } else if (has_state) {
        tap = bf16(s[(long)(h + offset) * state_token]);
      }
      conv += bf16(w[(long)c * K + k]) * tap;
    }
  }
  conv = bf16(to_bf16(conv));
  float y = bf16(to_bf16(run ? conv / (1.0f + exp(-conv)) : 0.0f));
  if (outer) {
    y = bf16(to_bf16(bf16(residual[row * channels + c]) + y));
    y += bf16(outer[row * channels + c]);
  }
  residual[row * channels + c] = to_bf16(y);
}

// The new state, after ple_conv, as every token reads the old one: the last inputs of each request. When verifying
// drafted tokens, all of them, as the next step rolls back to the last accepted one. In place, oldest first: each
// position reads a later one.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ple_state(const __global ushort* x, __global ushort* state, const __global int* slots,
                        const __global int* start, const __global int* accepted, const __global uchar* init,
                        const __global int* map, int slot_stride, int state_slot, int state_token, int state_channel,
                        int spec_len, int channels) {
  const int c = get_global_id(0), r = get_global_id(1);
  if (c >= channels) return;
  const int slot = slots[(long)r * slot_stride];
  if (slot == 0) return;
  const int first = start ? start[r] : r, len = start ? start[r + 1] - first : 1;
  const bool has_state = accepted || !init || init[r];
  const int offset = accepted ? clamp(accepted[r] - 1, 0, spec_len - 1) : 0;
  const int shift = accepted ? 1 : len;
  const int width = accepted ? min(STATE + spec_len - 1, STATE + len - 1) : STATE;
  if (shift <= 0) return;
  __global ushort* s = state + (long)slot * state_slot + (long)c * state_channel;
  for (int i = 0; i < width; i++) {
    const int h = shift + i;
    ushort v = 0;
    if (h >= STATE) {
      const int src = first + h - STATE;
      v = x[(long)(map ? map[src] : src) * channels + c];
    } else if (has_state) {
      v = s[(long)(h + offset) * state_token];
    }
    s[(long)i * state_token] = v;
  }
}
