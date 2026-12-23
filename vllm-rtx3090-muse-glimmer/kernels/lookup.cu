// Drafts from the request's own tokens: if the last tokens occurred before, propose those that followed there.
//
// scan_kernel finds the longest match of the last tokens (up to LONGEST), and of several the latest one. apply_kernel
// replaces the drafts of a request if its match has at least min_match tokens. With sampled drafts, the rejection sampler
// needs the distribution that a draft was sampled from: here all of the probability is on the proposed token.
#include <cstdint>
#include <cstdio>

namespace {

constexpr int LONGEST = 32;

__global__ void scan_kernel(const int* __restrict__ tokens, int64_t stride, const int64_t* __restrict__ slots,
                            const int* __restrict__ lens, long long* __restrict__ best) {
  const int64_t slot = slots[blockIdx.y];
  const int len = slot < 0 ? 0 : lens[slot];
  const int* t = tokens + slot * stride;
  long long mine = 0;
  // The candidate matches end at i, before the last token.
  const int per = gridDim.x * blockDim.x;
  int last = 0;
  if (len > 1) last = t[len - 1];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < len - 1; i += per) {
    if (t[i] != last) continue;
    int n = 1;
    while (n < LONGEST && n <= i && t[i - n] == t[len - 1 - n]) ++n;
    const long long score = ((long long)n << 32) | (long long)i;
    if (score > mine) mine = score;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const long long other = __shfl_xor_sync(0xffffffff, mine, o);
    if (other > mine) mine = other;
  }
  if (threadIdx.x % 32 == 0 && mine > 0) atomicMax(best + blockIdx.y, mine);
}

__global__ void apply_kernel(const int* __restrict__ tokens, int64_t stride, const int64_t* __restrict__ slots,
                             const int* __restrict__ lens, const long long* __restrict__ best, int min_match,
                             int64_t* __restrict__ drafts, int steps, float* __restrict__ logits, int64_t vocab,
                             int64_t* __restrict__ cached, int top_k) {
  const int request = blockIdx.x, step = threadIdx.x;
  const int64_t slot = slots[request];
  const int match = (int)(best[request] >> 32);
  if (slot < 0 || step >= steps || match < min_match) return;
  const int len = lens[slot];
  const int end = (int)(best[request] & 0xFFFFFFFF);
  // Past the end of the tokens, the match repeats with the distance between its two places.
  const int period = len - 1 - end;
  const int token = tokens[slot * stride + end + 1 + step % period];
  drafts[(int64_t)request * steps + step] = token;
  if (logits == nullptr) return;
  float* row = logits + (slot * steps + step) * vocab;
  int64_t* ids = cached + (slot * steps + step) * top_k;
  for (int k = 0; k < top_k; ++k) {
    row[ids[k]] = -INFINITY;
    ids[k] = token;
  }
  row[token] = 0.0f;
}

}  // namespace

// drafts [requests, steps]; logits [slots, steps, vocab] and cached [slots, steps, top_k] are those of vLLM's DFlash2 speculator
// (or null with greedy drafts).
extern "C" int muse_lookup(const void* tokens, int64_t stride, const void* slots, const void* lens, void* best,
                           int min_match, void* drafts, int requests, int steps, void* logits, int64_t vocab, void* cached,
                           int top_k, void* stream_) {
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_);
  scan_kernel<<<dim3(1024, requests), 128, 0, stream>>>(
      static_cast<const int*>(tokens), stride, static_cast<const int64_t*>(slots), static_cast<const int*>(lens),
      static_cast<long long*>(best));
  apply_kernel<<<requests, 32, 0, stream>>>(
      static_cast<const int*>(tokens), stride, static_cast<const int64_t*>(slots), static_cast<const int*>(lens),
      static_cast<const long long*>(best), min_match, static_cast<int64_t*>(drafts), steps, static_cast<float*>(logits),
      vocab, static_cast<int64_t*>(cached), top_k);
  const cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess) std::fprintf(stderr, "lookup: %s\n", cudaGetErrorString(error));
  return (int)error;
}
