// The cold experts that the next block probably needs (agx_offload.py, NEMOCHONK_PREDICT): the GPU's side of the CPU
// server's prefetch() in server.cpp.
#include <cuda_runtime.h>

#include "bridge.h"

using namespace nemo;

namespace {

// logits [tokens][EXPERTS]: the next block's router with this block's input, bias [EXPERTS] (or null): added to its
// scores. Of each token's TOP_K experts, those that the CPU computes (slots of the next block: -1) are posted with the bell of
// this block's request, the highest ranks first.
__global__ void predict_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                               const int* __restrict__ slots, int tokens, int block, int next,
                               const unsigned long long* counter, Shared* shared) {
  __shared__ float score[EXPERTS];
  __shared__ int rank[EXPERTS];  // the best one of all tokens
  Prediction* p = &shared->predictions[block];
  const int e = threadIdx.x;
  int best = TOP_K;
  for (int t = 0; t < tokens; ++t) {
    score[e] = 1.f / (1.f + expf(-logits[t * EXPERTS + e])) + (bias ? bias[e] : 0.f);
    __syncthreads();
    if (slots[e] == -1) {
      int r = 0;
      for (int j = 0; j < EXPERTS && r < best; ++j) r += score[j] > score[e];
      best = min(best, r);
    }
    __syncthreads();
  }
  rank[e] = best;
  __syncthreads();
  if (best < TOP_K) {
    int place = 0;
    for (int j = 0; j < EXPERTS; ++j) place += rank[j] < best || (rank[j] == best && j < e);
    if (place < PREDICTED) p->ids[place] = e;
  }
  if (e == 0) {
    int n = 0;
    for (int j = 0; j < EXPERTS; ++j) n += rank[j] < TOP_K;
    p->block = next;
    p->n = min(n, PREDICTED);
  }
  __threadfence_system();
  __syncthreads();
  if (e == 0) {
    const unsigned long long bell = *counter * 64 + block;
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(&p->bell), "l"(bell) : "memory");
  }
}

}  // namespace

extern "C" {

// After nemo_submit of the block. All pointers are device pointers, except shared (pinned host memory).
int nemo_predict(const void* logits, const void* bias, const void* slots, int tokens, int block, int next,
                 const void* counter, void* shared, void* stream) {
  predict_kernel<<<1, EXPERTS, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(logits), static_cast<const float*>(bias), static_cast<const int*>(slots), tokens, block,
      next, static_cast<const unsigned long long*>(counter), static_cast<Shared*>(shared));
  return cudaGetLastError();
}
}
