// SPDX-License-Identifier: Apache-2.0
// agx-ai: The kernels of the pre-gating hints (QWEN38_CPU_EXPERTS_PREGATE) and of the Radeon VII in prefill
// (rvii_prefill.py). Included by bridge_cuda.cu inside its anonymous namespace.
// (vllm-rtx3090-flash-next/cpu_moe/, copied next to it by the Dockerfile; see cpu-moe.patch)

// agx-ai: a pre-gating hint (cpu_moe.cpp, QWEN38_CPU_EXPERTS_PREGATE): the next layer's predicted experts of each
// token, published with the seq that the next layer's request will have (the counter was bumped by layer 0's submit).
template <typename IdT>
__global__ void hint_kernel(const IdT* __restrict__ ids, int T, char* hint, const long long* counter, int layer) {
  const int i = threadIdx.x;
  if (i < MAXT * TOPK) reinterpret_cast<int*>(hint + 16)[i] = i < T * TOPK ? static_cast<int>(ids[i]) : -1;
  if (i == 0) *reinterpret_cast<int*>(hint + 8) = T;
  __threadfence_system();
  __syncthreads();
  if (i == 0) {
    const long long seq = *reinterpret_cast<const volatile long long*>(counter) * 64 + layer;
    asm volatile("st.release.sys.global.b64 [%0], %1;" ::"l"(hint), "l"(seq) : "memory");
  }
}
// agx-ai: Radeon VII prefill (rvii_prefill.py, rvii_protocol.h): the request's T and layer, then its seq, after the
// DMAs of its data on the same stream; on the compute stream, a wait for the worker's response (with a timeout, after
// which *ok = 0 and the host's timeout counter is incremented) and the add of its y (BF16, in host memory).
__global__ void pf_publish_kernel(char* req, long long seq, int T, int layer) {
  *reinterpret_cast<volatile int*>(req + 8) = T;
  *reinterpret_cast<volatile int*>(req + 12) = layer;
  __threadfence_system();
  asm volatile("st.release.sys.global.b64 [%0], %1;" ::"l"(req), "l"(seq) : "memory");
}

__global__ void pf_wait_kernel(const char* resp, long long seq, long long timeout_ns, int* ok, int* timeouts) {
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  long long v;
  for (;;) {
    asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(resp) : "memory");
    if (v == seq) { *ok = 1; return; }
    __nanosleep(2000);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (static_cast<long long>(t - t0) > timeout_ns) {
      *ok = 0;
      *reinterpret_cast<volatile int*>(timeouts) += 1;
      __threadfence_system();
      return;
    }
  }
}

__global__ void pf_add_kernel(float* __restrict__ acc, long long n4, const uint2* y, const int* ok) {
  if (!*ok) return;
  for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n4;
       i += static_cast<long long>(gridDim.x) * blockDim.x) {
    const uint2 v = __ldcv(y + i);  // 4 BF16
    float4 a = reinterpret_cast<float4*>(acc)[i];
    a.x += __uint_as_float(v.x << 16); a.y += __uint_as_float(v.x & 0xFFFF0000u);
    a.z += __uint_as_float(v.y << 16); a.w += __uint_as_float(v.y & 0xFFFF0000u);
    reinterpret_cast<float4*>(acc)[i] = a;
  }
}
