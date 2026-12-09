// agx-ai patch: the GPU side of the AsyncStage of ple_rows.cpp (the rows of Qwen4's PLE n-gram table for decode
// steps, read by a CPU thread while the GPU computes the layers before the PLE layer).
//
// seq[0] (VRAM) is the sequence number of the last post, seq[1] the last one whose rows the wait kernel's block 0 saw.
// The mailbox is three words in mapped pinned memory: posted, done, n. The post kernel copies the step's ids into the
// mapped id buffer, writes n and raises `posted` to the next sequence number (kept on the GPU, so that CUDA graph
// replays count on); the thread of ple_rows.cpp reads the rows into mapped buffers and raises `done` to the same
// number; the wait kernel spins until then and copies the rows to the GPU. Plain kernels, so they can be captured in
// CUDA graphs, as the MoE hand-off of dp4a_w4a8.cu.
#include <cuda_runtime.h>

#include <cstdint>

namespace {

__global__ void ple_post_kernel(const int64_t* __restrict__ ids, int64_t* hids, int n, unsigned int* mb,
                                unsigned int* seq) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) hids[i] = ids[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    const unsigned int s = *seq + 1;
    *seq = s;
    reinterpret_cast<volatile unsigned int*>(mb)[2] = static_cast<unsigned int>(n);
    __threadfence_system();
    reinterpret_cast<volatile unsigned int*>(mb)[0] = s;
  }
}

constexpr int kMaxPlanes = 4;
struct WaitPlanes {
  int4* out[kMaxPlanes];
  const int4* src[kMaxPlanes];
  int n16[kMaxPlanes];
  int planes;
};

// Every block copies its share of the rows (a prefill chunk's are megabytes). Only block 0 polls `done` in host memory
// (each poll is a read over PCIe, which the expert copies of a prefill need); it releases the others through seq[1]
// in VRAM.
__global__ void ple_wait_kernel(WaitPlanes p, const unsigned int* mb, unsigned int* seq) {
  if (threadIdx.x == 0) {
    const unsigned int s = seq[0];
    if (blockIdx.x == 0) {
      while (reinterpret_cast<const volatile unsigned int*>(mb)[1] != s) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(1000);
#endif
      }
      __threadfence_system();
      reinterpret_cast<volatile unsigned int*>(seq)[1] = s;
      __threadfence();
    } else {
      while (reinterpret_cast<volatile unsigned int*>(seq)[1] != s) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(500);
#endif
      }
      __threadfence();
    }
  }
  __syncthreads();
  for (int k = 0; k < p.planes; ++k) {
    const volatile int4* src = p.src[k];
    int4* out = p.out[k];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < p.n16[k]; i += gridDim.x * blockDim.x) {
      int4 v;
      v.x = src[i].x, v.y = src[i].y, v.z = src[i].z, v.w = src[i].w;
      out[i] = v;
    }
  }
}

}  // namespace

void ple_post_launch(const int64_t* ids, int64_t* hids, int n, unsigned int* mb, unsigned int* seq, cudaStream_t st) {
  ple_post_kernel<<<1, 256, 0, st>>>(ids, hids, n, mb, seq);
}

void ple_wait_launch(uint8_t* const* out, const uint8_t* const* hrows, const int* bytes, int planes, unsigned int* mb,
                     unsigned int* seq, cudaStream_t st) {
  WaitPlanes p{};
  for (int k = 0; k < planes && k < kMaxPlanes; ++k) {
    p.out[k] = reinterpret_cast<int4*>(out[k]);
    p.src[k] = reinterpret_cast<const int4*>(hrows[k]);
    p.n16[k] = bytes[k] / 16;
  }
  p.planes = planes < kMaxPlanes ? planes : kMaxPlanes;
  int n16 = 0;
  for (int k = 0; k < p.planes; ++k) n16 = n16 > p.n16[k] ? n16 : p.n16[k];
  const int blocks = (n16 + 255) / 256 < 64 ? (n16 + 255) / 256 : 64;
  ple_wait_kernel<<<blocks > 0 ? blocks : 1, 256, 0, st>>>(p, mb, seq);
}
