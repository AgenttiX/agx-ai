// The GPU's side of the CPU experts (bridge.h): submit a decode step's cold experts, and wait for and add their sum.
// The kernels are launched on the caller's stream through raw pointers, so they can be captured in CUDA graphs.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "bridge.h"

using namespace nemo;

namespace {

// slots[e] >= 0: the expert is in that slot on this GPU; -1: it is sent to the CPU; -2: another GPU of the tensor
// parallel group computes it (neither). The ids kept for this GPU are written to local_ids (slot numbers, -1 for the
// others).
__global__ void submit_kernel(const uint4* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ w,
                              const int* __restrict__ slots, int* __restrict__ local_ids, int tokens, int block,
                              Shared* shared, unsigned long long* counter, int* __restrict__ usage) {
  Request* r = &shared->requests[block];
  for (int i = threadIdx.x; i < STEP_TOKENS * TOP_K; i += blockDim.x) {
    int send = -1;
    if (i < tokens * TOP_K) {
      const int e = ids[i];
      const int slot = e >= 0 ? slots[e] : -1;
      local_ids[i] = slot < 0 ? -1 : slot;
      if (usage && e >= 0) atomicAdd(&usage[block * EXPERTS + e], 1);
      if (e >= 0 && slot == -1) send = e;
    }
    r->ids[i] = send;
    r->weights[i] = send >= 0 ? w[i] : 0.f;
  }
  uint4* dst = reinterpret_cast<uint4*>(r->x);
  for (int i = threadIdx.x; i < tokens * LATENT / 8; i += blockDim.x) dst[i] = x[i];
  if (threadIdx.x == 0) {
    r->tokens = tokens;
    r->block = block;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned long long number = *counter + 1;
    *counter = number;
    const unsigned long long bell = number * 64 + block;
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(&shared->doorbell), "l"(bell) : "memory");
  }
}

__global__ void wait_add_kernel(__nv_bfloat16* out, int tokens, const Response* r, const unsigned long long* counter) {
  if (threadIdx.x == 0) {
    const unsigned long long expected = *reinterpret_cast<const volatile unsigned long long*>(counter);
    unsigned long long v;
    for (;;) {
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(&r->number) : "memory");
      if (v == expected) break;
      __nanosleep(128);
    }
  }
  __syncthreads();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (4 * i < tokens * LATENT) {
    // Uncached: a replayed graph reads the same address again
    const float4 y = __ldcv(reinterpret_cast<const float4*>(r->y) + i);
    __nv_bfloat16* o = out + 4 * i;
    o[0] = __float2bfloat16(__bfloat162float(o[0]) + y.x);
    o[1] = __float2bfloat16(__bfloat162float(o[1]) + y.y);
    o[2] = __float2bfloat16(__bfloat162float(o[2]) + y.z);
    o[3] = __float2bfloat16(__bfloat162float(o[3]) + y.w);
  }
}

constexpr int I = 4096, K_BLOCK = 16, N_BLOCK = 64, NIBBLES = K_BLOCK * N_BLOCK;
constexpr size_t W_BYTES = static_cast<size_t>(I) * LATENT / 2, S_BYTES = static_cast<size_t>(I) * LATENT / 32;
constexpr size_t EXPERT_BYTES = 2 * (W_BYTES + S_BYTES);

// Experts in the CPU's layout (expert_kernel.h) to Humming's: the weights [K / 16][N / 64][16 * 64 nibbles] with the
// nibbles of a block permuted (table: n * 16 + k of each place), and the scales [K / 32][N] with N permuted in blocks of
// 64 (scale_table). Both tables are read from Humming at startup (agx_offload.py).
__global__ void convert_weights_kernel(const unsigned char* __restrict__ raw, unsigned* __restrict__ w1,
                                       unsigned* __restrict__ w2, const unsigned short* __restrict__ table, int experts) {
  constexpr size_t WORDS = W_BYTES / 4;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= 2 * WORDS * experts) return;
  const size_t e = i / (2 * WORDS), j = i % (2 * WORDS);
  const bool second = j >= WORDS;
  const size_t word = second ? j - WORDS : j;
  const unsigned char* src = raw + e * EXPERT_BYTES + (second ? W_BYTES + S_BYTES : 0);
  const int n_size = second ? LATENT : I;
  const size_t nibble = word * 8;
  const int k0 = nibble / (static_cast<size_t>(n_size) * K_BLOCK) * K_BLOCK;
  const int n0 = nibble % (static_cast<size_t>(n_size) * K_BLOCK) / NIBBLES * N_BLOCK;
  unsigned out = 0;
  for (int q = 0; q < 8; ++q) {
    const int t = table[nibble % NIBBLES + q];
    const int n = n0 + t / K_BLOCK, k = k0 + t % K_BLOCK;
    // Both matrices are stored as [4096 neurons][768]: w1 with the neuron as its output, w2 as its input.
    const int neuron = second ? k : n, latent = second ? n : k;
    const unsigned b = src[static_cast<size_t>(neuron) * (LATENT / 2) + latent / 2];
    out |= ((latent & 1) ? b >> 4 : b & 15) << (4 * q);
  }
  (second ? w2 : w1)[e * WORDS + word] = out;
}

__global__ void convert_scales_kernel(const unsigned char* __restrict__ raw, unsigned char* __restrict__ s1,
                                      unsigned char* __restrict__ s2, const unsigned short* __restrict__ scale_table,
                                      int experts) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= 2 * S_BYTES * experts) return;
  const size_t e = i / (2 * S_BYTES), j = i % (2 * S_BYTES);
  const bool second = j >= S_BYTES;
  const int at = second ? j - S_BYTES : j, n_size = second ? LATENT : I;
  const int k = at / n_size, n = at % n_size / N_BLOCK * N_BLOCK + scale_table[at % N_BLOCK];
  const unsigned char* src = raw + e * EXPERT_BYTES + W_BYTES + (second ? S_BYTES + W_BYTES : 0);
  // s1 is stored as [4096 outputs][24], s2 as [128 inputs][768 outputs]
  (second ? s2 : s1)[e * S_BYTES + at] = second ? src[static_cast<size_t>(k) * LATENT + n]
                                                : src[static_cast<size_t>(n) * (LATENT / 32) + k];
}

// out[i] = table[ids[i]] for rows of 3072 BF16 values in pinned RAM (read over PCIe, 6 KiB per row)
__global__ void gather_kernel(const uint4* __restrict__ table, const long long* __restrict__ ids, uint4* __restrict__ out,
                              int row_vectors, long long rows) {
  const long long id = ids[blockIdx.x];
  if (id < 0 || id >= rows) {
    for (int i = threadIdx.x; i < row_vectors; i += blockDim.x) out[blockIdx.x * row_vectors + i] = make_uint4(0, 0, 0, 0);
    return;
  }
  for (int i = threadIdx.x; i < row_vectors; i += blockDim.x)
    out[static_cast<size_t>(blockIdx.x) * row_vectors + i] = table[id * row_vectors + i];
}

}  // namespace

extern "C" {

// Embedding rows from pinned RAM: ids int64 [n], rows of row_bytes (a multiple of 16).
int nemo_gather(const void* table, const void* ids, void* out, int n, int row_bytes, long long rows, void* stream) {
  if (n > 0)
    gather_kernel<<<n, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint4*>(table), static_cast<const long long*>(ids), static_cast<uint4*>(out), row_bytes / 16,
        rows);
  return cudaGetLastError();
}

// Copy n experts from pinned RAM to consecutive places of a buffer on the GPU.
int nemo_copy(void* dst, const void* const* src, int n, void* stream) {
  for (int i = 0; i < n; ++i)
    if (const auto e = cudaMemcpyAsync(static_cast<char*>(dst) + i * EXPERT_BYTES, src[i], EXPERT_BYTES,
                                       cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)))
      return e;
  return 0;
}

int nemo_convert(const void* raw, void* w1, void* s1, void* w2, void* s2, const void* table, const void* scale_table,
                 int experts, void* stream) {
  const auto s = static_cast<cudaStream_t>(stream);
  convert_weights_kernel<<<(2 * W_BYTES / 4 * experts + 255) / 256, 256, 0, s>>>(
      static_cast<const unsigned char*>(raw), static_cast<unsigned*>(w1), static_cast<unsigned*>(w2),
      static_cast<const unsigned short*>(table), experts);
  convert_scales_kernel<<<(2 * S_BYTES * experts + 255) / 256, 256, 0, s>>>(
      static_cast<const unsigned char*>(raw), static_cast<unsigned char*>(s1), static_cast<unsigned char*>(s2),
      static_cast<const unsigned short*>(scale_table), experts);
  return cudaGetLastError();
}

int nemo_pin(void* p, size_t bytes) { return cudaHostRegister(p, bytes, cudaHostRegisterPortable); }

// All pointers are device pointers, except shared (pinned host memory). Returns the CUDA error code.
int nemo_submit(const void* x, const int* ids, const float* weights, const int* slots, int* local_ids, int tokens,
                int block, void* shared, void* counter, int* usage, void* stream) {
  submit_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint4*>(x), ids, weights, slots, local_ids, tokens, block, static_cast<Shared*>(shared),
      static_cast<unsigned long long*>(counter), usage);
  return cudaGetLastError();
}

int nemo_wait_add(void* out, int tokens, int block, void* shared, const void* counter, void* stream) {
  wait_add_kernel<<<(tokens * LATENT / 4 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(out), tokens, &static_cast<Shared*>(shared)->responses[block],
      static_cast<const unsigned long long*>(counter));
  return cudaGetLastError();
}

size_t nemo_shared_bytes() { return sizeof(Shared); }
}
