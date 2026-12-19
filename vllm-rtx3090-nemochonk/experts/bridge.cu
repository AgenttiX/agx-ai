// The GPU's side of the CPU experts (bridge.h): submit a decode step's cold experts, and wait for and add their sum.
// The kernels are launched on the caller's stream through raw pointers, so they can be captured in CUDA graphs.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "bridge.h"

using namespace nemo;

namespace {

constexpr int I = 4096, K_BLOCK = 16, N_BLOCK = 64, NIBBLES = K_BLOCK * N_BLOCK;
constexpr size_t W_BYTES = static_cast<size_t>(I) * LATENT / 2, S_BYTES = static_cast<size_t>(I) * LATENT / 32;
constexpr size_t EXPERT_BYTES = 2 * (W_BYTES + S_BYTES);

// Cold experts that the GPU computes itself in a decode step, read from the pinned RAM over PCIe ("direct"), while the CPU
// computes the others: the most used of the step, as each more token costs the CPU ~40 % of an expert and the GPU little.
constexpr int DIRECT_TOKENS = 4;  // only in steps of up to this many tokens
constexpr int DIRECT_MAX = 8;     // experts per step and GPU

struct Direct {
  int n;
  int expert[DIRECT_MAX];
  float weight[DIRECT_MAX][DIRECT_TOKENS];
  float sum[DIRECT_TOKENS * LATENT];  // of their outputs
};

// slots[e] >= 0: the expert is in that slot on this GPU; -1: it is sent to the CPU; -2: another GPU of the tensor
// parallel group computes it (neither). The ids kept for this GPU are written to local_ids (slot numbers, -1 for the
// others).
__global__ void submit_kernel(const uint4* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ w,
                              const int* __restrict__ slots, int* __restrict__ local_ids, int tokens, int block,
                              Shared* shared, unsigned long long* counter, int* __restrict__ usage,
                              Direct* __restrict__ direct, int direct_max, float direct_share, float direct_offset) {
  Request* r = &shared->requests[block];
  // The experts that the GPU takes: round(share * (cold experts) - offset) of them, up to direct_max
  __shared__ int uses[DIRECT_TOKENS * TOP_K];  // of the cold expert at its first place in ids, 0 elsewhere
  __shared__ int taken[DIRECT_MAX];
  __shared__ int n_taken;
  if (threadIdx.x == 0) n_taken = 0;
  if (direct) {
    const int t = threadIdx.x, n = tokens * TOP_K;
    if (t < n) {
      const int e = ids[t];
      int same = 0;
      if (e >= 0 && slots[e] == -1) {
        for (int j = 0; j < n; ++j) same += ids[j] == e;
        for (int j = 0; j < t; ++j)
          if (ids[j] == e) same = 0;
      }
      uses[t] = same;
    }
    for (int i = t; i < DIRECT_TOKENS * LATENT; i += blockDim.x) direct->sum[i] = 0.f;
    __syncthreads();
    if (t == 0) {
      int cold = 0;
      for (int j = 0; j < n; ++j) cold += uses[j] > 0;
      const int want = max(0, min(min(direct_max, cold), static_cast<int>(floorf(direct_share * cold - direct_offset + 0.5f))));
      for (int k = 0; k < want; ++k) {
        int best = 0;
        for (int j = 1; j < n; ++j)
          if (uses[j] > uses[best]) best = j;
        uses[best] = 0;
        taken[k] = ids[best];
        direct->expert[k] = ids[best];
        for (int i = 0; i < DIRECT_TOKENS; ++i) direct->weight[k][i] = 0.f;
        for (int j = 0; j < n; ++j)
          if (ids[j] == ids[best]) direct->weight[k][j / TOP_K] += w[j];
      }
      n_taken = want;
      direct->n = want;
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < STEP_TOKENS * TOP_K; i += blockDim.x) {
    int send = -1;
    if (i < tokens * TOP_K) {
      const int e = ids[i];
      const int slot = e >= 0 ? slots[e] : -1;
      local_ids[i] = slot < 0 ? -1 : slot;
      if (usage && e >= 0) atomicAdd(&usage[block * EXPERTS + e], 1);
      if (e >= 0 && slot == -1) send = e;
      for (int k = 0; k < n_taken; ++k)
        if (taken[k] == send) send = -1;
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

__constant__ const float kE2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ float scale_of(unsigned char e) { return __uint_as_float(static_cast<unsigned>(e) << 23); }  // 2^(e - 127)

// direct->sum += weight * w2 @ relu(16 tanh(w1 @ x / 16))^2 for direct->n experts in pinned RAM (the CPU's layout,
// expert_kernel.h), in FP32 with the activation rounded to BF16 as in the fork. A CUDA block computes 64 neurons of an
// expert, 32 at a time: their rows of w1 are copied to shared memory (wide reads over PCIe), then those rows of w2 whose
// neuron is active for any token.
constexpr int DIRECT_BLOCKS = 64, DIRECT_THREADS = 256, NEURONS = 32;

__global__ void direct_kernel(const __nv_bfloat16* __restrict__ x, int tokens, const unsigned char* const* address,
                              Direct* __restrict__ direct) {
  __shared__ uint4 raw[NEURONS * LATENT / 32];
  __shared__ float xs[DIRECT_TOKENS][LATENT];
  __shared__ float y[DIRECT_TOKENS][LATENT];
  __shared__ float a[DIRECT_TOKENS][NEURONS];
  __shared__ uint4 scale_bytes[LATENT / 16];
  __shared__ int active[NEURONS];
  const int d = blockIdx.y, t = threadIdx.x;
  if (d >= direct->n) return;
  const unsigned char* base = address[direct->expert[d]];
  const unsigned char *w1 = base, *s1 = base + W_BYTES, *w2 = s1 + S_BYTES, *s2 = w2 + W_BYTES;
  float weight[DIRECT_TOKENS];
  for (int i = 0; i < DIRECT_TOKENS; ++i) weight[i] = i < tokens ? direct->weight[d][i] : 0.f;
  for (int i = t; i < DIRECT_TOKENS * LATENT; i += DIRECT_THREADS) {
    (&xs[0][0])[i] = i < tokens * LATENT ? __bfloat162float(x[i]) : 0.f;
    (&y[0][0])[i] = 0.f;
  }
  const auto* scales = reinterpret_cast<const unsigned char*>(scale_bytes);
  const auto* words = reinterpret_cast<const unsigned*>(raw);
  for (int part = 0; part < I / DIRECT_BLOCKS / NEURONS; ++part) {
    const int nb = blockIdx.x * (I / DIRECT_BLOCKS / NEURONS) + part, n0 = nb * NEURONS;
    __syncthreads();
    {
      const auto* src = reinterpret_cast<const uint4*>(w1 + static_cast<size_t>(n0) * (LATENT / 2));
      for (int i = t; i < NEURONS * LATENT / 32; i += DIRECT_THREADS) raw[i] = src[i];
      if (t < NEURONS * LATENT / 32 / 16) scale_bytes[t] = reinterpret_cast<const uint4*>(s1 + n0 * (LATENT / 32))[t];
    }
    __syncthreads();
    // 8 threads per neuron, 12 words (8 inputs each) per thread
    const int row = t / 8;
    float h[DIRECT_TOKENS] = {};
    for (int j = 0; j < 12; ++j) {
      const int word = (t & 7) * 12 + j;
      const unsigned v = words[row * (LATENT / 8) + word];
      const float s = scale_of(scales[row * (LATENT / 32) + word / 4]);
      float p[DIRECT_TOKENS] = {};
      for (int q = 0; q < 8; ++q) {
        const float wv = kE2M1[v >> (4 * q) & 15];
        for (int i = 0; i < DIRECT_TOKENS; ++i) p[i] += wv * xs[i][word * 8 + q];
      }
      for (int i = 0; i < DIRECT_TOKENS; ++i) h[i] += p[i] * s;
    }
    for (int i = 0; i < DIRECT_TOKENS; ++i)
      for (int k = 4; k; k >>= 1) h[i] += __shfl_xor_sync(0xffffffffu, h[i], k);
    if ((t & 7) == 0) {
      int any = 0;
      for (int i = 0; i < DIRECT_TOKENS; ++i) {
        const float r = weight[i] != 0.f && h[i] > 0.f
                            ? __bfloat162float(__float2bfloat16(16.f * tanhf(h[i] * (1.f / 16)))) : 0.f;
        a[i][row] = r * r * weight[i];
        any |= r != 0.f;
      }
      active[row] = any;
    }
    __syncthreads();
    {
      const auto* src = reinterpret_cast<const uint4*>(w2 + static_cast<size_t>(n0) * (LATENT / 2));
      for (int i = t; i < NEURONS * LATENT / 32; i += DIRECT_THREADS)
        raw[i] = active[i / (LATENT / 32)] ? src[i] : make_uint4(0, 0, 0, 0);
      if (t < LATENT / 16) scale_bytes[t] = reinterpret_cast<const uint4*>(s2 + nb * LATENT)[t];
    }
    __syncthreads();
    // 2 threads per word (8 outputs), each for half of the neurons
    if (t < LATENT / 4) {
      const int word = t / 2;
      float o[DIRECT_TOKENS][8] = {};
      for (int n = (t & 1) * (NEURONS / 2); n < ((t & 1) + 1) * (NEURONS / 2); ++n) {
        if (!active[n]) continue;
        const unsigned v = words[n * (LATENT / 8) + word];
        for (int q = 0; q < 8; ++q) {
          const float wv = kE2M1[v >> (4 * q) & 15];
          for (int i = 0; i < DIRECT_TOKENS; ++i) o[i][q] += wv * a[i][n];
        }
      }
      for (int q = 0; q < 8; ++q) {
        const float s = scale_of(scales[word * 8 + q]);
        for (int i = 0; i < DIRECT_TOKENS; ++i) {
          const float v = o[i][q] + __shfl_xor_sync(0xffffffffu, o[i][q], 1);
          if (!(t & 1)) y[i][word * 8 + q] += v * s;
        }
      }
    }
  }
  __syncthreads();
  for (int i = t; i < tokens * LATENT; i += DIRECT_THREADS)
    if (weight[i / LATENT] != 0.f) atomicAdd(&direct->sum[i], (&y[0][0])[i]);
}

// direct: the sum of the experts that the GPU has computed from RAM, or null
__global__ void wait_add_kernel(__nv_bfloat16* out, int tokens, const Response* r, const unsigned long long* counter,
                                const Direct* direct) {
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
    float4 y = __ldcv(reinterpret_cast<const float4*>(r->y) + i);
    if (direct) {
      const float4 z = make_float4(direct->sum[4 * i], direct->sum[4 * i + 1], direct->sum[4 * i + 2], direct->sum[4 * i + 3]);
      y = make_float4(y.x + z.x, y.y + z.y, y.z + z.z, y.w + z.w);
    }
    __nv_bfloat16* o = out + 4 * i;
    o[0] = __float2bfloat16(__bfloat162float(o[0]) + y.x);
    o[1] = __float2bfloat16(__bfloat162float(o[1]) + y.y);
    o[2] = __float2bfloat16(__bfloat162float(o[2]) + y.z);
    o[3] = __float2bfloat16(__bfloat162float(o[3]) + y.w);
  }
}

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

size_t nemo_direct_bytes() { return sizeof(Direct); }

// Compute the cold experts that nemo_submit has kept for the GPU. address: the (pinned) host address of each expert of
// the block, in VRAM.
int nemo_direct(const void* x, int tokens, const void* address, void* direct, int direct_max, void* stream) {
  if (tokens > DIRECT_TOKENS) return 0;
  direct_kernel<<<dim3(DIRECT_BLOCKS, min(direct_max, DIRECT_MAX)), DIRECT_THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x), tokens, static_cast<const unsigned char* const*>(address),
      static_cast<Direct*>(direct));
  return cudaGetLastError();
}

// All pointers are device pointers, except shared (pinned host memory). Returns the CUDA error code. direct (or null):
// nemo_direct_bytes of VRAM, for round(share * cold experts - offset) experts, up to direct_max, that the GPU computes.
int nemo_submit(const void* x, const int* ids, const float* weights, const int* slots, int* local_ids, int tokens,
                int block, void* shared, void* counter, int* usage, void* direct, int direct_max, float direct_share,
                float direct_offset, void* stream) {
  if (tokens > DIRECT_TOKENS) direct = nullptr;
  submit_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint4*>(x), ids, weights, slots, local_ids, tokens, block, static_cast<Shared*>(shared),
      static_cast<unsigned long long*>(counter), usage, static_cast<Direct*>(direct), min(direct_max, DIRECT_MAX),
      direct_share, direct_offset);
  return cudaGetLastError();
}

int nemo_wait_add(void* out, int tokens, int block, void* shared, const void* counter, const void* direct, void* stream) {
  if (tokens > DIRECT_TOKENS) direct = nullptr;
  wait_add_kernel<<<(tokens * LATENT / 4 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<__nv_bfloat16*>(out), tokens, &static_cast<Shared*>(shared)->responses[block],
      static_cast<const unsigned long long*>(counter), static_cast<const Direct*>(direct));
  return cudaGetLastError();
}

size_t nemo_shared_bytes() { return sizeof(Shared); }
}
