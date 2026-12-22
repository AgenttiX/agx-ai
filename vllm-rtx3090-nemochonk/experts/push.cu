// All-reduces and all-gathers of decode steps between two GPUs without NVLink (agx_push.py).
//
// vLLM's custom all-reduce waits until the other GPU has started, reads the other GPU's input over PCIe, and waits again
// until the other GPU has read this one's: three crossings of the bus for a few KB. Here each GPU writes its input into
// an inbox in the other GPU's memory and waits for what arrives in its own: one crossing.
//
// - A word of the inbox that has not arrived has the value EMPTY (a NaN, which the sender replaces by another one). The
//   receiver sets each word back to EMPTY after reading it. So no fence and no flag are needed, every word is checked by
//   itself, and the calls can have any sizes in any order.
// - Two slots alternate. This GPU sends into a slot for call n only after its call n - 1 has ended, i.e. after the other
//   GPU's data of call n - 1 has arrived. The other GPU sent that after its call n - 2 had ended, i.e. after it had emptied
//   the same slot.
// - All calls of a process must be ordered (one after another on a stream, or on streams that wait for each other), and
//   both GPUs must make the same calls, as with vLLM's custom all-reduce.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr uint32_t EMPTY = 0xffffffffu, OTHER_NAN = 0x7fff7fffu;
constexpr int THREADS = 512;

struct State {
  uint32_t calls;    // the slot of the next call is its lowest bit
  uint32_t arrived;  // blocks of the present call that have read calls
};

__device__ __forceinline__ uint4 load_volatile(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

__device__ __forceinline__ void store_volatile(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(p));
}

__device__ __forceinline__ uint32_t sendable(uint32_t v) { return v == EMPTY ? OTHER_NAN : v; }

__device__ __forceinline__ void send(uint4* p, uint4 v) {
  store_volatile(p, make_uint4(sendable(v.x), sendable(v.y), sendable(v.z), sendable(v.w)));
}

__device__ __forceinline__ uint4 receive(uint4* p) {
  uint4 v;
  do {
    v = load_volatile(p);
  } while (v.x == EMPTY || v.y == EMPTY || v.z == EMPTY || v.w == EMPTY);
  store_volatile(p, make_uint4(EMPTY, EMPTY, EMPTY, EMPTY));
  return v;
}

// The slot of this call. The last block that has read the number of calls counts this one.
__device__ __forceinline__ uint32_t slot_of(State* state) {
  __shared__ uint32_t slot;
  if (threadIdx.x == 0) {
    slot = *const_cast<volatile uint32_t*>(&state->calls) & 1u;
    __threadfence();
    if (atomicInc(&state->arrived, gridDim.x - 1) == gridDim.x - 1) atomicAdd(&state->calls, 1u);
  }
  __syncthreads();
  return slot;
}

__device__ __forceinline__ uint32_t add(uint32_t a, uint32_t b) {
  uint32_t out = 0;
  for (int i = 0; i < 2; ++i) {
    const float x = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(a >> (16 * i))));
    const float y = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(b >> (16 * i))));
    out |= static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(x + y))) << (16 * i);
  }
  return out;
}

// out = in + the other GPU's in, n vectors of 8 BF16 values
__global__ void reduce_kernel(const uint4* __restrict__ in, uint4* __restrict__ out, int n, uint4* theirs, uint4* mine,
                              size_t slot_size, State* state) {
  const size_t slot = slot_of(state) * slot_size;
  const int stride = gridDim.x * blockDim.x, first = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = first; i < n; i += stride) send(theirs + slot + i, in[i]);
  for (int i = first; i < n; i += stride) {
    const uint4 a = in[i], b = receive(mine + slot + i);
    out[i] = make_uint4(add(a.x, b.x), add(a.y, b.y), add(a.z, b.z), add(a.w, b.w));
  }
}

// out [rows, 2 * width]: the rows of GPU 0's in and GPU 1's in next to each other, in vectors of 16 bytes
__global__ void gather_kernel(const uint4* __restrict__ in, uint4* __restrict__ out, int rows, int width, int rank,
                              uint4* theirs, uint4* mine, size_t slot_size, State* state) {
  const size_t slot = slot_of(state) * slot_size;
  const int n = rows * width, stride = gridDim.x * blockDim.x, first = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = first; i < n; i += stride) {
    const uint4 v = in[i];
    send(theirs + slot + i, v);
    out[(i / width * 2 + rank) * width + i % width] = v;
  }
  for (int i = first; i < n; i += stride)
    out[(i / width * 2 + 1 - rank) * width + i % width] = receive(mine + slot + i);
}

int blocks(int n, int rounds, int most) { return max(1, min(most, (n + THREADS * rounds - 1) / (THREADS * rounds))); }

}  // namespace

extern "C" {

size_t nemo_push_state_bytes() { return sizeof(State); }

// Empty an inbox
int nemo_push_clear(void* inbox, size_t bytes) { return cudaMemset(inbox, 0xff, bytes); }

// The other GPU's inbox and this one's: 2 * slot_size vectors of 16 bytes each
int nemo_push_reduce(const void* in, void* out, int n, void* theirs, void* mine, size_t slot_size, void* state,
                     cudaStream_t stream) {
  reduce_kernel<<<blocks(n, 1, 48), THREADS, 0, stream>>>(
      static_cast<const uint4*>(in), static_cast<uint4*>(out), n, static_cast<uint4*>(theirs), static_cast<uint4*>(mine),
      slot_size, static_cast<State*>(state));
  return cudaGetLastError();
}

int nemo_push_gather(const void* in, void* out, int rows, int width, int rank, void* theirs, void* mine, size_t slot_size,
                     void* state, cudaStream_t stream) {
  gather_kernel<<<blocks(rows * width, 1, 48), THREADS, 0, stream>>>(
      static_cast<const uint4*>(in), static_cast<uint4*>(out), rows, width, rank, static_cast<uint4*>(theirs),
      static_cast<uint4*>(mine), slot_size, static_cast<State*>(state));
  return cudaGetLastError();
}

}  // extern "C"
