// All-reduces and all-gathers between two GPUs without NVLink (agx_push.py): first those of decode steps, then those of
// prompt chunks (Large).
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
#include <cuda.h>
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

// The all-reduces of prompt chunks, up to 50 MB. The copy engine writes the input into the other GPU's memory in pieces, at
// 23 instead of NCCL's 17 GB/s, and a kernel adds each piece that has arrived. Both run on streams of their own, so the
// caller's stream can compute something else until it needs the sum.
//
// - Piece k goes into slot k % SLOTS of the other GPU's inbox, followed by k + 1 in the slot's flag. The stream write
//   waits until the copy before it is visible (CU_STREAM_WRITE_VALUE_DEFAULT).
// - This GPU sends piece k after its own sum of piece k - 2, i.e. after the other GPU's piece k - 2 has arrived. The other
//   GPU sent that after its sum of piece k - 4, so it has read what was in the slot before.
constexpr int SLOTS = 4, CALLS = 16;
constexpr size_t FLAG = 128;  // bytes per flag

struct Large {
  cudaStream_t copies, sums;
  cudaEvent_t ready, sent, summed[SLOTS], done[CALLS];
  uint32_t pieces, calls;
  size_t piece;  // bytes
  char *theirs, *mine;
  decltype(&cuStreamWriteValue32) write;
  decltype(&cuStreamWaitValue32) wait;
};

__global__ void sum_kernel(const uint4* __restrict__ in, const uint4* __restrict__ other, uint4* __restrict__ out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const uint4 a = in[i], b = other[i];
    out[i] = make_uint4(add(a.x, b.x), add(a.y, b.y), add(a.z, b.z), add(a.w, b.w));
  }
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

// Bytes of an inbox for nemo_large_new, which has to be zeroed on both GPUs before the first call
size_t nemo_large_bytes(size_t piece) { return SLOTS * (piece + FLAG); }

int nemo_large_clear(void* inbox, size_t piece) { return cudaMemset(inbox, 0, nemo_large_bytes(piece)); }

// The other GPU's inbox and this one's, for pieces of this many bytes. nullptr: an error
void* nemo_large_new(void* theirs, void* mine, size_t piece) {
  Large* l = new Large{};
  l->piece = piece;
  l->theirs = static_cast<char*>(theirs);
  l->mine = static_cast<char*>(mine);
  cudaDriverEntryPointQueryResult found[2];
  int error = cudaGetDriverEntryPointByVersion("cuStreamWriteValue32", reinterpret_cast<void**>(&l->write),
                                               CUDA_VERSION, cudaEnableDefault, &found[0]);
  error |= cudaGetDriverEntryPointByVersion("cuStreamWaitValue32", reinterpret_cast<void**>(&l->wait), CUDA_VERSION,
                                            cudaEnableDefault, &found[1]);
  error |= cudaStreamCreateWithFlags(&l->copies, cudaStreamNonBlocking);
  error |= cudaStreamCreateWithFlags(&l->sums, cudaStreamNonBlocking);
  error |= cudaEventCreateWithFlags(&l->ready, cudaEventDisableTiming);
  error |= cudaEventCreateWithFlags(&l->sent, cudaEventDisableTiming);
  for (auto& e : l->summed) error |= cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
  for (auto& e : l->done) error |= cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
  return error || !l->write || !l->wait ? nullptr : l;
}

// Start out = in + the other GPU's in, of BF16 values (a multiple of 16 bytes), when stream gets here. in and out have to
// stay until nemo_large_wait with the number that this writes to call.
int nemo_large_start(void* state, const void* in, void* out, size_t bytes, cudaStream_t stream, int* call) {
  Large* l = static_cast<Large*>(state);
  int error = cudaEventRecord(l->ready, stream);
  error |= cudaStreamWaitEvent(l->copies, l->ready, 0);
  error |= cudaStreamWaitEvent(l->sums, l->ready, 0);
  for (size_t at = 0; at < bytes; at += l->piece) {
    const uint32_t k = l->pieces++, slot = k % SLOTS;
    const size_t size = min(l->piece, bytes - at), flag = SLOTS * l->piece + slot * FLAG;
    const char* from = static_cast<const char*>(in) + at;
    if (k >= 2) error |= cudaStreamWaitEvent(l->copies, l->summed[(k - 2) % SLOTS], 0);
    error |= cudaMemcpyAsync(l->theirs + slot * l->piece, from, size, cudaMemcpyDeviceToDevice, l->copies);
    error |= l->write(l->copies, reinterpret_cast<CUdeviceptr>(l->theirs + flag), k + 1, CU_STREAM_WRITE_VALUE_DEFAULT);
    error |= l->wait(l->sums, reinterpret_cast<CUdeviceptr>(l->mine + flag), k + 1, CU_STREAM_WAIT_VALUE_GEQ);
    const int n = static_cast<int>(size / sizeof(uint4));
    sum_kernel<<<blocks(n, 4, 96), THREADS, 0, l->sums>>>(
        reinterpret_cast<const uint4*>(from), reinterpret_cast<const uint4*>(l->mine + slot * l->piece),
        reinterpret_cast<uint4*>(static_cast<char*>(out) + at), n);
    error |= cudaEventRecord(l->summed[slot], l->sums);
  }
  // The call has ended when this GPU has also sent everything: if it started after the other one, all of the other's pieces
  // are added before its own last ones have left, and the caller would use the memory of in again too early.
  error |= cudaEventRecord(l->sent, l->copies);
  error |= cudaStreamWaitEvent(l->sums, l->sent, 0);
  *call = static_cast<int>(l->calls++ % CALLS);
  error |= cudaEventRecord(l->done[*call], l->sums);
  return error ? error : cudaGetLastError();
}

// Let stream wait for the sum of a call. (After CALLS more calls, it waits for a later one.)
int nemo_large_wait(void* state, int call, cudaStream_t stream) {
  return cudaStreamWaitEvent(stream, static_cast<Large*>(state)->done[call], 0);
}

}  // extern "C"
