// The Radeon VII's expert worker of Mistral 5 Nano (see README.md): some experts of each MoE block in its 16 GB of HBM2,
// computed for the CPU expert server (../experts/server.cpp) over the segment of ../experts/rvii.h.
//
//   worker --max-per-block               print how many experts per block fit in the free VRAM
//   worker INDEX                         load the experts of INDEX (from rvii_prepare.py) and serve
//
// An expert is kept in the layout of the RAM (../experts/layout.h): w1 [4096][384] MXFP4 (the even input in the low
// nibble), s1 [4096][24] E8M0 scales, and w2 [4096][384], s2 [128][768] transposed. The kernels compute in FP32 from the dequantized weights (exact, unlike the
// CPU's 8-bit activations): k_w1 = h = relu(16 tanh(w1 x / 16))^2 for each job, k_w2 = y += weight * w2 h. The
// products are FP16 dot products (v_dot2_f32_f16: the weights are exact in FP16, the activations rounded to it) summed in
// FP32, with the weights' FP16 pairs from a table of the 256 bytes in LDS (2026-12-18: 2-3 times as fast as FP32 FMAs
// of single E2M1 values).
#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "layout.h"
#include "rvii.h"

using namespace nemo_rvii;

#define CK(x)                                                                              \
  do {                                                                                     \
    hipError_t e_ = (x);                                                                   \
    if (e_ != hipSuccess) {                                                                \
      std::fprintf(stderr, "rvii: %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(1);                                                                        \
    }                                                                                      \
  }                                                                                        \
  while (0)

namespace {

constexpr int I = 4096, H = LATENT;
constexpr size_t W1 = static_cast<size_t>(I) * H / 2, S1 = static_cast<size_t>(I) * H / 32;
constexpr size_t EXPERT_BYTES = 2 * (W1 + S1);
constexpr size_t RESERVE = 400ull << 20;  // VRAM for the HIP runtime and the buffers

__device__ __forceinline__ float scale_of(uint8_t e) { return __uint_as_float(static_cast<uint32_t>(e) << 23); }

// The E2M1 values of a byte's two nibbles as an FP16 pair (exact: multiples of 0.5 up to 6), in LDS, for v_dot2_f32_f16
__device__ __forceinline__ void load_pairs(uint32_t* pairs) {
  const float v[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    const _Float16 lo = static_cast<_Float16>(v[i & 15]), hi = static_cast<_Float16>(v[i >> 4]);
    uint16_t a, b;
    __builtin_memcpy(&a, &lo, 2);
    __builtin_memcpy(&b, &hi, 2);
    pairs[i] = a | static_cast<uint32_t>(b) << 16;
  }
}

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2(uint32_t w, uint32_t x, float acc) {
  half2_t a, b;
  __builtin_memcpy(&a, &w, 4);
  __builtin_memcpy(&b, &x, 4);
  return __builtin_amdgcn_fdot2(a, b, acc, false);
}

// The 8 weights of a word as 4 FP16 pairs
__device__ __forceinline__ uint4 decode(const uint32_t* pairs, uint32_t v) {
  return make_uint4(pairs[v & 255], pairs[(v >> 8) & 255], pairs[(v >> 16) & 255], pairs[v >> 24]);
}

// 8 weights (4 FP16 pairs) times 8 FP16 activations (4 pairs)
__device__ __forceinline__ float dot8(uint4 w, uint4 x) {
  return dot2(w.w, x.w, dot2(w.z, x.z, dot2(w.y, x.y, dot2(w.x, x.x, 0.f))));
}

__device__ __forceinline__ uint32_t pack_half2(float a, float b) {
  const _Float16 x = static_cast<_Float16>(a), y = static_cast<_Float16>(b);
  uint16_t u, w;
  __builtin_memcpy(&u, &x, 2);
  __builtin_memcpy(&w, &y, 2);
  return u | static_cast<uint32_t>(w) << 16;
}

// The sum over the 32 lanes of a half-wave
__device__ __forceinline__ float sum32(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o, 32);
  return v;
}

// One workgroup: 16 rows of w1 of one job (2 per half-wave of 32 lanes). h[job][t][row]. All loads of a thread are
// issued before the arithmetic, so that the HBM's latency is hidden. x in FP16 in LDS, FP32 sums per block of 32.
// The tiles (16 rows here, 32 in k_w2; 2026-12-18): 9-12 % faster than 32 and 64 rows (28 and 30 instead of 53 and 46
// registers: 9 and 8 instead of 4 and 5 waves per SIMD); larger tiles, x in registers instead of LDS, a decode without
// the table and s_setprio were slower or the same (README.md, "The worker's wait under load").
constexpr int W1_ROWS = 16, CHUNK = 256;
__global__ void __launch_bounds__(256) k_w1(const uint8_t* __restrict__ arena, const Job* __restrict__ jobs,
                                           const float* __restrict__ x, float* __restrict__ h) {
  __shared__ uint32_t xs[JOB_TOKENS][H / 2];  // FP16 pairs
  __shared__ uint32_t pairs[256];
  load_pairs(pairs);
  const Job& job = jobs[blockIdx.y];
  const int n = job.n, t = threadIdx.x, lane = t % 32, half = t / 32;
  const uint8_t* e = arena + static_cast<size_t>(job.slot) * EXPERT_BYTES;
  constexpr int R = W1_ROWS / 8;
  uint32_t v[R][3];
  uint8_t sc[R][3];
  for (int r = 0; r < R; ++r) {
    const int row = blockIdx.x * W1_ROWS + half + 8 * r;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(e + static_cast<size_t>(row) * (H / 2));
    const uint8_t* s = e + W1 + static_cast<size_t>(row) * (H / 32);
    for (int k = 0; k < 3; ++k) {
      v[r][k] = w[lane + 32 * k];
      sc[r][k] = s[(lane + 32 * k) / 4];
    }
  }
  for (int i = t; i < n * H / 2; i += 256) {
    const float* xi = x + job.token[i / (H / 2)] * H + 2 * (i % (H / 2));
    xs[i / (H / 2)][i % (H / 2)] = pack_half2(xi[0], xi[1]);
  }
  __syncthreads();
  for (int r = 0; r < R; ++r) {
    float acc[JOB_TOKENS] = {};
    for (int k = 0; k < 3; ++k) {
      const int i = lane + 32 * k;  // word i: inputs 8i..8i+7
      const float f = scale_of(sc[r][k]);
      const uint4 w = decode(pairs, v[r][k]);
      for (int j = 0; j < JOB_TOKENS; ++j)
        if (j < n) acc[j] += f * dot8(w, *reinterpret_cast<const uint4*>(&xs[j][4 * i]));
    }
    for (int j = 0; j < n; ++j) {
      const float d = sum32(acc[j]);
      if (lane == 0) {
        const float c = d > 0.f ? 16.f * tanhf(d * (1.f / 16.f)) : 0.f;
        h[(static_cast<size_t>(blockIdx.y) * JOB_TOKENS + j) * I + blockIdx.x * W1_ROWS + half + 8 * r] = c * c;
      }
    }
  }
}

// An E2M1 value (nibble k of v) times 2^-126: the bits of an FP32 number with the exponents 0-3, where 0 means a subnormal
// number in both formats. h is multiplied by UNSCALE, and the sums by the rest (as in ../experts/hot.cu).
constexpr float UNSCALE = 0x1p63f;
__device__ __forceinline__ float weight(uint32_t v, int k) {
  const uint32_t magnitude = k <= 5 ? v << (22 - 4 * k) : v >> (4 * k - 22);
  return __uint_as_float((magnitude & 0x01c00000u) | ((v << (28 - 4 * k)) & 0x80000000u));
}

// One workgroup: CHUNK neurons of one job (grid: chunks x jobs). w2 has a row of 96 words of 8 outputs per neuron; two
// groups of 96 threads take every second block of 32 neurons, and read only the rows of those that are nonzero for any
// of the job's tokens, AHEAD loads in flight together. part[job][chunk][t][output] = the chunk's sum.
// (gfx906 has no float atomics in global memory.)
constexpr int AHEAD = 8, WORDS = H / 8;
__global__ void __launch_bounds__(256) k_w2(const uint8_t* __restrict__ arena, const Job* __restrict__ jobs,
                                           const float* __restrict__ h, float* __restrict__ part) {
  __shared__ float hs[JOB_TOKENS][CHUNK];
  __shared__ float other[JOB_TOKENS][H];
  __shared__ uint32_t nonzero[CHUNK / 32];
  const int c = blockIdx.x, t = threadIdx.x;
  const Job& job = jobs[blockIdx.y];
  const int n = job.n;
  const uint8_t* e = arena + static_cast<size_t>(job.slot) * EXPERT_BYTES + W1 + S1;
  const float* hj = h + static_cast<size_t>(blockIdx.y) * JOB_TOKENS * I + c * CHUNK;
  if (t < CHUNK / 32) nonzero[t] = 0;
  __syncthreads();
  bool any = false;
  for (int j = 0; j < n; ++j) {
    const float v = hj[j * I + t];
    hs[j][t] = v * UNSCALE;
    any |= v != 0.f;
  }
  if (any) atomicOr(&nonzero[t / 32], 1u << (t % 32));
  __syncthreads();
  const int word = t % WORDS, group = t / WORDS;
  float out[JOB_TOKENS][8] = {};
  if (group < 2)
    for (int b = group; b < CHUNK / 32; b += 2) {
      uint32_t mask = nonzero[b];
      if (!mask) continue;
      const int block = c * (CHUNK / 32) + b;
      const uint2 q = reinterpret_cast<const uint2*>(e + W1 + static_cast<size_t>(block) * H)[word];
      const uint32_t* w2 = reinterpret_cast<const uint32_t*>(e + static_cast<size_t>(block) * 32 * (H / 2)) + word;
      float acc[JOB_TOKENS][8] = {};
      while (mask) {
        int at[AHEAD];
        uint32_t w[AHEAD];
        for (int i = 0; i < AHEAD; ++i) {
          at[i] = mask ? __ffs(mask) - 1 : -1;
          mask &= mask - 1;
          w[i] = at[i] >= 0 ? w2[at[i] * WORDS] : 0u;
        }
        for (int i = 0; i < AHEAD && at[i] >= 0; ++i)
          for (int j = 0; j < JOB_TOKENS; ++j)
            if (j < n) {
              const float a = hs[j][b * 32 + at[i]];
              for (int k = 0; k < 8; ++k) acc[j][k] = fmaf(weight(w[i], k), a, acc[j][k]);
            }
      }
      for (int k = 0; k < 8; ++k) {
        const float f = scale_of(((k & 4 ? q.y : q.x) >> (8 * (k & 3))) & 255) * UNSCALE;
        for (int j = 0; j < n; ++j) out[j][k] = fmaf(acc[j][k], f, out[j][k]);
      }
    }
  if (group == 1)
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < 8; ++k) other[j][8 * word + k] = out[j][k];
  __syncthreads();
  if (group == 0)
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < 8; ++k)
        part[((static_cast<size_t>(blockIdx.y) * (I / CHUNK) + c) * JOB_TOKENS + j) * H + 8 * word + k] =
            out[j][k] + other[j][8 * word + k];
}

// y[token][row] = the sum of weight * part over the jobs' tokens and the chunks. One thread per (token, row).
__global__ void __launch_bounds__(256) k_sum(const Job* __restrict__ jobs, int count, const float* __restrict__ part,
                                            float* __restrict__ y, int tokens) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= tokens * H) return;
  const int token = i / H, row = i % H;
  float sum = 0.f;
  for (int b = 0; b < count; ++b)
    for (int j = 0; j < jobs[b].n; ++j)
      if (jobs[b].token[j] == token) {
        float s = 0.f;
        for (int c = 0; c < I / CHUNK; ++c) s += part[((static_cast<size_t>(b) * (I / CHUNK) + c) * JOB_TOKENS + j) * H + row];
        sum += s * jobs[b].weight[j];
      }
  y[i] = sum;
}

struct Index {
  int block, expert;
  std::string path;
  size_t offset[4];
};

std::vector<Index> read_index(const char* path) {
  std::vector<Index> out;
  FILE* f = std::fopen(path, "r");
  if (!f) { perror(path); std::exit(1); }
  char file[4096];
  Index e;
  while (std::fscanf(f, "%d %d %4095s %zu %zu %zu %zu", &e.block, &e.expert, file, &e.offset[0], &e.offset[1],
                     &e.offset[2], &e.offset[3]) == 7) {
    e.path = file;
    out.push_back(e);
  }
  std::fclose(f);
  return out;
}

std::atomic<bool> g_stop{false};

// Replaces experts while the worker serves (rvii.h): copies them from the RAM of the vLLM process, which passes its arena
// over a socket (layout.h), through a pinned buffer to their slots on its own stream.
class Loader {
 public:
  Loader(uint8_t* arena, Segment* seg) : vram_(arena), seg_(seg) {
    CK(hipHostMalloc(&staged_, MAX_SWAPS * EXPERT_BYTES));
    seg->swap_number = seg->swap_done = 0;
    seg->can_swap = 0;
    std::thread([this] { run(); }).detach();
  }

 private:
  static constexpr size_t ARENA = static_cast<size_t>(BLOCKS) * EXPERTS * EXPERT_BYTES;

  bool connect_arena() {
    const sockaddr_un address = nemo_layout::socket_address();
    connection_ = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    uint64_t bytes = 0;
    int fd = -1;
    if (connect(connection_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0)
      fd = nemo_layout::receive_file(connection_, &bytes);
    void* p = fd >= 0 && bytes == ARENA ? mmap(nullptr, ARENA, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    if (fd >= 0) close(fd);
    if (p == MAP_FAILED) {
      close(connection_);
      return false;
    }
    ram_ = static_cast<const uint8_t*>(p);
    __atomic_store_n(&seg_->can_swap, 1, __ATOMIC_RELEASE);
    std::fprintf(stderr, "rvii: connected to the experts in the RAM of the vLLM process\n");
    return true;
  }

  // The vLLM process has ended: let its memory go
  void disconnect() {
    __atomic_store_n(&seg_->can_swap, 0, __ATOMIC_RELEASE);
    munmap(const_cast<uint8_t*>(ram_), ARENA);
    ram_ = nullptr;
    close(connection_);
  }

  void run() {
    CK(hipSetDevice(0));
    hipStream_t st;
    CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    const bool stats = std::getenv("RVII_STATS") != nullptr;
    long replaced = 0, batches = 0;
    double busy = 0;
    auto checked = std::chrono::steady_clock::now();
    for (uint64_t seen = 0; !g_stop.load();) {
      if (!ram_ && !connect_arena()) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        continue;
      }
      const uint64_t number = __atomic_load_n(&seg_->swap_number, __ATOMIC_ACQUIRE);
      const auto start = std::chrono::steady_clock::now();
      if (number == seen) {
        if (start - checked > std::chrono::milliseconds(500)) {
          checked = start;
          char c;
          if (recv(connection_, &c, 1, MSG_DONTWAIT) == 0) disconnect();
        }
        std::this_thread::sleep_for(std::chrono::microseconds(500));
        continue;
      }
      const int n = seg_->swaps;
      for (int i = 0; i < n; ++i) {
        const Swap& s = seg_->swap[i];
        std::memcpy(staged_ + i * EXPERT_BYTES,
                    ram_ + (static_cast<size_t>(s.block) * EXPERTS + s.expert) * EXPERT_BYTES, EXPERT_BYTES);
        CK(hipMemcpyAsync(vram_ + s.slot * EXPERT_BYTES, staged_ + i * EXPERT_BYTES, EXPERT_BYTES, hipMemcpyHostToDevice,
                          st));
      }
      CK(hipStreamSynchronize(st));
      for (int i = 0; i < n; ++i) {
        const Swap& s = seg_->swap[i];
        for (auto& block : seg_->slot_of)
          for (int& slot : block)
            if (slot == s.slot) slot = -1;
        seg_->slot_of[s.block][s.expert] = s.slot;
      }
      __atomic_store_n(&seg_->swap_done, number, __ATOMIC_RELEASE);
      seen = number;
      replaced += n;
      busy += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (stats && ++batches % 100 == 0)
        std::fprintf(stderr, "rvii: %ld experts replaced, %.1f ms per batch\n", replaced, busy / batches);
    }
  }

  uint8_t *vram_, *staged_ = nullptr;
  const uint8_t* ram_ = nullptr;
  Segment* seg_;
  int connection_ = -1;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--max-per-block") == 0) {
    size_t free = 0, total = 0;
    CK(hipMemGetInfo(&free, &total));
    std::printf("%zu\n", free > RESERVE ? (free - RESERVE) / (BLOCKS * EXPERT_BYTES) : 0);
    return 0;
  }
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s --max-per-block | INDEX\n", argv[0]);
    return 2;
  }
  const auto start = std::chrono::steady_clock::now();
  const std::vector<Index> index = read_index(argv[1]);
  const int slots = static_cast<int>(index.size());

  // The segment, mapped into the GPU's address space
  const int fd = shm_open(SHM_NAME, O_CREAT | O_RDWR, 0666);
  if (fd < 0 || ftruncate(fd, sizeof(Segment)) != 0) { perror("rvii: shm"); return 1; }
  auto* seg = static_cast<Segment*>(mmap(nullptr, sizeof(Segment), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  if (seg == MAP_FAILED) { perror("rvii: mmap"); return 1; }
  __atomic_store_n(&seg->ready, 0, __ATOMIC_RELEASE);
  CK(hipHostRegister(seg, sizeof(Segment), hipHostRegisterMapped));

  uint8_t* arena;
  CK(hipMalloc(&arena, std::max<size_t>(1, slots) * EXPERT_BYTES));
  std::map<std::string, std::pair<const uint8_t*, size_t>> files;
  for (int i = 0; i < slots; ++i) {
    const Index& e = index[i];
    if (!files.count(e.path)) {
      const int f = open(e.path.c_str(), O_RDONLY);
      struct stat st {};
      if (f < 0 || fstat(f, &st)) { perror(e.path.c_str()); return 1; }
      auto* p = static_cast<const uint8_t*>(mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, f, 0));
      close(f);
      files.emplace(e.path, std::make_pair(p, static_cast<size_t>(st.st_size)));
    }
  }
  // To the layout of the RAM (layout.h) with some threads, a batch at a time
  constexpr int LOAD = 64;
  uint8_t* staged;
  CK(hipHostMalloc(&staged, LOAD * EXPERT_BYTES));
  for (int from = 0; from < slots; from += LOAD) {
    const int n = std::min(LOAD, slots - from);
    std::atomic<int> next{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 16; ++t)
      threads.emplace_back([&] {
        for (int i; (i = next.fetch_add(1)) < n;) {
          const Index& e = index[from + i];
          const uint8_t* f = files.at(e.path).first;
          uint8_t* to = staged + i * EXPERT_BYTES;
          std::memcpy(to, f + e.offset[0], W1);
          std::memcpy(to + W1, f + e.offset[1], S1);
          nemo_layout::transpose_w2(f + e.offset[2], f + e.offset[3], to + W1 + S1, to + 2 * W1 + S1);
        }
      });
    for (auto& t : threads) t.join();
    CK(hipMemcpy(arena + from * EXPERT_BYTES, staged, n * EXPERT_BYTES, hipMemcpyHostToDevice));
  }
  CK(hipHostFree(staged));
  for (auto& [path, m] : files) munmap(const_cast<uint8_t*>(m.first), m.second);
  Loader loader(arena, seg);

  for (int b = 0; b < BLOCKS; ++b)
    for (int e = 0; e < EXPERTS; ++e) seg->slot_of[b][e] = -1;
  for (int i = 0; i < slots; ++i) seg->slot_of[index[i].block][index[i].expert] = i;

  Job* jobs;
  float *h, *y, *x, *part;
  CK(hipMalloc(&part, sizeof(float) * MAX_JOBS * (I / CHUNK) * JOB_TOKENS * H));
  CK(hipMalloc(&jobs, sizeof(Job) * MAX_JOBS));
  CK(hipMalloc(&h, sizeof(float) * MAX_JOBS * JOB_TOKENS * I));
  CK(hipMalloc(&y, sizeof(float) * MAX_TOKENS * H));
  CK(hipMalloc(&x, sizeof(float) * MAX_TOKENS * H));
  hipStream_t st;
  CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));

  seg->magic = MAGIC;
  seg->version = VERSION;
  seg->slots = slots;
  seg->worker_pid = getpid();
  uint64_t seen = __atomic_load_n(&seg->req_number, __ATOMIC_ACQUIRE);
  seg->resp_number = seen;
  __atomic_store_n(&seg->ready, 1, __ATOMIC_RELEASE);
  std::fprintf(stderr, "rvii: %d experts (%.2f GiB) of %d blocks in VRAM, ready after %.1f s\n", slots,
               slots * EXPERT_BYTES / 1073741824.0, BLOCKS,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());

  std::thread beat([seg] {
    while (!g_stop.load()) {
      __atomic_fetch_add(&seg->heartbeat, 1, __ATOMIC_RELAXED);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  });
  const char* stats = std::getenv("RVII_STATS");
  const long every = stats ? std::atol(stats) : 0;
  long served = 0;
  double busy = 0;
  float kernel[2] = {};
  const bool profile = every > 0;
  hipEvent_t ev[3];
  for (auto& e : ev) CK(hipEventCreate(&e));
  auto last = std::chrono::steady_clock::now();
  for (;;) {
    const uint64_t n = __atomic_load_n(&seg->req_number, __ATOMIC_ACQUIRE);
    if (n == seen) {
      // Spin while requests come; sleep when idle for 50 ms, so that an idle worker takes no core.
      if (std::chrono::steady_clock::now() - last > std::chrono::milliseconds(50))
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      continue;
    }
    seen = n;
    const auto t0 = std::chrono::steady_clock::now();
    const int tokens = seg->tokens, count = seg->jobs;
    CK(hipMemcpyAsync(jobs, seg->job, sizeof(Job) * count, hipMemcpyHostToDevice, st));
    CK(hipMemcpyAsync(x, seg->x, sizeof(float) * tokens * H, hipMemcpyHostToDevice, st));
    if (!count) CK(hipMemsetAsync(y, 0, sizeof(float) * tokens * H, st));
    if (profile) CK(hipEventRecord(ev[0], st));
    if (count) {
      k_w1<<<dim3(I / W1_ROWS, count), 256, 0, st>>>(arena, jobs, x, h);
      if (profile) CK(hipEventRecord(ev[1], st));
      k_w2<<<dim3(I / CHUNK, count), 256, 0, st>>>(arena, jobs, h, part);
      k_sum<<<(tokens * H + 255) / 256, 256, 0, st>>>(jobs, count, part, y, tokens);
      if (profile) CK(hipEventRecord(ev[2], st));
    }
    CK(hipMemcpyAsync(seg->y, y, sizeof(float) * tokens * H, hipMemcpyDeviceToHost, st));
    CK(hipStreamSynchronize(st));
    seg->done_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    __atomic_store_n(&seg->resp_number, n, __ATOMIC_RELEASE);
    if (profile && count) {
      float a = 0, b = 0;
      CK(hipEventElapsedTime(&a, ev[0], ev[1]));
      CK(hipEventElapsedTime(&b, ev[1], ev[2]));
      kernel[0] += a;
      kernel[1] += b;
    }
    last = std::chrono::steady_clock::now();
    busy += std::chrono::duration<double>(last - t0).count();
    if (every && ++served % every == 0) {
      std::fprintf(stderr, "rvii: %.0f us per request (w1 %.0f us, w2 %.0f us)\n", busy / every * 1e6,
                   kernel[0] / every * 1e3, kernel[1] / every * 1e3);
      busy = kernel[0] = kernel[1] = 0;
    }
  }
}
