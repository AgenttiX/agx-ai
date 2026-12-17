// The Radeon VII's expert worker of Mistral 5 Nano (see README.md): some experts of each MoE block in its 16 GB of HBM2,
// computed for the CPU expert server (../experts/server.cpp) over the segment of ../experts/rvii.h.
//
//   worker --max-per-block               print how many experts per block fit in the free VRAM
//   worker INDEX                         load the experts of INDEX (from rvii_prepare.py) and serve
//
// An expert is kept in the checkpoint's layout: w1 [4096][384] MXFP4 (the even input in the low nibble), s1 [4096][24],
// w2 [768][2048], s2 [768][128] E8M0 scales. The kernels compute in FP32 from the dequantized weights (exact, unlike the
// CPU's 8-bit activations): k_w1 = h = relu(16 tanh(w1 x / 16))^2 for each job, k_w2 = y += weight * w2 h.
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

// The E2M1 values: in LDS, as the lanes index them differently (a constant-memory table serializes those loads)
__device__ __forceinline__ void load_table(float* lut) {
  if (threadIdx.x < 16) {
    const int c = threadIdx.x & 7;
    const float m = c == 4 ? 2.f : c == 5 ? 3.f : c == 6 ? 4.f : c == 7 ? 6.f : 0.5f * c;
    lut[threadIdx.x] = threadIdx.x & 8 ? -m : m;
  }
}

__device__ __forceinline__ float scale_of(uint8_t e) { return __uint_as_float(static_cast<uint32_t>(e) << 23); }

// The sum over the 32 lanes of a half-wave
__device__ __forceinline__ float sum32(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o, 32);
  return v;
}

// One workgroup: 32 rows of w1 of one job (4 per half-wave of 32 lanes). h[job][t][row]. All loads of a thread are
// issued before the arithmetic, so that the HBM's latency is hidden.
constexpr int W1_ROWS = 32, W2_ROWS = 64, CHUNK = 512;
__global__ void __launch_bounds__(256) k_w1(const uint8_t* __restrict__ arena, const Job* __restrict__ jobs,
                                           const float* __restrict__ x, float* __restrict__ h) {
  __shared__ float xs[JOB_TOKENS][H];
  __shared__ float E2M1[16];
  load_table(E2M1);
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
  for (int i = t; i < n * H; i += 256) xs[i / H][i % H] = x[job.token[i / H] * H + i % H];
  __syncthreads();
  for (int r = 0; r < R; ++r) {
    float acc[JOB_TOKENS] = {};
    for (int k = 0; k < 3; ++k) {
      const int i = lane + 32 * k;
      float wq[8];
      for (int q = 0; q < 8; ++q) wq[q] = E2M1[(v[r][k] >> (4 * q)) & 15];
      const float f = scale_of(sc[r][k]);
      for (int j = 0; j < JOB_TOKENS; ++j)
        if (j < n) {
          const float4 a = *reinterpret_cast<const float4*>(&xs[j][8 * i]);
          const float4 b = *reinterpret_cast<const float4*>(&xs[j][8 * i + 4]);
          acc[j] += f * (wq[0] * a.x + wq[1] * a.y + wq[2] * a.z + wq[3] * a.w + wq[4] * b.x + wq[5] * b.y +
                         wq[6] * b.z + wq[7] * b.w);
        }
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

// One workgroup: 64 rows (outputs) of w2 and 512 neurons of one job (grid: row blocks x chunks x jobs), with h in LDS.
// part[job][chunk][t][row] = (w2 h)[row] of the chunk's neurons. (gfx906 has no float atomics in global memory.)
__global__ void __launch_bounds__(256) k_w2(const uint8_t* __restrict__ arena, const Job* __restrict__ jobs,
                                           const float* __restrict__ h, float* __restrict__ part) {
  __shared__ float hs[JOB_TOKENS][CHUNK];
  __shared__ int nonzero[CHUNK / 8];  // whether a word's 8 neurons are nonzero for any token
  __shared__ float E2M1[16];
  load_table(E2M1);
  const int c = blockIdx.x % (I / CHUNK), rows = blockIdx.x / (I / CHUNK) * W2_ROWS;
  const Job& job = jobs[blockIdx.y];
  const int n = job.n, t = threadIdx.x, lane = t % 32, half = t / 32;
  const uint8_t* e = arena + static_cast<size_t>(job.slot) * EXPERT_BYTES;
  const float* hj = h + static_cast<size_t>(blockIdx.y) * JOB_TOKENS * I + c * CHUNK;
  if (t < CHUNK / 8) nonzero[t] = 0;
  __syncthreads();
  for (int i = t; i < n * CHUNK; i += 256) {
    const float v = hj[(i / CHUNK) * I + i % CHUNK];
    hs[i / CHUNK][i % CHUNK] = v;
    if (v != 0.f) nonzero[(i % CHUNK) / 8] = 1;
  }
  __syncthreads();
  constexpr int R = W2_ROWS / 8;
  uint32_t v[R][2];
  uint8_t sc[R][2];
  const bool use[2] = {nonzero[lane] != 0, nonzero[lane + 32] != 0};
  for (int r = 0; r < R; ++r) {
    const int row = rows + half + 8 * r;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(e + W1 + S1 + static_cast<size_t>(row) * (I / 2));
    const uint8_t* s = e + 2 * W1 + S1 + static_cast<size_t>(row) * (I / 32);
    for (int k = 0; k < 2; ++k) {
      const int i = c * (CHUNK / 8) + lane + 32 * k;
      v[r][k] = use[k] ? w[i] : 0u;
      sc[r][k] = s[i / 4];
    }
  }
  for (int r = 0; r < R; ++r) {
    float acc[JOB_TOKENS] = {};
    for (int j = n; j < JOB_TOKENS; ++j) acc[j] = 0.f;
    for (int k = 0; k < 2; ++k) {
      if (!use[k]) continue;
      const int local = lane + 32 * k;
      float wq[8];
      for (int q = 0; q < 8; ++q) wq[q] = E2M1[(v[r][k] >> (4 * q)) & 15];
      const float f = scale_of(sc[r][k]);
      for (int j = 0; j < JOB_TOKENS; ++j)
        if (j < n) {
          const float4 a = *reinterpret_cast<const float4*>(&hs[j][8 * local]);
          const float4 b = *reinterpret_cast<const float4*>(&hs[j][8 * local + 4]);
          acc[j] += f * (wq[0] * a.x + wq[1] * a.y + wq[2] * a.z + wq[3] * a.w + wq[4] * b.x + wq[5] * b.y +
                         wq[6] * b.z + wq[7] * b.w);
        }
    }
    for (int j = 0; j < n; ++j) {
      const float d = sum32(acc[j]);
      if (lane == 0)
        part[((static_cast<size_t>(blockIdx.y) * (I / CHUNK) + c) * JOB_TOKENS + j) * H + rows + half + 8 * r] = d;
    }
  }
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
  std::vector<uint8_t> staged(EXPERT_BYTES);
  constexpr size_t PART[4] = {W1, S1, W1, S1};
  for (int i = 0; i < slots; ++i) {
    const Index& e = index[i];
    auto it = files.find(e.path);
    if (it == files.end()) {
      const int f = open(e.path.c_str(), O_RDONLY);
      struct stat st {};
      if (f < 0 || fstat(f, &st)) { perror(e.path.c_str()); return 1; }
      auto* p = static_cast<const uint8_t*>(mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, f, 0));
      close(f);
      it = files.emplace(e.path, std::make_pair(p, static_cast<size_t>(st.st_size))).first;
    }
    size_t at = 0;
    for (int p = 0; p < 4; ++p) {
      std::memcpy(staged.data() + at, it->second.first + e.offset[p], PART[p]);
      at += PART[p];
    }
    CK(hipMemcpy(arena + i * EXPERT_BYTES, staged.data(), EXPERT_BYTES, hipMemcpyHostToDevice));
  }
  for (auto& [path, m] : files) munmap(const_cast<uint8_t*>(m.first), m.second);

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
      k_w2<<<dim3(H / W2_ROWS * (I / CHUNK), count), 256, 0, st>>>(arena, jobs, h, part);
      k_sum<<<(tokens * H + 255) / 256, 256, 0, st>>>(jobs, count, part, y, tokens);
      if (profile) CK(hipEventRecord(ev[2], st));
    }
    CK(hipMemcpyAsync(seg->y, y, sizeof(float) * tokens * H, hipMemcpyDeviceToHost, st));
    CK(hipStreamSynchronize(st));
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
