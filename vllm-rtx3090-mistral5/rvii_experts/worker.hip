// The Radeon VII's expert worker of Mistral 5 Nano (see README.md): some experts of each MoE block in its 16 GB of HBM2,
// computed for the CPU expert server (../../vllm-mistral5/experts/server.cpp) over the segment of ../../vllm-mistral5/experts/rvii.h.
//
//   worker --max-per-block               print how many experts per block fit in the free VRAM
//   worker INDEX                         load the experts of INDEX (from rvii_prepare.py) and serve
//
// An expert is kept in the layout of the RAM (../../vllm-mistral5/experts/layout.h): w1 [4096][384] MXFP4 (the even input in the low nibble),
// s1 [4096][24] E8M0 scales, and w2 [4096][384], s2 [128][768] transposed.
//
// A request of a decode step takes one launch of one kernel (kernels.hip) without the HIP runtime (Launcher below), as the
// runtime's copies and launches took most of its time before. The blocks of prompt chunks (../../vllm-mistral5/experts/rvii_prompt.h) take
// milliseconds: Prompt below, with the kernels of prompt.h.
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <immintrin.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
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
#include "prompt.h"
#include "request.h"
#include "rvii.h"
#include "rvii_prompt.h"

using namespace nemo_rvii;
using nemo_request::EXPERT_BYTES, nemo_request::Request, nemo_request::S1, nemo_request::W1;

#define CK(x)                                                                              \
  do {                                                                                     \
    hipError_t e_ = (x);                                                                   \
    if (e_ != hipSuccess) {                                                                \
      std::fprintf(stderr, "rvii: %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(1);                                                                        \
    }                                                                                      \
  }                                                                                        \
  while (0)

#define HK(x)                                                                              \
  do {                                                                                     \
    hsa_status_t e_ = (x);                                                                 \
    if (e_ != HSA_STATUS_SUCCESS) {                                                        \
      const char* text_ = "unknown error";                                                 \
      hsa_status_string(e_, &text_);                                                       \
      std::fprintf(stderr, "rvii: %s at %s:%d\n", text_, __FILE__, __LINE__);              \
      std::exit(1);                                                                        \
    }                                                                                      \
  }                                                                                        \
  while (0)

#ifndef __HIP_DEVICE_COMPILE__
// The code object of kernels.hip
asm(".pushsection .rodata\n.balign 4096\nnemo_kernels:\n.incbin \"kernels.hsaco\"\nnemo_kernels_end:\n.popsection");
#endif
extern "C" const uint8_t nemo_kernels[], nemo_kernels_end[];

namespace {

constexpr size_t RESERVE = 500ull << 20;  // VRAM for the HIP runtime and the buffers (103 MB for prompts)

// Launches the kernels from its own HSA queues. The CPU writes the request straight into the VRAM (the whole of it is in the
// CPU's address space with "Above 4G decoding"), then one AQL packet; the kernel writes y and then a flag, which the CPU
// polls, to the host's memory.
//
// The GPU has 4 compute pipes, each of which launches from one of its queues at a time: behind the long kernels of a
// neighbour (the embedding pair) on the same pipe, a request takes ~300 us longer, also with a high queue priority. The
// driver puts queues on the pipes in turn, so there is one queue per pipe here, and the worker goes to another one when the
// requests take too long.
class Launcher {
 public:
  // y: where the kernels write, as the GPU sees it
  Launcher(const uint8_t* arena, float* y) {
    HK(hsa_init());  // counted: the HIP runtime has done it too
    hsa_iterate_agents(
        [](hsa_agent_t agent, void* out) {
          hsa_device_type_t type;
          hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
          if (type != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
          *static_cast<hsa_agent_t*>(out) = agent;
          return HSA_STATUS_INFO_BREAK;
        },
        &gpu_);
    int visible = 0;
    CK(hipDeviceGetAttribute(&visible, hipDeviceAttributeIsLargeBar, 0));
    if (std::getenv("RVII_HOST_REQUESTS")) visible = 0;
    uint8_t* arguments = nullptr;
    if (visible) {
      CK(hipExtMallocWithFlags(reinterpret_cast<void**>(&request_), sizeof(Request), hipDeviceMallocFinegrained));
      CK(hipExtMallocWithFlags(reinterpret_cast<void**>(&arguments), 4096, hipDeviceMallocFinegrained));
      hsa_amd_hdp_flush_t flush;
      HK(hsa_agent_get_info(gpu_, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_HDP_FLUSH), &flush));
      flush_ = flush.HDP_MEM_FLUSH_CNTL;
    } else {
      std::fprintf(stderr, "rvii: the CPU does not see the whole VRAM (Above 4G decoding or resizable BAR off in the "
                   "firmware?): the requests stay in the RAM, which is slower\n");
      CK(hipHostMalloc(&request_, sizeof(Request), hipHostMallocCoherent));
      CK(hipHostMalloc(&arguments, 4096, hipHostMallocCoherent));
    }
    uint32_t table[256];
    const float e2m1[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    for (int i = 0; i < 256; ++i)
      table[i] = _cvtss_sh(e2m1[i & 15], 0) | static_cast<uint32_t>(_cvtss_sh(e2m1[i >> 4], 0)) << 16;
    std::memcpy(request_->table, table, sizeof(table));

    long long* sums;
    int* finished;
    CK(hipMalloc(&sums, sizeof(*sums) * MAX_TOKENS * LATENT));
    CK(hipMemset(sums, 0, sizeof(*sums) * MAX_TOKENS * LATENT));
    CK(hipMalloc(&finished, 64));
    CK(hipMemset(finished, 0, 64));
    CK(hipHostMalloc(&flag_, 64, hipHostMallocCoherent));
    *flag_ = 0;

    hsa_code_object_reader_t reader;
    hsa_executable_t program;
    HK(hsa_code_object_reader_create_from_memory(nemo_kernels, nemo_kernels_end - nemo_kernels, &reader));
    HK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &program));
    HK(hsa_executable_load_agent_code_object(program, gpu_, reader, nullptr, nullptr));
    HK(hsa_executable_freeze(program, nullptr));
    const struct {
      const uint8_t* arena;
      const Request* request;
      long long* sums;
      int* finished;
      float* y;
      uint64_t* flag;
    } values{arena, request_, sums, finished, y, flag_};
    small_ = kernel(program, "experts128.kd", 128, sizeof(values));
    large_ = kernel(program, "experts256.kd", 256, sizeof(values));
    std::memcpy(arguments, &values, sizeof(values));
    arguments_ = arguments;
    visible_to_gpu();

    for (Queue& q : queues_)
      HK(hsa_queue_create(
          gpu_, 64, HSA_QUEUE_TYPE_SINGLE,
          [](hsa_status_t status, hsa_queue_t*, void*) {
            const char* text = "unknown error";
            hsa_status_string(status, &text);
            std::fprintf(stderr, "rvii: a queue has failed: %s\n", text);
            std::_Exit(1);  // restarted by Docker; the CPU computes the experts meanwhile
          },
          nullptr, 0, 0, &q.queue));
  }

  // Compute a request, and return when y is complete
  void run(const Job* jobs, int count, const float* x, int tokens) {
    nemo_request::Pair pairs[nemo_request::MAX_PAIRS];
    int n = 0;
    for (int i = 0; i < count; ++i)
      for (int k = 0; k < jobs[i].n; ++k) pairs[n++] = {jobs[i].slot, jobs[i].token[k], jobs[i].weight[k]};
    const Kernel& kernel = n < LARGE_FROM ? small_ : large_;
    const int32_t head[2] = {n * (nemo_request::NEURONS / kernel.neurons), tokens};
    ++number_;
    std::memcpy(&request_->groups, head, sizeof(head));
    std::memcpy(&request_->number, &number_, sizeof(number_));
    std::memcpy(request_->pair, pairs, sizeof(pairs[0]) * n);
    for (int t = 0; t < tokens; ++t) write_input(request_->x[t], x + t * LATENT);
    visible_to_gpu();

    const auto start = std::chrono::steady_clock::now();
    hsa_queue_t* queue = queues_[current_].queue;
    const uint64_t at = hsa_queue_add_write_index_relaxed(queue, 1);
    auto* packet = static_cast<hsa_kernel_dispatch_packet_t*>(queue->base_address) + at % queue->size;
    packet->workgroup_size_x = GROUP;
    packet->workgroup_size_y = packet->workgroup_size_z = 1;
    packet->grid_size_x = head[0] * GROUP;
    packet->grid_size_y = packet->grid_size_z = 1;
    packet->private_segment_size = kernel.scratch;
    packet->group_segment_size = kernel.lds;
    packet->kernel_object = kernel.object;
    packet->kernarg_address = const_cast<void*>(arguments_);
    packet->completion_signal = {0};
    // The system scope invalidates the L2 cache, which sees neither the CPU's writes of the request nor the copies of new
    // experts (with the agent scope, the kernels got old requests). It costs ~1 us.
    const uint16_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE | 1 << HSA_PACKET_HEADER_BARRIER |
                            HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE |
                            HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE;
    __atomic_store_n(reinterpret_cast<uint32_t*>(packet), header | 1u << 16, __ATOMIC_RELEASE);  // 1 dimension
    hsa_signal_store_screlease(queue->doorbell_signal, at);

    for (uint64_t spins = 1; __atomic_load_n(flag_, __ATOMIC_ACQUIRE) != number_; ++spins) {
      _mm_pause();
      if (spins % 4096 == 0 && std::chrono::steady_clock::now() - start > std::chrono::seconds(5)) {
        std::fprintf(stderr, "rvii: no answer from the GPU\n");
        std::_Exit(1);
      }
    }
    choose_queue(std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - start).count(), n);
  }

  long queue_changes() const { return queue_changes_; }

 private:
  struct Queue {
    hsa_queue_t* queue = nullptr;
    float waits = 0;  // the mean time that its latest requests waited, in us
  };

  // Leave the present queue if its requests wait. A request of n pairs takes ~30 + 4 n us on an idle GPU, and up to twice as
  // long next to a neighbour's kernels on another pipe.
  void choose_queue(float us, int n) {
    for (Queue& q : queues_) q.waits *= 1 - 1.f / 1024;  // the others get another chance after some time
    float& waits = queues_[current_].waits;
    waits += (std::clamp(us - 2 * (30.f + 4 * n), 0.f, 400.f) - waits) / 8;  // one long wait alone changes nothing
    if (waits < 60) return;
    const auto best = std::min_element(std::begin(queues_), std::end(queues_),
                                       [](const Queue& a, const Queue& b) { return a.waits < b.waits; });
    const int next = static_cast<int>(best - std::begin(queues_));
    queue_changes_ += next != current_;
    current_ = next;
  }

  struct Kernel {
    uint64_t object;
    uint32_t lds, scratch;
    int neurons;  // per workgroup
  };
  static constexpr int GROUP = 192, LARGE_FROM = 8;

  Kernel kernel(hsa_executable_t program, const char* name, int neurons, size_t arguments) {
    hsa_executable_symbol_t symbol;
    HK(hsa_executable_get_symbol_by_name(program, name, &gpu_, &symbol));
    Kernel k{};
    uint32_t bytes = 0;
    HK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &k.object));
    HK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &k.lds));
    HK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &k.scratch));
    HK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &bytes));
    if (bytes != arguments) {  // e.g. hidden arguments of the compiler, which nothing would fill in
      std::fprintf(stderr, "rvii: %s has %u bytes of arguments instead of %zu\n", name, bytes, arguments);
      std::exit(1);
    }
    k.neurons = neurons;
    return k;
  }

  // A token's x in FP16, in the order of the kernels (BIT_WORDS of request.h)
  static void write_input(uint16_t* to, const float* x) {
    alignas(32) uint16_t h[LATENT], out[LATENT];
    for (int i = 0; i < LATENT; i += 8)
      _mm_store_si128(reinterpret_cast<__m128i*>(h + i), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), 0));
    std::memcpy(out, h, sizeof(h));
    for (int b = 0; b < LATENT; b += 32)
      for (int i = b; i < b + 8 * nemo_request::BIT_WORDS; i += 8)
        for (int k = 0; k < 4; ++k) {
          out[i + 2 * k] = h[i + k];
          out[i + 2 * k + 1] = h[i + k + 4];
        }
    std::memcpy(to, out, sizeof(out));
  }

  // The CPU's writes to the VRAM are combined and buffered on the way
  void visible_to_gpu() const {
    _mm_sfence();
    if (flush_) *static_cast<volatile uint32_t*>(flush_) = 1;
  }

  hsa_agent_t gpu_{};
  Queue queues_[4];  // one per pipe
  int current_ = 0;
  long queue_changes_ = 0;
  Kernel small_{}, large_{};
  Request* request_ = nullptr;
  const void* arguments_ = nullptr;
  uint64_t *flag_ = nullptr, number_ = 0;
  uint32_t* flush_ = nullptr;
};

// A segment in /dev/shm, mapped into the GPU's address space
template <typename T>
T* open_segment(const char* name) {
  const int fd = shm_open(name, O_CREAT | O_RDWR, 0666);
  if (fd < 0 || ftruncate(fd, sizeof(T)) != 0) { perror("rvii: shm"); std::exit(1); }
  void* p = mmap(nullptr, sizeof(T), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) { perror("rvii: mmap"); std::exit(1); }
  CK(hipHostRegister(p, sizeof(T), hipHostRegisterMapped));
  return static_cast<T*>(p);
}

// Computes the experts of prompt chunks: the batches of one block at a time
class Prompt {
 public:
  // worker: the number of this start; ready: whether to serve at all (RVII_PROMPT=0: only decode steps)
  Prompt(const uint8_t* arena, int worker, bool ready) : arena_(arena), seg_(open_segment<nemo_prompt::Segment>(nemo_prompt::SHM_NAME)) {
    __atomic_store_n(&seg_->ready, 0, __ATOMIC_RELEASE);
    if (!ready) return;
    constexpr size_t ROWS = nemo_prompt::MAX_TOKENS + 1;  // the last one: zeros, for the empty places of the batches
    CK(hipHostGetDevicePointer(reinterpret_cast<void**>(&y_), seg_->y, 0));
    CK(hipMalloc(&x_, ROWS * sizeof(seg_->x[0])));
    CK(hipMemset(x_, 0, ROWS * sizeof(seg_->x[0])));
    CK(hipMalloc(&total_, ROWS * nemo_prompt::LATENT * sizeof(*total_)));
    CK(hipMemset(total_, 0, ROWS * nemo_prompt::LATENT * sizeof(*total_)));
    CK(hipMalloc(&slot_, sizeof(seg_->slot)));
    CK(hipMalloc(&token_, sizeof(seg_->token)));
    CK(hipMalloc(&weight_, sizeof(seg_->weight)));
    CK(hipMalloc(&packed_, GROUP * sizeof(uint32_t) * nemo_prompt::STEPS * nemo_prompt::BATCH * 4));
    CK(hipMalloc(&activations_, GROUP * sizeof(uint16_t) * nemo_request::NEURONS * nemo_prompt::BATCH));
    CK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
    seg_->magic = nemo_prompt::MAGIC;
    seg_->version = nemo_prompt::VERSION;
    seg_->worker = worker;
    seen_ = __atomic_load_n(&seg_->number, __ATOMIC_ACQUIRE);
    __atomic_store_n(&seg_->ready, 1, __ATOMIC_RELEASE);
  }

  // Compute the next block, if there is one. Returns whether there was.
  bool serve() {
    const uint64_t number = __atomic_load_n(&seg_->number, __ATOMIC_ACQUIRE);
    if (!y_ || number == seen_) return false;  // y_: null if it does not serve
    seen_ = number;
    seg_->start_ns = now();
    const int tokens = seg_->tokens, batches = seg_->batches;
    if (tokens > 0 && tokens <= nemo_prompt::MAX_TOKENS && batches >= 0 && batches <= nemo_prompt::MAX_BATCHES)
      run(tokens, batches);
    seg_->done_ns = now();
    __atomic_store_n(&seg_->done, number, __ATOMIC_RELEASE);
    return true;
  }

 private:
  static constexpr int GROUP = 256;  // batches per launch: 40 MB of VRAM for their inputs and activations

  static uint64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  template <typename T>
  void copy(T* to, const void* from, size_t bytes) {
    CK(hipMemcpyAsync(to, from, bytes, hipMemcpyHostToDevice, stream_));
  }

  void run(int tokens, int batches) {
    using namespace nemo_prompt;
    copy(x_, seg_->x, tokens * sizeof(seg_->x[0]));
    copy(slot_, seg_->slot, batches * sizeof(seg_->slot[0]));
    copy(token_, seg_->token, batches * sizeof(seg_->token[0]));
    copy(weight_, seg_->weight, batches * sizeof(seg_->weight[0]));
    for (int at = 0; at < batches; at += GROUP) {
      const int n = std::min(GROUP, batches - at);
      pack<<<2 * n, 192, 0, stream_>>>(x_, token_ + at * BATCH, packed_);
      first<<<FIRST * n, 64, 0, stream_>>>(arena_, slot_ + at, packed_, activations_);
      second<<<SECOND * n, 64, 0, stream_>>>(arena_, slot_ + at, token_ + at * BATCH, weight_ + at * BATCH, activations_,
                                             total_);
    }
    finish<<<3 * tokens, nemo_prompt::LATENT / 3, 0, stream_>>>(total_, y_);
    CK(hipStreamSynchronize(stream_));
  }

  const uint8_t* arena_;
  nemo_prompt::Segment* seg_;
  float* y_ = nullptr;
  uint16_t* x_ = nullptr;
  long long* total_ = nullptr;
  int32_t *slot_ = nullptr, *token_ = nullptr;
  float* weight_ = nullptr;
  uint32_t *packed_ = nullptr, *activations_ = nullptr;
  hipStream_t stream_{};
  uint64_t seen_ = 0;
};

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

  auto* seg = open_segment<Segment>(SHM_NAME);
  __atomic_store_n(&seg->ready, 0, __ATOMIC_RELEASE);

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

  float* y;  // the GPU's address of the segment's y
  CK(hipHostGetDevicePointer(reinterpret_cast<void**>(&y), seg->y, 0));
  Launcher launcher(arena, y);
  const char* prompts = std::getenv("RVII_PROMPT");
  // This start's number: the CPU server reads the table of the slots again when it changes
  const int number = static_cast<int>(
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count() &
      0x7fffffff);
  Prompt prompt(arena, number, !prompts || std::strcmp(prompts, "0") != 0);

  seg->magic = MAGIC;
  seg->version = VERSION;
  seg->slots = slots;
  seg->worker = number;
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
  long served = 0, sent = 0, chunks = 0;
  double busy = 0, chunk_time = 0;
  auto last = std::chrono::steady_clock::now();
  for (;;) {
    const uint64_t n = __atomic_load_n(&seg->req_number, __ATOMIC_ACQUIRE);
    if (n == seen) {
      const auto t0 = std::chrono::steady_clock::now();
      if (prompt.serve()) {
        last = std::chrono::steady_clock::now();
        chunk_time += std::chrono::duration<double>(last - t0).count();
        if (every && ++chunks % 100 == 0) {
          std::fprintf(stderr, "rvii: %.1f ms per block of a prompt chunk\n", chunk_time / 100 * 1e3);
          chunk_time = 0;
        }
        continue;
      }
      // Spin while requests come; sleep when idle for 50 ms, so that an idle worker takes no core.
      if (std::chrono::steady_clock::now() - last > std::chrono::milliseconds(50))
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      continue;
    }
    seen = n;
    const auto t0 = std::chrono::steady_clock::now();
    const int tokens = seg->tokens, count = seg->jobs;
    if (count) launcher.run(seg->job, count, &seg->x[0][0], tokens);
    else std::memset(seg->y, 0, sizeof(float) * tokens * LATENT);
    seg->done_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    __atomic_store_n(&seg->resp_number, n, __ATOMIC_RELEASE);
    last = std::chrono::steady_clock::now();
    busy += std::chrono::duration<double>(last - t0).count();
    sent += count;
    if (every && ++served % every == 0) {
      std::fprintf(stderr, "rvii: %.0f us per request, %.1f jobs, %ld changes of the queue\n", busy / every * 1e6,
                   static_cast<double>(sent) / every, launcher.queue_changes());
      busy = sent = 0;
    }
  }
}
