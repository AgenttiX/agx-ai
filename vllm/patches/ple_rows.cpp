// agx-ai patch: rows of Qwen4's PLE n-gram table read from its checkpoint files (ple_rows.py next to this file).
//
// The disk offload of vLLM (engram-config disk_offload) reads each step's rows with one buffered preadv per row from
// Python: on the T550 4.5 ms per decode step (16 rows) and 1.0 s per prefill chunk of ~2k tokens (~30k rows), and
// every missing row reads ahead 128 KiB into the page cache. Here the rows are looked up in a direct-mapped cache in
// RAM first, and the missing ones are read with direct I/O (O_DIRECT: one or two sectors per row, no page cache) from
// a few threads at once.
//
// With an AsyncStage (VLLM_PLE_ASYNC_TOKENS), the rows of each step (up to that many tokens) are read by a thread of
// its own while the GPU computes the layers before the PLE layer: a kernel of ple_rows_gpu.cu posts the step's ids to a
// mailbox in mapped pinned memory, the thread reads their rows into mapped pinned buffers, and a kernel before the
// PLE layer waits for them and copies them to the GPU. So a decode step needs no stream sync on the host for its rows,
// and the whole step fits in a CUDA graph.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <memory>
#include <mutex>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

// The alignment of direct I/O (offsets, lengths and buffers): the logical block size of the device. 512 at first;
// 4096 after a read fails with EINVAL.
std::atomic<int64_t> g_align{512};

// Read row_bytes bytes at offset of fd into dst through the aligned buffer buf (of 2 * 4096 + row_bytes bytes).
void read_row(int fd, int64_t offset, int64_t row_bytes, uint8_t* buf, uint8_t* dst, bool direct) {
  if (!direct) {
    int64_t done = 0;
    while (done < row_bytes) {
      const ssize_t n = pread(fd, dst + done, row_bytes - done, offset + done);
      if (n <= 0) throw std::runtime_error("short read of the PLE table: " + std::string(strerror(errno)));
      done += n;
    }
    return;
  }
  for (;;) {
    const int64_t align = g_align.load();
    const int64_t base = offset - offset % align;
    const int64_t length = (offset + row_bytes - base + align - 1) / align * align;
    const ssize_t n = pread(fd, buf, length, base);
    if (n < 0 && errno == EINVAL && align < 4096) {
      g_align.store(4096);
      continue;
    }
    // At the end of the file, the read is shorter than the sectors.
    if (n < offset - base + row_bytes) {
      throw std::runtime_error("short direct read of the PLE table at " + std::to_string(offset) + ": " +
                               std::string(n < 0 ? strerror(errno) : "end of file"));
    }
    std::memcpy(dst, buf + (offset - base), row_bytes);
    return;
  }
}

// A plane of the table: its files (fds, bases: per checkpoint shard of shard_size rows, the file and the byte offset
// of its first row; num_rows rows in all) and a direct-mapped cache of rows (cache: uint8 [slots, row_bytes], tags:
// int64 [slots], -1 for empty; slot = id % slots; no cache with slots = 0). The mutex serializes the reads of the
// host (prefill chunks) and of an AsyncStage's thread (decode steps), which share the cache.
struct Table {
  torch::Tensor fds, bases, cache, tags;  // kept alive here
  int64_t shard_size = 0, num_rows = 0, row_bytes = 0, slots = 0;
  bool direct = true;
  std::mutex mutex;
};
std::vector<std::unique_ptr<Table>> g_tables;

// The rows id[0..n) (any order, repeats allowed) of table t into o (n rows of t.row_bytes). Each distinct missing row
// is read once, from at least rows_per_thread rows per thread on up to `threads` threads. Returns the number of rows
// read from the files. release_gil: for calls from Python.
int64_t read_rows_core(Table& t, const int64_t* id, int64_t n, uint8_t* o, int64_t threads, int64_t rows_per_thread,
                       bool release_gil) {
  const int64_t row_bytes = t.row_bytes, slots = t.slots, shard_size = t.shard_size;
  const int64_t* fd = t.fds.data_ptr<int64_t>();
  const int64_t* base = t.bases.data_ptr<int64_t>();
  const int64_t shards = t.fds.numel();
  for (int64_t i = 0; i < n; ++i) {
    TORCH_CHECK(id[i] >= 0 && id[i] < t.num_rows && id[i] / shard_size < shards, "PLE row ", id[i], " out of range");
  }
  std::optional<py::gil_scoped_release> no_gil;
  if (release_gil) no_gil.emplace();
  std::lock_guard<std::mutex> lock(t.mutex);
  uint8_t* c = slots ? t.cache.data_ptr<uint8_t>() : nullptr;
  int64_t* tag = slots ? t.tags.data_ptr<int64_t>() : nullptr;

  std::vector<int64_t> missing;
  for (int64_t i = 0; i < n; ++i) {
    if (slots && tag[id[i] % slots] == id[i]) {
      std::memcpy(o + i * row_bytes, c + (id[i] % slots) * row_bytes, row_bytes);
    } else {
      missing.push_back(i);
    }
  }
  if (missing.empty()) return 0;
  // The distinct missing rows (miss: the first index of each), and the other indices of the same rows (copies).
  std::sort(missing.begin(), missing.end(),
            [&](int64_t a, int64_t b) { return id[a] < id[b] || (id[a] == id[b] && a < b); });
  std::vector<int64_t> miss;
  std::vector<std::pair<int64_t, int64_t>> copies;  // (index, index of the same row in miss)
  for (int64_t i : missing) {
    if (!miss.empty() && id[miss.back()] == id[i]) {
      copies.emplace_back(i, miss.back());
    } else {
      miss.push_back(i);
    }
  }
  const int64_t m = static_cast<int64_t>(miss.size());

  auto work = [&](int64_t lo, int64_t hi) {
    void* buf = nullptr;
    if (posix_memalign(&buf, 4096, 2 * 4096 + row_bytes) != 0) throw std::bad_alloc();
    try {
      for (int64_t k = lo; k < hi; ++k) {
        const int64_t i = miss[k];
        const int64_t s = id[i] / shard_size;
        read_row(static_cast<int>(fd[s]), base[s] + (id[i] - s * shard_size) * row_bytes, row_bytes,
                 static_cast<uint8_t*>(buf), o + i * row_bytes, t.direct);
      }
    } catch (...) {
      free(buf);
      throw;
    }
    free(buf);
  };
  // At least rows_per_thread rows per thread: a decode step's 16 rows on 4 threads (1.35 ms on the T550's SSD, 2.9 ms
  // serially, 1.6 ms on 16 threads), a prefill chunk's ~20k on up to `threads`.
  const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(threads, (m + rows_per_thread - 1) / rows_per_thread));
  if (nt == 1) {
    work(0, m);
  } else {
    // The threads wait for the device most of the time, so they sleep instead of taking CPU from vLLM's threads.
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors(nt);
    const int64_t per = (m + nt - 1) / nt;
    for (int64_t j = 0; j < nt; ++j) {
      pool.emplace_back([&, j] {
        try {
          work(j * per, std::min(m, (j + 1) * per));
        } catch (...) {
          errors[j] = std::current_exception();
        }
      });
    }
    for (auto& th : pool) th.join();
    for (auto& e : errors) {
      if (e) std::rethrow_exception(e);
    }
  }
  for (const auto& [i, j] : copies) std::memcpy(o + i * row_bytes, o + j * row_bytes, row_bytes);
  // Into the cache after the reads, serially: two missing rows may share a slot.
  if (slots) {
    for (int64_t i : miss) {
      const int64_t s = id[i] % slots;
      std::memcpy(c + s * row_bytes, o + i * row_bytes, row_bytes);
      tag[s] = id[i];
    }
  }
  return m;
}

// The mailbox of an AsyncStage (mapped pinned memory): the GPU raises `posted` to its sequence number after writing
// `n` ids, the thread raises `done` to the same number after writing their rows (ple_rows_gpu.cu).
struct StageMailbox {
  volatile unsigned int posted;
  volatile unsigned int done;
  volatile unsigned int n;
};

struct AsyncStage {
  std::vector<Table*> planes;
  int64_t max_ids = 0;
  StageMailbox* mb = nullptr;
  int64_t* hids = nullptr;      // mapped pinned [max_ids]
  std::vector<uint8_t*> hrows;  // mapped pinned [max_ids, row_bytes] per plane
  unsigned int* seq = nullptr;  // GPU: the sequence number of the last post, and of the last rows seen (ple_rows_gpu.cu)
  int64_t threads = 1, rows_per_thread = 4, poll_us = 100;
};
std::vector<std::unique_ptr<AsyncStage>> g_stages;

// The thread of an AsyncStage: polls `posted` every poll_us (the GPU needs the rows a few layers later, and spinning
// would take power from the CPU's MoE threads), reads the rows and raises `done`. An error ends the process, as the
// GPU would otherwise wait for the rows forever.
void stage_thread(AsyncStage* st) {
  unsigned int seen = 0;
  while (true) {
    const unsigned int s = st->mb->posted;
    if (s == seen) {
      std::this_thread::sleep_for(std::chrono::microseconds(st->poll_us));
      continue;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const int64_t n = st->mb->n;
    try {
      TORCH_CHECK(n >= 0 && n <= st->max_ids, "PLE async stage: ", n, " ids for ", st->max_ids);
      for (size_t p = 0; p < st->planes.size(); ++p) {
        read_rows_core(*st->planes[p], st->hids, n, st->hrows[p], st->threads, st->rows_per_thread, false);
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "PLE async stage: %s\n", e.what());
      std::fflush(stderr);
      std::abort();
    }
    std::atomic_thread_fence(std::memory_order_release);
    st->mb->done = s;
    seen = s;
  }
}

AsyncStage& stage_of(int64_t stage) {
  TORCH_CHECK(stage >= 0 && stage < static_cast<int64_t>(g_stages.size()), "PLE async stage ", stage, " unknown");
  return *g_stages[stage];
}

}  // namespace

// ple_rows_gpu.cu
void ple_post_launch(const int64_t* ids, int64_t* hids, int n, unsigned int* mb, unsigned int* seq, cudaStream_t st);
void ple_wait_launch(uint8_t* const* out, const uint8_t* const* hrows, const int* bytes, int planes, unsigned int* mb,
                     unsigned int* seq, cudaStream_t st);

// Registers a plane of the table (see Table) and returns its handle.
int64_t add_table(torch::Tensor fds, torch::Tensor bases, int64_t shard_size, int64_t num_rows, int64_t row_bytes,
                  torch::Tensor cache, torch::Tensor tags, bool direct) {
  TORCH_CHECK(fds.dtype() == torch::kInt64 && bases.dtype() == torch::kInt64 && fds.numel() == bases.numel() &&
              fds.is_contiguous() && bases.is_contiguous() && fds.device().is_cpu() && bases.device().is_cpu());
  const int64_t slots = tags.numel();
  TORCH_CHECK(slots == 0 || (cache.dtype() == torch::kUInt8 && cache.is_contiguous() && cache.size(0) == slots &&
                             cache.size(1) == row_bytes && tags.dtype() == torch::kInt64 && tags.is_contiguous()));
  auto t = std::make_unique<Table>();
  t->fds = fds, t->bases = bases, t->cache = cache, t->tags = tags;
  t->shard_size = shard_size, t->num_rows = num_rows, t->row_bytes = row_bytes, t->slots = slots, t->direct = direct;
  g_tables.push_back(std::move(t));
  return static_cast<int64_t>(g_tables.size()) - 1;
}

// ids: int64 [n] row numbers (any order, repeats allowed); out: uint8 [>= n, row_bytes]. The GIL is released only for
// the reads of more than gil_rows rows (a prefill chunk): vLLM's engine runs other Python threads, and getting the GIL
// back after a short call took longer than the call (a decode step's rows: 3.3 instead of 1.35 ms). Returns the
// number of rows read from the files.
int64_t read_rows(int64_t table, torch::Tensor ids, torch::Tensor out, int64_t threads, int64_t rows_per_thread,
                  int64_t gil_rows) {
  TORCH_CHECK(table >= 0 && table < static_cast<int64_t>(g_tables.size()), "PLE table ", table, " unknown");
  Table& t = *g_tables[table];
  TORCH_CHECK(ids.dtype() == torch::kInt64 && ids.is_contiguous() && ids.device().is_cpu());
  TORCH_CHECK(out.dtype() == torch::kUInt8 && out.dim() == 2 && out.is_contiguous() && out.size(0) >= ids.numel() &&
              out.size(1) == t.row_bytes);
  return read_rows_core(t, ids.data_ptr<int64_t>(), ids.numel(), out.data_ptr<uint8_t>(), threads, rows_per_thread,
                        ids.numel() > gil_rows);
}

// An AsyncStage for planes of the table (handles of add_table) and up to max_ids ids per step; returns its handle.
int64_t add_stage(std::vector<int64_t> tables, int64_t max_ids, int64_t threads, int64_t rows_per_thread,
                  int64_t poll_us) {
  TORCH_CHECK(!tables.empty() && tables.size() <= 4 && max_ids > 0);
  auto st = std::make_unique<AsyncStage>();
  st->max_ids = max_ids, st->threads = threads, st->rows_per_thread = rows_per_thread, st->poll_us = poll_us;
  auto host = [](size_t bytes) {
    bytes = std::max<size_t>(bytes, 64);
    void* p = nullptr;
    TORCH_CHECK(cudaHostAlloc(&p, bytes, cudaHostAllocMapped) == cudaSuccess, "PLE async stage: cudaHostAlloc failed");
    std::memset(p, 0, bytes);
    return p;
  };
  st->mb = static_cast<StageMailbox*>(host(sizeof(StageMailbox)));
  st->hids = static_cast<int64_t*>(host(max_ids * sizeof(int64_t)));
  for (int64_t h : tables) {
    TORCH_CHECK(h >= 0 && h < static_cast<int64_t>(g_tables.size()), "PLE table ", h, " unknown");
    Table* t = g_tables[h].get();
    TORCH_CHECK(t->row_bytes % 16 == 0, "PLE async stage: rows of a multiple of 16 bytes");
    st->planes.push_back(t);
    st->hrows.push_back(static_cast<uint8_t*>(host(max_ids * t->row_bytes)));
  }
  TORCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&st->seq), 2 * sizeof(unsigned int)) == cudaSuccess);
  TORCH_CHECK(cudaMemset(st->seq, 0, 2 * sizeof(unsigned int)) == cudaSuccess);
  AsyncStage* raw = st.get();
  g_stages.push_back(std::move(st));
  std::thread([raw] { stage_thread(raw); }).detach();
  return static_cast<int64_t>(g_stages.size()) - 1;
}

// On the current stream: post the ids (CUDA int64, contiguous, at most max_ids) to the stage's thread.
void stage_post(int64_t stage, torch::Tensor ids) {
  AsyncStage& st = stage_of(stage);
  TORCH_CHECK(ids.is_cuda() && ids.dtype() == torch::kInt64 && ids.is_contiguous() && ids.numel() <= st.max_ids);
  ple_post_launch(ids.data_ptr<int64_t>(), st.hids, static_cast<int>(ids.numel()),
                  const_cast<unsigned int*>(&st.mb->posted), st.seq, c10::cuda::getCurrentCUDAStream());
}

// On the current stream: wait for the rows of the last post and copy them into outs (per plane: CUDA uint8,
// contiguous, the rows of the posted ids in order).
void stage_wait(int64_t stage, std::vector<torch::Tensor> outs) {
  AsyncStage& st = stage_of(stage);
  TORCH_CHECK(outs.size() == st.planes.size());
  uint8_t* out[4];
  const uint8_t* src[4];
  int bytes[4];
  for (size_t p = 0; p < outs.size(); ++p) {
    TORCH_CHECK(outs[p].is_cuda() && outs[p].dtype() == torch::kUInt8 && outs[p].is_contiguous() &&
                outs[p].numel() % 16 == 0 && outs[p].numel() <= st.max_ids * st.planes[p]->row_bytes);
    out[p] = outs[p].data_ptr<uint8_t>();
    src[p] = st.hrows[p];
    bytes[p] = static_cast<int>(outs[p].numel());
  }
  ple_wait_launch(out, src, bytes, static_cast<int>(outs.size()), const_cast<unsigned int*>(&st.mb->posted), st.seq,
                  c10::cuda::getCurrentCUDAStream());
}

int64_t open_direct(const std::string& path) {
  const int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
  return fd < 0 ? -errno : fd;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("add_table", &add_table, "Register a plane of the PLE table (see Table); returns its handle");
  m.def("read_rows", &read_rows, "Rows of a plane of the PLE table: from the cache, else read from the files");
  m.def("add_stage", &add_stage, "An AsyncStage for planes of the table; returns its handle");
  m.def("stage_post", &stage_post, "Post a step's ids (CUDA) to an AsyncStage on the current stream");
  m.def("stage_wait", &stage_wait, "Wait for the rows of the last post and copy them (CUDA) on the current stream");
  m.def("open_direct", &open_direct, "open(path, O_RDONLY | O_DIRECT): the fd, or -errno");
}
