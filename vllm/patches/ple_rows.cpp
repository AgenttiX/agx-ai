// agx-ai patch: rows of Qwen4's PLE n-gram table read from its checkpoint files (ple_rows.py next to this file).
//
// The disk offload of vLLM (engram-config disk_offload) reads each step's rows with one buffered preadv per row from
// Python: on the T550 4.5 ms per decode step (16 rows) and 1.0 s per prefill chunk of ~2k tokens (~30k rows), and
// every missing row reads ahead 128 KiB into the page cache. Here the rows are looked up in a direct-mapped cache in
// RAM first, and the missing ones are read with direct I/O (O_DIRECT: one or two sectors per row, no page cache) from
// a few threads at once.
#include <torch/extension.h>

#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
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

}  // namespace

// ids: int64 [n] row numbers of the table (any order, repeats allowed); fds, bases: int64 [S] per checkpoint shard of shard_size rows
// (its file and the byte offset of its first row), num_rows rows in all; out: uint8 [n, row_bytes]; cache: uint8 [slots, row_bytes] and
// tags: int64 [slots] (-1: empty), a direct-mapped cache of rows (slot = id % slots), or empty tensors for none.
// Each distinct missing row is read once. The GIL is released only for the reads of more than gil_rows rows (a
// prefill chunk): vLLM's engine runs other Python threads, and getting the GIL back after a short call took longer
// than the call (a decode step's rows: 3.3 instead of 1.35 ms). Returns the number of rows read from the files.
int64_t read_rows(torch::Tensor ids, torch::Tensor fds, torch::Tensor bases, int64_t shard_size, int64_t num_rows,
                  torch::Tensor out,
                  torch::Tensor cache, torch::Tensor tags, bool direct, int64_t threads, int64_t rows_per_thread,
                  int64_t gil_rows) {
  TORCH_CHECK(ids.dtype() == torch::kInt64 && ids.is_contiguous() && ids.device().is_cpu());
  TORCH_CHECK(fds.dtype() == torch::kInt64 && bases.dtype() == torch::kInt64 && fds.numel() == bases.numel());
  TORCH_CHECK(out.dtype() == torch::kUInt8 && out.dim() == 2 && out.is_contiguous() && out.size(0) >= ids.numel());
  const int64_t n = ids.numel();
  const int64_t row_bytes = out.size(1);
  const int64_t slots = tags.numel();
  TORCH_CHECK(slots == 0 || (cache.dtype() == torch::kUInt8 && cache.is_contiguous() && cache.size(0) == slots &&
                             cache.size(1) == row_bytes && tags.dtype() == torch::kInt64 && tags.is_contiguous()));
  const int64_t* id = ids.data_ptr<int64_t>();
  const int64_t* fd = fds.data_ptr<int64_t>();
  const int64_t* base = bases.data_ptr<int64_t>();
  const int64_t shards = fds.numel();
  uint8_t* o = out.data_ptr<uint8_t>();
  uint8_t* c = slots ? cache.data_ptr<uint8_t>() : nullptr;
  int64_t* tag = slots ? tags.data_ptr<int64_t>() : nullptr;

  std::vector<int64_t> missing;
  for (int64_t i = 0; i < n; ++i) {
    TORCH_CHECK(id[i] >= 0 && id[i] < num_rows && id[i] / shard_size < shards, "PLE row ", id[i], " out of range");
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
                 static_cast<uint8_t*>(buf), o + i * row_bytes, direct);
      }
    } catch (...) {
      free(buf);
      throw;
    }
    free(buf);
  };
  // At least rows_per_thread rows per thread: a decode step's 16 rows on 4 threads (1.35 ms on the T550's SSD, 2.9 ms
  // serially, 1.6 ms on 16 threads), a prefill chunk's ~20k on up to `threads`.
  const int64_t t = std::max<int64_t>(1, std::min<int64_t>(threads, (m + rows_per_thread - 1) / rows_per_thread));
  std::optional<py::gil_scoped_release> no_gil;
  if (m > gil_rows) no_gil.emplace();
  if (t == 1) {
    work(0, m);
  } else {
    // The threads wait for the device most of the time, so they sleep instead of taking CPU from vLLM's threads.
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors(t);
    const int64_t per = (m + t - 1) / t;
    for (int64_t j = 0; j < t; ++j) {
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
  no_gil.reset();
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

int64_t open_direct(const std::string& path) {
  const int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
  return fd < 0 ? -errno : fd;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("read_rows", &read_rows, "Rows of the PLE table: from the cache, else read from the files (see above)");
  m.def("open_direct", &open_direct, "open(path, O_RDONLY | O_DIRECT): the fd, or -errno");
}
