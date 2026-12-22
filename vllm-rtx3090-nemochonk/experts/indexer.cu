// The sparse-attention indexer of Mistral 5 Nano (agx_indexer.py): the scores of decode steps, and an exact top-k.
// All kernels have sizes that do not depend on the data, so they can be captured in CUDA graphs.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int PAGE = 64, DIM = 128, HEADS = 4, MAX_ROWS = 4;
constexpr int CHUNK = 4096, THREADS = 256, PER_THREAD = CHUNK / THREADS, BINS = 2048;
// Rows of at least GATHER_WIDTH scores keep the positions of the first pass's threshold bin (up to CANDIDATES of them),
// so that the second and third passes read only those: 3 reads of all scores instead of 5. A row with more falls back to
// reading all scores in those passes; the selection is the same either way.
constexpr int GATHER_WIDTH = 131072, CANDIDATES = 32768;

// scores[r * n + j][p] = sum_h w[h] * relu(q[h] . k[p]) for the n tokens of request r and the positions of its pages.
// A page of the cache is [64][128] int8 and 64 FP32 scales.
__global__ void score_kernel(const __nv_bfloat16* __restrict__ q, const float* __restrict__ w,
                             const signed char* __restrict__ cache, size_t page_stride, const int* __restrict__ pages,
                             size_t pages_stride, const int* __restrict__ lens, int n, float* __restrict__ scores,
                             size_t width) {
  __shared__ float qs[MAX_ROWS][HEADS][DIM];
  __shared__ int ks[PAGE][DIM / 4 + 1];  // + 1: thread p reads row p, without bank conflicts
  const int page = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  if (page * PAGE >= lens[r * n + n - 1]) return;  // the last token sees the most positions
  const signed char* k = cache + static_cast<size_t>(pages[r * pages_stride + page]) * page_stride;
  for (int i = t; i < PAGE * DIM / 4; i += THREADS) ks[i / (DIM / 4)][i % (DIM / 4)] = reinterpret_cast<const int*>(k)[i];
  const __nv_bfloat16* qr = q + static_cast<size_t>(r) * n * HEADS * DIM;
  for (int i = t; i < n * HEADS * DIM; i += THREADS) (&qs[0][0][0])[i] = __bfloat162float(qr[i]);
  __syncthreads();
  const int p = t % PAGE, j = t / PAGE;
  if (j >= n) return;
  const float scale = reinterpret_cast<const float*>(k + PAGE * DIM)[p];
  float sum = 0.f;
  for (int h = 0; h < HEADS; ++h) {
    float dot = 0.f;
    for (int d = 0; d < DIM / 4; ++d) {
      const int v = ks[p][d];
      dot += qs[j][h][4 * d] * static_cast<signed char>(v) + qs[j][h][4 * d + 1] * static_cast<signed char>(v >> 8) +
             qs[j][h][4 * d + 2] * static_cast<signed char>(v >> 16) + qs[j][h][4 * d + 3] * static_cast<float>(v >> 24);
    }
    sum += w[(r * n + j) * HEADS + h] * fmaxf(dot * scale, 0.f);
  }
  scores[static_cast<size_t>(r * n + j) * width + page * PAGE + p] = sum;
}

// Floats as unsigned integers in the same order
__device__ unsigned key_of(float f) {
  const unsigned b = __float_as_uint(f);
  return b & 0x80000000u ? ~b : b | 0x80000000u;
}

// The state of the selection of a row: the key of the k-th largest score is found 11, 11 and 10 bits at a time.
struct Row {
  unsigned prefix;  // the bits found so far
  int above;        // scores with a larger key than all keys with this prefix
  int candidates;   // positions in the first pass's threshold bin (gather_kernel)
};

__device__ int bin_of(unsigned key, unsigned prefix, int pass) {
  if (pass == 0) return key >> 21;
  if (pass == 1) return key >> 21 == prefix ? (key >> 10) & 2047 : -1;
  return key >> 10 == prefix ? key & 1023 : -1;
}

__global__ void histogram_kernel(const float* __restrict__ scores, size_t width, const int* __restrict__ lens, int topk,
                                 const Row* __restrict__ rows, int* __restrict__ bins, int pass) {
  __shared__ int local[BINS];
  const int row = blockIdx.y, t = threadIdx.x, start = blockIdx.x * CHUNK, len = lens[row];
  if (start >= len || len <= topk) return;
  for (int i = t; i < BINS; i += THREADS) local[i] = 0;
  __syncthreads();
  const unsigned prefix = pass ? rows[row].prefix : 0;
  const float* s = scores + row * width;
  for (int i = start + t; i < start + CHUNK && i < len; i += THREADS) {
    const int b = bin_of(key_of(s[i]), prefix, pass);
    if (b >= 0) atomicAdd(&local[b], 1);
  }
  __syncthreads();
  for (int i = t; i < BINS; i += THREADS)
    if (local[i]) atomicAdd(&bins[static_cast<size_t>(row) * BINS + i], local[i]);
}

__global__ void clear_kernel(int* bins, int n) {
  for (int i = blockIdx.x * THREADS + threadIdx.x; i < n; i += gridDim.x * THREADS) bins[i] = 0;
}

// The bin with the k-th largest score. Clears the bins for the next pass. The bins are summed in THREADS parts first, so
// that one thread walks down the groups of 16 parts, the parts and then the bins of one part (not all 2048 bins).
__global__ void find_kernel(int* __restrict__ bins, const int* __restrict__ lens, int topk, Row* __restrict__ rows,
                            int pass) {
  __shared__ int suffix[BINS];
  __shared__ int parts[THREADS];
  __shared__ int groups[THREADS / 16];
  const int r = blockIdx.x, t = threadIdx.x;
  if (lens[r] <= topk) return;
  int* b = bins + static_cast<size_t>(r) * BINS;
  for (int i = t; i < BINS; i += THREADS) { suffix[i] = b[i]; b[i] = 0; }
  __syncthreads();
  const int n = pass == 2 ? 1024 : BINS, per = n / THREADS;
  int sum = 0;
  for (int k = 0; k < per; ++k) sum += suffix[t * per + k];
  parts[t] = sum;
  __syncthreads();
  if (t < THREADS / 16) {
    int group = 0;
    for (int k = 0; k < 16; ++k) group += parts[t * 16 + k];
    groups[t] = group;
  }
  __syncthreads();
  if (t == 0) {
    int above = pass ? rows[r].above : 0, g = THREADS / 16 - 1;
    for (; g > 0 && above + groups[g] < topk; --g) above += groups[g];
    int p = 16 * g + 15;
    for (; p > 0 && above + parts[p] < topk; --p) above += parts[p];
    int i = (p + 1) * per - 1;
    for (; i > 0 && above + suffix[i] < topk; --i) above += suffix[i];
    rows[r].above = above;
    rows[r].prefix = pass ? rows[r].prefix << (pass == 1 ? 11 : 10) | i : i;
    if (pass == 0) rows[r].candidates = 0;
  }
}

// After the first pass: per chunk, the scores above the threshold bin (counts[0], and counts[1] = 0), and the positions
// in the bin (cand, in no particular order; counted beyond the capacity, which then marks the row as overflowing)
__global__ void gather_kernel(const float* __restrict__ scores, size_t width, const int* __restrict__ lens, int topk,
                              Row* __restrict__ rows, int* __restrict__ counts, int* __restrict__ cand) {
  const int row = blockIdx.y, t = threadIdx.x, start = blockIdx.x * CHUNK, len = lens[row];
  if (len <= topk) return;
  __shared__ int sum;
  if (t == 0) sum = 0;
  __syncthreads();
  const unsigned bin = rows[row].prefix;
  const float* s = scores + row * width;
  int* c = cand + static_cast<size_t>(row) * CANDIDATES;
  int above = 0;
  for (int base = start; base < start + CHUNK && base < len; base += THREADS) {
    const int i = base + t;
    const unsigned b = i < len ? key_of(s[i]) >> 21 : 0;
    above += i < len && b > bin;
    const bool in = i < len && b == bin;
    const unsigned mask = __ballot_sync(0xffffffffu, in);  // one atomic per warp
    if (mask) {
      const int lane = t & 31, leader = __ffs(mask) - 1;
      int at = 0;
      if (lane == leader) at = atomicAdd(&rows[row].candidates, __popc(mask));
      at = __shfl_sync(0xffffffffu, at, leader) + __popc(mask & ((1u << lane) - 1));
      if (in && at < CANDIDATES) c[at] = i;
    }
  }
  if (above) atomicAdd(&sum, above);
  __syncthreads();
  if (t == 0) {
    int* out = counts + 2 * (static_cast<size_t>(row) * gridDim.x + blockIdx.x);
    out[0] = sum;
    out[1] = 0;
  }
}

// With the largest score of each tile of PER_THREAD positions (from the kernel that computes the scores of a prompt
// chunk), the passes over all scores skip most of them. The k-th largest of the tiles' maxima is at most the k-th largest
// score, as each tile has at least one score as large as its maximum. So only tiles with a maximum in the bin of that
// bound or above can have selected scores: at 1M positions ~4 % of them. In these kernels, each thread has one tile.

// The first pass's bins of the tiles' maxima. find_kernel then sets the bound (Row.prefix).
__global__ void tile_bound_kernel(const float* __restrict__ maxima, size_t tiles, const int* __restrict__ lens, int topk,
                                  int* __restrict__ bins) {
  __shared__ int local[BINS];
  const int row = blockIdx.y, t = threadIdx.x, start = blockIdx.x * CHUNK, len = lens[row];
  const int used = (len + PER_THREAD - 1) / PER_THREAD;
  if (start >= used || len <= topk) return;
  for (int i = t; i < BINS; i += THREADS) local[i] = 0;
  __syncthreads();
  const float* m = maxima + row * tiles;
  for (int i = start + t; i < start + CHUNK && i < used; i += THREADS) atomicAdd(&local[key_of(m[i]) >> 21], 1);
  __syncthreads();
  for (int i = t; i < BINS; i += THREADS)
    if (local[i]) atomicAdd(&bins[static_cast<size_t>(row) * BINS + i], local[i]);
}

// histogram_kernel's first pass over the tiles that reach the bound
__global__ void tile_histogram_kernel(const float* __restrict__ scores, size_t width, const float* __restrict__ maxima,
                                      const int* __restrict__ lens, int topk, const Row* __restrict__ rows,
                                      int* __restrict__ bins) {
  __shared__ int local[BINS];
  const int row = blockIdx.y, t = threadIdx.x, start = blockIdx.x * CHUNK, len = lens[row], from = start + t * PER_THREAD;
  if (start >= len || len <= topk) return;
  for (int i = t; i < BINS; i += THREADS) local[i] = 0;
  __syncthreads();
  if (from < len && key_of(maxima[row * (width / PER_THREAD) + from / PER_THREAD]) >> 21 >= rows[row].prefix) {
    const float* s = scores + row * width;
    for (int i = from; i < from + PER_THREAD && i < len; ++i) atomicAdd(&local[key_of(s[i]) >> 21], 1);
  }
  __syncthreads();
  for (int i = t; i < BINS; i += THREADS)
    if (local[i]) atomicAdd(&bins[static_cast<size_t>(row) * BINS + i], local[i]);
}

// gather_kernel over the tiles that reach the threshold bin
__global__ void tile_gather_kernel(const float* __restrict__ scores, size_t width, const float* __restrict__ maxima,
                                   const int* __restrict__ lens, int topk, Row* __restrict__ rows,
                                   int* __restrict__ counts, int* __restrict__ cand) {
  const int row = blockIdx.y, t = threadIdx.x, start = blockIdx.x * CHUNK, len = lens[row], from = start + t * PER_THREAD;
  if (len <= topk) return;
  __shared__ int sum;
  if (t == 0) sum = 0;
  __syncthreads();
  const unsigned bin = rows[row].prefix;
  const float* s = scores + row * width;
  int* c = cand + static_cast<size_t>(row) * CANDIDATES;
  unsigned above = 0, in = 0;  // bit j: position from + j
  if (from < len && key_of(maxima[row * (width / PER_THREAD) + from / PER_THREAD]) >> 21 >= bin)
    for (int j = 0; j < PER_THREAD && from + j < len; ++j) {
      const unsigned b = key_of(s[from + j]) >> 21;
      above |= static_cast<unsigned>(b > bin) << j;
      in |= static_cast<unsigned>(b == bin) << j;
    }
  if (in) {
    int at = atomicAdd(&rows[row].candidates, __popc(in));
    for (; in; in &= in - 1, ++at)
      if (at < CANDIDATES) c[at] = from + __ffs(in) - 1;
  }
  if (above) atomicAdd(&sum, __popc(above));
  __syncthreads();
  if (t == 0) {
    int* out = counts + 2 * (static_cast<size_t>(row) * gridDim.x + blockIdx.x);
    out[0] = sum;
    out[1] = 0;
  }
}

// The second and third passes over the candidates (block x: candidates x * CHUNK ...), or over all scores of an
// overflowing row (block x: chunk x)
__global__ void candidate_histogram_kernel(const float* __restrict__ scores, size_t width, const int* __restrict__ lens,
                                           int topk, const Row* __restrict__ rows, int* __restrict__ bins,
                                           const int* __restrict__ cand, int pass) {
  __shared__ int local[BINS];
  const int row = blockIdx.y, t = threadIdx.x, len = lens[row], n = rows[row].candidates;
  if (len <= topk) return;
  const bool all = n > CANDIDATES;
  const int start = blockIdx.x * CHUNK, end = min(start + CHUNK, all ? len : n);
  if (start >= end) return;
  for (int i = t; i < BINS; i += THREADS) local[i] = 0;
  __syncthreads();
  const unsigned prefix = rows[row].prefix;
  const float* s = scores + row * width;
  const int* c = cand + static_cast<size_t>(row) * CANDIDATES;
  for (int i = start + t; i < end; i += THREADS) {
    const int b = bin_of(key_of(s[all ? i : c[i]]), prefix, pass);
    if (b >= 0) atomicAdd(&local[b], 1);
  }
  __syncthreads();
  for (int i = t; i < BINS; i += THREADS)
    if (local[i]) atomicAdd(&bins[static_cast<size_t>(row) * BINS + i], local[i]);
}

// The candidates above and equal to the threshold, added to their chunks' counts (rows that did not overflow)
__global__ void candidate_count_kernel(const float* __restrict__ scores, size_t width, const int* __restrict__ lens,
                                       int topk, const Row* __restrict__ rows, int* __restrict__ counts,
                                       const int* __restrict__ cand, int chunks) {
  const int row = blockIdx.y, n = rows[row].candidates;
  if (lens[row] <= topk || n > CANDIDATES) return;
  const unsigned threshold = rows[row].prefix;
  const float* s = scores + row * width;
  const int* c = cand + static_cast<size_t>(row) * CANDIDATES;
  int* out = counts + 2 * static_cast<size_t>(row) * chunks;
  for (int j = blockIdx.x * THREADS + threadIdx.x; j < n; j += gridDim.x * THREADS) {
    const int i = c[j];
    const unsigned k = key_of(s[i]);
    if (k > threshold) atomicAdd(&out[2 * (i / CHUNK)], 1);
    else if (k == threshold) atomicAdd(&out[2 * (i / CHUNK) + 1], 1);
  }
}

// Scores above the threshold and equal to it in each chunk
__global__ void count_kernel(const float* __restrict__ scores, size_t width, const int* __restrict__ lens, int topk,
                             const Row* __restrict__ rows, int* __restrict__ counts, bool gathered) {
  const int row = blockIdx.y, t = threadIdx.x, start = blockIdx.x * CHUNK, len = lens[row];
  if (len <= topk || (gathered && rows[row].candidates <= CANDIDATES)) return;  // gather_kernel counted
  int* c = counts + 2 * (static_cast<size_t>(row) * gridDim.x + blockIdx.x);
  __shared__ int sum[2];
  if (t == 0) sum[0] = sum[1] = 0;
  __syncthreads();
  const float* s = scores + row * width;
  int above = 0, equal = 0;
  for (int i = start + t; i < start + CHUNK && i < len; i += THREADS) {
    const unsigned k = key_of(s[i]);
    above += k > rows[row].prefix;
    equal += k == rows[row].prefix;
  }
  if (above) atomicAdd(&sum[0], above);
  if (equal) atomicAdd(&sum[1], equal);
  __syncthreads();
  if (t == 0) { c[0] = sum[0]; c[1] = sum[1]; }
}

// Exclusive sums over the chunks of a row, in SEGMENTS segments per count (above, equal) at once
__global__ void prefix_kernel(int* counts, int chunks, const int* __restrict__ lens, int topk) {
  constexpr int SEGMENTS = THREADS / 2;
  __shared__ int sums[2][SEGMENTS];
  const int row = blockIdx.x, kind = threadIdx.x & 1, segment = threadIdx.x >> 1, len = lens[row];
  if (len <= topk) return;
  const int used = min(chunks, (len + CHUNK - 1) / CHUNK);  // the chunks after the row's length are not read
  int* c = counts + 2 * static_cast<size_t>(row) * chunks + kind;
  const int from = static_cast<long long>(used) * segment / SEGMENTS;
  const int to = static_cast<long long>(used) * (segment + 1) / SEGMENTS;
  int own = 0;
  for (int i = from; i < to; ++i) own += c[2 * i];
  sums[kind][segment] = own;
  __syncthreads();
  for (int step = 1; step < SEGMENTS; step *= 2) {  // inclusive sums of the segments (Hillis-Steele)
    const int v = segment >= step ? sums[kind][segment - step] : 0;
    __syncthreads();
    sums[kind][segment] += v;
    __syncthreads();
  }
  int sum = sums[kind][segment] - own;
  for (int i = from; i < to; ++i) { const int v = c[2 * i]; c[2 * i] = sum; sum += v; }
}

// The positions, ordered: those above the threshold, then those equal to it until there are k. With the tiles' maxima
// (or nullptr), the tiles below the threshold are not read.
__global__ void emit_kernel(const float* __restrict__ scores, size_t width, const float* __restrict__ maxima,
                            const int* __restrict__ lens, int topk, const Row* __restrict__ rows,
                            const int* __restrict__ counts, int* __restrict__ out, size_t out_stride) {
  __shared__ unsigned sums[THREADS];  // the scores above the threshold, and those equal to it in the high half
  const int row = blockIdx.y, t = threadIdx.x, start = blockIdx.x * CHUNK, len = lens[row];
  int* o = out + row * out_stride;
  if (len <= topk) {
    if (start < topk)
      for (int i = start + t; i < start + CHUNK && i < topk; i += THREADS) o[i] = i < len ? i : -1;
    return;
  }
  if (start >= len) return;
  const float* s = scores + row * width;
  const unsigned threshold = rows[row].prefix;
  const int from = start + t * PER_THREAD;
  int to = min(from + PER_THREAD, len);
  if (maxima && from < len && key_of(maxima[row * (width / PER_THREAD) + from / PER_THREAD]) < threshold) to = from;
  unsigned above = 0, equal = 0;
  for (int i = from; i < to; ++i) {
    const unsigned k = key_of(s[i]);
    above |= static_cast<unsigned>(k > threshold) << (i - from);
    equal |= static_cast<unsigned>(k == threshold) << (i - from);
  }
  const unsigned own = __popc(above) | __popc(equal) << 16;  // at most CHUNK each in a chunk
  sums[t] = own;
  __syncthreads();
  for (int step = 1; step < THREADS; step *= 2) {  // inclusive sums (Hillis-Steele)
    const unsigned v = t >= step ? sums[t - step] : 0;
    __syncthreads();
    sums[t] += v;
    __syncthreads();
  }
  const unsigned before = sums[t] - own;
  const int* c = counts + 2 * (static_cast<size_t>(row) * gridDim.x + blockIdx.x);
  int a = c[0] + (before & 0xffff), e = rows[row].above + c[1] + (before >> 16);
  for (int i = from; i < to; ++i) {
    if (above >> (i - from) & 1) o[a++] = i;
    if (equal >> (i - from) & 1) { if (e < topk) o[e] = i; ++e; }
  }
}

}  // namespace

extern "C" {

// Bytes of the workspace of nemo_topk
size_t nemo_topk_bytes(int rows, int width) {
  return static_cast<size_t>(rows) * (sizeof(Row) + BINS * 4 + 8 * static_cast<size_t>((width + CHUNK - 1) / CHUNK) +
                                      (width >= GATHER_WIDTH ? 4 * static_cast<size_t>(CANDIDATES) : 0));
}

int nemo_score(const void* q, const void* w, const void* cache, size_t page_stride, const void* pages,
               size_t pages_stride, const void* lens, int requests, int n, void* scores, int width, void* stream) {
  if (n > MAX_ROWS) return -1;
  score_kernel<<<dim3(width / PAGE, requests), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(q), static_cast<const float*>(w), static_cast<const signed char*>(cache),
      page_stride, static_cast<const int*>(pages), pages_stride, static_cast<const int*>(lens), n,
      static_cast<float*>(scores), width);
  return cudaGetLastError();
}

// The positions of the topk largest of the first lens[row] scores of each row, or 0..lens[row] - 1 and then -1 if there
// are no more than topk. maxima: the largest of the first lens[row] scores in each tile of PER_THREAD positions
// [rows, width / PER_THREAD] (-inf in tiles without any), or nullptr. The selection is the same with and without them.
int nemo_topk(const void* scores, int rows, int width, const void* maxima, const void* lens, int topk, void* out,
              size_t out_stride, void* workspace, void* stream) {
  const auto st = static_cast<cudaStream_t>(stream);
  const auto* s = static_cast<const float*>(scores);
  const auto* l = static_cast<const int*>(lens);
  const bool gather = width >= GATHER_WIDTH && width > topk;
  const auto* m = gather ? static_cast<const float*>(maxima) : nullptr;
  auto* state = static_cast<Row*>(workspace);
  auto* bins = reinterpret_cast<int*>(state + rows);
  int* counts = bins + static_cast<size_t>(rows) * BINS;
  const int chunks = (width + CHUNK - 1) / CHUNK;
  int* cand = counts + 2 * static_cast<size_t>(rows) * chunks;
  const dim3 grid(chunks, rows);
  if (gather) {  // chunks >= CANDIDATES / CHUNK: the grid covers the candidates
    clear_kernel<<<min(rows * BINS / THREADS, 1024), THREADS, 0, st>>>(bins, rows * BINS);
    if (m) {
      const int tiles = width / PER_THREAD;
      tile_bound_kernel<<<dim3((tiles + CHUNK - 1) / CHUNK, rows), THREADS, 0, st>>>(m, tiles, l, topk, bins);
      find_kernel<<<rows, THREADS, 0, st>>>(bins, l, topk, state, 0);
      tile_histogram_kernel<<<grid, THREADS, 0, st>>>(s, width, m, l, topk, state, bins);
    } else {
      histogram_kernel<<<grid, THREADS, 0, st>>>(s, width, l, topk, state, bins, 0);
    }
    find_kernel<<<rows, THREADS, 0, st>>>(bins, l, topk, state, 0);
    if (m) tile_gather_kernel<<<grid, THREADS, 0, st>>>(s, width, m, l, topk, state, counts, cand);
    else gather_kernel<<<grid, THREADS, 0, st>>>(s, width, l, topk, state, counts, cand);
    for (int pass = 1; pass < 3; ++pass) {
      candidate_histogram_kernel<<<grid, THREADS, 0, st>>>(s, width, l, topk, state, bins, cand, pass);
      find_kernel<<<rows, THREADS, 0, st>>>(bins, l, topk, state, pass);
    }
    count_kernel<<<grid, THREADS, 0, st>>>(s, width, l, topk, state, counts, true);
    candidate_count_kernel<<<dim3(CANDIDATES / THREADS, rows), THREADS, 0, st>>>(s, width, l, topk, state, counts, cand,
                                                                                  chunks);
    prefix_kernel<<<rows, THREADS, 0, st>>>(counts, chunks, l, topk);
  } else if (width > topk) {
    clear_kernel<<<min(rows * BINS / THREADS, 1024), THREADS, 0, st>>>(bins, rows * BINS);
    for (int pass = 0; pass < 3; ++pass) {
      histogram_kernel<<<grid, THREADS, 0, st>>>(s, width, l, topk, state, bins, pass);
      find_kernel<<<rows, THREADS, 0, st>>>(bins, l, topk, state, pass);
    }
    count_kernel<<<grid, THREADS, 0, st>>>(s, width, l, topk, state, counts, false);
    prefix_kernel<<<rows, THREADS, 0, st>>>(counts, chunks, l, topk);
  }
  emit_kernel<<<grid, THREADS, 0, st>>>(s, width, m, l, topk, state, counts, static_cast<int*>(out), out_stride);
  return cudaGetLastError();
}
}
