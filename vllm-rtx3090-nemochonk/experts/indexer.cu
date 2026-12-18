// The sparse-attention indexer of Mistral 5 Nano (agx_indexer.py): the scores of decode steps, and an exact top-k.
// All kernels have sizes that do not depend on the data, so they can be captured in CUDA graphs.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int PAGE = 64, DIM = 128, HEADS = 4, MAX_ROWS = 4;
constexpr int CHUNK = 4096, THREADS = 256, PER_THREAD = CHUNK / THREADS, BINS = 2048;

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
// that one thread walks down the parts and then the bins of one part (not all 2048 bins one by one).
__global__ void find_kernel(int* __restrict__ bins, const int* __restrict__ lens, int topk, Row* __restrict__ rows,
                            int pass) {
  __shared__ int suffix[BINS];
  __shared__ int parts[THREADS];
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
  if (t == 0) {
    int above = pass ? rows[r].above : 0, p = THREADS - 1;
    for (; p > 0 && above + parts[p] < topk; --p) above += parts[p];
    int i = (p + 1) * per - 1;
    for (; i > 0 && above + suffix[i] < topk; --i) above += suffix[i];
    rows[r].above = above;
    rows[r].prefix = pass ? rows[r].prefix << (pass == 1 ? 11 : 10) | i : i;
  }
}

// Scores above the threshold and equal to it in each chunk
__global__ void count_kernel(const float* __restrict__ scores, size_t width, const int* __restrict__ lens, int topk,
                             const Row* __restrict__ rows, int* __restrict__ counts) {
  const int row = blockIdx.y, t = threadIdx.x, start = blockIdx.x * CHUNK, len = lens[row];
  if (len <= topk) return;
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

__global__ void prefix_kernel(int* counts, int chunks) {  // exclusive sums over the chunks of a row
  if (threadIdx.x > 1) return;
  int* c = counts + 2 * static_cast<size_t>(blockIdx.x) * chunks + threadIdx.x;
  int sum = 0;
  for (int i = 0; i < chunks; ++i) { const int v = c[2 * i]; c[2 * i] = sum; sum += v; }
}

// The positions, ordered: those above the threshold, then those equal to it until there are k.
__global__ void emit_kernel(const float* __restrict__ scores, size_t width, const int* __restrict__ lens, int topk,
                            const Row* __restrict__ rows, const int* __restrict__ counts, int* __restrict__ out,
                            size_t out_stride) {
  __shared__ int sums[2][THREADS + 1];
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
  const int from = start + t * PER_THREAD, to = min(from + PER_THREAD, len);
  unsigned above = 0, equal = 0;
  for (int i = from; i < to; ++i) {
    const unsigned k = key_of(s[i]);
    above |= static_cast<unsigned>(k > threshold) << (i - from);
    equal |= static_cast<unsigned>(k == threshold) << (i - from);
  }
  sums[0][t] = __popc(above);
  sums[1][t] = __popc(equal);
  __syncthreads();
  if (t < 2) {
    int sum = 0;
    for (int i = 0; i < THREADS; ++i) { const int v = sums[t][i]; sums[t][i] = sum; sum += v; }
  }
  __syncthreads();
  const int* c = counts + 2 * (static_cast<size_t>(row) * gridDim.x + blockIdx.x);
  int a = c[0] + sums[0][t], e = rows[row].above + c[1] + sums[1][t];
  for (int i = from; i < to; ++i) {
    if (above >> (i - from) & 1) o[a++] = i;
    if (equal >> (i - from) & 1) { if (e < topk) o[e] = i; ++e; }
  }
}

}  // namespace

extern "C" {

// Bytes of the workspace of nemo_topk
size_t nemo_topk_bytes(int rows, int width) {
  return static_cast<size_t>(rows) * (sizeof(Row) + BINS * 4 + 8 * static_cast<size_t>((width + CHUNK - 1) / CHUNK));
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
// are no more than topk.
int nemo_topk(const void* scores, int rows, int width, const void* lens, int topk, void* out, size_t out_stride,
              void* workspace, void* stream) {
  const auto st = static_cast<cudaStream_t>(stream);
  const auto* s = static_cast<const float*>(scores);
  const auto* l = static_cast<const int*>(lens);
  auto* state = static_cast<Row*>(workspace);
  auto* bins = reinterpret_cast<int*>(state + rows);
  int* counts = bins + static_cast<size_t>(rows) * BINS;
  const int chunks = (width + CHUNK - 1) / CHUNK;
  const dim3 grid(chunks, rows);
  if (width > topk) {
    clear_kernel<<<min(rows * BINS / THREADS, 1024), THREADS, 0, st>>>(bins, rows * BINS);
    for (int pass = 0; pass < 3; ++pass) {
      histogram_kernel<<<grid, THREADS, 0, st>>>(s, width, l, topk, state, bins, pass);
      find_kernel<<<rows, THREADS, 0, st>>>(bins, l, topk, state, pass);
    }
    count_kernel<<<grid, THREADS, 0, st>>>(s, width, l, topk, state, counts);
    prefix_kernel<<<rows, 2, 0, st>>>(counts, chunks);
  }
  emit_kernel<<<grid, THREADS, 0, st>>>(s, width, l, topk, state, counts, static_cast<int*>(out), out_stride);
  return cudaGetLastError();
}
}
