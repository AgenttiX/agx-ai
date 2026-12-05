// agx-ai patch: an FP16 GEMM on the CUDA cores for GPUs whose cuBLAS FP16/FP32 GEMMs are slow (e.g. the T550,
// TU117: cuBLAS 0.37 TFLOPS in FP16 and 0.48 in FP32, while its CUDA cores sustain 3.2 TFLOPS of FP32 FMAs).
//
// y[M, N] = x[M, K] w[N, K]^T (+ bias[N]): FP16 inputs and output, FP32 products and sums. Both operands are
// K-contiguous (activations and nn.Linear weights). Tiles of 128 x 128 outputs per block of 256 threads, 16 values of
// K per step: each thread loads 8 consecutive FP16 values of x and of w per step (one 16-byte load each), stores them
// as FP32 transposed into shared memory, and computes 8 x 8 outputs (rows ty * 4 + {0..3} and 64 + ty * 4 + {0..3},
// columns likewise), so that its shared-memory reads are float4 without bank conflicts. The next step's loads are
// issued before the current step's FMAs (two shared-memory buffers, one barrier per step). K must be a multiple of 8.

#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace {

constexpr int BM = 128, BN = 128, BK = 16, THREADS = 256;

__device__ __forceinline__ void load8(const half* __restrict__ p, bool ok, float (&v)[8]) {
  if (ok) {
    const int4 raw = __ldg(reinterpret_cast<const int4*>(p));
    const half2* h = reinterpret_cast<const half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f = __half22float2(h[i]);
      v[2 * i] = f.x;
      v[2 * i + 1] = f.y;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = 0.0f;
  }
}

__global__ void __launch_bounds__(THREADS, 1)
    gemm_kernel(const half* __restrict__ x, const half* __restrict__ w, const half* __restrict__ bias,
                half* __restrict__ y, int M, int N, int K) {
  __shared__ __align__(16) float As[2][BK][BM];
  __shared__ __align__(16) float Bs[2][BK][BN];
  const int tid = threadIdx.x;
  const int tx = tid % 16, ty = tid / 16;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

  // This thread's loads: row lr of the tile, values lk..lk+7 of the step.
  const int lr = tid / 2, lk = (tid % 2) * 8;
  const int am = m0 + lr, bn = n0 + lr;
  const half* ap = x + (int64_t)min(am, M - 1) * K + lk;
  const half* bp = w + (int64_t)min(bn, N - 1) * K + lk;

  float acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;

  float ra[8], rb[8];
  const int steps = (K + BK - 1) / BK;
  load8(ap, am < M && lk < K, ra);
  load8(bp, bn < N && lk < K, rb);
#pragma unroll
  for (int i = 0; i < 8; i++) {
    As[0][lk + i][lr] = ra[i];
    Bs[0][lk + i][lr] = rb[i];
  }
  __syncthreads();

  for (int s = 0; s < steps; s++) {
    const int cur = s & 1;
    const int kn = (s + 1) * BK + lk;
    const bool more = s + 1 < steps;
    if (more) {
      load8(ap + (s + 1) * BK, am < M && kn < K, ra);
      load8(bp + (s + 1) * BK, bn < N && kn < K, rb);
    }
#pragma unroll
    for (int k = 0; k < BK; k++) {
      float a[8], b[8];
      *reinterpret_cast<float4*>(a) = *reinterpret_cast<const float4*>(&As[cur][k][ty * 4]);
      *reinterpret_cast<float4*>(a + 4) = *reinterpret_cast<const float4*>(&As[cur][k][64 + ty * 4]);
      *reinterpret_cast<float4*>(b) = *reinterpret_cast<const float4*>(&Bs[cur][k][tx * 4]);
      *reinterpret_cast<float4*>(b + 4) = *reinterpret_cast<const float4*>(&Bs[cur][k][64 + tx * 4]);
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    if (more) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        As[cur ^ 1][lk + i][lr] = ra[i];
        Bs[cur ^ 1][lk + i][lr] = rb[i];
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int m = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
    if (m >= M) continue;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int n = n0 + h * 64 + tx * 4;
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = acc[i][4 * h + j] + (bias != nullptr && n + j < N ? __half2float(bias[n + j]) : 0.0f);
      half* yp = y + (int64_t)m * N + n;
      if (n + 3 < N && N % 4 == 0) {
        const half2 lo = __floats2half2_rn(v[0], v[1]), hi = __floats2half2_rn(v[2], v[3]);
        *reinterpret_cast<half2*>(yp) = lo;
        *reinterpret_cast<half2*>(yp + 2) = hi;
      } else {
#pragma unroll
        for (int j = 0; j < 4; j++)
          if (n + j < N) yp[j] = __float2half_rn(v[j]);
      }
    }
  }
}

}  // namespace

torch::Tensor cc_gemm(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kHalf && w.scalar_type() == torch::kHalf, "FP16 tensors");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "x [M, K], w [N, K]");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "contiguous tensors");
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(K % 8 == 0, "K must be a multiple of 8");
  const half* bp = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->scalar_type() == torch::kHalf && bias->is_contiguous() && bias->numel() == N, "bias [N] FP16");
    bp = reinterpret_cast<const half*>(bias->data_ptr());
  }
  auto y = torch::empty({M, N}, x.options());
  if (M == 0) return y;
  const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  gemm_kernel<<<grid, THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(x.data_ptr()), reinterpret_cast<const half*>(w.data_ptr()), bp,
      reinterpret_cast<half*>(y.data_ptr()), M, N, K);
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("cc_gemm", &cc_gemm, "FP16 GEMM on the CUDA cores (FP32 sums)"); }
