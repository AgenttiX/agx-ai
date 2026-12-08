// agx-ai patch: the Gated DeltaNet prefill of Qwen3.5/3.6 as a recurrence on CUDA cores (gdn_rec.py next to this file).
//
// FLA's chunked algorithm (chunk_gated_delta_rule) is built from tl.dot, which Triton lowers to FMA loops on GPUs
// without tensor cores (Pascal): ~18-36 GFLOPS on the MX150, ~100-200 tokens/s for the 30 Gated DeltaNet layers of
// Qwen3.6-35B-A3B. The recurrence itself is cheap (about 3 x K x V FMAs per token and head) and parallel over the heads
// and the value columns of the state, so this kernel runs it token by token:
//
//   S <- exp(g_t) S;   u = beta_t (v_t - S^T k_t);   S <- S + k_t u^T;   o_t = S^T q_t * scale
//
// with the state S [V, K] of a (sequence, head) in FP32 registers: each value column is split over 4 threads of 32
// keys, which combine their dot products with two warp shuffles. The decay is applied lazily: the registers hold
// S / c with c the product of the decays so far, so that a token costs 3 instead of 4 operations per state element;
// c is folded back into the registers when it falls below 1e-20. q and k are staged in shared memory per TT tokens
// (FP32, the slices padded against bank conflicts).
//
// Inputs (one batch of varlen sequences, like the FLA call of vLLM's GDN layer with use_qk_l2norm_in_kernel=False):
// q, k [T, Hg, K] fp16 (token stride given), v [T, HV, V] fp16 (token stride given), g [T, HV] fp32 (log decay),
// beta [T, HV] fp32, h0 [N, HV, V, K] fp32, cu_seqlens [N + 1] int32. Outputs: o [T, HV, V] fp16, ht [N, HV, V, K] fp32.
// Optionally also the state after the first ckpt_off[n] tokens of sequence n (0: none) into ckpt [N, HV, V, K] fp32:
// vLLM's internal prefill checkpoint of the prefix cache (mamba_cache_mode 'align'), which otherwise splits the
// prefill at that position.

// c10's stream and guard only: ATen/cuda/CUDAContext.h needs cuSPARSE's headers, which the vllm-openai image lacks.
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

namespace {

constexpr int K = 128;           // key head size
constexpr int V = 128;           // value head size
constexpr int SL = 32;           // keys per thread
constexpr int TPC = K / SL;      // threads per value column
constexpr int KP = SL + 4;       // padded stride of a slice in shared memory (floats)
constexpr float RENORM = 1e-20f;

template <int VB, int TT>
__global__ void __launch_bounds__(VB * TPC) gdn_rec_kernel(
    const half* __restrict__ q, const half* __restrict__ k, const half* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta, const float* __restrict__ h0,
    float* __restrict__ ht, half* __restrict__ o, const int* __restrict__ cu_seqlens,
    const int* __restrict__ ckpt_off, float* __restrict__ ckpt, int HV, int HG, long sq, long sk, long sv,
    float scale) {
  constexpr int NT = VB * TPC;
  __shared__ __align__(16) float s_q[TT][TPC * KP];
  __shared__ __align__(16) float s_k[TT][TPC * KP];
  __shared__ float s_v[TT][VB];
  __shared__ float s_g[TT];
  __shared__ float s_b[TT];

  const int n = blockIdx.y;
  const int hv = blockIdx.x / (V / VB);
  const int v0 = (blockIdx.x % (V / VB)) * VB;
  const int hk = hv / (HV / HG);
  const int tid = threadIdx.x;
  const int col = tid / TPC;
  const int sl = tid % TPC;
  const int bos = cu_seqlens[n];
  const int eos = cu_seqlens[n + 1];
  const int ckpt_end = ckpt_off != nullptr && ckpt_off[n] > 0 ? bos + ckpt_off[n] : -1;  // after token ckpt_end - 1

  float S[SL];
  const long state = ((static_cast<long>(n) * HV + hv) * V + v0 + col) * K + sl * SL;
#pragma unroll
  for (int i = 0; i < SL; i += 4) {
    const float4 x = *reinterpret_cast<const float4*>(h0 + state + i);
    S[i] = x.x; S[i + 1] = x.y; S[i + 2] = x.z; S[i + 3] = x.w;
  }
  float c = 1.f;

  for (int t0 = bos; t0 < eos; t0 += TT) {
    const int nt = min(TT, eos - t0);
    __syncthreads();
    for (int idx = tid; idx < TT * K / 2; idx += NT) {
      const int tt = idx / (K / 2);
      const int kk = (idx % (K / 2)) * 2;
      float2 qa = make_float2(0.f, 0.f), ka = make_float2(0.f, 0.f);
      if (tt < nt) {
        qa = __half22float2(*reinterpret_cast<const half2*>(q + (t0 + tt) * sq + hk * K + kk));
        ka = __half22float2(*reinterpret_cast<const half2*>(k + (t0 + tt) * sk + hk * K + kk));
      }
      const int off = (kk / SL) * KP + kk % SL;
      s_q[tt][off] = qa.x * scale;
      s_q[tt][off + 1] = qa.y * scale;
      s_k[tt][off] = ka.x;
      s_k[tt][off + 1] = ka.y;
    }
    for (int idx = tid; idx < TT * VB; idx += NT) {
      const int tt = idx / VB;
      const int cc = idx % VB;
      s_v[tt][cc] = tt < nt ? __half2float(v[(t0 + tt) * sv + hv * V + v0 + cc]) : 0.f;
    }
    if (tid < TT) {
      s_g[tid] = tid < nt ? g[static_cast<long>(t0 + tid) * HV + hv] : 0.f;
      s_b[tid] = tid < nt ? beta[static_cast<long>(t0 + tid) * HV + hv] : 0.f;
    }
    __syncthreads();

    for (int tt = 0; tt < nt; ++tt) {
      c *= __expf(s_g[tt]);
      if (c < RENORM) {  // the same for all threads of the block (one head)
#pragma unroll
        for (int i = 0; i < SL; ++i) S[i] *= c;
        c = 1.f;
      }
      const float* kp = &s_k[tt][sl * KP];
      const float* qp = &s_q[tt][sl * KP];
      float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
      for (int i = 0; i < SL; i += 4) {
        const float4 kv = *reinterpret_cast<const float4*>(kp + i);
        d0 = fmaf(S[i], kv.x, d0);
        d1 = fmaf(S[i + 1], kv.y, d1);
        d2 = fmaf(S[i + 2], kv.z, d2);
        d3 = fmaf(S[i + 3], kv.w, d3);
      }
      float d = (d0 + d1) + (d2 + d3);
      d += __shfl_xor_sync(0xffffffffu, d, 1);
      d += __shfl_xor_sync(0xffffffffu, d, 2);
      const float u = s_b[tt] * (s_v[tt][col] - c * d);
      const float uc = u / c;
      float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
      for (int i = 0; i < SL; i += 4) {
        const float4 kv = *reinterpret_cast<const float4*>(kp + i);
        const float4 qv = *reinterpret_cast<const float4*>(qp + i);
        S[i] = fmaf(kv.x, uc, S[i]);
        S[i + 1] = fmaf(kv.y, uc, S[i + 1]);
        S[i + 2] = fmaf(kv.z, uc, S[i + 2]);
        S[i + 3] = fmaf(kv.w, uc, S[i + 3]);
        o0 = fmaf(S[i], qv.x, o0);
        o1 = fmaf(S[i + 1], qv.y, o1);
        o2 = fmaf(S[i + 2], qv.z, o2);
        o3 = fmaf(S[i + 3], qv.w, o3);
      }
      float ov = (o0 + o1) + (o2 + o3);
      ov += __shfl_xor_sync(0xffffffffu, ov, 1);
      ov += __shfl_xor_sync(0xffffffffu, ov, 2);
      if (sl == 0) o[(static_cast<long>(t0 + tt) * HV + hv) * V + v0 + col] = __float2half(c * ov);
      if (t0 + tt + 1 == ckpt_end) {  // the same for all threads of the block
#pragma unroll
        for (int i = 0; i < SL; i += 4) {
          *reinterpret_cast<float4*>(ckpt + state + i) =
              make_float4(c * S[i], c * S[i + 1], c * S[i + 2], c * S[i + 3]);
        }
      }
    }
  }

#pragma unroll
  for (int i = 0; i < SL; i += 4) {
    *reinterpret_cast<float4*>(ht + state + i) = make_float4(c * S[i], c * S[i + 1], c * S[i + 2], c * S[i + 3]);
  }
}

}  // namespace

// o [T, HV, V] fp16 and ht [N, HV, V, K] fp32 are written, and ckpt [N, HV, V, K] fp32 if ckpt_off is given.
void gdn_rec(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g, torch::Tensor beta, torch::Tensor h0,
             torch::Tensor ht, torch::Tensor o, torch::Tensor cu_seqlens, double scale, int64_t vb,
             std::optional<torch::Tensor> ckpt_off, std::optional<torch::Tensor> ckpt) {
  TORCH_CHECK(q.dtype() == torch::kHalf && k.dtype() == torch::kHalf && v.dtype() == torch::kHalf, "fp16 q, k, v");
  TORCH_CHECK(g.dtype() == torch::kFloat && beta.dtype() == torch::kFloat, "fp32 g and beta");
  TORCH_CHECK(h0.dtype() == torch::kFloat && ht.dtype() == torch::kFloat && h0.is_contiguous() && ht.is_contiguous(),
              "contiguous fp32 states");
  TORCH_CHECK(o.dtype() == torch::kHalf && o.is_contiguous() && g.is_contiguous() && beta.is_contiguous(), "layouts");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3, "q, k, v as [T, heads, dim]");
  TORCH_CHECK(q.size(2) == K && v.size(2) == V && q.stride(2) == 1 && q.stride(1) == K && k.stride(2) == 1 &&
                  k.stride(1) == K && v.stride(2) == 1 && v.stride(1) == V,
              "head sizes 128, heads contiguous within a token");
  const int HG = q.size(1);
  const int HV = v.size(1);
  TORCH_CHECK(HV % HG == 0, "value heads a multiple of the key heads");
  const int N = cu_seqlens.size(0) - 1;
  TORCH_CHECK(ckpt_off.has_value() == ckpt.has_value(), "ckpt_off and ckpt together");
  if (ckpt_off) {
    TORCH_CHECK(ckpt_off->dtype() == torch::kInt && ckpt_off->is_contiguous() && ckpt_off->numel() == N,
                "ckpt_off: N int32");
    TORCH_CHECK(ckpt->dtype() == torch::kFloat && ckpt->is_contiguous() && ckpt->numel() >= ht.numel(),
                "ckpt like ht");
  }
  const c10::cuda::OptionalCUDAGuard guard(q.device());
  auto stream = c10::cuda::getCurrentCUDAStream();
  constexpr int TT = 8;
  auto args = std::make_tuple(
      reinterpret_cast<const half*>(q.data_ptr()), reinterpret_cast<const half*>(k.data_ptr()),
      reinterpret_cast<const half*>(v.data_ptr()), g.data_ptr<float>(), beta.data_ptr<float>(),
      h0.data_ptr<float>(), ht.data_ptr<float>(), reinterpret_cast<half*>(o.data_ptr()),
      cu_seqlens.data_ptr<int>(), ckpt_off ? ckpt_off->data_ptr<int>() : nullptr,
      ckpt ? ckpt->data_ptr<float>() : nullptr, HV, HG, static_cast<long>(q.stride(0)), static_cast<long>(k.stride(0)),
      static_cast<long>(v.stride(0)), static_cast<float>(scale));
  if (N == 0) return;
  if (vb == 16) {
    std::apply([&](auto... a) { gdn_rec_kernel<16, TT><<<dim3(HV * (V / 16), N), 16 * TPC, 0, stream>>>(a...); },
               args);
  } else {
    std::apply([&](auto... a) { gdn_rec_kernel<32, TT><<<dim3(HV * (V / 32), N), 32 * TPC, 0, stream>>>(a...); },
               args);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdn_rec", &gdn_rec, "Gated DeltaNet prefill recurrence", py::arg("q"), py::arg("k"), py::arg("v"),
        py::arg("g"), py::arg("beta"), py::arg("h0"), py::arg("ht"), py::arg("o"), py::arg("cu_seqlens"),
        py::arg("scale"), py::arg("vb"), py::arg("ckpt_off") = py::none(), py::arg("ckpt") = py::none());
}
