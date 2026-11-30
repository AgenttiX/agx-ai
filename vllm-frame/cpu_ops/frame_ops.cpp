// CPU ops for vLLM on the Steam Frame, as the extension _C_frame (see README.md).
//
// gelu_tanh_and_mul: Gemma 4's gated GELU, GELU_tanh(x[..., :d]) * x[..., d:]. Inductor's fused kernel, and vLLM's own
// gelu_tanh_and_mul, parallelize only over the tokens, so in decoding (one token) one thread computes all 10240 values
// of E4B while the others wait: 110 us per layer, ~4.6 ms of a ~90 ms step. This splits the values of each token into
// chunks across the threads.
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <torch/library.h>

namespace {

constexpr int64_t kChunk = 1024;  // values per task: 10 tasks per token for E4B (d = 10240)

template <typename scalar_t>
void gelu_tanh_and_mul_impl(const scalar_t* x, scalar_t* out, int64_t num_tokens, int64_t d) {
  using fVec = at::vec::Vectorized<float>;
  const int64_t chunks = (d + kChunk - 1) / kChunk;
  at::parallel_for(0, num_tokens * chunks, 1, [&](int64_t begin, int64_t end) {
    const fVec half(0.5f), one(1.0f), k0(0.7978845608028654f), k1(0.044715f);
    for (int64_t task = begin; task < end; ++task) {
      const int64_t t = task / chunks;
      const int64_t j0 = (task % chunks) * kChunk;
      const int64_t j1 = std::min(d, j0 + kChunk);
      const scalar_t* gate = x + t * 2 * d;
      const scalar_t* up = gate + d;
      scalar_t* o = out + t * d;
      int64_t j = j0;
      if constexpr (std::is_same_v<scalar_t, float>) {
        for (; j + fVec::size() <= j1; j += fVec::size()) {
          const fVec g = fVec::loadu(gate + j);
          const fVec inner = k0 * (g + k1 * g * g * g);
          (half * g * (one + inner.tanh()) * fVec::loadu(up + j)).store(o + j);
        }
      }
      for (; j < j1; ++j) {
        const float g = static_cast<float>(gate[j]);
        const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        o[j] = static_cast<scalar_t>(0.5f * g * (1.0f + std::tanh(inner)) * static_cast<float>(up[j]));
      }
    }
  });
}

at::Tensor gelu_tanh_and_mul(const at::Tensor& x) {
  TORCH_CHECK(x.is_contiguous(), "gelu_tanh_and_mul: x must be contiguous");
  const int64_t d = x.size(-1) / 2;
  auto sizes = x.sizes().vec();
  sizes.back() = d;
  at::Tensor out = at::empty(sizes, x.options());
  const int64_t num_tokens = d == 0 ? 0 : x.numel() / (2 * d);
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, x.scalar_type(), "gelu_tanh_and_mul", [&] {
    gelu_tanh_and_mul_impl<scalar_t>(x.const_data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), num_tokens, d);
  });
  return out;
}

}  // namespace

TORCH_LIBRARY(_C_frame, m) {
  m.def("gelu_tanh_and_mul(Tensor x) -> Tensor");
}

TORCH_LIBRARY_IMPL(_C_frame, CPU, m) {
  m.impl("gelu_tanh_and_mul", &gelu_tanh_and_mul);
}
