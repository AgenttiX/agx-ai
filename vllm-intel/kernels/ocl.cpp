// OpenCL C kernels on PyTorch's XPU queue (agx-ai, ../README.md).
//
// The kernels of this directory are OpenCL C, compiled at run time by SYCL's kernel compiler (ocloc, for the GPU
// that is present) and launched on the SYCL queue of PyTorch's current XPU stream: in order with PyTorch's own
// kernels, on its USM tensors, without copies or host synchronization. Compiled with g++ against libsycl (host code
// only, no device code), so that the image needs no DPC++ compiler.
#include <c10/xpu/XPUStream.h>
#include <pybind11/pybind11.h>
#include <sycl/sycl.hpp>
#include <torch/extension.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace syclex = sycl::ext::oneapi::experimental;
namespace py = pybind11;

namespace {

using Bundle = sycl::kernel_bundle<sycl::bundle_state::executable>;
std::vector<std::unique_ptr<Bundle>> g_programs;
std::vector<std::unique_ptr<sycl::kernel>> g_kernels;

// Compiles OpenCL C source with the build options (e.g. "-cl-std=CL3.0 -DD=512"); returns the program's id.
int64_t program(const std::string& src, const std::string& options) {
  sycl::queue& q = c10::xpu::getCurrentXPUStream().queue();
  auto source = syclex::create_kernel_bundle_from_source(q.get_context(), syclex::source_language::opencl, src);
  std::vector<std::string> opts;
  if (!options.empty()) opts.push_back(options);
  std::string log;
  try {
    Bundle exe = syclex::build(source, syclex::properties{syclex::build_options{opts}, syclex::save_log{&log}});
    g_programs.push_back(std::make_unique<Bundle>(std::move(exe)));
  } catch (const sycl::exception& e) {
    throw std::runtime_error(std::string("OpenCL C build failed: ") + e.what() + "\n" + log);
  }
  return static_cast<int64_t>(g_programs.size()) - 1;
}

// The kernel `name` of a program; returns the kernel's id.
int64_t kernel(int64_t prog, const std::string& name) {
  g_kernels.push_back(std::make_unique<sycl::kernel>(g_programs.at(prog)->ext_oneapi_get_kernel(name)));
  return static_cast<int64_t>(g_kernels.size()) - 1;
}

// Kernel arguments: a tensor (its USM pointer), None (a null pointer), an int (int32), a float (float32).
struct Arg {
  enum { PTR, I32, F32 } kind;
  void* ptr = nullptr;
  int32_t i = 0;
  float f = 0.0f;
  Arg(void* p) : kind(PTR), ptr(p) {}
  Arg(const at::Tensor& t) : kind(PTR), ptr(t.data_ptr()) {}
  Arg(int64_t v) : kind(I32), i(static_cast<int32_t>(v)) {}
  Arg(float v) : kind(F32), f(v) {}
};

// Submits kernel k with the global and local sizes (dims dimensions, x first) on the current XPU stream.
void submit(int64_t k, const int64_t* gws, const int64_t* lws, size_t dims, const Arg* a, size_t num_args) {
  const sycl::kernel& kern = *g_kernels.at(k);
  sycl::queue& q = c10::xpu::getCurrentXPUStream().queue();
  q.submit([&](sycl::handler& cgh) {
    for (size_t i = 0; i < num_args; i++) {
      switch (a[i].kind) {
        case Arg::PTR: cgh.set_arg(static_cast<int>(i), a[i].ptr); break;
        case Arg::I32: cgh.set_arg(static_cast<int>(i), a[i].i); break;
        case Arg::F32: cgh.set_arg(static_cast<int>(i), a[i].f); break;
      }
    }
    const auto g = [&](size_t i) { return static_cast<size_t>(gws[i]); };
    const auto l = [&](size_t i) { return static_cast<size_t>(lws[i]); };
    // SYCL's last dimension is the fastest-varying one (OpenCL's dimension 0).
    if (dims == 1) {
      cgh.parallel_for(sycl::nd_range<1>({g(0)}, {l(0)}), kern);
    } else if (dims == 2) {
      cgh.parallel_for(sycl::nd_range<2>({g(1), g(0)}, {l(1), l(0)}), kern);
    } else {
      cgh.parallel_for(sycl::nd_range<3>({g(2), g(1), g(0)}, {l(2), l(1), l(0)}), kern);
    }
  });
}

void submit(int64_t k, std::initializer_list<int64_t> gws, std::initializer_list<int64_t> lws,
            std::initializer_list<Arg> args) {
  submit(k, gws.begin(), lws.begin(), gws.size(), args.begin(), args.size());
}

// Launches kernel k with the global and local sizes (1 to 3 dimensions, x first) on the current XPU stream.
void launch(int64_t k, const std::vector<int64_t>& gws, const std::vector<int64_t>& lws, const py::list& args) {
  if (gws.empty() || gws.size() > 3 || lws.size() != gws.size()) throw std::invalid_argument("1 to 3 dimensions");
  std::vector<Arg> a;
  a.reserve(args.size());
  for (const py::handle h : args) {
    if (h.is_none()) {
      a.emplace_back(static_cast<void*>(nullptr));
    } else if (THPVariable_Check(h.ptr())) {
      a.emplace_back(THPVariable_Unpack(h.ptr()));
    } else if (py::isinstance<py::bool_>(h) || py::isinstance<py::int_>(h)) {
      a.emplace_back(static_cast<int64_t>(h.cast<int32_t>()));
    } else {
      a.emplace_back(h.cast<float>());
    }
  }
  submit(k, gws.data(), lws.data(), gws.size(), a.data(), a.size());
}

// Memory that the CPU and the kernels read and write in place (SYCL's shared USM), as bytes. Not PyTorch's pinned
// memory, whose allocator rounds the size up to a power of two, and not host USM, which failed above 4 GiB.
at::Tensor shared_memory(int64_t bytes) {
  sycl::queue& q = c10::xpu::getCurrentXPUStream().queue();
  void* p = sycl::malloc_shared(static_cast<size_t>(bytes), q);
  if (p == nullptr) throw std::runtime_error("no " + std::to_string(bytes) + " bytes of shared memory for the GPU");
  const sycl::context ctx = q.get_context();
  return at::from_blob(p, {bytes}, [ctx](void* d) { sycl::free(d, ctx); }, at::kByte);
}

// Runs expert_cache_serve() (../expert_cache.cpp, its address in fn) on the current XPU stream as a host task: after
// the kernels launched before it, and before the ones launched after it, without blocking the caller. routing, slots
// and ahead are in shared_memory(). Returns the error of an earlier task, or 0.
using Serve = int (*)(void*, int64_t, const int32_t*, int64_t, int32_t*, int, const int32_t*, int64_t);
std::atomic<int> g_serve_error{0};

int serve_experts(int64_t fn, int64_t handle, int64_t layer, const at::Tensor& routing, int64_t n,
                  const at::Tensor& slots, bool cold, int64_t n_ahead) {
  const auto serve = reinterpret_cast<Serve>(fn);
  void* cache = reinterpret_cast<void*>(handle);
  const int32_t* ids = routing.data_ptr<int32_t>();
  int32_t* out = slots.data_ptr<int32_t>();
  c10::xpu::getCurrentXPUStream().queue().submit([&](sycl::handler& cgh) {
    cgh.host_task([=] {
      const int error = serve(cache, layer, ids, n, out, cold, ids + n, n_ahead);
      if (error) g_serve_error = error;
    });
  });
  return g_serve_error;
}

// Copies the rows ids[0..n) of a table of num_rows rows of row_bytes bytes at the address base (a memory map of the
// checkpoint, disk_embedding.py) into out, as a host task on the current XPU stream (as serve_experts): after the
// kernel that wrote ids, before the one that reads out, without blocking the caller. ids and out are in
// shared_memory(). Missing pages are read from the file by the page faults of the copies; more than 64 rows are split
// between 8 threads. An id out of range gives a row of zeros, and an error at the next call (returned, then cleared).
std::atomic<int> g_gather_error{0};

int gather_rows(int64_t base, int64_t num_rows, int64_t row_bytes, const at::Tensor& ids, int64_t n,
                const at::Tensor& out) {
  const char* src = reinterpret_cast<const char*>(base);
  const int32_t* id = ids.data_ptr<int32_t>();
  char* dst = static_cast<char*>(out.data_ptr());
  const size_t bytes = static_cast<size_t>(row_bytes);
  c10::xpu::getCurrentXPUStream().queue().submit([&](sycl::handler& cgh) {
    cgh.host_task([=] {
      const auto copy = [=](int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; i++) {
          const int64_t r = id[i];
          if (r < 0 || r >= num_rows) {
            std::memset(dst + i * bytes, 0, bytes);
            g_gather_error = 1;
          } else {
            std::memcpy(dst + i * bytes, src + r * bytes, bytes);
          }
        }
      };
      if (n <= 64) {
        copy(0, n);
        return;
      }
      constexpr int64_t kThreads = 8;
      std::vector<std::thread> threads;
      for (int64_t t = 0; t < kThreads; t++) {
        threads.emplace_back(copy, n * t / kThreads, n * (t + 1) / kThreads);
      }
      for (auto& t : threads) t.join();
    });
  });
  return g_gather_error.exchange(0);
}

// The steps of decoding that run hundreds of times per token (linear layers, hyper-connections, experts), with their
// allocations and launches in one call from Python. Decoding on Meteor Lake's iGPU is limited by the host's time, most
// of it Python's (../README.md). They launch the same kernels with the same arguments as the Python functions
// named in their comments, which choose the kernels (by the ids given here) and are used for everything else.
at::Tensor empty(at::IntArrayRef size, at::ScalarType dtype, const at::Tensor& like) {
  return at::empty(size, at::TensorOptions().dtype(dtype).device(like.device()));
}

// x with contiguous rows, and with align, their starts at multiples of 16 bytes.
at::Tensor rows_of(const at::Tensor& x, bool align) {
  if (x.stride(1) == 1 &&
      (!align || (x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0))) {
    return x;
  }
  return x.contiguous();
}

// The shape of the output of a linear layer: that of x with n instead of its last dimension.
at::Tensor like_input(const at::Tensor& y, const at::Tensor& x) {
  if (x.dim() == 2) return y;
  std::vector<int64_t> shape(x.sizes().begin(), x.sizes().end() - 1);
  shape.push_back(y.size(1));
  return y.view(shape);
}

// xpu_w4a8.linear_impl for up to 8 rows: x [..., K] by the int4 weights wq [N, K / 32, 4] with the scales wd. The
// kernels: quantize_q8 and gemv of w4a8.cl, with r output rows per subgroup in work-groups of lws.
at::Tensor linear_w4a8(int64_t k_quantize, int64_t k_gemv, const at::Tensor& x_in, const at::Tensor& wq,
                       const at::Tensor& wd, int64_t r, int64_t lws) {
  const int64_t k = x_in.size(-1), n = wq.size(0);
  const at::Tensor x = rows_of(x_in.dim() == 2 ? x_in : x_in.reshape({-1, k}), false);
  const int64_t m = x.size(0);
  const at::Tensor qa = empty({m, k}, at::kChar, x), ds = empty({m, k / 32, 2}, at::kFloat, x);
  submit(k_quantize, {k / 2, m}, {16, 1}, {x, x.stride(0), qa, ds, k});
  const at::Tensor y = empty({m, n}, x.scalar_type(), x);
  submit(k_gemv, {(n + r - 1) / r * 16}, {lws}, {wq, wd, qa, ds, y, n, m, n, k});
  return like_input(y, x_in);
}

// xpu_dense.gemv: x [..., K] by the unquantized weight [N, K]. The kernel: gemv of dense.cl, with the global and local
// size.
at::Tensor linear_dense(int64_t k_gemv, const at::Tensor& x_in, const at::Tensor& weight, int64_t gws, int64_t lws) {
  const int64_t k = x_in.size(-1), n = weight.size(0);
  const at::Tensor x = rows_of(x_in.dim() == 2 ? x_in : x_in.reshape({-1, k}), true);
  const int64_t m = x.size(0);
  const at::Tensor y = empty({m, n}, x.scalar_type(), x);
  submit(k_gemv, {gws}, {lws}, {weight, x, x.stride(0), y, n, m, n, k});
  return like_input(y, x_in);
}

// Whether linear_dense can multiply x [..., K] by weight [N, K] (xpu_dense.supported).
bool dense_supported(const at::Tensor& x, const at::Tensor& weight, int64_t max_rows) {
  if (!x.is_xpu() || x.dim() < 1 || weight.dim() != 2) return false;
  const int64_t k = x.size(-1);
  const at::ScalarType t = x.scalar_type();
  return (t == at::kHalf || t == at::kBFloat16) && weight.scalar_type() == t && weight.size(1) == k && k > 0 &&
         k % 8 == 0 && x.numel() > 0 && x.numel() <= max_rows * k && weight.is_contiguous() &&
         reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0;
}

// xpu_hc.up_gate_mix: the up projection of the hyper-connections and the gated mean over the hc streams.
at::Tensor up_gate_mix(int64_t kernel, const at::Tensor& lowrank_in, const at::Tensor& weight, const at::Tensor& xn_in,
                       int64_t hc, int64_t r) {
  const at::Tensor lowrank = rows_of(lowrank_in, true), xn = rows_of(xn_in, false);
  const int64_t m = lowrank.size(0), k = lowrank.size(1), hd = weight.size(0) / hc;
  const at::Tensor y = empty({m, hd}, xn.scalar_type(), xn);
  submit(kernel, {(hd + r - 1) / r * hc * 16}, {hc * 16},
         {weight, lowrank, lowrank.stride(0), xn, xn.stride(0), y, y.stride(0), m, hd, k});
  return y;
}

// xpu_moe.moe_impl for up to 8 tokens: x [M, K], the routing weights and ids [M, topk], the output into out. The kernels of moe.cl: moe_quantize, moe_gate_up_gemv (work-groups of lws1) and moe_down_gemv
// (r output rows per subgroup, work-groups of lws2).
void moe_decode(int64_t k_quantize, int64_t k_gate_up, int64_t k_down, const at::Tensor& x_in, const at::Tensor& w13,
                const at::Tensor& s13, const at::Tensor& w2, const at::Tensor& s2, const at::Tensor& topk_weights,
                const at::Tensor& topk_ids, const at::Tensor& out, int64_t lws1, int64_t r, int64_t lws2) {
  const at::Tensor x = rows_of(x_in, false);
  const int64_t m = x.size(0), k = x.size(1), inter = w13.size(1) / 2, topk = topk_ids.size(1), rows = m * topk;
  const at::Tensor ids = topk_ids.reshape({-1}).to(at::kInt);
  const at::Tensor tw = topk_weights.reshape({-1}).to(at::kFloat);
  const at::Tensor qa = empty({m, k}, at::kChar, x), ds = empty({m, k / 32, 2}, at::kFloat, x);
  submit(k_quantize, {k / 2, m}, {16, 1}, {x, x.stride(0), qa, ds, k});
  const at::Tensor hq = empty({rows, inter}, at::kChar, x), hds = empty({rows, inter / 32, 2}, at::kFloat, x);
  submit(k_gate_up, {inter / 32 * lws1, rows}, {lws1, 1}, {w13, s13, qa, ds, ids, hq, hds, inter, k, topk});
  submit(k_down, {k / r * 16, m}, {lws2, 1}, {w2, s2, hq, hds, ids, tw, out, out.stride(0), inter, k, topk});
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("program", &program, "Compile OpenCL C source; returns a program id");
  m.def("kernel", &kernel, "A kernel of a program; returns a kernel id");
  m.def("shared_memory", &shared_memory, "Bytes of memory that the CPU and the kernels use in place");
  m.def("serve_experts", &serve_experts, "Queue a host task that reads the experts of a layer");
  m.def("gather_rows", &gather_rows, "Queue a host task that copies rows of a memory-mapped table");
  m.def("launch", &launch, "Launch a kernel on the current XPU stream");
  m.def("linear_w4a8", &linear_w4a8, "An int4 linear layer for a few rows");
  m.def("linear_dense", &linear_dense, "An unquantized linear layer for a few rows");
  m.def("dense_supported", &dense_supported, "Whether linear_dense can compute the product");
  m.def("up_gate_mix", &up_gate_mix, "The up projection of the hyper-connections with the gated mean");
  m.def("moe_decode", &moe_decode, "The int4 experts of a few tokens");
}
