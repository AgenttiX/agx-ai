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

#include <memory>
#include <string>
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
  void* ptr;
  int32_t i;
  float f;
};

// Launches kernel k with the global and local sizes (1 to 3 dimensions, x first) on the current XPU stream.
void launch(int64_t k, const std::vector<int64_t>& gws, const std::vector<int64_t>& lws, const py::list& args) {
  std::vector<Arg> a;
  a.reserve(args.size());
  for (const py::handle h : args) {
    if (h.is_none()) {
      a.push_back({Arg::PTR, nullptr, 0, 0.0f});
    } else if (THPVariable_Check(h.ptr())) {
      a.push_back({Arg::PTR, THPVariable_Unpack(h.ptr()).data_ptr(), 0, 0.0f});
    } else if (py::isinstance<py::bool_>(h) || py::isinstance<py::int_>(h)) {
      a.push_back({Arg::I32, nullptr, h.cast<int32_t>(), 0.0f});
    } else {
      a.push_back({Arg::F32, nullptr, 0, h.cast<float>()});
    }
  }
  const sycl::kernel& kern = *g_kernels.at(k);
  sycl::queue& q = c10::xpu::getCurrentXPUStream().queue();
  q.submit([&](sycl::handler& cgh) {
    for (size_t i = 0; i < a.size(); i++) {
      switch (a[i].kind) {
        case Arg::PTR: cgh.set_arg(static_cast<int>(i), a[i].ptr); break;
        case Arg::I32: cgh.set_arg(static_cast<int>(i), a[i].i); break;
        case Arg::F32: cgh.set_arg(static_cast<int>(i), a[i].f); break;
      }
    }
    const auto g = [&](size_t i) { return static_cast<size_t>(gws.at(i)); };
    const auto l = [&](size_t i) { return static_cast<size_t>(lws.at(i)); };
    // SYCL's last dimension is the fastest-varying one (OpenCL's dimension 0).
    if (gws.size() == 1) {
      cgh.parallel_for(sycl::nd_range<1>({g(0)}, {l(0)}), kern);
    } else if (gws.size() == 2) {
      cgh.parallel_for(sycl::nd_range<2>({g(1), g(0)}, {l(1), l(0)}), kern);
    } else {
      cgh.parallel_for(sycl::nd_range<3>({g(2), g(1), g(0)}, {l(2), l(1), l(0)}), kern);
    }
  });
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("program", &program, "Compile OpenCL C source; returns a program id");
  m.def("kernel", &kernel, "A kernel of a program; returns a kernel id");
  m.def("launch", &launch, "Launch a kernel on the current XPU stream");
}
