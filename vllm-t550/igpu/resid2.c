// With CUDA_LAYERS x 0.4 GB registered with CUDA (as the experts of the 26B server), how many of them can the iGPU
// wrap zero-copy, and does the queue still work for the earlier ones after a kernel fails on a new one?
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static const char *src = "__kernel void touch(__global const uint* a, __global uint* out, ulong n) {"
                         "  size_t i = get_global_id(0) * (n / get_global_size(0));"
                         "  atomic_add(out, a[i]); }";

static cl_int run(cl_command_queue q, cl_kernel k, cl_mem b, cl_mem out, cl_ulong n) {
  const size_t gsz = 1024;
  clSetKernelArg(k, 0, sizeof(cl_mem), &b);
  clSetKernelArg(k, 1, sizeof(cl_mem), &out);
  clSetKernelArg(k, 2, sizeof n, &n);
  cl_int err = clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, NULL, 0, NULL, NULL);
  return err ? err : clFinish(q);
}

int main(int argc, char **argv) {
  const int cuda_layers = argc > 1 ? atoi(argv[1]) : 28;
  const int wrap = argc > 2 ? atoi(argv[2]) : 1000;
  const size_t bytes = (size_t)400 << 20;
  void *cu = dlopen("libcudart.so.13", RTLD_NOW);
  int (*reg)(void *, size_t, unsigned) = (int (*)(void *, size_t, unsigned))dlsym(cu, "cudaHostRegister");
  void **ptr = calloc(cuda_layers, sizeof(void *));
  for (int l = 0; l < cuda_layers; l++) {
    ptr[l] = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(ptr[l], bytes, MADV_HUGEPAGE);
    memset(ptr[l], l, bytes);
    int r = reg(ptr[l], bytes, 0);
    if (r) { printf("cudaHostRegister failed at layer %d: %d\n", l, r); return 0; }
  }
  printf("%d layers (%.1f GB) registered with CUDA\n", cuda_layers, cuda_layers * 0.4194);
  cl_platform_id plat; cl_device_id dev; cl_int err;
  clGetPlatformIDs(1, &plat, NULL);
  clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
  cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
  cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, NULL, &err);
  cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
  clBuildProgram(prog, 1, &dev, "", NULL, NULL);
  cl_kernel k = clCreateKernel(prog, "touch", &err);
  cl_mem out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 64, NULL, &err);
  cl_mem *bufs = calloc(cuda_layers, sizeof(cl_mem));
  const cl_ulong n = bytes / 4;
  int ok = 0;
  for (int l = 0; l < cuda_layers && l < wrap; l++) {
    bufs[l] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, bytes, ptr[l], &err);
    if (err) { printf("layer %d: clCreateBuffer %d\n", l, err); break; }
    err = run(q, k, bufs[l], out, n);
    if (err) {
      printf("iGPU kernel failed on layer %d (%d layers, %.1f GB wrapped fine): error %d\n", l, l, l * 0.4194, err);
      clReleaseMemObject(bufs[l]);
      bufs[l] = NULL;
      break;
    }
    ok = l + 1;
  }
  if (ok == cuda_layers) printf("all %d layers wrapped fine\n", ok);
  int fine = 0;
  for (int l = 0; l < ok; l++) fine += run(q, k, bufs[l], out, n) == CL_SUCCESS;
  printf("after that, %d of the %d wrapped layers still run\n", fine, ok);
  for (int rep = 0; rep < 3; rep++) {
    double best = 1e9, sum = 0;
    int cnt = 0;
    for (int it = 0; it < 200; it++) {
      for (int l = 0; l < ok; l++) {
        double a = now();
        run(q, k, bufs[l], out, n);
        double t = now() - a;
        sum += t, cnt++;
        if (t < best) best = t;
      }
      double b = now();
      while (now() - b < 0.01) {}
    }
    printf("touch kernel on %d wrapped layers (10 ms pause per round): best %.0f us, mean %.0f us\n", ok, best * 1e6,
           sum / cnt * 1e6);
  }
  return 0;
}
