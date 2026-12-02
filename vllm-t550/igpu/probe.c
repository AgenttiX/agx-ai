// Probe: one MoE layer (1 token, 8 of 128 experts, Gemma 4 26B-A4B shapes) on the Intel iGPU with OpenCL.
// Measures the submission round trip, the layer's time with the experts in host memory wrapped zero-copy
// (CL_MEM_USE_HOST_PTR) and in buffers of the driver, and checks the result against a CPU reference.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

typedef void *(*HostAllocFn)(cl_context, const cl_ulong *, size_t, cl_uint, cl_int *);
typedef cl_int (*SetPtrFn)(cl_kernel, cl_uint, const void *);
enum { E = 128, TOPK = 8, K = 2816, I = 704, N13 = 2 * I, G = K / 32, GI = I / 32 };

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}
#define CK(x) do { cl_int e_ = (x); if (e_ != CL_SUCCESS) { printf("%s: %d (line %d)\n", #x, e_, __LINE__); exit(1); } } while (0)

static uint16_t f2h(float f) {  // round to nearest, normal range only (scales)
  uint32_t x; memcpy(&x, &f, 4);
  uint32_t s = (x >> 16) & 0x8000, ex = ((x >> 23) & 0xff), m = x & 0x7fffff;
  int e = (int)ex - 127 + 15;
  if (e <= 0) return s;
  uint32_t h = s | (e << 10) | (m >> 13);
  if (m & 0x1000) h++;
  return h;
}
static float h2f(uint16_t h) {
  uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  uint32_t x = e ? s | ((e - 15 + 127) << 23) | (m << 13) : s;
  float f; memcpy(&f, &x, 4);
  return f;
}
static void *huge_alloc(size_t n) {
  void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  madvise(p, n, MADV_HUGEPAGE);
  return p;
}
static void quant(const float *v, int n, int8_t *q, float *ds) {  // q8 blocks of 32: ds = (d, d * sum(q))
  for (int b = 0; b < n / 32; b++) {
    float amax = 0;
    for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[b * 32 + i]));
    float d = amax / 127.0f;
    int qs = 0;
    for (int i = 0; i < 32; i++) {
      int qi = amax == 0 ? 0 : (int)nearbyintf(v[b * 32 + i] / d);
      q[b * 32 + i] = (int8_t)qi;
      qs += qi;
    }
    ds[2 * b] = d;
    ds[2 * b + 1] = d * qs;
  }
}
static float rowdot(const uint8_t *w, const uint16_t *wd, const int8_t *q, const float *ds, int nb) {
  float acc = 0;
  for (int g = 0; g < nb; g++) {
    int s = 0, qs = 0;
    for (int j = 0; j < 16; j++) {
      s += (w[g * 16 + j] & 15) * q[g * 32 + j] + (w[g * 16 + j] >> 4) * q[g * 32 + j + 16];
    }
    (void)qs;
    acc += h2f(wd[g]) * (ds[2 * g] * s - 8.0f * ds[2 * g + 1]);
  }
  return acc;
}

int main(int argc, char **argv) {
  const int iters = argc > 1 ? atoi(argv[1]) : 200;
  cl_platform_id plat; cl_device_id dev;
  CK(clGetPlatformIDs(1, &plat, NULL));
  CK(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL));
  cl_int err;
  cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err); CK(err);
  cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
  cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, &err); CK(err);
  FILE *f = fopen(argv[2] ? argv[2] : "moe.cl", "rb");
  fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
  char *src = malloc(len + 1); fread(src, 1, len, f); src[len] = 0; fclose(f);
  cl_program prog = clCreateProgramWithSource(ctx, 1, (const char **)&src, NULL, &err); CK(err);
  char opts[256];  // CLOPTS: extra build options, e.g. -DNO_DP4A for Gen 9
  snprintf(opts, sizeof opts, "-cl-std=CL3.0 %s", getenv("CLOPTS") ? getenv("CLOPTS") : "");
  if (clBuildProgram(prog, 1, &dev, opts, NULL, NULL) != CL_SUCCESS) {
    char log[16384]; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
    printf("%s\n", log); return 1;
  }
  cl_kernel kg = clCreateKernel(prog, "gate_up", &err); CK(err);
  cl_kernel ka = clCreateKernel(prog, "act_quant", &err); CK(err);
  cl_kernel kd = clCreateKernel(prog, "down", &err); CK(err);
  cl_kernel ke = clCreateKernel(prog, "empty", &err); CK(err);

  // Experts in host memory (as the pinned UVA tensors of vLLM).
  const size_t n13 = (size_t)E * N13 * G, n2 = (size_t)E * K * GI;
  uint8_t *w13 = huge_alloc(n13 * 16), *w2 = huge_alloc(n2 * 16);
  uint16_t *d13 = huge_alloc(n13 * 2), *d2 = huge_alloc(n2 * 2);
  srand(1);
  for (size_t i = 0; i < n13 * 16; i++) w13[i] = rand();
  for (size_t i = 0; i < n2 * 16; i++) w2[i] = rand();
  for (size_t i = 0; i < n13; i++) d13[i] = f2h(0.002f + 0.002f * (rand() % 100) / 100.0f);
  for (size_t i = 0; i < n2; i++) d2[i] = f2h(0.002f + 0.002f * (rand() % 100) / 100.0f);
  printf("experts: %.0f MB in host memory\n", (n13 + n2) * 18.0 / 1e6);

  float x[K]; int8_t xq[K]; float xds[2 * G];
  for (int i = 0; i < K; i++) x[i] = (rand() % 2001 - 1000) / 500.0f;
  quant(x, K, xq, xds);

  for (int mode = 0; mode < 2; mode++) {
    cl_mem bw13, bd13, bw2, bd2;
    double t0 = now();
    if (mode == 0) {
      bw13 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, n13 * 16, w13, &err); CK(err);
      bd13 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, n13 * 2, d13, &err); CK(err);
      bw2 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, n2 * 16, w2, &err); CK(err);
      bd2 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, n2 * 2, d2, &err); CK(err);
    } else {
      bw13 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n13 * 16, w13, &err); CK(err);
      bd13 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n13 * 2, d13, &err); CK(err);
      bw2 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n2 * 16, w2, &err); CK(err);
      bd2 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n2 * 2, d2, &err); CK(err);
    }
    // Small per-call buffers in host memory too (the CPU writes the token, reads the result).
    HostAllocFn halloc = (HostAllocFn)clGetExtensionFunctionAddressForPlatform(plat, "clHostMemAllocINTEL");
    SetPtrFn setptr = (SetPtrFn)clGetExtensionFunctionAddressForPlatform(plat, "clSetKernelArgMemPointerINTEL");
    int8_t *hxq = halloc(ctx, NULL, K, 64, &err); CK(err);
    float *hxds = halloc(ctx, NULL, sizeof xds, 64, &err); CK(err);
    int *hids = halloc(ctx, NULL, TOPK * 4, 64, &err); CK(err);
    float *htw = halloc(ctx, NULL, TOPK * 4, 64, &err); CK(err);
    float *hy = halloc(ctx, NULL, K * 4, 64, &err); CK(err);
    memcpy(hxq, xq, K); memcpy(hxds, xds, sizeof xds);
    cl_mem bh = clCreateBuffer(ctx, CL_MEM_READ_WRITE, TOPK * N13 * 4, NULL, &err); CK(err);
    cl_mem baq = clCreateBuffer(ctx, CL_MEM_READ_WRITE, TOPK * I, NULL, &err); CK(err);
    cl_mem bads = clCreateBuffer(ctx, CL_MEM_READ_WRITE, TOPK * GI * 8, NULL, &err); CK(err);
    printf("\n%s: buffers in %.2f s\n", mode == 0 ? "zero-copy (CL_MEM_USE_HOST_PTR)" : "copied (driver buffers)",
           now() - t0);
    int n13i = N13, Ki = K, Ii = I, topk = TOPK;
    CK(clSetKernelArg(kg, 0, sizeof bw13, &bw13)); CK(clSetKernelArg(kg, 1, sizeof bd13, &bd13));
    CK(setptr(kg, 2, hxq)); CK(setptr(kg, 3, hxds));
    CK(setptr(kg, 4, hids)); CK(clSetKernelArg(kg, 5, sizeof bh, &bh));
    CK(clSetKernelArg(kg, 6, 4, &n13i)); CK(clSetKernelArg(kg, 7, 4, &Ki));
    CK(clSetKernelArg(ka, 0, sizeof bh, &bh)); CK(clSetKernelArg(ka, 1, sizeof baq, &baq));
    CK(clSetKernelArg(ka, 2, sizeof bads, &bads)); CK(clSetKernelArg(ka, 3, 4, &Ii));
    CK(clSetKernelArg(kd, 0, sizeof bw2, &bw2)); CK(clSetKernelArg(kd, 1, sizeof bd2, &bd2));
    CK(clSetKernelArg(kd, 2, sizeof baq, &baq)); CK(clSetKernelArg(kd, 3, sizeof bads, &bads));
    CK(setptr(kd, 4, hids)); CK(setptr(kd, 5, htw));
    CK(setptr(kd, 6, hy)); CK(clSetKernelArg(kd, 7, 4, &Ki));
    CK(clSetKernelArg(kd, 8, 4, &Ii)); CK(clSetKernelArg(kd, 9, 4, &topk));
    CK(setptr(ke, 0, hy));
    const size_t lg = 64, gg = (size_t)TOPK * N13 * 16, ga = TOPK * GI, gd = (size_t)K * 16, one = 64;

    if (getenv("SUSTAIN") && mode == 0) {  // SUSTAIN=s: the layer back to back (GAP=us between the calls), each second
      const double gap = getenv("GAP") ? atof(getenv("GAP")) * 1e-6 : 0;
      int ntop = getenv("TOPK") ? atoi(getenv("TOPK")) : TOPK;  // TOPK=n: only n of the 8 experts (a split's share)
      const size_t ggs = (size_t)ntop * N13 * 16, gas = (size_t)ntop * GI;
      CK(clSetKernelArg(kd, 9, 4, &ntop));
      const double t0s = now();
      int calls = 0; double busy = 0, sec = t0s;
      while (now() - t0s < atof(getenv("SUSTAIN"))) {
        for (int e = 0; e < TOPK; e++) { hids[e] = (rand() % (E / TOPK)) * TOPK + e; htw[e] = 1.0f / TOPK; }
        double a = now();
        CK(clEnqueueNDRangeKernel(q, kg, 1, NULL, &ggs, &lg, 0, NULL, NULL));
        CK(clEnqueueNDRangeKernel(q, ka, 1, NULL, &gas, NULL, 0, NULL, NULL));
        CK(clEnqueueNDRangeKernel(q, kd, 1, NULL, &gd, &lg, 0, NULL, NULL));
        CK(clFinish(q));
        const double b = now();
        busy += b - a; calls++;
        while (now() - b < gap) {}
        if (now() - sec >= 1.0) {
          printf("%5.1f s: %d calls, %.0f us per call\n", now() - t0s, calls, busy / calls * 1e6);
          fflush(stdout); calls = 0; busy = 0; sec = now();
        }
      }
      return 0;
    }

    // Round trip of an empty kernel.
    double best = 1e9, sum = 0;
    for (int it = 0; it < iters; it++) {
      double a = now();
      CK(clEnqueueNDRangeKernel(q, ke, 1, NULL, &one, &one, 0, NULL, NULL));
      CK(clFinish(q));
      double t = now() - a; sum += t; if (t < best) best = t;
    }
    printf("empty kernel + clFinish: %.0f us (mean %.0f)\n", best * 1e6, sum / iters * 1e6);

    // The layer, different experts each call.
    double tbest = 1e9, tsum = 0, kbest = 1e9, ksum = 0;
    float maxerr = 0, maxref = 0;
    for (int it = 0; it < iters; it++) {
      int used[E] = {0};
      for (int e = 0; e < TOPK; e++) {
        int id; do id = rand() % E; while (used[id]); used[id] = 1;
        hids[e] = id; htw[e] = 1.0f / TOPK;
      }
      cl_event ev0, ev1;
      double a = now();
      CK(clEnqueueNDRangeKernel(q, kg, 1, NULL, &gg, &lg, 0, NULL, &ev0));
      CK(clEnqueueNDRangeKernel(q, ka, 1, NULL, &ga, NULL, 0, NULL, NULL));
      CK(clEnqueueNDRangeKernel(q, kd, 1, NULL, &gd, &lg, 0, NULL, &ev1));
      CK(clFinish(q));
      double t = now() - a; tsum += t; if (t < tbest) tbest = t;
      cl_ulong s0, e1;
      clGetEventProfilingInfo(ev0, CL_PROFILING_COMMAND_START, 8, &s0, NULL);
      clGetEventProfilingInfo(ev1, CL_PROFILING_COMMAND_END, 8, &e1, NULL);
      double kt = (e1 - s0) * 1e-9; ksum += kt; if (kt < kbest) kbest = kt;
      clReleaseEvent(ev0); clReleaseEvent(ev1);
      if (it == 0) {  // CPU reference
        static float h[TOPK * N13], av[TOPK * I], aqds[TOPK * GI * 2], yr[K];
        static int8_t aq8[TOPK * I];
        for (int e = 0; e < TOPK; e++)
          for (int n = 0; n < N13; n++) {
            size_t r = (size_t)hids[e] * N13 + n;
            h[e * N13 + n] = rowdot(w13 + r * G * 16, d13 + r * G, xq, xds, G);
          }
        for (int e = 0; e < TOPK; e++)
          for (int i = 0; i < I; i++) {
            float g = h[e * N13 + i], u = h[e * N13 + I + i];
            av[e * I + i] = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
          }
        for (int e = 0; e < TOPK; e++) quant(av + e * I, I, aq8 + e * I, aqds + e * GI * 2);
        for (int n = 0; n < K; n++) {
          float acc = 0;
          for (int e = 0; e < TOPK; e++) {
            size_t r = (size_t)hids[e] * K + n;
            acc += htw[e] * rowdot(w2 + r * GI * 16, d2 + r * GI, aq8 + e * I, aqds + e * GI * 2, GI);
          }
          yr[n] = acc;
        }
        for (int n = 0; n < K; n++) {
          maxerr = fmaxf(maxerr, fabsf(hy[n] - yr[n]));
          maxref = fmaxf(maxref, fabsf(yr[n]));
        }
      }
    }
    printf("layer (8 experts, 1 token): %.0f us wall incl. submission (mean %.0f), kernels %.0f us (mean %.0f); "
           "max error %.1e relative\n", tbest * 1e6, tsum / iters * 1e6, kbest * 1e6, ksum / iters * 1e6,
           maxerr / maxref);
    const double mb = TOPK * ((double)N13 * G + (double)K * GI) * 18 / 1e6;
    printf("expert weights read per layer: %.1f MB -> %.0f GB/s in the kernels\n", mb, mb / (kbest * 1e3));
    {  // No profiling, the last subgroup signals completion in host memory, 1 ms of CPU work between the calls.
      cl_command_queue q2 = clCreateCommandQueueWithProperties(ctx, dev, NULL, &err); CK(err);
      cl_kernel ks = clCreateKernel(prog, "down_signal", &err); CK(err);
      int *count = halloc(ctx, NULL, 64, 64, &err); CK(err);
      volatile int *done = halloc(ctx, NULL, 64, 64, &err); CK(err);
      *count = 0; *done = 0;
      CK(clSetKernelArg(ks, 0, sizeof bw2, &bw2)); CK(clSetKernelArg(ks, 1, sizeof bd2, &bd2));
      CK(clSetKernelArg(ks, 2, sizeof baq, &baq)); CK(clSetKernelArg(ks, 3, sizeof bads, &bads));
      CK(setptr(ks, 4, hids)); CK(setptr(ks, 5, htw)); CK(setptr(ks, 6, hy));
      CK(clSetKernelArg(ks, 7, 4, &Ki)); CK(clSetKernelArg(ks, 8, 4, &Ii)); CK(clSetKernelArg(ks, 9, 4, &topk));
      CK(setptr(ks, 10, count)); CK(setptr(ks, 11, (void *)done));
      for (int variant = 0; variant < 2; variant++) {
        double wb = 1e9, ws = 0;
        static double lat[1000];
        for (int it = 0; it < iters; it++) {
          double b0 = now();
          const double pause = getenv("BURST") && it % 5 == 0 ? atof(getenv("BURST")) * 1e-3 : 1e-3;
          double kat = now();
          while (now() - b0 < pause) {
            if (getenv("KEEP") && now() - kat > atof(getenv("KEEP")) * 1e-3) { size_t one1 = 64; clEnqueueNDRangeKernel(q2, ke, 1, NULL, &one1, &one1, 0, NULL, NULL); clFlush(q2); kat = now(); }
          }
          clFinish(q2);
          int target = *done + 1;
          double a = now();
          CK(clEnqueueNDRangeKernel(q2, kg, 1, NULL, &gg, &lg, 0, NULL, NULL));
          CK(clEnqueueNDRangeKernel(q2, ka, 1, NULL, &ga, NULL, 0, NULL, NULL));
          CK(clEnqueueNDRangeKernel(q2, ks, 1, NULL, &gd, &lg, 0, NULL, NULL));
          if (variant == 0) {
            CK(clFinish(q2));
          } else {
            CK(clFlush(q2));
            while (*done < target) {}
          }
          double t = now() - a; ws += t; if (t < wb) wb = t; lat[it % 1000] = t;
        }
        if (variant == 1) CK(clFinish(q2));
        int n = iters < 1000 ? iters : 1000;
        for (int i = 1; i < n; i++) {
          double v = lat[i]; int j = i;
          while (j > 0 && lat[j - 1] > v) { lat[j] = lat[j - 1]; j--; }
          lat[j] = v;
        }
        printf("%s, 1 ms apart: best %.0f us, mean %.0f, median %.0f, p90 %.0f us\n",
               variant == 0 ? "no profiling, clFinish" : "no profiling, host spins on a flag", wb * 1e6,
               ws / iters * 1e6, lat[n / 2] * 1e6, lat[n * 9 / 10] * 1e6);
      }
    }
    clReleaseMemObject(bw13); clReleaseMemObject(bd13); clReleaseMemObject(bw2); clReleaseMemObject(bd2);
  }
  return 0;
}
