// Keeps some VRAM free, as the amdgpu driver wipes mapped memory when the VRAM is almost full.
//
// With less than ~18 MiB of free VRAM (Radeon VII, Linux 7.0, ROCm 7.14), the first pages of the memory that the process
// mapped with hipMemMap, i.e. PyTorch's expandable segments, are replaced by zeros without any error. Memory from
// hipMalloc is not affected. At the first start of Qwen3.8-27B, the autotuning of the Triton kernels fills the VRAM, which
// destroyed the embedding and the small tensors of the first layers (README.md).
//
// This library is preloaded (LD_PRELOAD) and makes hipMalloc and hipMemCreate return an out-of-memory error if less than
// VRAM_GUARD_MIB (default 48, 0: off) would stay free. PyTorch then releases its cached memory and tries again.
// hipMemGetInfo counts released memory as free at once, but the driver frees it up to ~100 ms later, so memory that is
// allocated in between can fill the VRAM too. Therefore, the driver's own number (sysfs) has to allow the allocation as
// well, and the library waits for it.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include <hip/hip_runtime_api.h>

#define MAX_DEVICES 16
#define MAX_WAIT_MS 2000

static void* real(const char* name) {
  void* f = dlsym(RTLD_NEXT, name);
  if (!f) {  // libamdhip64 was loaded with dlopen(RTLD_LOCAL)
    void* lib = dlopen("libamdhip64.so.7", RTLD_LAZY | RTLD_NOLOAD);
    if (lib) f = dlsym(lib, name);
  }
  return f;
}

// The VRAM that the driver has allocated on the current device, or 0 if it is not known.
static size_t driver_used(void) {
  static int fds[MAX_DEVICES];  // file descriptor + 1, or -1 without the file
  static hipError_t (*get_device)(int*);
  static hipError_t (*pci_bus_id)(char*, int, int);
  int dev = 0;
  if (!get_device) {
    pci_bus_id = (hipError_t(*)(char*, int, int))real("hipDeviceGetPCIBusId");
    get_device = (hipError_t(*)(int*))real("hipGetDevice");
  }
  if (!get_device || !pci_bus_id || get_device(&dev) != hipSuccess || dev < 0 || dev >= MAX_DEVICES) return 0;
  if (!fds[dev]) {
    char id[32], path[96];
    int fd = -1;
    if (pci_bus_id(id, sizeof id, dev) == hipSuccess) {
      snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/mem_info_vram_used", id);
      fd = open(path, O_RDONLY | O_CLOEXEC);
    }
    if (fd < 0) fprintf(stderr, "vram_guard: no mem_info_vram_used for device %d, relying on hipMemGetInfo\n", dev);
    fds[dev] = fd < 0 ? -1 : fd + 1;
  }
  if (fds[dev] < 0) return 0;
  char s[32];
  ssize_t n = pread(fds[dev] - 1, s, sizeof s - 1, 0);
  if (n <= 0) return 0;
  s[n] = 0;
  return strtoull(s, NULL, 10);
}

static int too_full(size_t size) {
  static long reserve = -1;
  static hipError_t (*mem_info)(size_t*, size_t*);
  if (reserve < 0) {
    const char* s = getenv("VRAM_GUARD_MIB");
    mem_info = (hipError_t(*)(size_t*, size_t*))real("hipMemGetInfo");
    reserve = (s ? atol(s) : 48) << 20;
  }
  size_t free_bytes, total, need = size + (size_t)reserve;
  if (reserve <= 0 || !mem_info || mem_info(&free_bytes, &total) != hipSuccess) return 0;
  if (free_bytes < need) return 1;
  for (int ms = 0; ms < MAX_WAIT_MS; ms++) {
    if (driver_used() + need <= total) return 0;
    usleep(1000);
  }
  return 1;
}

hipError_t hipMalloc(void** ptr, size_t size) {
  static hipError_t (*f)(void**, size_t);
  if (!f && !(f = (hipError_t(*)(void**, size_t))real("hipMalloc"))) return hipErrorNotInitialized;
  if (size && too_full(size)) return hipErrorOutOfMemory;
  return f(ptr, size);
}

hipError_t hipMemCreate(hipMemGenericAllocationHandle_t* handle, size_t size, const hipMemAllocationProp* prop,
                        unsigned long long flags) {
  typedef hipError_t (*create_t)(hipMemGenericAllocationHandle_t*, size_t, const hipMemAllocationProp*,
                                 unsigned long long);
  static create_t f;
  if (!f && !(f = (create_t)real("hipMemCreate"))) return hipErrorNotInitialized;
  if (too_full(size)) return hipErrorOutOfMemory;
  return f(handle, size, prop, flags);
}
