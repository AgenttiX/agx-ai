// The int4 linear layers of vLLM's prompt processing on the Adreno 750 GPU of the Steam Frame, through Vulkan. See
// README.md.
//
// torch.ops.frame_vk.adopt(w) moves a weight packed by torch.ops.aten._dyn_quant_pack_4bit_weight (KleidiAI's
// qsi4c32p8x8 layout) into Vulkan memory that is host-visible and cached, and returns a tensor over that memory: the
// CPU keeps using it for KleidiAI's GEMVs at the same speed, and the GPU reads the same copy (unified memory).
// torch.ops.frame_vk.linear(x, w, ...) runs a matrix multiplication of at least FRAME_VK_MIN_TOKENS rows (tokens) on
// the GPU (gemm_q4.comp, with int8 dot products), and smaller ones, such as decoding, with KleidiAI on the CPU. It
// takes and returns float32, like KleidiAI's groupwise kernel, so that torch.compile fuses the conversions from and to
// bf16 into the neighboring kernels: converting inside the op cost ~15 us per call, 3-4 % of a decoding step.
//
// torch.ops.frame_vk.kv_buffer(size) allocates vLLM's KV cache in Vulkan memory, and torch.ops.frame_vk.attention()
// computes the attention of prompt chunks over the int8 KV cache of vllm-frame's cpu_attn_quant on the GPU
// (attn_*.comp), reading the cache through buffer device addresses (it is larger than maxStorageBufferRange).
//
// Batches of FRAME_VK_KAI_MIN_ROWS to FRAME_VK_MIN_TOKENS rows on the CPU (the verification of 4 or more drafted
// tokens) call KleidiAI's micro-kernel directly (kai_rows()) instead of PyTorch's _dyn_quant_matmul_4bit.
//
// The routed experts of Qwen4's prompts (vllm-frame/qwen4): torch.ops.frame_vk.host_buffer(size, unit) allocates the
// expert cache as a memfd that the GPU imports as dma-bufs (udmabuf), so that the SSD's O_DIRECT reads land where
// both the CPU and the GPU read them (O_DIRECT into memory that Vulkan allocated fails with EFAULT). moe_begin(x),
// moe_submit(...) for each batch of experts, and moe_finish(out) compute a share of a layer's experts on the GPU
// (gemm_q4.comp with GROUPED, moe_act.comp, moe_sum.comp).
#include <arm_neon.h>
#include <fcntl.h>
#include <linux/udmabuf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <ATen/Parallel.h>
#include <torch/all.h>
#include <torch/library.h>
#include <vulkan/vulkan.h>

#include <kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm.h>
#include <kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// gemm_q4_spv, gemm_q4_bf16_spv, gemv_q4_spv, attn_*_spv: SPIR-V from glslangValidator, as `xxd -i` arrays
#include "frame_vk_shaders.h"
// kai8::tile, the GEMM micro-kernel of kai_rows()
#include "kai8.h"

namespace {

#define VK_CHECK(x)                                                                                    \
  do {                                                                                                 \
    const VkResult r_ = (x);                                                                           \
    if (r_ != VK_SUCCESS) throw std::runtime_error(std::string(#x " failed: ") + std::to_string(r_)); \
  } while (0)

int64_t env_int(const char* name, int64_t dflt) {
  const char* s = getenv(name);
  return s ? std::atoll(s) : dflt;
}

// The tile of gemm_q4.comp: BM rows (tokens) x BN columns (output features) per workgroup. The environment variables
// are for trying shaders built with other tiles (FRAME_VK_SHADER_DIR, see bench_shaders.py).
const int64_t kBM = env_int("FRAME_VK_GEMM_BM", 64), kBN = env_int("FRAME_VK_GEMM_BN", 128);
constexpr int64_t kGroup = 32;
// The fewest rows that the GPU computes when the CPU takes a share.
constexpr int64_t kMinGpuRows = 128;
const uint32_t kGemmSubgroup = uint32_t(env_int("FRAME_VK_GEMM_SUBGROUP", 0));
// gemm_q8.comp's tile (its BM and BN)
const int64_t kQ8BM = env_int("FRAME_VK_Q8_BM", 128), kQ8BN = env_int("FRAME_VK_Q8_BN", 128);
// The rows per workgroup of attn_qk.comp, with 64 keys.
const int64_t kQkBM = env_int("FRAME_VK_QK_BM", 128);
// The tile of attn_pv.comp: BM rows x BN dims per workgroup.
const int64_t kPvBM = env_int("FRAME_VK_PV_BM", 64), kPvBN = env_int("FRAME_VK_PV_BN", 128);

struct Buf {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  void* ptr = nullptr;
  size_t size = 0;
  VkDeviceAddress addr = 0;  // only for buffers allocated with device_address
};

struct Pipe {
  VkPipeline pipe = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  uint32_t nbind = 0, pc_size = 0;
  std::string name;
};

class Ctx {
 public:
  // Command buffers that can be in flight at the same time (see Slot).
  static constexpr int kSlots = 4;

  // Development settings (bench_shaders.py): FRAME_VK_TIMESTAMPS=1 times each dispatch on the GPU (timings()),
  // FRAME_VK_SHADER_STATS=1 prints the driver's compiler statistics of each shader, and FRAME_VK_SHADER_DIR is a
  // directory whose NAME.spv files replace the embedded shaders.
  Ctx() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "frame_vk";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst_));
    uint32_t n = 1;
    const VkResult r = vkEnumeratePhysicalDevices(inst_, &n, &phys_);
    if (n == 0 || (r != VK_SUCCESS && r != VK_INCOMPLETE)) throw std::runtime_error("no Vulkan device");
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys_, &props);
    name_ = props.deviceName;
    max_range_ = props.limits.maxStorageBufferRange;
    ts_period_ = props.limits.timestampPeriod;

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    vkGetPhysicalDeviceFeatures2(phys_, &f2);
    if (!f11.storageBuffer16BitAccess || !f12.shaderInt8 || !f13.shaderIntegerDotProduct)
      throw std::runtime_error(name_ + " lacks 16-bit storage, int8 or integer dot products");
    // The attention reads the KV cache through buffer device addresses (64-bit).
    bda_ = f12.bufferDeviceAddress && f2.features.shaderInt64;

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &nq, qf.data());
    qfam_ = UINT32_MAX;
    for (uint32_t i = 0; i < nq && qfam_ == UINT32_MAX; ++i)
      if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) qfam_ = i;
    if (qfam_ == UINT32_MAX) throw std::runtime_error("no compute queue");

    // Host-visible, coherent and cached: the CPU reads the weights in it as fast as from malloc (43 vs 41 GB/s).
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys_, &mp);
    const VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    memtype_ = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount && memtype_ == UINT32_MAX; ++i)
      if ((mp.memoryTypes[i].propertyFlags & want) == want) memtype_ = i;
    if (memtype_ == UINT32_MAX) throw std::runtime_error("no host-visible, coherent and cached memory type");

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    e13.shaderIntegerDotProduct = VK_TRUE;
    e13.subgroupSizeControl = VK_TRUE;
    e13.computeFullSubgroups = VK_TRUE;
    VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &e13};
    e12.shaderInt8 = VK_TRUE;
    e12.storageBuffer8BitAccess = VK_TRUE;
    e12.bufferDeviceAddress = bda_;
    VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &e12};
    e11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures2 e2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &e11};
    e2.features.shaderInt16 = VK_TRUE;
    e2.features.shaderInt64 = bda_;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &e2};
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR epf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    std::vector<const char*> exts;
    if (shader_stats_) {
      epf.pipelineExecutableInfo = VK_TRUE;
      e13.pNext = &epf;
      exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    }
    // dma-buf import, for the expert cache of Qwen4's prompts (host_buffer)
    {
      uint32_t ne = 0;
      vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, nullptr);
      std::vector<VkExtensionProperties> ep(ne);
      vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, ep.data());
      int found = 0;
      for (const auto& e : ep)
        found += !strcmp(e.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) ||
                 !strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
      dmabuf_ = found == 2 && bda_;
      if (dmabuf_) {
        exts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        exts.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
      }
    }
    dci.enabledExtensionCount = uint32_t(exts.size());
    dci.ppEnabledExtensionNames = exts.data();
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VK_CHECK(vkCreateDevice(phys_, &dci, nullptr, &dev_));
    vkGetDeviceQueue(dev_, qfam_, 0, &queue_);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = qfam_;
    VK_CHECK(vkCreateCommandPool(dev_, &pci, nullptr, &pool_));
    for (Cmd& c : cmds_) {
      VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      cai.commandPool = pool_;
      cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cai.commandBufferCount = 1;
      VK_CHECK(vkAllocateCommandBuffers(dev_, &cai, &c.cmd));
      VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
      VK_CHECK(vkCreateFence(dev_, &fci, nullptr, &c.fence));
      if (timestamps_) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = kQueries;
        VK_CHECK(vkCreateQueryPool(dev_, &qi, nullptr, &c.queries));
      }
    }
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpi.maxSets = 64;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(dev_, &dpi, nullptr, &dpool_));

    gemm_ = pipeline("gemm_q4", gemm_q4_spv, gemm_q4_spv_len, 4, 16, kGemmSubgroup);
    gemm_bf16_ = pipeline("gemm_q4_bf16", gemm_q4_bf16_spv, gemm_q4_bf16_spv_len, 4, 16, kGemmSubgroup);
    gemm_q8_ = pipeline("gemm_q8", gemm_q8_spv, gemm_q8_spv_len, 6, 16, kGemmSubgroup);
    gemm_q8_bf16_ = pipeline("gemm_q8_bf16", gemm_q8_bf16_spv, gemm_q8_bf16_spv_len, 6, 16, kGemmSubgroup);
    if (bda_) {
      gemv_ = pipeline("gemv_q4", gemv_q4_spv, gemv_q4_spv_len, 3, 8 + 5 * 4);
      attn_qk_ = pipeline("attn_qk", attn_qk_spv, attn_qk_spv_len, 8, 12 * 4);
      attn_norm_ = pipeline("attn_norm", attn_norm_spv, attn_norm_spv_len, 4, 2 * 4);
      attn_pv_ = pipeline("attn_pv", attn_pv_spv, attn_pv_spv_len, 4, 7 * 4);
      attn_out_ = pipeline("attn_out", attn_out_spv, attn_out_spv_len, 3, 6 * 4);
      moe_gu_ = pipeline("moe_gu", moe_gu_spv, moe_gu_spv_len, 5, 16);
      moe_dn_ = pipeline("moe_dn", moe_dn_spv, moe_dn_spv_len, 4, 16);
      moe_act_ = pipeline("moe_act", moe_act_spv, moe_act_spv_len, 3, 4);
      moe_sum_ = pipeline("moe_sum", moe_sum_spv, moe_sum_spv_len, 4, 4);
    }
  }

  const std::string& name() const { return name_; }
  // The most Vulkan memory allocated since the last reset_peak().
  size_t peak() const { return peak_; }
  void reset_peak() { peak_ = bytes_; }
  size_t max_range() const { return max_range_; }
  bool has_attention() const { return bda_; }
  const Pipe& gemv() const { return gemv_; }
  const Pipe& attn_qk() const { return attn_qk_; }
  const Pipe& attn_norm() const { return attn_norm_; }
  const Pipe& attn_pv() const { return attn_pv_; }
  const Pipe& attn_out() const { return attn_out_; }
  bool has_moe() const { return bda_ && dmabuf_; }
  const Pipe& moe_gu() const { return moe_gu_; }
  const Pipe& moe_dn() const { return moe_dn_; }
  const Pipe& moe_act() const { return moe_act_; }
  const Pipe& moe_sum() const { return moe_sum_; }

  // A buffer over a dma-buf (its fd is owned by Vulkan afterwards), read by the shaders through its address; not
  // mapped (the CPU uses the memory that the dma-buf was made from).
  Buf import_dmabuf(int fd, size_t size) {
    Buf b;
    b.size = size;
    VkExternalMemoryBufferCreateInfo ebi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ebi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ebi};
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VK_CHECK(vkCreateBuffer(dev_, &bci, nullptr, &b.buf));
    auto fd_props = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(vkGetDeviceProcAddr(dev_, "vkGetMemoryFdPropertiesKHR"));
    VkMemoryFdPropertiesKHR fp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    VK_CHECK(fd_props(dev_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fp));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev_, b.buf, &req);
    const uint32_t types = fp.memoryTypeBits & req.memoryTypeBits;
    if (!types) throw std::runtime_error("no memory type for the dma-buf");
    VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    imp.fd = fd;
    VkMemoryAllocateFlagsInfo mfi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &imp};
    mfi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &mfi};
    mai.allocationSize = size;
    // the coherent and cached type if allowed (memtype_): the GPU then sees what the CPU wrote and has not yet written
    // back; with the first type of the dma-buf (not cached), the GPU read stale memory after the CPU's writes
    mai.memoryTypeIndex = (types >> memtype_ & 1) ? memtype_ : uint32_t(__builtin_ctz(types));
    VK_CHECK(vkAllocateMemory(dev_, &mai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(dev_, b.buf, b.mem, 0));
    VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    ai.buffer = b.buf;
    b.addr = vkGetBufferDeviceAddress(dev_, &ai);
    return b;
  }

  // device_address: for a buffer that the shaders read through its address (b.addr) rather than a binding, which
  // may then be larger than maxStorageBufferRange.
  Buf alloc(size_t size, bool device_address = false) {
    Buf b;
    b.size = size;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (device_address) bci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VK_CHECK(vkCreateBuffer(dev_, &bci, nullptr, &b.buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev_, b.buf, &req);
    VkMemoryAllocateFlagsInfo mfi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    mfi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, device_address ? &mfi : nullptr};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memtype_;
    const VkResult r = vkAllocateMemory(dev_, &mai, nullptr, &b.mem);
    if (r != VK_SUCCESS) {
      vkDestroyBuffer(dev_, b.buf, nullptr);
      throw std::runtime_error("vkAllocateMemory of " + std::to_string(size) + " bytes failed: " + std::to_string(r));
    }
    VK_CHECK(vkBindBufferMemory(dev_, b.buf, b.mem, 0));
    VK_CHECK(vkMapMemory(dev_, b.mem, 0, VK_WHOLE_SIZE, 0, &b.ptr));
    bytes_ += size;
    peak_ = std::max(peak_, bytes_);
    if (device_address) {
      VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
      ai.buffer = b.buf;
      b.addr = vkGetBufferDeviceAddress(dev_, &ai);
    }
    return b;
  }

  void free(Buf& b) {
    if (b.buf == VK_NULL_HANDLE) return;
    bytes_ -= b.size;
    vkUnmapMemory(dev_, b.mem);
    vkDestroyBuffer(dev_, b.buf, nullptr);
    vkFreeMemory(dev_, b.mem, nullptr);
    b = Buf();
  }

  // Grow a scratch buffer to at least `size` bytes.
  void reserve(Buf& b, size_t size) {
    if (b.size >= size) return;
    free(b);
    b = alloc(size);
  }

  // Start multiplying the quantized activations (rows x K, see quantize_rows) by the weight w on the GPU, in the
  // command buffer of slot s: yout = x * w^T (rows x N, float32 or bf16). wait(s) waits for the result.
  void submit(int s, const Buf& w, size_t w_size, uint32_t rows, uint32_t N, uint32_t K, uint32_t wstride,
              const Buf& xq, const Buf& sx, const Buf& yout, bool bf16 = false) {
    begin(s);
    const uint32_t pcg[4] = {rows, N, K, wstride};
    const Pipe& p = bf16 ? gemm_bf16_ : gemm_;
    const VkDescriptorSet ds = set(s, p, {{w.buf, w_size},
                                          {xq.buf, size_t(rows) * K},
                                          {sx.buf, size_t(rows) * 8},
                                          {yout.buf, size_t(rows) * N * (bf16 ? 2 : 4)}});
    dispatch(s, p, ds, pcg, uint32_t((N + kBN - 1) / kBN), uint32_t((rows + kBM - 1) / kBM));
    end_submit(s);
  }

  // The same for int8 weights as they are in the CPU's memory (gemm_q8.comp): w [N, K], their scales ws [N, K / 32]
  // and row sums rs [N].
  // The rows of xq and sx start at row xm0 of these buffers, those of yout at row ym0.
  void submit_q8(int s, const Buf& w, const Buf& ws, const Buf& rs, uint32_t xm0, uint32_t ym0, uint32_t rows,
                 uint32_t N, uint32_t K, const Buf& xq, const Buf& sx, const Buf& yout, bool bf16) {
    begin(s);
    const uint32_t pcg[4] = {rows, N, K, 0};
    const Pipe& p = bf16 ? gemm_q8_bf16_ : gemm_q8_;
    const size_t yb = bf16 ? 2 : 4;
    const VkDescriptorSet ds = set(s, p, {{w.buf, size_t(N) * K},
                                          {xq.buf, size_t(rows) * K, size_t(xm0) * K},
                                          {sx.buf, size_t(rows) * 8, size_t(xm0) * 8},
                                          {yout.buf, size_t(rows) * N * yb, size_t(ym0) * N * yb},
                                          {ws.buf, size_t(N) * K / 32 * 4},
                                          {rs.buf, size_t(N) * 4}});
    dispatch(s, p, ds, pcg, uint32_t((N + kQ8BN - 1) / kQ8BN), uint32_t((rows + kQ8BM - 1) / kQ8BM));
    end_submit(s);
  }

  struct Bind {
    VkBuffer buf;
    size_t size;
    size_t offset = 0;  // a multiple of minStorageBufferOffsetAlignment (64 on the Adreno 750)
  };

  // Recording of the command buffer of slot s: begin(s), set() and dispatch() as needed, barrier() between dependent
  // dispatches, end_submit(s), then wait(s). Each command buffer starts after the shader writes of the ones
  // submitted before it (they share the GPU's scratch buffers).
  void begin(int s) {
    VkCommandBuffer cmd = cmds_[s].cmd;
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    if (timestamps_) vkCmdResetQueryPool(cmd, cmds_[s].queries, 0, kQueries);
    barrier(s);
  }

  // A descriptor set of the buffers of p's bindings, freed by wait(s).
  VkDescriptorSet set(int s, const Pipe& p, const std::vector<Bind>& binds) {
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = dpool_;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &p.dsl;
    VkDescriptorSet ds;
    VK_CHECK(vkAllocateDescriptorSets(dev_, &dai, &ds));
    cmds_[s].sets.push_back(ds);
    std::vector<VkDescriptorBufferInfo> infos(binds.size());
    std::vector<VkWriteDescriptorSet> writes(binds.size());
    for (size_t i = 0; i < binds.size(); ++i) {
      infos[i] = {binds[i].buf, binds[i].offset, binds[i].size};
      writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      writes[i].dstSet = ds;
      writes[i].dstBinding = uint32_t(i);
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(dev_, uint32_t(writes.size()), writes.data(), 0, nullptr);
    return ds;
  }

  void dispatch(int s, const Pipe& p, VkDescriptorSet ds, const void* pc, uint32_t gx, uint32_t gy, uint32_t gz = 1) {
    VkCommandBuffer cmd = cmds_[s].cmd;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.pc_size, pc);
    Cmd& c = cmds_[s];
    const uint32_t q = uint32_t(c.timed.size()) * 2;
    const bool time = timestamps_ && q + 2 <= kQueries;
    if (time) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c.queries, q);
    vkCmdDispatch(cmd, gx, gy, gz);
    if (time) {
      vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c.queries, q + 1);
      c.timed.push_back(p.name);
    }
  }

  // The writes of the previous dispatches visible to the next ones.
  void barrier(int s) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmds_[s].cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         1, &mb, 0, nullptr, 0, nullptr);
  }

  void end_submit(int s) {
    VkCommandBuffer cmd = cmds_[s].cmd;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                         0, nullptr);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VK_CHECK(vkQueueSubmit(queue_, 1, &si, cmds_[s].fence));
  }

  void wait(int s) {
    Cmd& c = cmds_[s];
    const VkResult r = vkWaitForFences(dev_, 1, &c.fence, VK_TRUE, UINT64_MAX);
    vkResetFences(dev_, 1, &c.fence);
    if (!c.sets.empty()) vkFreeDescriptorSets(dev_, dpool_, uint32_t(c.sets.size()), c.sets.data());
    c.sets.clear();
    VK_CHECK(r);
    if (!c.timed.empty()) {
      std::vector<uint64_t> t(c.timed.size() * 2);
      VK_CHECK(vkGetQueryPoolResults(dev_, c.queries, 0, uint32_t(t.size()), t.size() * 8, t.data(), 8,
                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      for (size_t i = 0; i < c.timed.size(); ++i) {
        auto& [n, ms] = timings_[c.timed[i]];
        ++n;
        ms += double(t[2 * i + 1] - t[2 * i]) * ts_period_ * 1e-6;
      }
      c.timed.clear();
    }
  }

  // The dispatches and their GPU time per shader since the last call, as lines of "name count ms".
  std::string timings() {
    std::string out;
    for (const auto& [name, t] : timings_)
      out += name + " " + std::to_string(t.first) + " " + std::to_string(t.second) + "\n";
    timings_.clear();
    return out;
  }

 private:
  // subgroup: the subgroup size the shader needs (0: the driver's choice).
  Pipe pipeline(const char* name, const unsigned char* spv, unsigned int len, uint32_t nbind, uint32_t pc_size,
                uint32_t subgroup = 0) {
    std::vector<uint32_t> code((len + 3) / 4);
    memcpy(code.data(), spv, len);
    if (const char* dir = getenv("FRAME_VK_SHADER_DIR")) {
      if (FILE* f = fopen((std::string(dir) + "/" + name + ".spv").c_str(), "rb")) {
        fseek(f, 0, SEEK_END);
        len = static_cast<unsigned int>(ftell(f));
        rewind(f);
        code.assign((len + 3) / 4, 0);
        const size_t n = fread(code.data(), 1, len, f);
        fclose(f);
        if (n != len) throw std::runtime_error(std::string("cannot read the shader ") + name);
        fprintf(stderr, "frame_vk: %s.spv from %s\n", name, dir);
      }
    }
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = len;
    smi.pCode = code.data();
    VkShaderModule sm;
    VK_CHECK(vkCreateShaderModule(dev_, &smi, nullptr, &sm));
    std::vector<VkDescriptorSetLayoutBinding> binds(nbind);
    for (uint32_t i = 0; i < nbind; ++i)
      binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = nbind;
    dli.pBindings = binds.data();
    Pipe p;
    p.name = name;
    p.nbind = nbind;
    p.pc_size = pc_size;
    VK_CHECK(vkCreateDescriptorSetLayout(dev_, &dli, nullptr, &p.dsl));
    const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p.dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(dev_, &pli, nullptr, &p.layout));
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                 nullptr,
                 0,
                 VK_SHADER_STAGE_COMPUTE_BIT,
                 sm,
                 "main",
                 nullptr};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rss.requiredSubgroupSize = subgroup;
    if (subgroup) {
      cpi.stage.pNext = &rss;
      cpi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    cpi.layout = p.layout;
    if (shader_stats_) cpi.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    VK_CHECK(vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &cpi, nullptr, &p.pipe));
    vkDestroyShaderModule(dev_, sm, nullptr);
    if (shader_stats_) print_stats(p);
    return p;
  }

  // The compiler statistics of a pipeline (Turnip: instructions, registers, waves, ...) on one line of stderr.
  void print_stats(const Pipe& p) {
    const auto get =
        PFN_vkGetPipelineExecutableStatisticsKHR(vkGetDeviceProcAddr(dev_, "vkGetPipelineExecutableStatisticsKHR"));
    VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
    ei.pipeline = p.pipe;
    uint32_t n = 0;
    if (!get || get(dev_, &ei, &n, nullptr) != VK_SUCCESS) return;
    std::vector<VkPipelineExecutableStatisticKHR> st(n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
    if (get(dev_, &ei, &n, st.data()) != VK_SUCCESS) return;
    std::string line = "frame_vk stats of " + p.name + ":";
    for (const auto& x : st) {
      const double v = x.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR  ? x.value.f64
                       : x.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR ? double(x.value.b32)
                                                                                       : double(x.value.u64);
      char buf[320];
      snprintf(buf, sizeof buf, " %s=%g;", x.name, v);
      line += buf;
    }
    fprintf(stderr, "%s\n", line.c_str());
  }

  static constexpr uint32_t kQueries = 512;
  const bool timestamps_ = env_int("FRAME_VK_TIMESTAMPS", 0) != 0;
  const bool shader_stats_ = env_int("FRAME_VK_SHADER_STATS", 0) != 0;
  double ts_period_ = 1.0;
  std::map<std::string, std::pair<int64_t, double>> timings_;
  VkInstance inst_ = VK_NULL_HANDLE;
  VkPhysicalDevice phys_ = VK_NULL_HANDLE;
  VkDevice dev_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t qfam_ = 0, memtype_ = 0;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  struct Cmd {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets;
    VkQueryPool queries = VK_NULL_HANDLE;
    std::vector<std::string> timed;  // the shader of each timed dispatch
  };
  Cmd cmds_[kSlots];
  VkDescriptorPool dpool_ = VK_NULL_HANDLE;
  Pipe gemm_, gemm_bf16_, gemm_q8_, gemm_q8_bf16_, gemv_, attn_qk_, attn_norm_, attn_pv_, attn_out_, moe_gu_, moe_dn_, moe_act_, moe_sum_;
  std::string name_;
  size_t max_range_ = 0, bytes_ = 0, peak_ = 0;
  bool bda_ = false, dmabuf_ = false;
};

// Recursive: releasing a slot can free an output tensor, whose deleter (release_out) locks it too.
std::recursive_mutex g_mutex;
Ctx* g_ctx = nullptr;
bool g_failed = false;
// The adopted weights by the address of their mapped memory.
std::unordered_map<const void*, Buf> g_weights;
size_t g_weight_bytes = 0;
// The outputs: Vulkan buffers that the returned tensors own, reused when the tensors are freed (by the address of
// their memory), so that the GPU writes the results where PyTorch reads them.
std::unordered_map<const void*, Buf> g_out_used;
std::vector<Buf> g_out_free;
// The float32 output when it does not fit in one buffer (rows are then processed in chunks).
Buf g_yout;
void parallel_copy(void* dst, const void* src, size_t n) {
  at::parallel_for(0, int64_t(n), int64_t(1) << 20, [&](int64_t a, int64_t b) {
    memcpy(static_cast<char*>(dst) + a, static_cast<const char*>(src) + a, size_t(b - a));
  });
}

// The work on the GPU, in slots of a command buffer each (Ctx::kSlots), so that several can be in flight: the CPU
// prepares the next while the GPU computes the previous (prefill pipelined over two halves of a chunk, see
// frame_prefill.py). Each slot has the buffers that the CPU writes for its work, and a ticket by which the caller
// collects the result. The buffers that only the GPU uses (the attention's probabilities) are shared: the command
// buffers run one after another.
struct Slot {
  int64_t ticket = 0;  // 0: free
  bool inflight = false;
  Buf xq, sx;                // the activations quantized to uint8, and their scales and zero points
  Buf aq, asq, aqs, ka, aout;  // the attention's quantized queries, their scales and sums, the key addresses, output
  at::Tensor y;              // the output of a linear layer
  at::Tensor x, w;           // its input and weight, if the CPU computes its last rows (from row mg, see linear_result)
  int64_t mg = 0;
  char* out = nullptr;       // the attention output, copied there from aout when complete
  size_t out_bytes = 0;
};
Slot g_slots[Ctx::kSlots];
int64_t g_next_ticket = 1;
// The ticket of an attention() with async = true, completed by attention_wait().
int64_t g_attn_ticket = 0;

// A free slot with a new ticket (g_mutex held).
int acquire() {
  for (int s = 0; s < Ctx::kSlots; ++s)
    if (g_slots[s].ticket == 0) {
      g_slots[s].ticket = g_next_ticket++;
      return s;
    }
  throw std::runtime_error("frame_vk: all command buffers are in use");
}

// Wait for the slot's work and copy the attention output, if any.
void complete(int s) {
  Slot& sl = g_slots[s];
  if (!sl.inflight) return;
  g_ctx->wait(s);
  sl.inflight = false;
  if (sl.out) {
    parallel_copy(sl.out, sl.aout.ptr, sl.out_bytes);
    sl.out = nullptr;
  }
}

void release_slot(int s) {
  complete(s);
  g_slots[s].ticket = 0;
  g_slots[s].y = at::Tensor();
  g_slots[s].x = at::Tensor();
  g_slots[s].w = at::Tensor();
}

int slot_of(int64_t ticket) {
  for (int s = 0; s < Ctx::kSlots; ++s)
    if (g_slots[s].ticket == ticket) return s;
  throw std::runtime_error("frame_vk: unknown ticket " + std::to_string(ticket));
}

// Grow a buffer that the GPU work in flight may use, after that work.
void reserve_shared(Buf& b, size_t size) {
  if (b.size >= size) return;
  for (int s = 0; s < Ctx::kSlots; ++s) complete(s);
  g_ctx->reserve(b, size);
}

// Wait for the attention() still running on the GPU, if any, and copy its output (g_mutex held).
void finish_attention() {
  if (!g_attn_ticket) return;
  release_slot(slot_of(g_attn_ticket));
  g_attn_ticket = 0;
}

int64_t min_tokens() {
  static const int64_t v = env_int("FRAME_VK_MIN_TOKENS", 128);
  return v;
}

// Log the path of the first linear calls and the adopted weights (FRAME_VK_DEBUG=1).
bool debug() {
  static const bool v = env_int("FRAME_VK_DEBUG", 0) != 0;
  return v;
}

// FRAME_VK_GEMV_MIN_MB > 0: weights of at least this size that are larger than maxStorageBufferRange (the lm_head)
// are adopted into Vulkan memory with a device address, and their products with a few rows (decoding and speculative
// steps) are shared between the GPU (gemv_q4.comp) and KleidiAI on the CPU, which then read the weights from memory
// at the same time. Off by default: alone, the GPU reads the lm_head faster (3 rows: 7.2 vs 9.5 ms), but in the
// server it idles between the decoding steps at its lowest clock, and the logits took 21 instead of 12 ms (README.md).
int64_t gemv_min_bytes() {
  static const int64_t v = env_int("FRAME_VK_GEMV_MIN_MB", 0) << 20;
  return v;
}

// Percentage of the rows of such a product that KleidiAI computes on the CPU.
int64_t gemv_cpu_share() {
  static const int64_t v = env_int("FRAME_VK_GEMV_CPU_SHARE", 30);
  return v;
}

// FRAME_VK_STATS=n: every n GPU calls, log where the time of the prompt chunks went (the GEMMs and attention on the
// GPU, waiting for them, and the CPU's own work between the calls).
struct Stats {
  using Clock = std::chrono::steady_clock;
  int64_t every = env_int("FRAME_VK_STATS", 0), calls = 0;
  Clock::time_point first;
  double linear = 0, wait = 0, quant = 0, cpu = 0, attn = 0, attn_wait = 0;
  static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
  void call() {
    if (calls++ == 0) first = Clock::now();
  }
  void maybe_log() {
    if (calls < every) return;
    const double wall = since(first);
    fprintf(stderr,
            "frame_vk stats: %lld calls in %.3f s: GEMMs %.3f s (quantizing %.3f, CPU share %.3f, waiting %.3f), "
            "attention %.3f s (waiting %.3f), elsewhere %.3f s\n",
            static_cast<long long>(calls), wall, linear, quant, cpu, wait, attn, attn_wait, wall - linear - attn);
    *this = Stats();
  }
};
Stats g_stats;

// Percentage of the rows that KleidiAI computes on the CPU while the GPU computes the others. 20 % was fastest
// (README.md): prompts +16 % at 2k tokens and +8 % at 16k against 0 %, while 25-30 % were slower at 16k.
int64_t cpu_share() {
  static const int64_t v = env_int("FRAME_VK_CPU_SHARE", 20);
  return v;
}

// The Vulkan context, created on first use; nullptr if there is no usable GPU (then everything stays on the CPU).
Ctx* ctx() {
  if (g_ctx || g_failed) return g_ctx;
  try {
    g_ctx = new Ctx();
    fprintf(stderr, "frame_vk: using %s for matrix multiplications of >= %lld tokens\n", g_ctx->name().c_str(),
            static_cast<long long>(min_tokens()));
  } catch (const std::exception& e) {
    fprintf(stderr, "frame_vk: no GPU, the linear layers stay on the CPU: %s\n", e.what());
    g_failed = true;
  }
  return g_ctx;
}

void release_out(void* ptr) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  auto it = g_out_used.find(ptr);
  if (it == g_out_used.end()) return;
  g_out_free.push_back(it->second);
  g_out_used.erase(it);
  // Keep a few free buffers of the sizes in use; free the oldest beyond that.
  if (g_out_free.size() > 8) {
    g_ctx->free(g_out_free.front());
    g_out_free.erase(g_out_free.begin());
  }
}

// An output tensor of M x N (float32 or bf16, of options) in a Vulkan buffer (at most maxStorageBufferRange), owned
// by the tensor.
at::Tensor out_tensor(int64_t M, int64_t N, const at::TensorOptions& options, Buf& buf) {
  const size_t size = size_t(M) * N * c10::elementSize(options.dtype().toScalarType());
  // The smallest free buffer that is large enough but not more than twice the size.
  size_t best = g_out_free.size();
  for (size_t i = 0; i < g_out_free.size(); ++i)
    if (g_out_free[i].size >= size && g_out_free[i].size <= 2 * size &&
        (best == g_out_free.size() || g_out_free[i].size < g_out_free[best].size))
      best = i;
  if (best < g_out_free.size()) {
    buf = g_out_free[best];
    g_out_free.erase(g_out_free.begin() + best);
  } else {
    buf = g_ctx->alloc(size);
  }
  g_out_used[buf.ptr] = buf;
  return at::from_blob(buf.ptr, {M, N}, [](void* p) { release_out(p); }, options);
}

void release(void* ptr) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  auto it = g_weights.find(ptr);
  if (it == g_weights.end()) return;
  g_weight_bytes -= it->second.size;
  g_ctx->free(it->second);
  g_weights.erase(it);
}

// Bytes per block of 8 rows of KleidiAI's qsi4c32p8x8 layout: per group of 32 values 8 x 16 bytes of int4 and 8 bf16
// scales, then 8 float row sums and 8 float biases.
int64_t block_stride(int64_t K) { return 8 * (16 + 2) * (K / kGroup) + 8 * 4 * 2; }

// Whether the packed weight w (of unknown shape) has a nonzero bias: KleidiAI stores it after each block of 8 rows.
// Checks the last block, whose bias ends the buffer; good enough for rejecting layers with biases.
bool has_bias(const at::Tensor& w) {
  if (w.nbytes() < 32) return true;
  const float* b = reinterpret_cast<const float*>(static_cast<const char*>(w.data_ptr()) + w.nbytes() - 32);
  for (int i = 0; i < 8; ++i)
    if (b[i] != 0.0f) return true;
  return false;
}

at::Tensor adopt(const at::Tensor& w) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  Ctx* c = ctx();
  if (!c || !w.is_contiguous() || w.device().type() != at::kCPU) return w;
  // Larger than a binding can be: only for gemv_q4.comp, which reads it by address.
  const bool big = size_t(w.nbytes()) > c->max_range();
  if (big && (!c->has_attention() || gemv_min_bytes() <= 0 || int64_t(w.nbytes()) < gemv_min_bytes())) return w;
  if (has_bias(w)) return w;  // gemm_q4.comp does not add the bias (Gemma has none)
  Buf b;
  try {
    b = c->alloc(w.nbytes(), big);
  } catch (const std::exception& e) {
    fprintf(stderr, "frame_vk: weight stays on the CPU: %s\n", e.what());
    return w;
  }
  memcpy(b.ptr, w.data_ptr(), w.nbytes());
  g_weights[b.ptr] = b;
  g_weight_bytes += b.size;
  if (debug() || big)
    fprintf(stderr, "frame_vk: adopted %zu bytes%s, %zu MiB in all\n", b.size, big ? " for the GEMV" : "",
            g_weight_bytes >> 20);
  return at::from_blob(b.ptr, w.sizes(), w.strides(), [](void* p) { release(p); }, w.options());
}

// Quantize rows x K float32 activations per row to uint8 with a scale and a zero point for gemm_q4.comp (asymmetric,
// like KleidiAI's qai8dx activations: the range from min(x, 0) to max(x, 0) in 255 steps, x = scale * (xq - zero)),
// stored in sx as (scale, zero) per row. Done by the CPU while copying them into Vulkan memory, which moves a quarter
// of the bytes of the float32 values. The symmetric int8 of the first version (absmax / 127) lost a bit of the range
// of skewed rows such as the GELU outputs: the KL divergence of prompts with all rows on the GPU was twice the noise
// floor (README.md).
void quantize_rows(const float* x, int64_t rows, int64_t K, uint8_t* xq, float* sx) {
  at::parallel_for(0, rows, 8, [&](int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float* xr = x + r * K;
      float32x4_t lo4 = vdupq_n_f32(0.0f), hi4 = vdupq_n_f32(0.0f);
      for (int64_t k = 0; k < K; k += 4) {
        const float32x4_t v = vld1q_f32(xr + k);
        lo4 = vminq_f32(lo4, v);
        hi4 = vmaxq_f32(hi4, v);
      }
      const float lo = vminvq_f32(lo4), hi = vmaxvq_f32(hi4);
      const float scale = hi > lo ? (hi - lo) / 255.0f : 1.0f;
      const float zero = std::min(255.0f, std::max(0.0f, std::nearbyint(-lo / scale)));
      sx[2 * r] = scale;
      sx[2 * r + 1] = zero;
      const float32x4_t inv = vdupq_n_f32(1.0f / scale);
      const int32x4_t z = vdupq_n_s32(int32_t(zero));
      uint8_t* qr = xq + r * K;
      for (int64_t k = 0; k < K; k += 16) {
        int16x8_t h[2];
        for (int t = 0; t < 2; ++t) {
          // round to nearest, ties to even
          const int32x4_t a = vaddq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + k + 8 * t), inv)), z);
          const int32x4_t b = vaddq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + k + 8 * t + 4), inv)), z);
          h[t] = vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
        }
        vst1q_u8(qr + k, vcombine_u8(vqmovun_s16(h[0]), vqmovun_s16(h[1])));
      }
    }
  });
}

// FRAME_VK_KAI_MIN_ROWS (0: off): the smallest batch of rows for kai_rows().
int64_t kai_min_rows() {
  static const int64_t v = env_int("FRAME_VK_KAI_MIN_ROWS", 5);
  return v;
}

#define KAI_MM(f) kai_##f##_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm

// x (M x K float32) times a weight packed by _dyn_quant_pack_4bit_weight (group size 32), with the same results as
// PyTorch's _dyn_quant_matmul_4bit, which uses KleidiAI's GEMM micro-kernel for M > 1. PyTorch gives each thread an
// equal share of the columns, and the micro-kernel loops over its rows in tiles of 4 outside the columns, so it reads
// each thread's share of the weight from DRAM again for every 4 rows. Here the threads take blocks of 32 columns
// (~46 KiB of E4B's weights) from a shared counter, so a block stays in the cache for all the row tiles, and the
// faster X4 core takes more blocks than the A720s: 5-8 rows 2.2-2.4 instead of 2.9-3.1 ms per layer of E4B. Beyond
// that the micro-kernel is bound by its arithmetic (~350 GMAC/s on the 5 big cores with the weights in the cache),
// and kai8::tile (8 rows x 4 columns, kai8.h) issues fewer instructions than KleidiAI's 4 x 8: 1.9-2.1 ms.
// With out, the result goes there (M x N float32, contiguous), and an undefined tensor is returned.
at::Tensor kai_rows(const at::Tensor& x, const at::Tensor& w, int64_t K, int64_t N, float* out = nullptr) {
  constexpr int64_t kCols = 32;
  const int64_t M = x.size(0);
  const size_t mr = KAI_MM(get_mr)(), kr = KAI_MM(get_kr)(), sr = KAI_MM(get_sr)();
  at::Tensor lhs = at::empty(
      {int64_t(kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(M, K, mr, kr, sr))}, x.options().dtype(at::kByte));
  kai_run_lhs_quant_pack_qai8dxp_f32(M, K, mr, kr, sr, 0, x.const_data_ptr<float>(), K * sizeof(float),
                                     lhs.data_ptr());
  at::Tensor y = out ? at::Tensor() : at::empty({M, N}, x.options());
  const auto* lp = lhs.const_data_ptr<uint8_t>();
  const auto* rhs = static_cast<const uint8_t*>(w.const_data_ptr());
  float* dst = out ? out : y.data_ptr<float>();
  const int64_t blocks = (N + kCols - 1) / kCols, tiles = (M + 3) / 4, wstride = block_stride(K);
  const int64_t lhs_tile = int64_t(KAI_MM(get_lhs_packed_offset)(4, K));  // 4 * K + 32
  std::atomic<int64_t> next{0};
  at::parallel_for(0, at::get_num_threads(), 1, [&](int64_t, int64_t) {
    for (int64_t b; (b = next.fetch_add(1, std::memory_order_relaxed)) < blocks;) {
      const int64_t n0 = b * kCols;
      for (int64_t n = n0; n < std::min(N, n0 + kCols); n += 8) {
        for (int h = 0; h < 2; ++h) {
          for (int64_t t = 0; t < tiles; t += 2) {
            const int rows = int(std::min<int64_t>(8, M - 4 * t));
            float* d = dst + 4 * t * N + n + 4 * h;
            if (t + 1 < tiles) {
              kai8::tile<2>(lp + t * lhs_tile, K, rhs + n / 8 * wstride, h, d, N, rows);
            } else {
              kai8::tile<1>(lp + t * lhs_tile, K, rhs + n / 8 * wstride, h, d, N, rows);
            }
          }
        }
      }
    }
  });
  return y;
}

#undef KAI_MM

// y = x w^T for the CPU's share of the rows of a GPU product (y: those rows of the output, float32 or bf16): kai_rows
// where the weight's layout allows, which gives the same bytes as _dyn_quant_matmul_4bit and is faster for hundreds of
// rows (448 rows of Qwen4's projections: 25.4 instead of 34.0 ms for 2048 x 13920, 9.0 instead of 10.4 ms for
// 4096 x 2048; 2026-12-15).
void cpu_share_rows(const at::Tensor& x, const at::Tensor& w, int64_t group_size, int64_t K, int64_t N, at::Tensor y) {
  if (kai_min_rows() > 0 && group_size == kGroup && K % kGroup == 0 && N % 8 == 0 &&
      w.nbytes() == size_t(N / 8 * block_stride(K)) && x.scalar_type() == at::kFloat) {
    if (y.scalar_type() == at::kFloat && y.is_contiguous()) {
      kai_rows(x.contiguous(), w, K, N, y.data_ptr<float>());
    } else {
      y.copy_(kai_rows(x.contiguous(), w, K, N));
    }
    return;
  }
  y.copy_(at::_dyn_quant_matmul_4bit(x, w, group_size, K, N));
}

constexpr int64_t kGemvMaxRows = 4, kGemvMaxK = 2560;  // those of gemv_q4.comp

// x (M x K, M <= kGemvMaxRows) times a weight adopted for the GEMV (big): the GPU computes the first blocks of
// 8 rows of the weight, KleidiAI the last FRAME_VK_GEMV_CPU_SHARE percent of them meanwhile.
at::Tensor gemv(const at::Tensor& x, const at::Tensor& w, const Buf& big, int64_t K, int64_t N) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  Ctx& c = *g_ctx;
  const int64_t M = x.size(0), nb = N / 8, wstride = block_stride(K);
  const int64_t nb_cpu = std::min(nb, nb * gemv_cpu_share() / 100), nb_gpu = nb - nb_cpu;
  const at::Tensor xc = x.contiguous();
  if (nb_gpu == 0) return at::_dyn_quant_matmul_4bit(xc, w, kGroup, K, N);
  const int s = acquire();
  Slot& sl = g_slots[s];
  Buf ybuf;
  at::Tensor y = out_tensor(M, N, x.options(), ybuf);
  c.reserve(sl.xq, size_t(kGemvMaxRows) * K);
  c.reserve(sl.sx, size_t(kGemvMaxRows) * 8);
  quantize_rows(xc.data_ptr<float>(), M, K, static_cast<uint8_t*>(sl.xq.ptr), static_cast<float*>(sl.sx.ptr));
  c.begin(s);
  struct {
    uint64_t waddr;
    uint32_t M, N, K, wstride, nblocks;
  } pc{big.addr, uint32_t(M), uint32_t(N), uint32_t(K), uint32_t(wstride), uint32_t(nb_gpu)};
  const VkDescriptorSet ds =
      c.set(s, c.gemv(), {{sl.xq.buf, size_t(M) * K}, {sl.sx.buf, size_t(M) * 8}, {ybuf.buf, size_t(M) * N * 4}});
  c.dispatch(s, c.gemv(), ds, &pc, uint32_t((nb_gpu + 7) / 8), 1);
  c.end_submit(s);
  sl.inflight = true;
  if (nb_cpu) {
    // The last blocks of the packed weight are a packed weight of their own.
    const at::Tensor wb = w.view(at::kByte).reshape({-1});
    const at::Tensor tail = wb.narrow(0, nb_gpu * wstride, nb_cpu * wstride);
    y.slice(1, nb_gpu * 8).copy_(at::_dyn_quant_matmul_4bit(xc, tail, kGroup, K, nb_cpu * 8));
  }
  release_slot(s);
  return y;
}

// The Vulkan buffer of w if the GPU can multiply x (M x K float32) by it: M >= min_rows, KleidiAI's layout with the
// group size of gemm_q4.comp, and w adopted (not for the GEMV only); else a buffer without a handle.
Buf gpu_weight(const at::Tensor& x2, const at::Tensor& w, int64_t group_size, int64_t K, int64_t N, int64_t min_rows) {
  Buf wbuf;
  if (x2.size(0) >= min_rows && g_ctx && group_size == kGroup && x2.scalar_type() == at::kFloat && N % 64 == 0 &&
      K % kGroup == 0 && w.nbytes() == size_t(N / 8 * block_stride(K))) {
    std::lock_guard<std::recursive_mutex> lock(g_mutex);
    auto it = g_weights.find(w.data_ptr());
    if (it != g_weights.end() && it->second.addr == 0) wbuf = it->second;
  }
  return wbuf;
}

// Start x2 * w^T on the GPU in a new slot, for the first rows of x2 if the CPU computes the others (cpu_pct percent
// of them, see linear()); the result (float32, or bf16 if bf16) goes to sl.y (g_mutex held, the rows fit in one
// buffer).
int start_linear(const at::Tensor& xc, const at::Tensor& w, const Buf& wbuf, int64_t K, int64_t N, int64_t mg,
                 bool bf16 = false) {
  Ctx& c = *g_ctx;
  const int s = acquire();
  Slot& sl = g_slots[s];
  Buf ybuf;
  sl.y = out_tensor(xc.size(0), N, xc.options().dtype(bf16 ? at::kBFloat16 : at::kFloat), ybuf);
  c.reserve(sl.xq, size_t(mg) * K);
  c.reserve(sl.sx, size_t(mg) * 8);
  quantize_rows(xc.data_ptr<float>(), mg, K, static_cast<uint8_t*>(sl.xq.ptr), static_cast<float*>(sl.sx.ptr));
  c.submit(s, wbuf, w.nbytes(), uint32_t(mg), uint32_t(N), uint32_t(K), uint32_t(block_stride(K)), sl.xq, sl.sx, ybuf,
           bf16);
  sl.inflight = true;
  return s;
}

at::Tensor linear(const at::Tensor& x, const at::Tensor& w, int64_t group_size, int64_t in_features,
                  int64_t out_features) {
  const int64_t K = in_features, N = out_features;
  const at::Tensor x2 = x.reshape({-1, K});
  const int64_t M = x2.size(0);
  const Buf wbuf = gpu_weight(x2, w, group_size, K, N, min_tokens());
  if (M <= kGemvMaxRows && g_ctx && group_size == kGroup && x.scalar_type() == at::kFloat && K % kGroup == 0 &&
      K <= kGemvMaxK && N % 8 == 0 && w.nbytes() == size_t(N / 8 * block_stride(K))) {
    Buf big;
    {
      std::lock_guard<std::recursive_mutex> lock(g_mutex);
      auto it = g_weights.find(w.data_ptr());
      if (it != g_weights.end()) big = it->second;
    }
    if (big.addr != 0) return gemv(x2, w, big, K, N);
  }
  if (debug()) {
    static int calls = 0;
    if (M >= 16 && calls++ < 40)
      fprintf(stderr, "frame_vk: linear M=%lld N=%lld K=%lld dtype=%s known=%d -> %s\n", (long long)M,
              (long long)N, (long long)K, c10::toString(x.scalar_type()), int(g_weights.count(w.data_ptr())),
              wbuf.buf == VK_NULL_HANDLE ? "CPU" : "GPU");
  }
  if (wbuf.buf == VK_NULL_HANDLE) {
    // KleidiAI on the CPU, as vLLM's Dynamic4bitLinearKernel (its groupwise kernel takes float32 activations).
    if (kai_min_rows() > 0 && M >= kai_min_rows() && group_size == kGroup && K % kGroup == 0 && N % 8 == 0 &&
        w.nbytes() == size_t(N / 8 * block_stride(K)))
      return kai_rows(x2.to(at::kFloat).contiguous(), w, K, N);
    return at::_dyn_quant_matmul_4bit(x2.to(at::kFloat), w, group_size, K, N);
  }

  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  const auto t0 = Stats::Clock::now();
  g_stats.call();
  Ctx& c = *g_ctx;
  const at::Tensor xc = x2.contiguous();
  if (size_t(M) * std::max(N, K) * 4 <= c.max_range()) {
    // KleidiAI computes the last rows on the CPU (FRAME_VK_CPU_SHARE) while the GPU computes the others.
    int64_t mg = M - M * cpu_share() / 100;
    mg = std::min(M, std::max<int64_t>(kMinGpuRows, (mg + 31) / 32 * 32));
    const int s = start_linear(xc, w, wbuf, K, N, mg);
    const auto t1 = Stats::Clock::now();
    at::Tensor y = g_slots[s].y;
    if (mg < M) {
      cpu_share_rows(xc.slice(0, mg), w, group_size, K, N, y.slice(0, mg));
    }
    const auto t2 = Stats::Clock::now();
    release_slot(s);
    if (g_stats.every) {
      g_stats.quant += std::chrono::duration<double>(t1 - t0).count();
      g_stats.cpu += std::chrono::duration<double>(t2 - t1).count();
      g_stats.wait += Stats::since(t2);
      g_stats.linear += Stats::since(t0);
      g_stats.maybe_log();
    }
    return y;
  }
  // Too large for one buffer: in chunks of rows, copying the results.
  at::Tensor y = at::empty({M, N}, x.options());
  int64_t chunk = std::min<int64_t>(M, int64_t(c.max_range()) / (std::max(N, K) * 4));
  chunk = std::max<int64_t>(kMinGpuRows, chunk / kMinGpuRows * kMinGpuRows);
  const int s = acquire();
  Slot& sl = g_slots[s];
  c.reserve(sl.xq, size_t(chunk) * K);
  c.reserve(sl.sx, size_t(chunk) * 8);
  reserve_shared(g_yout, size_t(chunk) * N * 4);
  const float* src = xc.data_ptr<float>();
  char* dst = static_cast<char*>(y.data_ptr());
  for (int64_t m0 = 0; m0 < M; m0 += chunk) {
    const int64_t rows = std::min(chunk, M - m0);
    quantize_rows(src + m0 * K, rows, K, static_cast<uint8_t*>(sl.xq.ptr), static_cast<float*>(sl.sx.ptr));
    c.submit(s, wbuf, w.nbytes(), uint32_t(rows), uint32_t(N), uint32_t(K), uint32_t(block_stride(K)), sl.xq, sl.sx,
             g_yout);
    sl.inflight = true;
    complete(s);
    parallel_copy(dst + m0 * N * 4, g_yout.ptr, size_t(rows) * N * 4);
  }
  release_slot(s);
  return y;
}

// The asynchronous linear() for the pipelined prefill (frame_prefill.py): returns a ticket for linear_result(), or
// 0 if the GPU cannot compute it (then the caller computes it on the CPU). The GPU computes the first rows, and
// linear_result() the last cpu_pct percent of them with KleidiAI before it waits for the GPU: the CPU then does
// that while it would otherwise wait. With out_bf16, the result is bf16 instead of float32 (half the memory).
int64_t linear_submit(const at::Tensor& x, const at::Tensor& w, int64_t group_size, int64_t in_features,
                      int64_t out_features, int64_t cpu_pct, bool out_bf16) {
  const int64_t K = in_features, N = out_features;
  const at::Tensor x2 = x.reshape({-1, K});
  const Buf wbuf = gpu_weight(x2, w, group_size, K, N, 1);
  if (wbuf.buf == VK_NULL_HANDLE) return 0;
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  const int64_t M = x2.size(0);
  if (size_t(M) * std::max(N, K) * 4 > g_ctx->max_range()) return 0;
  const at::Tensor xc = x2.contiguous();
  int64_t mg = M;
  if (cpu_pct > 0 && M >= 2 * kMinGpuRows)
    mg = std::min(M, std::max<int64_t>(kMinGpuRows, (M - M * cpu_pct / 100 + 31) / 32 * 32));
  Slot& sl = g_slots[start_linear(xc, w, wbuf, K, N, mg, out_bf16)];
  sl.mg = mg;
  if (mg < M) {
    sl.x = xc;
    sl.w = w;
  }
  return sl.ticket;
}

at::Tensor linear_result(int64_t ticket) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  const int s = slot_of(ticket);
  Slot& sl = g_slots[s];
  at::Tensor y = sl.y;
  if (sl.x.defined()) {
    const int64_t K = sl.x.size(1), N = y.size(1);
    cpu_share_rows(sl.x.slice(0, sl.mg), sl.w, kGroup, K, N, y.slice(0, sl.mg));
  }
  release_slot(s);
  return y;
}

// The KV cache (frame_vk.kv_buffer) and the scratch buffers of attention().
std::vector<Buf> g_kv;
Buf g_p, g_mt, g_lt, g_ps, g_invl, g_opart;

void release_kv(void* ptr) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  for (size_t i = 0; i < g_kv.size(); ++i)
    if (g_kv[i].ptr == ptr) {
      g_ctx->free(g_kv[i]);
      g_kv.erase(g_kv.begin() + i);
      return;
    }
}

// vLLM's KV cache (allocate_kv_cache): size bytes of zeroed int8 in Vulkan memory that the GPU reads by address.
at::Tensor kv_buffer(int64_t size) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  Ctx* c = ctx();
  if (c && c->has_attention()) {
    try {
      Buf b = c->alloc(size_t(size), true);
      memset(b.ptr, 0, b.size);
      g_kv.push_back(b);
      fprintf(stderr, "frame_vk: KV cache of %lld MiB in Vulkan memory\n", static_cast<long long>(size >> 20));
      return at::from_blob(b.ptr, {size}, [](void* p) { release_kv(p); }, at::TensorOptions().dtype(at::kChar));
    } catch (const std::exception& e) {
      fprintf(stderr, "frame_vk: KV cache stays on the CPU: %s\n", e.what());
    }
  }
  return at::zeros({size}, at::TensorOptions().dtype(at::kChar));
}

// Quantize the query rows of KV head h (row r = token r / G, query head h * G + r % G) of T tokens from bf16 to int8
// with a scale per row (absmax / 127, times the softmax scale) for attn_qk.comp: xq is [Hkv][T * G][D], sq and qs (the
// sum of the row's int8 values) [Hkv][T * G].
void quantize_query(const at::Tensor& q, int64_t t0, int64_t T, int64_t Hkv, int64_t G, int64_t D, float scale,
                    int8_t* xq, float* sq, int32_t* qs) {
  const int64_t rows = T * G, s0 = q.stride(0), s1 = q.stride(1);
  const auto* base = static_cast<const uint16_t*>(q.data_ptr());
  at::parallel_for(0, Hkv * rows, 16, [&](int64_t a, int64_t b) {
    for (int64_t idx = a; idx < b; ++idx) {
      const int64_t h = idx / rows, r = idx % rows;
      const uint16_t* x = base + (t0 + r / G) * s0 + (h * G + r % G) * s1;
      float32x4_t m = vdupq_n_f32(0.0f);
      for (int64_t d = 0; d < D; d += 4)
        m = vmaxq_f32(m, vabsq_f32(vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(x + d), 16))));
      const float amax = vmaxvq_f32(m);
      const float qscale = amax > 0.0f ? amax / 127.0f : 1.0f;
      sq[idx] = qscale * scale;
      const float32x4_t inv = vdupq_n_f32(1.0f / qscale);
      int8_t* dst = xq + idx * D;
      int32x4_t sum = vdupq_n_s32(0);
      for (int64_t d = 0; d < D; d += 8) {
        const uint16x8_t v = vld1q_u16(x + d);
        const int32x4_t lo = vcvtnq_s32_f32(vmulq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)), inv));
        const int32x4_t hi = vcvtnq_s32_f32(vmulq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v), 16)), inv));
        const int8x8_t q8 = vqmovn_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)));
        vst1_s8(dst + d, q8);
        sum = vpadalq_s16(sum, vmovl_s8(q8));
      }
      qs[idx] = vaddvq_s32(sum);
    }
  });
}

int64_t attn_min_tokens() {
  static const int64_t v = env_int("FRAME_VK_ATTN_MIN_TOKENS", 128);
  return v;
}

// The scratch memory of the uint8 probabilities of a pass: the query tokens of a chunk are processed in parts that fit.
int64_t attn_scratch_bytes() {
  static const int64_t v = env_int("FRAME_VK_ATTN_SCRATCH_MB", 96) << 20;
  return v;
}

// Whether the GPU can compute the attention of query [T, Hq, D] (bf16) over the int8 KV cache of vllm-frame's
// cpu_attn_quant (key_cache and value_cache [blocks, Hkv, block_size, D + 4], in a kv_buffer) into output (bf16,
// T x Hq x D contiguous): a GPU, enough tokens (FRAME_VK_ATTN_MIN_TOKENS), no softcap, these dtypes and layouts.
bool attention_ok(const at::Tensor& query, const at::Tensor& key_cache, const at::Tensor& value_cache,
                  const at::Tensor& output, const at::Tensor& query_start_loc, const at::Tensor& seq_lens,
                  const at::Tensor& block_table, double softcap, int64_t min_tokens) {
  const int64_t T = query.size(0), Hq = query.size(1), D = query.size(2);
  const int64_t Hkv = key_cache.size(1), bs = key_cache.size(2);
  return g_ctx && g_ctx->has_attention() && T >= min_tokens && softcap == 0.0 &&
         query.scalar_type() == at::kBFloat16 && output.scalar_type() == at::kBFloat16 &&
         key_cache.scalar_type() == at::kChar && value_cache.scalar_type() == at::kChar && query.stride(2) == 1 &&
         output.is_contiguous() && output.numel() == T * Hq * D && D % 64 == 0 && key_cache.size(3) == D + 4 &&
         bs % 16 == 0 && Hq % Hkv == 0 && key_cache.strides() == value_cache.strides() &&
         query_start_loc.scalar_type() == at::kInt && seq_lens.scalar_type() == at::kInt &&
         block_table.scalar_type() == at::kInt && block_table.stride(1) == 1;
}

// The Vulkan buffer of the KV cache that key_cache is in, or nullptr (g_mutex held).
const Buf* kv_buf(const at::Tensor& key_cache) {
  const char* kptr = static_cast<const char*>(key_cache.data_ptr());
  for (const Buf& b : g_kv)
    if (kptr >= static_cast<const char*>(b.ptr) && kptr < static_cast<const char*>(b.ptr) + b.size) return &b;
  return nullptr;
}

// Start the attention of sequence i (see attention()) on the GPU in a new slot, which copies the output when
// complete (g_mutex held).
int start_attention(const at::Tensor& query, const at::Tensor& key_cache, const at::Tensor& value_cache,
                    at::Tensor& output, const at::Tensor& query_start_loc, const at::Tensor& seq_lens,
                    const at::Tensor& block_table, double scale, int64_t sliding_window, const Buf& kv, int64_t i) {
  const int64_t Hq = query.size(1), D = query.size(2);
  const int64_t Hkv = key_cache.size(1), bs = key_cache.size(2);
  const char* kptr = static_cast<const char*>(key_cache.data_ptr());
  const int64_t voff = static_cast<const char*>(value_cache.data_ptr()) - kptr;
  Ctx& c = *g_ctx;
  const int64_t G = Hq / Hkv, gbytes = 16 * (D + 4);
  const VkDeviceAddress kbase = kv.addr + uint64_t(kptr - static_cast<const char*>(kv.ptr));
  const int32_t* qsl = query_start_loc.data_ptr<int32_t>();
  const int32_t* bt = block_table.data_ptr<int32_t>();
  const int64_t t0 = qsl[i], Ti = qsl[i + 1] - qsl[i], L = seq_lens.data_ptr<int32_t>()[i], p0 = L - Ti;
  const int s = acquire();
  Slot& sl = g_slots[s];
  // The keys from k0 (the window of the first token, a multiple of 64) to the end of the sequence.
  const int64_t k0 = sliding_window > 0 ? std::max<int64_t>(0, p0 - sliding_window + 1) / 64 * 64 : 0;
  const int64_t Lk = L - k0, Lkpad = (Lk + 63) / 64 * 64, ngroups = Lkpad / 16;
  // The address of each group of 16 keys of KV head 0 (the padding repeats the last one).
  c.reserve(sl.ka, size_t(ngroups) * 8);
  auto* ka = static_cast<uint64_t*>(sl.ka.ptr);
  const int32_t* bti = bt + i * block_table.stride(0);
  for (int64_t g = 0; g < ngroups; ++g) {
    const int64_t j = std::min(k0 + g * 16, L - 1);
    ka[g] = kbase + uint64_t(bti[j / bs]) * key_cache.stride(0) + uint64_t((j % bs) / 16 * gbytes);
  }
  const int64_t Rtot = Ti * G;
  c.reserve(sl.aq, size_t(Hkv * Rtot * D));
  c.reserve(sl.asq, size_t(Hkv * Rtot * 4));
  c.reserve(sl.aqs, size_t(Hkv * Rtot * 4));
  quantize_query(query, t0, Ti, Hkv, G, D, float(scale), static_cast<int8_t*>(sl.aq.ptr),
                 static_cast<float*>(sl.asq.ptr), static_cast<int32_t*>(sl.aqs.ptr));
  // Tokens per pass: as many as the scratch of the probabilities holds, in steps of 32.
  const int64_t per_token = Hkv * G * Lkpad;
  int64_t Tc = std::max<int64_t>(32, attn_scratch_bytes() / per_token / 32 * 32);
  Tc = std::min(Tc, Ti);
  const int64_t R = Tc * G;
  // Split the keys of P @ V so that it has enough workgroups.
  const int64_t ntiles = Lkpad / 32, wg = (D + kPvBN - 1) / kPvBN * ((R + kPvBM - 1) / kPvBM) * Hkv;
  const int64_t KS = std::max<int64_t>(1, std::min<int64_t>((256 + wg - 1) / wg, ntiles / 16));
  reserve_shared(g_p, size_t(Hkv * R * Lkpad));
  reserve_shared(g_mt, size_t(Hkv * R * (Lkpad / 64) * 4));
  reserve_shared(g_lt, size_t(Hkv * R * (Lkpad / 64) * 4));
  reserve_shared(g_ps, size_t(Hkv * R * ntiles * 4));
  reserve_shared(g_invl, size_t(Hkv * R * 4));
  reserve_shared(g_opart, size_t(KS * Hkv * R * D * 4));
  c.reserve(sl.aout, size_t(Ti * Hq * D * 2));
  if (debug()) {
    static int calls = 0;
    if (calls++ < 20)
      fprintf(stderr, "frame_vk: attention T=%lld L=%lld k0=%lld D=%lld window=%lld: %lld tokens per pass, KS=%lld\n",
              (long long)Ti, (long long)L, (long long)k0, (long long)D, (long long)sliding_window, (long long)Tc,
              (long long)KS);
  }

  c.begin(s);
  const VkDescriptorSet ds_qk = c.set(s, c.attn_qk(), {{sl.aq.buf, sl.aq.size},
                                                       {sl.asq.buf, sl.asq.size},
                                                       {sl.ka.buf, sl.ka.size},
                                                       {g_p.buf, g_p.size},
                                                       {g_mt.buf, g_mt.size},
                                                       {g_lt.buf, g_lt.size},
                                                       {g_ps.buf, g_ps.size},
                                                       {sl.aqs.buf, sl.aqs.size}});
  const VkDescriptorSet ds_norm = c.set(
      s, c.attn_norm(), {{g_mt.buf, g_mt.size}, {g_lt.buf, g_lt.size}, {g_ps.buf, g_ps.size}, {g_invl.buf, g_invl.size}});
  const VkDescriptorSet ds_pv = c.set(s, c.attn_pv(), {{g_p.buf, g_p.size},
                                                       {g_ps.buf, g_ps.size},
                                                       {sl.ka.buf, sl.ka.size},
                                                       {g_opart.buf, g_opart.size}});
  const VkDescriptorSet ds_out =
      c.set(s, c.attn_out(), {{g_opart.buf, g_opart.size}, {g_invl.buf, g_invl.size}, {sl.aout.buf, sl.aout.size}});
  const uint32_t hstride = uint32_t(key_cache.stride(1)), W = uint32_t(std::max<int64_t>(0, sliding_window));
  for (int64_t r0 = 0; r0 < Rtot; r0 += R) {
    const uint32_t Rs = uint32_t(std::min(R, Rtot - r0));
    const uint32_t pc_qk[12] = {Rs,           uint32_t(r0), uint32_t(Rtot), uint32_t(D), uint32_t(Lk),
                                uint32_t(Lkpad), uint32_t(k0), uint32_t(p0), W,           uint32_t(G),
                                hstride,      uint32_t(voff)};
    c.dispatch(s, c.attn_qk(), ds_qk, pc_qk, uint32_t(Lkpad / 64), uint32_t((Rs + kQkBM - 1) / kQkBM),
               uint32_t(Hkv));
    c.barrier(s);
    const uint32_t pc_norm[2] = {Rs, uint32_t(Lkpad)};
    c.dispatch(s, c.attn_norm(), ds_norm, pc_norm, Rs, uint32_t(Hkv));
    c.barrier(s);
    const uint32_t pc_pv[7] = {Rs, uint32_t(Lkpad), uint32_t(D), hstride, uint32_t(voff), uint32_t(KS),
                               uint32_t(Hkv)};
    c.dispatch(s, c.attn_pv(), ds_pv, pc_pv, uint32_t((D + kPvBN - 1) / kPvBN), uint32_t((Rs + kPvBM - 1) / kPvBM),
               uint32_t(Hkv * KS));
    c.barrier(s);
    const uint32_t pc_out[6] = {Rs, uint32_t(r0), uint32_t(D), uint32_t(KS), uint32_t(Hkv), uint32_t(G)};
    c.dispatch(s, c.attn_out(), ds_out, pc_out, (Rs * uint32_t(D) / 2 + 255) / 256, uint32_t(Hkv));
    c.barrier(s);
  }
  c.end_submit(s);
  sl.inflight = true;
  sl.out = static_cast<char*>(output.data_ptr()) + t0 * Hq * D * 2;
  sl.out_bytes = size_t(Ti * Hq * D * 2);
  return s;
}

// The attention of the sequences of query_start_loc, seq_lens and block_table (causal, a sliding window if > 0), see
// attention_ok(). Returns false without computing anything if the GPU cannot do it (then vLLM's CPU kernel does).
// With async, the last sequence is still running on the GPU on return, so that the CPU can compute something else
// meanwhile, and attention_wait() completes it.
bool attention(const at::Tensor& query, const at::Tensor& key_cache, const at::Tensor& value_cache,
               at::Tensor& output, const at::Tensor& query_start_loc, const at::Tensor& seq_lens,
               const at::Tensor& block_table, double scale, int64_t sliding_window, double softcap, bool async) {
  if (!attention_ok(query, key_cache, value_cache, output, query_start_loc, seq_lens, block_table, softcap,
                    attn_min_tokens()))
    return false;
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  const auto ta = Stats::Clock::now();
  g_stats.call();
  finish_attention();
  const Buf* kv = kv_buf(key_cache);
  if (!kv || value_cache.data_ptr() < key_cache.data_ptr()) return false;
  const int32_t* qsl = query_start_loc.data_ptr<int32_t>();
  int64_t last = -1;
  for (int64_t i = 0; i < seq_lens.size(0); ++i)
    if (qsl[i + 1] > qsl[i]) last = i;
  for (int64_t i = 0; i < seq_lens.size(0); ++i) {
    if (qsl[i + 1] <= qsl[i]) continue;
    const int s = start_attention(query, key_cache, value_cache, output, query_start_loc, seq_lens, block_table, scale,
                                  sliding_window, *kv, i);
    if (async && i == last)
      g_attn_ticket = g_slots[s].ticket;
    else
      release_slot(s);
  }
  if (g_stats.every) g_stats.attn += Stats::since(ta);
  return true;
}

// The attention of one sequence (query_start_loc [0, T]) on the GPU, for the pipelined prefill (frame_prefill.py):
// returns a ticket for wait(), or 0 if the GPU cannot compute it.
int64_t attention_submit(const at::Tensor& query, const at::Tensor& key_cache, const at::Tensor& value_cache,
                         at::Tensor& output, const at::Tensor& query_start_loc, const at::Tensor& seq_lens,
                         const at::Tensor& block_table, double scale, int64_t sliding_window, double softcap) {
  if (seq_lens.size(0) != 1 ||
      !attention_ok(query, key_cache, value_cache, output, query_start_loc, seq_lens, block_table, softcap, 1))
    return 0;
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  const Buf* kv = kv_buf(key_cache);
  if (!kv || value_cache.data_ptr() < key_cache.data_ptr()) return 0;
  return g_slots[start_attention(query, key_cache, value_cache, output, query_start_loc, seq_lens, block_table, scale,
                                 sliding_window, *kv, 0)]
      .ticket;
}

// Wait for the work of a ticket and release it (an attention_submit(), or a linear_submit() whose result is unused).
void wait_ticket(int64_t ticket) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  release_slot(slot_of(ticket));
}

void attention_wait() {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  const auto t = Stats::Clock::now();
  finish_attention();
  if (g_stats.every) {
    const double d = Stats::since(t);
    g_stats.attn += d;
    g_stats.attn_wait += d;
    g_stats.maybe_log();
  }
}

// ---- The routed experts of Qwen4's prompts (vllm-frame/qwen4/qwen4_ops.cpp's moe_experts_cached) ----

// The tiles of the grouped GEMMs (gemm_q4.comp with GROUPED, compiled with these in build.sh)
constexpr int64_t kMoeBM = 32, kMoeBN = 128;
// host_buffer's memory: [ptr, ptr + size) is buf on the GPU
struct HostRegion {
  const uint8_t* ptr;
  size_t size;
  Buf buf;
};
std::vector<HostRegion> g_regions;

// The GPU's address of CPU memory in a host_buffer (g_mutex held).
VkDeviceAddress device_address(const void* p) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (const HostRegion& r : g_regions)
    if (b >= r.ptr && b < r.ptr + r.size) return r.buf.addr + VkDeviceAddress(b - r.ptr);
  throw std::runtime_error("frame_vk: memory not from host_buffer");
}

// `size` bytes of memory (a memfd, mapped) that the GPU reads too, through dma-bufs of /dev/udmabuf of at most its
// size_limit_mb (512 MB here), each a whole number of `unit` bytes (an expert must not straddle two of them). The
// pages are allocated and pinned at once. Never freed.
at::Tensor host_buffer(int64_t size, int64_t unit) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  Ctx* c = ctx();
  if (!c || !c->has_moe()) throw std::runtime_error("frame_vk: host_buffer needs dma-buf import and device addresses");
  if (unit <= 0 || unit % 4096 || size % unit) throw std::runtime_error("frame_vk: host_buffer: bad size or unit");
  int64_t limit_mb = 64;
  if (FILE* f = fopen("/sys/module/udmabuf/parameters/size_limit_mb", "r")) {
    if (fscanf(f, "%lld", reinterpret_cast<long long*>(&limit_mb)) != 1) limit_mb = 64;
    fclose(f);
  }
  const int64_t per = std::max<int64_t>(1, (limit_mb << 20) / unit) * unit;
  const int mfd = memfd_create("frame_vk_host", MFD_ALLOW_SEALING | MFD_CLOEXEC);
  if (mfd < 0 || ftruncate(mfd, size) || fcntl(mfd, F_ADD_SEALS, F_SEAL_SHRINK))
    throw std::runtime_error(std::string("frame_vk: memfd: ") + strerror(errno));
  const int ud = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
  if (ud < 0) {
    close(mfd);
    throw std::runtime_error(std::string("frame_vk: /dev/udmabuf: ") + strerror(errno));
  }
  // (MAP_POPULATE: the page tables filled now, not by a fault per 4 KiB page during the first prompt)
  auto* ptr = static_cast<uint8_t*>(
      mmap(nullptr, size_t(size), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, mfd, 0));
  if (ptr == MAP_FAILED) throw std::runtime_error("frame_vk: host_buffer: mmap failed");
  for (int64_t off = 0; off < size; off += per) {
    udmabuf_create uc{};
    uc.memfd = uint32_t(mfd);
    uc.flags = UDMABUF_FLAGS_CLOEXEC;
    uc.offset = uint64_t(off);
    uc.size = uint64_t(std::min(per, size - off));
    const int dfd = ioctl(ud, UDMABUF_CREATE, &uc);
    if (dfd < 0) throw std::runtime_error(std::string("frame_vk: UDMABUF_CREATE: ") + strerror(errno));
    g_regions.push_back({ptr + off, size_t(uc.size), c->import_dmabuf(dfd, size_t(uc.size))});
  }
  close(ud);
  close(mfd);
  fprintf(stderr, "frame_vk: %lld MB of host memory for the GPU, in %zu dma-bufs\n", (long long)(size >> 20),
          g_regions.size());
  return at::from_blob(ptr, {size}, [](void*) {}, at::TensorOptions().dtype(at::kByte));
}

// The CPU-written tables of a slot's moe_submit, and the buffers that only the GPU uses (shared: the batches run one
// after another)
struct MoeTables {
  Buf tg, td, xr, tk, rw;
};
MoeTables g_moe_tables[Ctx::kSlots];
Buf g_moe_xq, g_moe_sx, g_moe_acc, g_moe_h, g_moe_aq, g_moe_asx, g_moe_y;
int64_t g_moe_T = 0, g_moe_H = 0;
std::vector<int64_t> g_moe_tickets;

void moe_drain() {
  for (const int64_t t : g_moe_tickets) release_slot(slot_of(t));
  g_moe_tickets.clear();
}

// A layer's input x [T, H] float32: quantized for the gate/up products (quantize_rows), and the GPU's sum zeroed.
void moe_begin(const at::Tensor& x) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  Ctx* c = ctx();
  if (!c || !c->has_moe()) throw std::runtime_error("frame_vk: no MoE on the GPU");
  moe_drain();
  const at::Tensor xc = x.contiguous();
  TORCH_CHECK(xc.scalar_type() == at::kFloat && xc.dim() == 2 && xc.size(1) % 16 == 0);
  g_moe_T = xc.size(0);
  g_moe_H = xc.size(1);
  reserve_shared(g_moe_xq, size_t(g_moe_T * g_moe_H));
  reserve_shared(g_moe_sx, size_t(g_moe_T * 8));
  reserve_shared(g_moe_acc, size_t(g_moe_T * g_moe_H * 4));
  quantize_rows(xc.const_data_ptr<float>(), g_moe_T, g_moe_H, static_cast<uint8_t*>(g_moe_xq.ptr),
                static_cast<float*>(g_moe_sx.ptr));
  at::parallel_for(0, g_moe_T, 64, [&](int64_t a, int64_t b) {
    memset(static_cast<float*>(g_moe_acc.ptr) + a * g_moe_H, 0, size_t((b - a) * g_moe_H) * 4);
  });
}

// Queues a batch of experts: expert e (its packed weights at the CPU address ptrs[e], in a host_buffer: gate/up,
// then down at gate_up_bytes) for the counts[e] next entries of rows, which index the router's [T * k] choices
// (token = row / k, weight = weights[row]). The GPU adds the weighted outputs to its sum (moe_finish).
void moe_submit(const at::Tensor& ptrs, const at::Tensor& counts, const at::Tensor& rows, const at::Tensor& weights,
                int64_t k, int64_t gate_up_bytes, int64_t I) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  const int64_t E = ptrs.numel(), R = rows.numel(), H = g_moe_H;
  if (R == 0) return;
  TORCH_CHECK(g_moe_T > 0 && I % 512 == 0 && H % kMoeBN == 0 && (2 * I) % kMoeBN == 0);
  TORCH_CHECK(size_t(R) * size_t(std::max(H, 2 * I)) * 4 <= g_ctx->max_range(), "moe_submit: too many rows");
  const int64_t* pp = ptrs.const_data_ptr<int64_t>();
  const int64_t* cp = counts.const_data_ptr<int64_t>();
  const int64_t* rp = rows.const_data_ptr<int64_t>();
  const float* wp = weights.const_data_ptr<float>();
  // The tiles: per expert, rows [m, m + kMoeBM) of its rows
  std::vector<uint32_t> tg, td;
  int64_t m = 0;
  for (int64_t e = 0; e < E; ++e) {
    const VkDeviceAddress a = device_address(reinterpret_cast<const void*>(pp[e]));
    const VkDeviceAddress d = a + VkDeviceAddress(gate_up_bytes);
    for (int64_t m0 = m; m0 < m + cp[e]; m0 += kMoeBM) {
      const uint32_t m1 = uint32_t(std::min(m0 + kMoeBM, m + cp[e]));
      tg.insert(tg.end(), {uint32_t(a), uint32_t(a >> 32), uint32_t(m0), m1});
      td.insert(td.end(), {uint32_t(d), uint32_t(d >> 32), uint32_t(m0), m1});
    }
    m += cp[e];
  }
  TORCH_CHECK(m == R, "moe_submit: counts do not add up to the rows");
  const uint32_t ntiles = uint32_t(tg.size() / 4);
  // The rows of each token, for moe_sum.comp
  std::vector<std::pair<int64_t, int64_t>> order(static_cast<size_t>(R));
  for (int64_t j = 0; j < R; ++j) order[size_t(j)] = {rp[j] / k, j};
  std::sort(order.begin(), order.end());
  std::vector<uint32_t> xr(static_cast<size_t>(R)), tk, rw(static_cast<size_t>(2 * R));
  for (int64_t j = 0; j < R; ++j) {
    xr[size_t(j)] = uint32_t(rp[j] / k);
    const auto [tok, row] = order[size_t(j)];
    if (j == 0 || order[size_t(j - 1)].first != tok) tk.insert(tk.end(), {uint32_t(tok), uint32_t(j)});
    rw[size_t(2 * j)] = uint32_t(row);
    float wv = wp[rp[row]];
    memcpy(&rw[size_t(2 * j + 1)], &wv, 4);
  }
  const uint32_t ntok = uint32_t(tk.size() / 2);
  tk.insert(tk.end(), {0u, uint32_t(R)});
  reserve_shared(g_moe_h, size_t(R * 2 * I * 4));
  reserve_shared(g_moe_aq, size_t(R * I));
  reserve_shared(g_moe_asx, size_t(R * 8));
  reserve_shared(g_moe_y, size_t(R * H * 4));
  // at most 2 batches in flight (the other slots are the prompt pipeline's)
  while (g_moe_tickets.size() >= 2) {
    release_slot(slot_of(g_moe_tickets.front()));
    g_moe_tickets.erase(g_moe_tickets.begin());
  }
  const int s = acquire();
  MoeTables& t = g_moe_tables[s];
  auto put = [](Buf& b, const std::vector<uint32_t>& v) {
    g_ctx->reserve(b, std::max<size_t>(v.size() * 4, 64));
    memcpy(b.ptr, v.data(), v.size() * 4);
  };
  put(t.tg, tg);
  put(t.td, td);
  put(t.xr, xr);
  put(t.tk, tk);
  put(t.rw, rw);
  Ctx& c = *g_ctx;
  c.begin(s);
  const uint32_t pg[4] = {uint32_t(R), uint32_t(2 * I), uint32_t(H), uint32_t(block_stride(H))};
  c.dispatch(s, c.moe_gu(),
             c.set(s, c.moe_gu(), {{t.tg.buf, tg.size() * 4}, {g_moe_xq.buf, size_t(g_moe_T * H)},
                                   {g_moe_sx.buf, size_t(g_moe_T * 8)}, {g_moe_h.buf, size_t(R * 2 * I * 4)},
                                   {t.xr.buf, xr.size() * 4}}),
             pg, uint32_t(2 * I / kMoeBN), ntiles);
  c.barrier(s);
  const uint32_t pa[1] = {uint32_t(I)};
  c.dispatch(s, c.moe_act(),
             c.set(s, c.moe_act(), {{g_moe_h.buf, size_t(R * 2 * I * 4)}, {g_moe_aq.buf, size_t(R * I)},
                                    {g_moe_asx.buf, size_t(R * 8)}}),
             pa, uint32_t(R), 1);
  c.barrier(s);
  const uint32_t pd[4] = {uint32_t(R), uint32_t(H), uint32_t(I), uint32_t(block_stride(I))};
  c.dispatch(s, c.moe_dn(),
             c.set(s, c.moe_dn(), {{t.td.buf, td.size() * 4}, {g_moe_aq.buf, size_t(R * I)},
                                   {g_moe_asx.buf, size_t(R * 8)}, {g_moe_y.buf, size_t(R * H * 4)}}),
             pd, uint32_t(H / kMoeBN), ntiles);
  c.barrier(s);
  const uint32_t ps[1] = {uint32_t(H)};
  c.dispatch(s, c.moe_sum(),
             c.set(s, c.moe_sum(), {{t.tk.buf, tk.size() * 4}, {t.rw.buf, rw.size() * 4},
                                    {g_moe_y.buf, size_t(R * H * 4)}, {g_moe_acc.buf, size_t(g_moe_T * H * 4)}}),
             ps, ntok, 1);
  c.end_submit(s);
  g_slots[s].inflight = true;
  g_moe_tickets.push_back(g_slots[s].ticket);
}

// Waits for the batches and adds the GPU's sum to out [T, H] float32.
void moe_finish(const at::Tensor& out) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  moe_drain();
  TORCH_CHECK(out.is_contiguous() && out.size(0) == g_moe_T && out.size(1) == g_moe_H);
  float* o = out.data_ptr<float>();
  const float* a = static_cast<const float*>(g_moe_acc.ptr);
  at::parallel_for(0, g_moe_T * g_moe_H, 1 << 16, [&](int64_t b, int64_t e) {
    for (int64_t i = b; i < e; ++i) o[i] += a[i];
  });
}

// Qwen4's hyper-connections in prompts: int8 weights [N, K] with float32 scales per group of 32 [N, K / 32]
// (quant.py's Int8Linear), moved into Vulkan memory by q8_adopt, where the CPU's decoding steps read them too (one
// copy), with the row sums of gemm_q8.comp's zero points.
struct Q8Weight {
  Buf w, s, rs;
  int64_t N = 0, K = 0;
};
std::map<const void*, Q8Weight> g_q8;
Buf g_hc_g, g_hc_xq, g_hc_sx;

// The weights in Vulkan memory, as tensors over it ([wq, ws]); the same tensors if the GPU cannot take them.
std::vector<at::Tensor> q8_adopt(const at::Tensor& wq, const at::Tensor& ws) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  Ctx* c = ctx();
  const int64_t N = wq.size(0), K = wq.size(1);
  if (!c || wq.dim() != 2 || wq.scalar_type() != at::kChar || ws.scalar_type() != at::kFloat || K % 32 ||
      N % kQ8BN || ws.dim() != 2 || ws.size(0) != N || ws.size(1) != K / 32 || size_t(N) * K > c->max_range())
    return {wq, ws};
  const at::Tensor qc = wq.contiguous(), sc = ws.contiguous();
  Q8Weight q;
  q.N = N;
  q.K = K;
  try {
    q.w = c->alloc(size_t(N) * K);
    q.s = c->alloc(size_t(N) * K / 32 * 4);
    q.rs = c->alloc(size_t(N) * 4);
  } catch (const std::exception& e) {
    fprintf(stderr, "frame_vk: int8 weight stays on the CPU: %s\n", e.what());
    return {wq, ws};
  }
  memcpy(q.w.ptr, qc.const_data_ptr(), size_t(N) * K);
  memcpy(q.s.ptr, sc.const_data_ptr(), size_t(N) * K / 32 * 4);
  const auto* wp = static_cast<const int8_t*>(q.w.ptr);
  const auto* sp = static_cast<const float*>(q.s.ptr);
  auto* rp = static_cast<float*>(q.rs.ptr);
  for (int64_t n = 0; n < N; ++n) {
    double sum = 0;
    for (int64_t g = 0; g < K / 32; ++g) {
      int32_t t = 0;
      for (int64_t k = 0; k < 32; ++k) t += wp[n * K + g * 32 + k];
      sum += double(sp[n * (K / 32) + g]) * t;
    }
    rp[n] = float(sum);
  }
  g_weight_bytes += q.w.size + q.s.size + q.rs.size;
  g_q8[q.w.ptr] = q;
  auto keep = [](void*) {};  // never freed (the model's weights)
  return {at::from_blob(q.w.ptr, {N, K}, keep, wq.options()), at::from_blob(q.s.ptr, {N, K / 32}, keep, ws.options())};
}

// quantize_rows for bf16 rows.
void quantize_rows_bf16(const uint16_t* x, int64_t rows, int64_t K, uint8_t* xq, float* sx) {
  auto load8 = [](const uint16_t* p, float32x4_t& lo, float32x4_t& hi) {
    const uint16x8_t v = vld1q_u16(p);
    lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16));
    hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v), 16));
  };
  at::parallel_for(0, rows, 8, [&](int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const uint16_t* xr = x + r * K;
      float32x4_t lo4 = vdupq_n_f32(0.0f), hi4 = vdupq_n_f32(0.0f);
      for (int64_t k = 0; k < K; k += 8) {
        float32x4_t a, b;
        load8(xr + k, a, b);
        lo4 = vminq_f32(lo4, vminq_f32(a, b));
        hi4 = vmaxq_f32(hi4, vmaxq_f32(a, b));
      }
      const float lo = vminvq_f32(lo4), hi = vmaxvq_f32(hi4);
      const float scale = hi > lo ? (hi - lo) / 255.0f : 1.0f;
      const float zero = std::min(255.0f, std::max(0.0f, std::nearbyint(-lo / scale)));
      sx[2 * r] = scale;
      sx[2 * r + 1] = zero;
      const float32x4_t inv = vdupq_n_f32(1.0f / scale);
      const int32x4_t z = vdupq_n_s32(int32_t(zero));
      uint8_t* qr = xq + r * K;
      for (int64_t k = 0; k < K; k += 16) {
        int16x8_t h[2];
        for (int t = 0; t < 2; ++t) {
          float32x4_t a, b;
          load8(xr + k + 8 * t, a, b);
          const int32x4_t qa = vaddq_s32(vcvtnq_s32_f32(vmulq_f32(a, inv)), z);
          const int32x4_t qb = vaddq_s32(vcvtnq_s32_f32(vmulq_f32(b, inv)), z);
          h[t] = vcombine_s16(vqmovn_s32(qa), vqmovn_s32(qb));
        }
        vst1q_u8(qr + k, vcombine_u8(vqmovun_s16(h[0]), vqmovun_s16(h[1])));
      }
    }
  });
}

// A hyper-connection's low-rank products for a prompt chunk (hc_mix of qwen4_ops.cpp): u = up(silu(down(normed) *
// inv_hc)) [T, N] bf16 for normed [T, K] bf16, with the weights of q8_adopt; the SiLU's outputs rounded to bf16 as the
// CPU's version rounds them. hc_products_begin starts it (false if the weights are not on the GPU), and the CPU can
// work meanwhile (hc_mix: the injection weights) until hc_products_end returns u. The rows are done in two parts, so
// that the CPU quantizes the second part's input while the GPU multiplies the first's, and so on.
struct HcWork {
  const Q8Weight *D = nullptr, *U = nullptr;
  int64_t T = 0, K = 0, R = 0, split = 0;
  float inv_hc = 1;
  int slots[2] = {-1, -1};
  bool active = false;
};
HcWork g_hc;

bool hc_products_begin(const at::Tensor& normed, const at::Tensor& down_q, const at::Tensor& up_q, double inv_hc) {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  const auto di = g_q8.find(down_q.data_ptr()), ui = g_q8.find(up_q.data_ptr());
  if (!g_ctx || g_hc.active || di == g_q8.end() || ui == g_q8.end() || normed.scalar_type() != at::kBFloat16 ||
      normed.dim() != 2 || !normed.is_contiguous())
    return false;
  const Q8Weight &D = di->second, &U = ui->second;
  const int64_t T = normed.size(0), K = normed.size(1), R = D.N;
  Ctx& c = *g_ctx;
  if (D.K != K || U.K != R || U.N != K || K % 16 || R % 16 || size_t(T) * K * 2 > c.max_range() ||
      size_t(T) * R * 4 > c.max_range())
    return false;
  HcWork& h = g_hc;
  h = HcWork{&D, &U, T, K, R, T >= 2 * kQ8BM ? (T / 2 + kQ8BM - 1) / kQ8BM * kQ8BM : T, float(inv_hc)};
  reserve_shared(g_hc_g, size_t(T) * R * 4);
  reserve_shared(g_hc_xq, size_t(T) * R);
  reserve_shared(g_hc_sx, size_t(T) * 8);
  const auto* np = reinterpret_cast<const uint16_t*>(normed.const_data_ptr());
  for (int part = 0; part < 2; ++part) {
    const int64_t m0 = part ? h.split : 0, rows = (part ? T : h.split) - m0;
    if (rows <= 0) break;
    const int s = acquire();
    h.slots[part] = s;
    Slot& sl = g_slots[s];
    c.reserve(sl.xq, size_t(rows) * K);
    c.reserve(sl.sx, size_t(rows) * 8);
    quantize_rows_bf16(np + m0 * K, rows, K, static_cast<uint8_t*>(sl.xq.ptr), static_cast<float*>(sl.sx.ptr));
    c.submit_q8(s, D.w, D.s, D.rs, 0, uint32_t(m0), uint32_t(rows), uint32_t(R), uint32_t(K), sl.xq, sl.sx, g_hc_g,
                false);
    sl.inflight = true;
  }
  h.active = true;
  return true;
}

at::Tensor hc_products_end() {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  HcWork& h = g_hc;
  if (!h.active) throw std::runtime_error("frame_vk: hc_products_end without hc_products_begin");
  Ctx& c = *g_ctx;
  Buf ob;
  at::Tensor u = out_tensor(h.T, h.K, at::TensorOptions().dtype(at::kBFloat16), ob);
  const float* gp = static_cast<const float*>(g_hc_g.ptr);
  for (int part = 0; part < 2; ++part) {
    const int s = h.slots[part];
    if (s < 0) break;
    const int64_t m0 = part ? h.split : 0, rows = (part ? h.T : h.split) - m0, R = h.R;
    complete(s);
    // SiLU(g * inv_hc), rounded to bf16, quantized per row
    std::vector<float> a(size_t(rows * R));
    at::parallel_for(0, rows, 16, [&](int64_t t0, int64_t t1) {
      for (int64_t i = t0 * R; i < t1 * R; ++i) {
        const float v = gp[m0 * R + i] * h.inv_hc, y = v / (1.f + std::exp(-v));
        uint32_t b;
        memcpy(&b, &y, 4);
        b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;  // to bf16, nearest even
        memcpy(&a[size_t(i)], &b, 4);
      }
    });
    quantize_rows(a.data(), rows, R, static_cast<uint8_t*>(g_hc_xq.ptr) + m0 * R,
                  static_cast<float*>(g_hc_sx.ptr) + m0 * 2);
    c.submit_q8(s, h.U->w, h.U->s, h.U->rs, uint32_t(m0), uint32_t(m0), uint32_t(rows), uint32_t(h.K), uint32_t(R),
                g_hc_xq, g_hc_sx, ob, true);
    g_slots[s].inflight = true;
  }
  for (const int s : h.slots)
    if (s >= 0) release_slot(s);
  h.active = false;
  return u;
}

at::Tensor hc_products(const at::Tensor& normed, const at::Tensor& down_q, const at::Tensor& up_q, double inv_hc) {
  if (!hc_products_begin(normed.contiguous(), down_q, up_q, inv_hc)) return at::Tensor();
  return hc_products_end();
}

int64_t weight_bytes() {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  return int64_t(g_weight_bytes);
}

// The most Vulkan memory of the work buffers (all but the weights and the KV cache) since the last call, for
// FRAME_VK_PIPELINE_STATS.
int64_t peak_scratch_bytes() {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  if (!g_ctx) return 0;
  size_t kv = 0;
  for (const Buf& b : g_kv) kv += b.size;
  const int64_t peak = int64_t(g_ctx->peak() - g_weight_bytes - kv);
  g_ctx->reset_peak();
  return peak;
}

// See Ctx::timings() (FRAME_VK_TIMESTAMPS=1).
std::string timings() {
  std::lock_guard<std::recursive_mutex> lock(g_mutex);
  return g_ctx ? g_ctx->timings() : std::string();
}

}  // namespace

TORCH_LIBRARY(frame_vk, m) {
  m.def("adopt(Tensor w) -> Tensor");
  m.def("linear(Tensor x, Tensor w, int group_size, int in_features, int out_features) -> Tensor");
  m.def("weight_bytes() -> int", &weight_bytes);
  m.def("timings() -> str", &timings);
  m.def("peak_scratch_bytes() -> int", &peak_scratch_bytes);
  m.def("kv_buffer(int size) -> Tensor", &kv_buffer);
  m.def(
      "attention(Tensor query, Tensor key_cache, Tensor value_cache, Tensor(a!) output, Tensor query_start_loc, "
      "Tensor seq_lens, Tensor block_table, float scale, int sliding_window, float softcap, bool async) -> bool");
  m.def("attention_wait() -> ()", &attention_wait);
  m.def(
      "linear_submit(Tensor x, Tensor w, int group_size, int in_features, int out_features, int cpu_pct, "
      "bool out_bf16=False) -> int");
  m.def("linear_result(int ticket) -> Tensor", &linear_result);
  m.def(
      "attention_submit(Tensor query, Tensor key_cache, Tensor value_cache, Tensor(a!) output, "
      "Tensor query_start_loc, Tensor seq_lens, Tensor block_table, float scale, int sliding_window, float softcap) "
      "-> int");
  m.def("wait(int ticket) -> ()", &wait_ticket);
  m.def("host_buffer(int size, int unit) -> Tensor", &host_buffer);
  m.def("moe_begin(Tensor x) -> ()", &moe_begin);
  m.def("moe_submit(Tensor ptrs, Tensor counts, Tensor rows, Tensor weights, int k, int gate_up_bytes, int intermediate) -> ()",
        &moe_submit);
  m.def("moe_finish(Tensor(a!) out) -> ()", &moe_finish);
  m.def("q8_adopt(Tensor wq, Tensor ws) -> Tensor[]", &q8_adopt);
  m.def("hc_products(Tensor normed, Tensor down_q, Tensor up_q, float inv_hc) -> Tensor", &hc_products);
  m.def("hc_products_begin(Tensor normed, Tensor down_q, Tensor up_q, float inv_hc) -> bool", &hc_products_begin);
  m.def("hc_products_end() -> Tensor", &hc_products_end);
}

TORCH_LIBRARY_IMPL(frame_vk, CPU, m) {
  m.impl("adopt", &adopt);
  m.impl("linear", &linear);
  m.impl("attention", &attention);
  m.impl("linear_submit", &linear_submit);
  m.impl("attention_submit", &attention_submit);
}
