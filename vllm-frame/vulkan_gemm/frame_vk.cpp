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
#include <arm_neon.h>

#include <ATen/Parallel.h>
#include <torch/all.h>
#include <torch/library.h>
#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "frame_vk_shaders.h"  // gemm_q4_spv, attn_*_spv: SPIR-V from glslangValidator, as `xxd -i` arrays

namespace {

#define VK_CHECK(x)                                                                                    \
  do {                                                                                                 \
    const VkResult r_ = (x);                                                                           \
    if (r_ != VK_SUCCESS) throw std::runtime_error(std::string(#x " failed: ") + std::to_string(r_)); \
  } while (0)

// The tile of gemm_q4.comp: BM rows (tokens) x BN columns (output features) per workgroup.
constexpr int64_t kBM = 128, kBN = 64, kGroup = 32;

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
};

class Ctx {
 public:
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
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VK_CHECK(vkCreateDevice(phys_, &dci, nullptr, &dev_));
    vkGetDeviceQueue(dev_, qfam_, 0, &queue_);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = qfam_;
    VK_CHECK(vkCreateCommandPool(dev_, &pci, nullptr, &pool_));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool_;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(dev_, &cai, &cmd_));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(dev_, &fci, nullptr, &fence_));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpi.maxSets = 64;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(dev_, &dpi, nullptr, &dpool_));

    gemm_ = pipeline(gemm_q4_spv, gemm_q4_spv_len, 4, 16);
    if (bda_) {
      attn_qk_ = pipeline(attn_qk_spv, attn_qk_spv_len, 7, 12 * 4);
      attn_norm_ = pipeline(attn_norm_spv, attn_norm_spv_len, 4, 2 * 4);
      attn_pv_ = pipeline(attn_pv_spv, attn_pv_spv_len, 4, 7 * 4);
      attn_out_ = pipeline(attn_out_spv, attn_out_spv_len, 3, 6 * 4);
    }
  }

  const std::string& name() const { return name_; }
  size_t max_range() const { return max_range_; }
  bool has_attention() const { return bda_; }
  const Pipe& attn_qk() const { return attn_qk_; }
  const Pipe& attn_norm() const { return attn_norm_; }
  const Pipe& attn_pv() const { return attn_pv_; }
  const Pipe& attn_out() const { return attn_out_; }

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
    if (device_address) {
      VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
      ai.buffer = b.buf;
      b.addr = vkGetBufferDeviceAddress(dev_, &ai);
    }
    return b;
  }

  void free(Buf& b) {
    if (b.buf == VK_NULL_HANDLE) return;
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

  // Start multiplying the quantized activations (rows x K, see quantize_rows) by the weight w on the GPU:
  // yout = x * w^T (rows x N). wait() waits for the result.
  void submit(const Buf& w, size_t w_size, uint32_t rows, uint32_t N, uint32_t K, uint32_t wstride, const Buf& xq,
            const Buf& sx, const Buf& yout) {
    begin();
    const uint32_t pcg[4] = {rows, N, K, wstride};
    const VkDescriptorSet ds = set(gemm_, {{w.buf, w_size},
                                           {xq.buf, size_t(rows) * K},
                                           {sx.buf, size_t(rows) * 4},
                                           {yout.buf, size_t(rows) * N * 4}});
    dispatch(gemm_, ds, pcg, uint32_t(N / kBN), uint32_t((rows + kBM - 1) / kBM));
    end_submit();
  }

  struct Bind {
    VkBuffer buf;
    size_t size;
  };

  // Recording of a command buffer: begin(), set() and dispatch() as needed, barrier() between dependent
  // dispatches, end_submit(), then wait().
  void begin() {
    VK_CHECK(vkResetCommandBuffer(cmd_, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd_, &bi));
  }

  // A descriptor set of the buffers of p's bindings, freed by wait().
  VkDescriptorSet set(const Pipe& p, const std::vector<Bind>& binds) {
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = dpool_;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &p.dsl;
    VkDescriptorSet ds;
    VK_CHECK(vkAllocateDescriptorSets(dev_, &dai, &ds));
    sets_.push_back(ds);
    std::vector<VkDescriptorBufferInfo> infos(binds.size());
    std::vector<VkWriteDescriptorSet> writes(binds.size());
    for (size_t i = 0; i < binds.size(); ++i) {
      infos[i] = {binds[i].buf, 0, binds[i].size};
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

  void dispatch(const Pipe& p, VkDescriptorSet ds, const void* pc, uint32_t gx, uint32_t gy, uint32_t gz = 1) {
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.pc_size, pc);
    vkCmdDispatch(cmd_, gx, gy, gz);
  }

  // The writes of the previous dispatches visible to the next ones.
  void barrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                         0, nullptr, 0, nullptr);
  }

  void end_submit() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                         0, nullptr);
    VK_CHECK(vkEndCommandBuffer(cmd_));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    VK_CHECK(vkQueueSubmit(queue_, 1, &si, fence_));
  }

  void wait() {
    const VkResult r = vkWaitForFences(dev_, 1, &fence_, VK_TRUE, UINT64_MAX);
    vkResetFences(dev_, 1, &fence_);
    vkFreeDescriptorSets(dev_, dpool_, uint32_t(sets_.size()), sets_.data());
    sets_.clear();
    VK_CHECK(r);
  }

 private:
  Pipe pipeline(const unsigned char* spv, unsigned int len, uint32_t nbind, uint32_t pc_size) {
    std::vector<uint32_t> code((len + 3) / 4);
    memcpy(code.data(), spv, len);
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
    cpi.layout = p.layout;
    VK_CHECK(vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &cpi, nullptr, &p.pipe));
    vkDestroyShaderModule(dev_, sm, nullptr);
    return p;
  }

  VkInstance inst_ = VK_NULL_HANDLE;
  VkPhysicalDevice phys_ = VK_NULL_HANDLE;
  VkDevice dev_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t qfam_ = 0, memtype_ = 0;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
  VkDescriptorPool dpool_ = VK_NULL_HANDLE;
  std::vector<VkDescriptorSet> sets_;
  Pipe gemm_, attn_qk_, attn_norm_, attn_pv_, attn_out_;
  std::string name_;
  size_t max_range_ = 0;
  bool bda_ = false;
};

std::mutex g_mutex;
Ctx* g_ctx = nullptr;
bool g_failed = false;
// The adopted weights by the address of their mapped memory.
std::unordered_map<const void*, Buf> g_weights;
size_t g_weight_bytes = 0;
// Scratch buffers: the activations quantized to int8 and their scales.
Buf g_xq, g_sx;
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

// The output of an attention() with async = true, still running on the GPU: attention_wait() copies it there.
char* g_pending_out = nullptr;
size_t g_pending_bytes = 0;
// The staging buffer of the attention output (bf16), see attention().
Buf g_aout;

// Wait for the attention() still running on the GPU, if any, and copy its output. Called with g_mutex held, before
// anything else uses the command buffer.
void finish_attention() {
  if (!g_pending_out) return;
  g_ctx->wait();
  parallel_copy(g_pending_out, g_aout.ptr, g_pending_bytes);
  g_pending_out = nullptr;
}

int64_t env_int(const char* name, int64_t dflt) {
  const char* s = getenv(name);
  return s ? std::atoll(s) : dflt;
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
  std::lock_guard<std::mutex> lock(g_mutex);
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

// An output tensor of M x N float32 in a Vulkan buffer (at most maxStorageBufferRange), owned by the tensor.
at::Tensor out_tensor(int64_t M, int64_t N, const at::TensorOptions& options, Buf& buf) {
  const size_t size = size_t(M) * N * 4;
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
  std::lock_guard<std::mutex> lock(g_mutex);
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
  std::lock_guard<std::mutex> lock(g_mutex);
  Ctx* c = ctx();
  if (!c || !w.is_contiguous() || w.device().type() != at::kCPU || size_t(w.nbytes()) > c->max_range()) return w;
  if (has_bias(w)) return w;  // gemm_q4.comp does not add the bias (Gemma has none)
  Buf b;
  try {
    b = c->alloc(w.nbytes());
  } catch (const std::exception& e) {
    fprintf(stderr, "frame_vk: weight stays on the CPU: %s\n", e.what());
    return w;
  }
  memcpy(b.ptr, w.data_ptr(), w.nbytes());
  g_weights[b.ptr] = b;
  g_weight_bytes += b.size;
  if (debug()) fprintf(stderr, "frame_vk: adopted %zu bytes, %zu MiB in all\n", b.size, g_weight_bytes >> 20);
  return at::from_blob(b.ptr, w.sizes(), w.strides(), [](void* p) { release(p); }, w.options());
}

// Quantize rows x K float32 activations per row to int8 with a scale (absmax / 127) for gemm_q4.comp, stored with an
// offset of 128 as uint8 for the dot products of mixed signedness: xq = round(x / scale) + 128. Done by the CPU while
// copying them into Vulkan memory, which moves a quarter of the bytes of the float32 values.
void quantize_rows(const float* x, int64_t rows, int64_t K, uint8_t* xq, float* sx) {
  at::parallel_for(0, rows, 8, [&](int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float* xr = x + r * K;
      float32x4_t m = vdupq_n_f32(0.0f);
      for (int64_t k = 0; k < K; k += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(xr + k)));
      const float amax = vmaxvq_f32(m);
      const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
      sx[r] = scale;
      const float32x4_t inv = vdupq_n_f32(1.0f / scale);
      const int32x4_t lo = vdupq_n_s32(-127), hi = vdupq_n_s32(127);
      uint8_t* qr = xq + r * K;
      for (int64_t k = 0; k < K; k += 16) {
        int16x8_t h[2];
        for (int t = 0; t < 2; ++t) {
          // round to nearest, ties to even, like the CPU path's int8 quantization
          const int32x4_t a = vminq_s32(hi, vmaxq_s32(lo, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + k + 8 * t), inv))));
          const int32x4_t b =
              vminq_s32(hi, vmaxq_s32(lo, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + k + 8 * t + 4), inv))));
          h[t] = vaddq_s16(vcombine_s16(vmovn_s32(a), vmovn_s32(b)), vdupq_n_s16(128));
        }
        vst1q_u8(qr + k, vcombine_u8(vqmovun_s16(h[0]), vqmovun_s16(h[1])));
      }
    }
  });
}

at::Tensor linear(const at::Tensor& x, const at::Tensor& w, int64_t group_size, int64_t in_features,
                  int64_t out_features) {
  const int64_t K = in_features, N = out_features;
  const at::Tensor x2 = x.reshape({-1, K});
  const int64_t M = x2.size(0);
  Buf wbuf;
  if (M >= min_tokens() && g_ctx && group_size == kGroup && x.scalar_type() == at::kFloat && N % kBN == 0 &&
      K % kGroup == 0 && w.nbytes() == size_t(N / 8 * block_stride(K))) {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_weights.find(w.data_ptr());
    if (it != g_weights.end()) wbuf = it->second;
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
    return at::_dyn_quant_matmul_4bit(x2.to(at::kFloat), w, group_size, K, N);
  }

  std::lock_guard<std::mutex> lock(g_mutex);
  finish_attention();
  Ctx& c = *g_ctx;
  const at::Tensor xc = x2.contiguous();
  const float* src = xc.data_ptr<float>();
  const int64_t wstride = block_stride(K);
  if (size_t(M) * std::max(N, K) * 4 <= c.max_range()) {
    Buf ybuf;
    at::Tensor y = out_tensor(M, N, x.options(), ybuf);
    // KleidiAI computes the last rows on the CPU (FRAME_VK_CPU_SHARE) while the GPU computes the others.
    int64_t mg = M - M * cpu_share() / 100;
    mg = std::min(M, std::max<int64_t>(kBM, (mg + 31) / 32 * 32));
    c.reserve(g_xq, size_t(mg) * K);
    c.reserve(g_sx, size_t(mg) * 4);
    quantize_rows(src, mg, K, static_cast<uint8_t*>(g_xq.ptr), static_cast<float*>(g_sx.ptr));
    c.submit(wbuf, w.nbytes(), uint32_t(mg), uint32_t(N), uint32_t(K), uint32_t(wstride), g_xq, g_sx, ybuf);
    if (mg < M) {
      y.slice(0, mg).copy_(at::_dyn_quant_matmul_4bit(xc.slice(0, mg), w, group_size, K, N));
    }
    c.wait();
    return y;
  }
  // Too large for one buffer: in chunks of rows, copying the results.
  at::Tensor y = at::empty({M, N}, x.options());
  int64_t chunk = std::min<int64_t>(M, int64_t(c.max_range()) / (std::max(N, K) * 4));
  chunk = std::max<int64_t>(kBM, chunk / kBM * kBM);
  c.reserve(g_xq, size_t(chunk) * K);
  c.reserve(g_sx, size_t(chunk) * 4);
  c.reserve(g_yout, size_t(chunk) * N * 4);
  char* dst = static_cast<char*>(y.data_ptr());
  for (int64_t m0 = 0; m0 < M; m0 += chunk) {
    const int64_t rows = std::min(chunk, M - m0);
    quantize_rows(src + m0 * K, rows, K, static_cast<uint8_t*>(g_xq.ptr), static_cast<float*>(g_sx.ptr));
    c.submit(wbuf, w.nbytes(), uint32_t(rows), uint32_t(N), uint32_t(K), uint32_t(wstride), g_xq, g_sx, g_yout);
    c.wait();
    parallel_copy(dst + m0 * N * 4, g_yout.ptr, size_t(rows) * N * 4);
  }
  return y;
}

// The KV cache (frame_vk.kv_buffer) and the scratch buffers of attention().
std::vector<Buf> g_kv;
Buf g_aq, g_asq, g_ka, g_p, g_mt, g_lt, g_ps, g_invl, g_opart;

void release_kv(void* ptr) {
  std::lock_guard<std::mutex> lock(g_mutex);
  for (size_t i = 0; i < g_kv.size(); ++i)
    if (g_kv[i].ptr == ptr) {
      g_ctx->free(g_kv[i]);
      g_kv.erase(g_kv.begin() + i);
      return;
    }
}

// vLLM's KV cache (allocate_kv_cache): size bytes of zeroed int8 in Vulkan memory that the GPU reads by address.
at::Tensor kv_buffer(int64_t size) {
  std::lock_guard<std::mutex> lock(g_mutex);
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

// Quantize the query rows of KV head h (row r = token r / G, query head h * G + r % G) of T tokens from bf16 to uint8
// with an offset of 128 and a scale per row (absmax / 127, times the softmax scale) for attn_qk.comp: xq is
// [Hkv][T * G][D], sq [Hkv][T * G].
void quantize_query(const at::Tensor& q, int64_t t0, int64_t T, int64_t Hkv, int64_t G, int64_t D, float scale,
                    uint8_t* xq, float* sq) {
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
      const float qs = amax > 0.0f ? amax / 127.0f : 1.0f;
      sq[idx] = qs * scale;
      const float32x4_t inv = vdupq_n_f32(1.0f / qs);
      uint8_t* dst = xq + idx * D;
      for (int64_t d = 0; d < D; d += 8) {
        const uint16x8_t v = vld1q_u16(x + d);
        const int32x4_t lo = vcvtnq_s32_f32(vmulq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)), inv));
        const int32x4_t hi = vcvtnq_s32_f32(vmulq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v), 16)), inv));
        const int16x8_t h16 = vaddq_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)), vdupq_n_s16(128));
        vst1_u8(dst + d, vqmovun_s16(h16));
      }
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

// Attention of query [T, Hq, D] (bf16) over the int8 KV cache of vllm-frame's cpu_attn_quant (key_cache and
// value_cache [blocks, Hkv, block_size, D + 4], in a kv_buffer) into output (bf16, T x Hq x D contiguous), for the
// sequences of query_start_loc, seq_lens and block_table (causal, a sliding window if > 0). Returns false without
// computing anything if the GPU cannot do it (then vLLM's CPU kernel does): no GPU, too few tokens
// (FRAME_VK_ATTN_MIN_TOKENS), a softcap, another dtype or layout. With async, the last sequence is still running on
// the GPU on return, so that the CPU can compute something else meanwhile, and attention_wait() completes it.
bool attention(const at::Tensor& query, const at::Tensor& key_cache, const at::Tensor& value_cache,
               at::Tensor& output, const at::Tensor& query_start_loc, const at::Tensor& seq_lens,
               const at::Tensor& block_table, double scale, int64_t sliding_window, double softcap, bool async) {
  const int64_t T = query.size(0), Hq = query.size(1), D = query.size(2);
  const int64_t Hkv = key_cache.size(1), bs = key_cache.size(2);
  if (!g_ctx || !g_ctx->has_attention() || T < attn_min_tokens() || softcap != 0.0) return false;
  if (query.scalar_type() != at::kBFloat16 || output.scalar_type() != at::kBFloat16 ||
      key_cache.scalar_type() != at::kChar || value_cache.scalar_type() != at::kChar || query.stride(2) != 1 ||
      !output.is_contiguous() || output.numel() != T * Hq * D || D % 64 != 0 || key_cache.size(3) != D + 4 ||
      bs % 16 != 0 || Hq % Hkv != 0 || key_cache.strides() != value_cache.strides() ||
      query_start_loc.scalar_type() != at::kInt || seq_lens.scalar_type() != at::kInt ||
      block_table.scalar_type() != at::kInt || block_table.stride(1) != 1)
    return false;
  std::lock_guard<std::mutex> lock(g_mutex);
  finish_attention();
  const char* kptr = static_cast<const char*>(key_cache.data_ptr());
  const int64_t voff = static_cast<const char*>(value_cache.data_ptr()) - kptr;
  const Buf* kv = nullptr;
  for (const Buf& b : g_kv)
    if (kptr >= static_cast<const char*>(b.ptr) && kptr < static_cast<const char*>(b.ptr) + b.size) kv = &b;
  if (!kv || voff < 0) return false;
  Ctx& c = *g_ctx;
  const int64_t G = Hq / Hkv, gbytes = 16 * (D + 4);
  const VkDeviceAddress kbase = kv->addr + uint64_t(kptr - static_cast<const char*>(kv->ptr));
  const int32_t* qsl = query_start_loc.data_ptr<int32_t>();
  const int32_t* sl = seq_lens.data_ptr<int32_t>();
  const int32_t* bt = block_table.data_ptr<int32_t>();
  char* out = static_cast<char*>(output.data_ptr());
  int64_t last = -1;
  for (int64_t i = 0; i < seq_lens.size(0); ++i)
    if (qsl[i + 1] > qsl[i]) last = i;
  for (int64_t i = 0; i < seq_lens.size(0); ++i) {
    const int64_t t0 = qsl[i], Ti = qsl[i + 1] - qsl[i], L = sl[i], p0 = L - Ti;
    if (Ti <= 0) continue;
    // The keys from k0 (the window of the first token, a multiple of 64) to the end of the sequence.
    const int64_t k0 = sliding_window > 0 ? std::max<int64_t>(0, p0 - sliding_window + 1) / 64 * 64 : 0;
    const int64_t Lk = L - k0, Lkpad = (Lk + 63) / 64 * 64, ngroups = Lkpad / 16;
    // The address of each group of 16 keys of KV head 0 (the padding repeats the last one).
    c.reserve(g_ka, size_t(ngroups) * 8);
    auto* ka = static_cast<uint64_t*>(g_ka.ptr);
    const int32_t* bti = bt + i * block_table.stride(0);
    for (int64_t g = 0; g < ngroups; ++g) {
      const int64_t j = std::min(k0 + g * 16, L - 1);
      ka[g] = kbase + uint64_t(bti[j / bs]) * key_cache.stride(0) + uint64_t((j % bs) / 16 * gbytes);
    }
    const int64_t Rtot = Ti * G;
    c.reserve(g_aq, size_t(Hkv * Rtot * D));
    c.reserve(g_asq, size_t(Hkv * Rtot * 4));
    quantize_query(query, t0, Ti, Hkv, G, D, float(scale), static_cast<uint8_t*>(g_aq.ptr),
                   static_cast<float*>(g_asq.ptr));
    // Tokens per pass: as many as the scratch of the probabilities holds, in steps of 32.
    const int64_t per_token = Hkv * G * Lkpad;
    int64_t Tc = std::max<int64_t>(32, attn_scratch_bytes() / per_token / 32 * 32);
    Tc = std::min(Tc, Ti);
    const int64_t R = Tc * G;
    // Split the keys of P @ V so that it has enough workgroups.
    const int64_t ntiles = Lkpad / 32, wg = D / 64 * ((R + 127) / 128) * Hkv;
    const int64_t KS = std::max<int64_t>(1, std::min<int64_t>((256 + wg - 1) / wg, ntiles / 16));
    c.reserve(g_p, size_t(Hkv * R * Lkpad));
    c.reserve(g_mt, size_t(Hkv * R * (Lkpad / 64) * 4));
    c.reserve(g_lt, size_t(Hkv * R * (Lkpad / 64) * 4));
    c.reserve(g_ps, size_t(Hkv * R * ntiles * 4));
    c.reserve(g_invl, size_t(Hkv * R * 4));
    c.reserve(g_opart, size_t(KS * Hkv * R * D * 4));
    c.reserve(g_aout, size_t(Ti * Hq * D * 2));
    if (debug()) {
      static int calls = 0;
      if (calls++ < 20)
        fprintf(stderr, "frame_vk: attention T=%lld L=%lld k0=%lld D=%lld window=%lld: %lld tokens per pass, KS=%lld\n",
                (long long)Ti, (long long)L, (long long)k0, (long long)D, (long long)sliding_window, (long long)Tc,
                (long long)KS);
    }

    c.begin();
    const VkDescriptorSet ds_qk = c.set(c.attn_qk(), {{g_aq.buf, g_aq.size},
                                                      {g_asq.buf, g_asq.size},
                                                      {g_ka.buf, g_ka.size},
                                                      {g_p.buf, g_p.size},
                                                      {g_mt.buf, g_mt.size},
                                                      {g_lt.buf, g_lt.size},
                                                      {g_ps.buf, g_ps.size}});
    const VkDescriptorSet ds_norm = c.set(
        c.attn_norm(), {{g_mt.buf, g_mt.size}, {g_lt.buf, g_lt.size}, {g_ps.buf, g_ps.size}, {g_invl.buf, g_invl.size}});
    const VkDescriptorSet ds_pv = c.set(c.attn_pv(), {{g_p.buf, g_p.size},
                                                      {g_ps.buf, g_ps.size},
                                                      {g_ka.buf, g_ka.size},
                                                      {g_opart.buf, g_opart.size}});
    const VkDescriptorSet ds_out =
        c.set(c.attn_out(), {{g_opart.buf, g_opart.size}, {g_invl.buf, g_invl.size}, {g_aout.buf, g_aout.size}});
    const uint32_t hstride = uint32_t(key_cache.stride(1)), W = uint32_t(std::max<int64_t>(0, sliding_window));
    for (int64_t r0 = 0; r0 < Rtot; r0 += R) {
      const uint32_t Rs = uint32_t(std::min(R, Rtot - r0));
      const uint32_t pc_qk[12] = {Rs,           uint32_t(r0), uint32_t(Rtot), uint32_t(D), uint32_t(Lk),
                                  uint32_t(Lkpad), uint32_t(k0), uint32_t(p0), W,           uint32_t(G),
                                  hstride,      uint32_t(voff)};
      c.dispatch(c.attn_qk(), ds_qk, pc_qk, uint32_t(Lkpad / 64), (Rs + 127) / 128, uint32_t(Hkv));
      c.barrier();
      const uint32_t pc_norm[2] = {Rs, uint32_t(Lkpad)};
      c.dispatch(c.attn_norm(), ds_norm, pc_norm, Rs, uint32_t(Hkv));
      c.barrier();
      const uint32_t pc_pv[7] = {Rs, uint32_t(Lkpad), uint32_t(D), hstride, uint32_t(voff), uint32_t(KS),
                                 uint32_t(Hkv)};
      c.dispatch(c.attn_pv(), ds_pv, pc_pv, uint32_t(D / 64), (Rs + 127) / 128, uint32_t(Hkv * KS));
      c.barrier();
      const uint32_t pc_out[6] = {Rs, uint32_t(r0), uint32_t(D), uint32_t(KS), uint32_t(Hkv), uint32_t(G)};
      c.dispatch(c.attn_out(), ds_out, pc_out, (Rs * uint32_t(D) / 2 + 255) / 256, uint32_t(Hkv));
      c.barrier();
    }
    c.end_submit();
    g_pending_out = out + t0 * Hq * D * 2;
    g_pending_bytes = size_t(Ti * Hq * D * 2);
    if (!async || i != last) finish_attention();
  }
  return true;
}

void attention_wait() {
  std::lock_guard<std::mutex> lock(g_mutex);
  finish_attention();
}

int64_t weight_bytes() {
  std::lock_guard<std::mutex> lock(g_mutex);
  return int64_t(g_weight_bytes);
}

}  // namespace

TORCH_LIBRARY(frame_vk, m) {
  m.def("adopt(Tensor w) -> Tensor");
  m.def("linear(Tensor x, Tensor w, int group_size, int in_features, int out_features) -> Tensor");
  m.def("weight_bytes() -> int", &weight_bytes);
  m.def("kv_buffer(int size) -> Tensor", &kv_buffer);
  m.def(
      "attention(Tensor query, Tensor key_cache, Tensor value_cache, Tensor(a!) output, Tensor query_start_loc, "
      "Tensor seq_lens, Tensor block_table, float scale, int sliding_window, float softcap, bool async) -> bool");
  m.def("attention_wait() -> ()", &attention_wait);
}

TORCH_LIBRARY_IMPL(frame_vk, CPU, m) {
  m.impl("adopt", &adopt);
  m.impl("linear", &linear);
  m.impl("attention", &attention);
}
