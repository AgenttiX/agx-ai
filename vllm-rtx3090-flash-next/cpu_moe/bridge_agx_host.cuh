// SPDX-License-Identifier: Apache-2.0
// agx-ai: The host functions of the kernels of bridge_agx_kernels.cuh. Included by bridge_cuda.cu after its anonymous
// namespace.
// (vllm-rtx3090-flash-next/cpu_moe/, copied next to it by the Dockerfile; see cpu-moe.patch)

void rvii_pf_publish(int64_t req_addr, int64_t seq, int64_t T, int64_t layer) {
  pf_publish_kernel<<<1, 1, 0, c10::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<char*>(req_addr), seq,
                                                                     static_cast<int>(T), static_cast<int>(layer));
}

void rvii_pf_wait_add(torch::Tensor acc, int64_t resp_addr, int64_t y_addr, int64_t seq, int64_t timeout_ns,
                      torch::Tensor ok, int64_t timeouts_addr) {
  TORCH_CHECK(acc.dtype() == torch::kFloat32 && acc.is_contiguous() && acc.numel() % 4 == 0);
  TORCH_CHECK(ok.dtype() == torch::kInt32 && ok.is_cuda());
  auto stream = c10::cuda::getCurrentCUDAStream();
  int* okp = ok.data_ptr<int32_t>();
  pf_wait_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<const char*>(resp_addr), seq, timeout_ns, okp,
                                      reinterpret_cast<int*>(timeouts_addr));
  const long long n4 = acc.numel() / 4;
  pf_add_kernel<<<static_cast<int>(std::min<long long>(1312, (n4 + 255) / 256)), 256, 0, stream>>>(
      acc.data_ptr<float>(), n4, reinterpret_cast<const uint2*>(y_addr), okp);
}

void bridge_hint(torch::Tensor ids, int64_t hint_addr, torch::Tensor counter, int64_t layer) {
  TORCH_CHECK(ids.is_contiguous() && ids.dim() == 2 && ids.size(1) == TOPK && ids.size(0) <= MAXT,
              "hint: ids [T <= 8, 10]");
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto* cp = reinterpret_cast<const long long*>(counter.data_ptr<int64_t>());
  char* h = reinterpret_cast<char*>(hint_addr);
  const int T = ids.size(0);
  if (ids.dtype() == torch::kInt64)
    hint_kernel<long long><<<1, 128, 0, stream>>>(reinterpret_cast<const long long*>(ids.data_ptr<int64_t>()), T, h,
                                                  cp, static_cast<int>(layer));
  else
    hint_kernel<int><<<1, 128, 0, stream>>>(ids.data_ptr<int32_t>(), T, h, cp, static_cast<int>(layer));
}

