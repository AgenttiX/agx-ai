# Bug reports for upstream projects

Drafts of issues found while running [`..`](..) on the Meteor Lake iGPU of [`../../vllm-l14`](../../vllm-l14/README.md).
They have not been submitted yet.

| Report | Project | Effect | Workaround in this repository |
|---|---|---|---|
| [`01-triton-4gb-buffers.md`](01-triton-4gb-buffers.md) | [intel/intel-xpu-backend-for-triton](https://github.com/intel/intel-xpu-backend-for-triton) | Triton kernels write nothing to tensors more than 4 GiB from the start of their allocation: Qwen4 answered garbage with a KV cache over 4.29 GB | `-cl-intel-greater-than-4GB-buffer-required` in [`triton_bf16.py`](../../agx_ai/vllm/intel/triton_bf16.py) and [`ocl.py`](../../agx_ai/vllm/intel/ocl.py); vLLM's KV cache allocation rounded up to 2 MiB in [`../vllm-intel-qwen4.patch`](../vllm-intel-qwen4.patch) |
