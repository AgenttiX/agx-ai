# TODO

- Rebuild the Pascal image with `embedding.patch` and `encoder_sdpa.py` (pushed to main), then check both configurations
  without the mounted files.
- Qwen3-VL-Embedding-2B: an int4 checkpoint of its text model (~1.1 GB, with an int8 or int4 token embedding, or the
  embedding in pinned RAM) might fit next to a small KV cache. Measure its retrieval against the BF16 model first
  (`agx_ai/benchmark/embedding_retrieval_eval.py`), on another machine.
- Qwen3-Embedding-0.6B: SDPA only for the long texts of a step and Triton's attention for the short ones (100-token
  texts were ~8 % faster with Triton, 8000-token texts 1.45 times as fast with SDPA).
- An int8 KV cache for Qwen3-Embedding-0.6B (`int8_per_token_head`, `VLLM_CUDA_CORE_ATTN=1`), with the cosine check:
  room for larger SDPA calls or longer inputs.
- The CPU (llama.cpp or vLLM's CPU image on the i7-8550U) as an embedding server next to the LLM on the GPU.
- The GPU undervolt (`overclocking/t480/gpu-undervolt.md`), which would raise the clocks at the 70 °C target.
