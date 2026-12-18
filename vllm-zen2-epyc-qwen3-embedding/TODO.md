# TODO

In order of priority:

- Update to the next vLLM release when it fixes the compile cache on the CPU
  ([vllm-project/vllm#60611](https://github.com/vllm-project/vllm/issues/60611), fix in
  [vllm-project/vllm#60661](https://github.com/vllm-project/vllm/pull/60661)), which would save ~1.5 min per start, and
  measure the speed and the cosine check again (`check_reference.py`).
- `skip-mm-profiling: true` with a fixed `VLLM_CPU_KVCACHE_SPACE` (the encoder cache then needs its own room): the
  profiling run of 12 images of the maximum size takes ~1.5 min of each start. Check the peak RAM with many images.
- Add both servers to [`../litellm/config.yaml`](../litellm/config.yaml) (as for the Radeon VII pair, with credentials
  for ports 9933 and 9934) if clients should reach them through LiteLLM.
- Smaller images (`max_pixels` of e.g. 0.65 megapixels instead of 1.31) would take ~4 instead of ~10.5 s, as the
  attention of the vision tower grows with the square of the patches. Measure the retrieval of images first (the
  embeddings would no longer match the Radeon VII server's).
- Split the cores between the two servers (e.g. 8 each) if they are often busy at the same time (see the README's
  "Both at once"): each would be half as fast alone, but they would no longer slow each other down.
- A retrieval test on this server (`agx_ai/benchmark/embedding_retrieval_eval.py`), when a question set is available
  here; the FP32 outputs match transformers exactly, so it should only confirm the Radeon VII results.
