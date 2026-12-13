# TODO

- Check the Radeon VII peak with a video in Qwen4 next to the embedding server.
- Measure Qwen4's generation speed while the embedding server is busy (both use the Radeon VII).
- Add the embedding server to LiteLLM if the CPU embedding servers on port 9933 are replaced by it.
- Compare the int8 Qwen3-Embedding-4B with the FP16 one on a retrieval benchmark
  (`agx_ai/benchmark/embedding_retrieval_eval.py`), and try a GPTQ-calibrated checkpoint.
