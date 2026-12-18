# Changelog

## 2026-12-19: ports

- The embedding model on port 9933 instead of 9934, the reranker on 9934 instead of 9935 (the scheme of `AGENTS.md`).

## 2026-12-17/18: the configuration

Qwen3-VL-Embedding-2B (port 9934) and Qwen3-VL-Reranker-2B (port 9935) on the EPYC 7302 of `agx-ai`, with
`vllm/vllm-openai-cpu:v0.35.0-x86_64` in FP32, starting from the settings of
[`../vllm-zen2-qwen3-embedding`](../vllm-zen2-qwen3-embedding) (Threadripper 3970X) and the Qwen3-VL settings of
[`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding).

- **Correctness:** both match transformers in FP32 (cosine similarity 1.000000 for texts of 30-3112 tokens and an
  image; reranker scores within 2e-6), [`check_reference.py`](check_reference.py).
- **Memory:** the first start failed in a loop with a 20 GiB limit: 9.2 GiB of FP32 weights, the profiling of 12
  images of the maximum size, and the 6 GiB KV cache did not fit (`Available memory on node 0 (0.55/20.0 GiB)`). Now
  32 GiB, of which ~20-21.5 GiB are used.
- **Startup:** both at once took 15+ min and competed for the same cores; the reranker now waits until the embedding
  server is healthy (~8-9 min each). The health check's grace period had to be 20 min (with 5 min, the embedding server
  was marked unhealthy before it was ready, and the reranker never started).
- **Threads:** 16 (one per core, `VLLM_CPU_NUM_OF_RESERVED_CPU=0`) instead of vLLM's 15: 315 -> 347 t/s for 500-token
  texts, 324 -> 362 t/s for 100-token texts, 213 -> 230 t/s for 8000-token texts, images 10.8-11.5 -> 10.3-11.1 s.
  24 threads with SMT were 27-37 % slower in a GEMM test.
- **8192 batched tokens** instead of 16384: 2-6 % slower (339 / 341 / 225 t/s), 2 min faster startup, 1.4 GiB less
  RAM. Not adopted.
- **Not adopted:** W8A8 int8 (oneDNN without VNNI: slower than FP32 in GEMMs), zentorch (as fast in FP32 linears, its
  SDPA needs AVX-512 for FP32).
- New tools: [`../agx_ai/benchmark/bench_rerank.py`](../agx_ai/benchmark/bench_rerank.py) (the time to rerank the
  candidates of a question); `bench_http.py` no longer fails when `nvidia-smi` exists without a working driver (this
  LXC container).
- **Host load:** from 2026-12-18 00:00, other guests of `agx-h12` halved the CPU's speed for over an hour (GEMM probe
  346-390 instead of 182-185 ms, [`gemm_threads.py`](gemm_threads.py)); the final runs of that time were discarded
  except for the ratios of both servers at once (embedding 0.54, reranker 0.72 of their speed alone).
