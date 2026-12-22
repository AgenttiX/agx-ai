# Changelog: vLLM on the Steam Frame

The earlier changes (2026-11-27 to 2026-12-17) are in the dated sections of the [README](README.md), with their
measurements; this file starts with 2026-12-21.

## 2026-12-21: Qwen4-35B-A3B with an NVFP4 K/V cache and 131072 tokens

[README](README.md#qwen4-35b-a3b-an-nvfp4-kv-cache-for-131072-tokens-2026-12-21),
[config-qwen4-35b-a3b.yaml](config-qwen4-35b-a3b.yaml).

- `kv-cache-dtype: nvfp4`: the QSA layers' K and V in Qwen4's QAT NVFP4 format (288 instead of 1024 bytes per head and
  token), written and read by [qwen4_ops.cpp](qwen4/qwen4_ops.cpp). **137029 tokens in 1088 MiB** (BF16: 37941 in
  1 GiB): `max-model-len` **131072** instead of 32768.
- `prefix-match-unit: 384`: the NVFP4 blocks hold 3840 tokens (BF16: 1152), and prefix-cache hits would land only on
  their boundaries.
- Long contexts: the indexer's prompt scores with BFMMLA (5.7x as fast), a faster `qsa_select`, the BFMMLA attention
  packing only the selected groups one KV head at a time, one RoPE table for all layers.
- Tried and not kept: decoding and verification steps through the BFMMLA attention kernel (2.6x as fast per layer for
  8 rows in a test program, 9 % slower generation in the server).

| Test (2026-12-22, back to back, without SteamVR) | BF16, 32768 tokens | NVFP4, 131072 tokens |
|---|---|---|
| Prompt, 4096 tokens | 178.3 t/s | 174.8 t/s |
| Chat | 8.6 t/s | 8.9 t/s |
| 6.4k / 16k code context: generation | 7.9 / 7.9 t/s | 8.1 / 7.7 t/s |
| Edits | 13.6 t/s | 13.4 t/s |
| 129.5k code context: prompt / generation | (does not fit) | 119.2 / 7.0 t/s |

Quality (retrieval at 8k and 28k, 88 questions, against a BF16 server with the new kernels): NVFP4 79/88, mean KL
0.030 (10 top-token flips); a second BF16 server 80/88, 0.040 (9 flips); the image's old code 80/88, 0.024 (7 flips).
Retrieval at 60k: 12/12, at 120k: 5/6 and 20/20 (the image built from 4c49caf; prefix-cache hits of the whole context
between the questions). One cache miss near the full context in an earlier run, not reproduced in 24 requests
(README).
