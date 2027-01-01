# vLLM's Rust front-end

vLLM has two API servers ("front-ends"): the original one in Python (FastAPI) and a newer one in Rust
([`rust/`](https://github.com/vllm-project/vllm/blob/main/rust/README.md), the program `vllm-rs`). The engine behind
them is the same Python process. `vllm serve` selects between them with an environment variable:

| `VLLM_USE_RUST_FRONTEND` | Meaning |
|---|---|
| `0` | Python |
| `1` | Rust. The server does not start if Rust does not support the configuration. |
| `auto` (the default of the newer versions, see [below](#the-auto-mode)) | Rust if it supports the configuration, otherwise Python |

**Decision of 2026-12-23: not enabled in the images that agx-z2e uses.** With `1`, none of their configurations would
keep all of its features, and most would not start. Upstream still calls the Rust front-end experimental and not
feature-complete.

## The images of agx-z2e

What `VLLM_USE_RUST_FRONTEND=1` would do in each image, with the configuration that agx-z2e runs:

| Image | vLLM | What Rust lacks | How checked |
|---|---|---|---|
| [`vllm-hyperqwen-qwen4`](../vllm-hyperqwen-qwen4/README.md): Qwen4-35B-A3B, the default | 0.35.0rc1.dev241 | The reasoning and tool parsers `qwen4`, Qwen4's chat format, its images and videos, and `--media-io-kwargs` | `vllm-rs render` of the image with the checkpoint; the source code of its commit for `--media-io-kwargs` |
| [`vllm-mistral5`](../vllm-mistral5): Mistral 5 Nano | 0.35.0rc1.dev1031 | `tokenizer-mode: mistral` (the chat format of `mistral_common`), and `mm-processor-cache-gb` without `mm-processor-cache-type: shm` | Dry run in the image |
| [`vllm-muse-glimmer`](../vllm-rtx3090-muse-glimmer/README.md): Muse Glimmer 1.5 | 0.36.0rc1.dev494 | Images and videos of this model, `media-io-kwargs`, and `mm-processor-cache-gb` as above. As text only, it works. | Dry run in the image, and [measured](#speed) as text only |
| [`vllm-gfx906`](../vllm-gfx906/README.md): the embedding model and the reranker | 0.33.0 | `/v1/embeddings`, `/rerank`, `/score` and `/pooling`, i.e. everything that these two servers are for | The routes in the source code of v0.33.0 (not run) |

On 2027-01-01, `vllm-gfx906`, the generic image of `vllm-rtx3090` and `vllm-mistral5` moved to vLLM v0.36.0, whose default is
`VLLM_USE_RUST_FRONTEND=0`. The table has not been checked again with it.

The other images of agx-z2e were not tested. Of their configurations with images and videos, those of `vllm-rtx3090`,
`vllm-rtx3090` (Qwen4), `vllm-rtx3090-hyperqwen` and `vllm-radeon-vii` also set `media-io-kwargs` (Flash-Next was not
checked), which Rust rejects in every version checked (v0.33.0, the Qwen4 image's commit, 0.36.0rc1.dev494 and
`main` of 2026-12-23). The text-only configurations of [`vllm-rtx3090`](../vllm-rtx3090) (Gemma 4) might work, but
they share the generic image [`vllm`](README.md) with configurations that would not, also on other computers.
So the variable belongs in the compose file of a configuration, not in a Dockerfile.

Besides the missing features, `vllm-hyperqwen-qwen4` runs code of this repository in the Python front-end:
[`vision_prefetch.py`](../agx_ai/vllm/hyperqwen/vision_prefetch.py) encodes images on the Radeon VII before the engine
gets the request (only with `QWEN4_VISION_DEVICE=rvii`, not the default). Rust would skip it.

## What LiteLLM needs

The LiteLLM configuration uses `/v1/chat/completions` (streaming and not), `/v1/embeddings` and `/rerank`.

- **Embeddings and reranking** are missing from Rust, also on `main`
  ([roadmap](https://github.com/vllm-project/vllm/issues/44280),
  [#53742](https://github.com/vllm-project/vllm/issues/53742)).
- **Chat completions work** if the model is supported. Results with Muse Glimmer 1.5 as text only: a tool call, a JSON
  schema answer, the reasoning in its own field and the token usage were the same as with Python, and so was the text
  of four long answers at temperature 0 (their first 400 characters were compared). `/v1/responses`, `/v1/messages`
  and `/tokenize` also answered. LiteLLM itself was not tested in front of it.

Open upstream bugs of the Rust front-end that would affect these servers (as of 2026-12-23, only those marked with \*
were reproduced here):

- **\*[#76925](https://github.com/vllm-project/vllm/issues/76925): one request can stop the whole server.** With
  `"schema": true` in a `json_schema` response format, the engine and then the server exited (Muse Glimmer's image);
  Python answered the same request with status 400 and kept running.
- \*[#73240](https://github.com/vllm-project/vllm/issues/73240): with Qwen4's `tiktoken.model`, unbroken runs of 500
  characters or more, e.g. a line of dashes, get other tokens than the model's own tokenizer gives. The text is the
  same, but the model sees an unusual split. The issue reports that `VLLM_RS_DISABLE_RIPTOKEN=1` avoids this (not
  tested here).
- [#70054](https://github.com/vllm-project/vllm/issues/70054): if the connection to the engine stalls, requests hang
  while `/health` still answers 200, so Docker's health check would not notice.
- [#73537](https://github.com/vllm-project/vllm/issues/73537): a Qwen4 tool call whose argument contains tool-call
  markup is returned as plain text.
- [#63917](https://github.com/vllm-project/vllm/issues/63917): small differences, e.g. several text parts in one
  message are joined without a line break, so the same request gives another prompt than with Python.

## Speed

Measured on 2026-12-23 with Muse Glimmer 1.5 on the RTX 3090: the image and settings of [its
configuration](../vllm-rtx3090-muse-glimmer/README.md), but text only (`language-model-only`), as Rust does not start
otherwise. Four starts in the order Rust, Python, Python, Rust; "a / b" are the two starts of each front-end.

| | Python | Rust |
|---|---|---|
| Time to the first token, short prompt (median of 40) | 127 / 129 ms | 135 / 127 ms |
| The same, cached prompt of 24.6k tokens (median of 5) | 232 / 232 ms | 219 / 205 ms |
| The same, cached prompt of 100.9k tokens (median of 5) | 1052 / 988 ms | 836 / 812 ms |
| One request, 4 x 600 tokens | 107.8 / 106.9 t/s | 112.8 / 101.7 t/s |
| Four requests at once, in total (mean of 3) | 257 / 263 t/s | 274 / 268 t/s |
| CPU time of the front-end for those 7200 tokens | 2.4 / 2.3 s | 0.3 / 0.2 s |
| `bench_http` (one start each): chat | 122.7 t/s | 125.1 t/s |
| Prompts of 6.6k / 32k tokens | 1928 / 2133 t/s | 2019 / 2233 t/s |
| Generation after them | 175.9 / 127.3 t/s | 182.3 / 130.9 t/s |
| Edits | 489 t/s | 497 t/s |
| Start of the server | 43 / 42 s | 35 / 33 s |

- **Generation is about as fast:** the differences (up to 5 %) are within the usual variation of ±5-10 % between runs.
- **Long prompts that are already in the prefix cache start sooner:** about 0.2 s of 1.0 s less at 100k tokens. Next to
  the computation of a new prompt of that length (almost a minute), this does not matter.
- **The front-end takes about a tenth of the CPU time.** With at most 4 requests at once, the Python front-end is not a
  bottleneck here. Servers with many short requests at once could gain more; that was not measured.

## The `auto` mode

In the images of Mistral 5 and Muse Glimmer, the variable is unset, which means `auto`: vLLM uses Rust only for
configurations that it considers safe, and otherwise Python. Besides unsupported arguments, it leaves these to Python:
models with image or video input, Mistral tokenizers, embedding models and rerankers, and servers with third-party
plugins such as ours. The log tells the choice:

```
Frontend selection: frontend=python mode=auto reason=general-plugin: agx_muse_glimmer
```

In v0.33.0, v0.35.0 and the Qwen4 image, the default is `0`. So a vLLM update can switch a text-only configuration to
Rust without any change here: look for this line in the log after an update, and set `VLLM_USE_RUST_FRONTEND: "0"` in
the compose file if Rust causes problems.

## When to check again

- **Qwen4** is the closest: `vllm-rs` of 0.36.0rc1.dev494 (the binary of the Muse Glimmer image) has its parsers and
  chat format, gave the same tokens as the model's own tokenizer for a plain and a tool prompt, and accepted an image.
  Still missing is `--media-io-kwargs`, with which the configurations limit videos to 64 frames.
- **Muse Glimmer 1.5** needs its image processor in Rust, **Mistral 5** the `mistral` renderer, and the **embedding
  model and the reranker** their endpoints.

How to check a configuration, without loading the model (needs the image, the YAML file and the model's small files):

- vLLM with the `auto` mode asks Rust itself: `vllm-rs frontend --dry-run --args-json ...` prints whether it can serve
  the arguments, and the first reason if it can't. `rust_dry_run` in
  `vllm/entrypoints/launchers/frontend_selection.py` makes the arguments from the parsed command line. It stops at the
  first problem, so remove that and repeat.
- In the Qwen4 image, which has no dry run: `vllm-rs render MODEL --reasoning-parser ... --tool-call-parser ...`
  starts only the tokenizer, the chat format and the image processing, and `/v1/chat/completions/render` returns the
  tokens. `vllm-rs` is in the directory of the Python package `vllm`.
