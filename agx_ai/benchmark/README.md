# Benchmarks

Tools for measuring how a model, its settings or the hardware affect the performance and output quality of
llama.cpp and vLLM servers.

| Module | Backends |
|---|---|
| [`bench_http`](bench_http.py) | llama.cpp, vLLM, OpenVINO Model Server |
| [`quality_http`](quality_http.py) | llama.cpp, vLLM |
| [`embedding_retrieval_eval`](embedding_retrieval_eval.py) | llama.cpp, vLLM |
| [`embedding_corpus`](embedding_corpus.py) | none (writes the corpus for `embedding_retrieval_eval`) |
| [`chat_stream`](chat_stream.py) | any OpenAI-compatible chat server, e.g. llama.cpp, vLLM and OpenVINO Model Server ([`../../openvino-l14-e4b`](../../openvino-l14-e4b)) |
| [`media_overlap`](media_overlap.py) | any OpenAI-compatible chat server with image or video input |
| [`media_check`](media_check.py) | any OpenAI-compatible chat server with image or video input |
| [`llama_cpp.bench_container`](llama_cpp/bench_container.py), [`llama_cpp.kld`](llama_cpp/kld.py), [`llama_cpp.test_server`](llama_cpp/test_server.py) | llama.cpp |
| [`vllm.test_server`](vllm/test_server.py), [`vllm.prefix_return`](vllm/prefix_return.py), [`vllm.concurrent_agents`](vllm/concurrent_agents.py), [`vllm.parallel_check`](vllm/parallel_check.py), [`vllm.memprobe`](vllm/memprobe.py) | vLLM |
| [`core_fault`](core_fault.py), [`ramcheck.c`](ramcheck.c) | none: the original fault of a crashed server's core dump (needs sudo), and a test for wrong reads of the RAM |

Run them as modules with `uv run -m agx_ai.benchmark.<module>`, which works in any directory of the repository,
so that relative paths in the arguments are relative to the current directory. The commands below are run from the
repository root. Except for `embedding_retrieval_eval` (NumPy) and `media_check` (NumPy, Pillow and ffmpeg), the modules need only the Python standard library
(Python 3.11+), so on a computer without uv they can also be run with `python3 -m agx_ai.benchmark.<module>` from the
repository root.

Results accumulate in [`benchmark/results/<host>.jsonl`](../../benchmark/results) in the repository root (one JSON
line per run) so that configurations can be compared later.
By default, the scripts get the hostname from [`agx_ai.utils.hostname`](../utils/hostname.py).
On computers whose hostname should not be published (e.g. work computers), give the scripts another name with
`--hostname NAME`, or set the environment variable `LLAMA_BENCH_HOSTNAME=NAME` once for all of them; the name is then
used in the stored results and in the file names. `--hash-hostname` replaces the hostname by its SHA-256 hash instead,
but a hash of a predictable name (e.g. one with a running number) can be found by trying the candidates.
If `uv run agx-ai info` shows the repository hostname as "censored" (the hostname is gitignored in `benchmark/results/`), one of these is required.

The unit tests are in [`../../tests`](../../tests) (`uv run pytest`). The tests that need a server use the
llama.cpp and vLLM servers running on this computer (see [`../../tests/conftest.py`](../../tests/conftest.py)), and
are skipped if there are none.

## Checks before the start

All benchmarks of this directory refuse to start ([`guard.py`](guard.py)):

- **if another one of them is running** on this computer, from any checkout of the repository (a lock on `~/.cache/agx-ai/benchmark.lock`, which the
  operating system releases when the process exits, also after a crash). `--allow-parallel` turns this off, e.g. for servers on different GPUs.
- **if the CPU is busy:** the load average of the past minute is above 10 % of the logical CPUs (6.4 on agx-z2e), but at least 1.5. On Windows,
  which has no load average, the CPU use is measured for 10 s instead. `--allow-busy-cpu` turns this off.

The load average also has the start of the server and the previous benchmark in it, and falls within 1-2 minutes after them. So for a benchmark right
after either, use `--wait-idle 300`, which waits up to 300 s for a low load. The checks are made only at the start: they do not see a program that
starts later, and not the load of the server's computer if that is another one. The microbenchmarks of kernels elsewhere in the repository,
most of which run in the containers, do not have them.

Give the API key with `--env-file` or in the environment variable `LLAMA_API_KEY` instead of `--api-key`, as the arguments of a process are visible to all
users of the computer.

## `bench_http.py`: the serving configuration over HTTP

Benchmarks a *running* `llama-server` through its API, so the numbers reflect the real serving setup:
router presets, slot count, KV cache, speculative decoding, tensor split.

```sh
uv run -m agx_ai.benchmark.bench_http --env-file llama-cpp/llama-cpp.env --label "what was changed"
uv run -m agx_ai.benchmark.bench_http --url http://agx-z2e:9932 --env-file llama-cpp/llama-cpp.env --no-embedding  # another server
uv run -m agx_ai.benchmark.bench_http --concurrency 1 2 4 8 --n-predict 512 --prompt-tokens 8192  # heavier settings
uv run -m agx_ai.benchmark.bench_http --mixed   # embedding batches concurrently with the concurrent requests (PaperQA2-like load)
uv run -m agx_ai.benchmark.bench_http --tests chat depth --depth 6400 16000 36500   # speculative decoding, long contexts
```

What it measures (LLM speeds come from the server's own `timings`, so they exclude network and client overhead):

| Test | Metric |
|---|---|
| Generation, one request | tokens/s (best of `--repeat`), draft-token acceptance if speculative decoding is on |
| Prompt processing, one long prompt (`--prompt-tokens`) | tokens/s |
| Concurrent requests (`--concurrency`, default 1 and the slot count) | aggregate generated tokens/s over the wall time including prompt processing, and per-request tokens/s |
| Embeddings (`--embed-texts` x `--embed-tokens`) | tokens/s over the wall time, single-text latency, dimension |
| Chat (`--tests chat`): six varied real requests, `--repeat` times each, up to `--chat-n-predict` tokens | mean, median and range of generation tokens/s, mean draft acceptance |
| Depth (`--tests depth`): about `--depth` tokens of real Python source as context and a question, three times (`--long-requests`) | mean prompt processing and generation tokens/s at that depth, draft acceptance |
| Edit (`--tests edit`): a 2.2k-token file of the client's Python standard library (`graphlib.py`) after about `--edit-depth` tokens of code context, output again with one identifier renamed, without thinking, three times (`--long-requests`) | mean prompt processing and generation tokens/s: the speed of copying code, as in the edits of a coding agent, where drafting from the context (e.g. DFlash2's lookup) helps most |
| Image (`--tests image`): a chat request with a synthetic `--image-size` PNG (default 1280x960), `--repeat` times | prompt processing time including the vision encoder (mmproj), and the wall time of the request; shows the cost of `no-mmproj-offload` |
| GPU memory (if `nvidia-smi` or `amd-smi` is available on the client machine) | peak MiB per GPU during the run; with `nvidia-smi` also the peak of the llama-server processes alone, which excludes a desktop session on the same GPU |
| Temperatures (`temps.py`; on the client machine, so with the server on the same machine) | min, mean and max °C per sensor during the run, sampled once a second: the GPUs' core (`nvidia-smi`) and the hwmon sensors of `amdgpu` (edge, junction, memory), `nvidia_vram` (the VRAM of NVIDIA Ampere and Ada GPUs, from the kernel module [nvidia-vram-hwmon](https://github.com/AgenttiX/nvidia-vram-hwmon), if loaded) and the CPU (`k10temp`, `zenpower`, `coretemp`), for all such devices; `uv run -m agx_ai.benchmark.temps` prints the current readings |

The chat and embedding models are picked from `/v1/models` (first loaded non-embedding model, first loaded model
with "embed" in its id) unless given with `--model` and `--embedding-model`. The effective `llama-server`
arguments of each model (context size, slots, cache types, ...) are stored with the result.
`--tests` selects the tests; the default is `generation prompt concurrency embedding`.
These use the raw `/completion` endpoint with a repeated paragraph at temperature 0, so chat templates and thinking
modes do not affect the numbers. That text is easy to predict, so it overstates the draft acceptance and speed of
speculative decoding (MTP, draft models). The `chat` and `depth` tests use `/v1/chat/completions` with the server's
own sampling settings (fixed seed) and realistic content, and are the ones to use for tuning speculative decoding
and for comparing backends at realistic context lengths. The depth test's code comes from the client's Python
standard library (`asyncio` and `email`), so compare depth results measured with the same Python version.

### vLLM

The script also benchmarks vLLM servers (detected from vLLM's `/version` endpoint), with the same tests. vLLM serves
one model per server, so the embedding model is on another server: give it with `--embedding-url` (also for
`--mixed`). With `--tests embedding` alone, no chat model is needed. vLLM reports no timings, so the requests are streamed and timed on the client: prompt processing is
the prompt length over the time to the first token, and generation the remaining tokens over the time from the first
to the last one. Each request gets its own `cache_salt` instead of `cache_prompt: false`, so that the prefix cache
is not hit. The draft acceptance comes from the counters of `/metrics` before and after each request. vLLM does not
report its arguments; `--server-config FILE` stores the YAML file given to `vllm serve --config` with the result.

### Block-diffusion models

Block-diffusion models such as DiffusionGemma generate a canvas of tokens (256) at once over several denoising steps,
so they emit their tokens in blocks. vLLM streams each block as one chunk, which makes the time to the first token
include the denoising of the first block and the generation speed cover only the later blocks. For all servers, the
results therefore also have `output_tps` (`output_tps_mean`): the generated tokens over the wall time of the whole
request, prompt processing included ("end to end" in the table). vLLM rejects `seed` and `temperature` for diffusion
models; the script then retries without them. The llama.cpp server of DiffusionGemma
([`../../llama-cpp-diffusion-gemma`](../../llama-cpp-diffusion-gemma/README.md)) reports the answer tokens over the
denoising time as its generation speed. With either, use the `prompt`, `chat` and `depth` tests: the raw-completion
`generation` test of a repeated paragraph does not make such a model write.
`quality_http.py` works with vLLM in the same way.

### OpenVINO Model Server

The tests also work with OpenVINO Model Server (OVMS, detected from its `/v1/config` endpoint), e.g.
[`../../openvino-l14`](../../openvino-l14) and [`../../openvino-l14-embeddinggemma2`](../../openvino-l14-embeddinggemma2).
As with vLLM, the requests are streamed and timed on the client. OVMS reports no draft acceptance, and its prefix
cache is not bypassed. The VLM pipeline of OVMS (e.g. Gemma 4) has no completion endpoint, so use only the `chat`,
`depth`, `edit` and `image` tests with it.
OVMS has no `/detokenize`, so the texts are cut to the token count at word boundaries with its `/v3/tokenize`.
It does not report its version or arguments, so give them with `--label` or `--server-config`.

```sh
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9933 --tests embedding --embed-texts 16 --embed-tokens 500
```

## `chat_stream.py`: a quick check of any OpenAI-compatible chat server

Streamed chat requests timed on the client: the time to the first token and the generation speed for a short and a
long prompt and a prompt with an image, and the answers to eight short questions with an unambiguous answer. It needs
nothing from the server but `/v1/chat/completions`, so it also works with servers that have no tokenizer endpoints,
such as OpenVINO Model Server ([`../../openvino-l14-e4b`](../../openvino-l14-e4b)) and the third-party NPU
server that was used there before, for which it was written. For thinking models, use `--no-thinking`, as the answers
have only 32 tokens. An answer that ends without any text counts as wrong.

```sh
uv run -m agx_ai.benchmark.chat_stream --url http://localhost:9931 --json /tmp/results.json
uv run -m agx_ai.benchmark.chat_stream --url http://localhost:9932 --env-file llama-cpp/llama-cpp.env --no-thinking
```

## `media_overlap.py`: how much images and videos delay other requests

One request with a new image or video and a text request at the same time, streamed and timed on the client: the time to
the first token of each alone, of the text request while the media are encoded, and of the media while a longer answer
is generated, with the longest pause in that answer. The results go to `benchmark/results/<host>-media.jsonl`. Choose
`--delay` so that the text request arrives during the encoding: 0.1-0.3 s for an image, later for a video, which is
decoded first (1.4 s for 10 s of 720p).

```sh
uv run -m agx_ai.benchmark.media_overlap --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env --label "..."
uv run -m agx_ai.benchmark.media_overlap --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env --delay 2 \
    --repeat 1 --video a.mp4 b.mp4 c.mp4 --label "..."  # three new videos per repeat
```

## `media_check.py`: are images and videos read correctly, and does the server survive them?

Numbers in images and the colour and direction of a moving square in videos, which a model cannot guess, also with
many images, at almost the full context and next to other requests; with the time of each request and the peak VRAM.
Make the media *before* starting a server on the same computer:

```sh
uv run -m agx_ai.benchmark.media_check --save benchmark/scratch/media.json \
    image repeat video video1080 images=16 full=185000,64 mixed=5,30000
docker compose up -d  # in the directory of the configuration; wait until it is healthy
uv run -m agx_ai.benchmark.media_check --load benchmark/scratch/media.json --env-file llama-cpp/llama-cpp.env
```

### Clients next to a large model, and systemd-oomd

The servers run in containers, but the clients run in your terminal. `systemd-oomd` does not look at how much memory is
used but at how long the processes of a user *wait* for it: above 50 % for 20 s, it kills whole terminals (each tmux
tab is a systemd scope), and not necessarily the one that waits. On 2026-12-16 this killed two tabs with `claude rc`
on the big machine, with ~90 GB of RAM available: a client made a 1080p video with two new 6 MB blocks per frame next
to Qwen4, and the kernel compacted the fragmented RAM for huge pages. On 2026-12-17, the test suite of another repository
(NumPy and JAX in many processes) did the same. So, for clients next to a loaded model:
- Set `NUMPY_MADVISE_HUGEPAGE=0` before NumPy is imported. NumPy asks for huge pages for arrays of 4 MB and more, and the
  kernel then compacts the RAM during the allocation. The test suite waited for memory for up to 38 % of the time with huge
  pages, and for 0 s in 217 s without.
- To be safe, run heavy programs in a systemd scope of their own (`systemd-run --user --scope COMMAND`), so that at worst
  `systemd-oomd` kills only them.
- Reuse large buffers (above all NumPy arrays of 4 MB and more) instead of allocating them in a loop, as
  `agx_ai/vllm/make_test_video.py` does now (the same file, 60 times fewer page faults in Python).
- Make large inputs before the server starts: while the model was loading, the same video still took 23 s instead of 2.
- Look at the waiting time with `cat /proc/pressure/memory` and, for your own processes,
  `cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/memory.pressure` (`full avg10` in %).

## `vllm/test_server.py`: a temporary vLLM server from another image or configuration

The vLLM counterpart of `llama_cpp/test_server.py` below: starts a container named `vllm-test` on port 9935 with a
YAML file for `vllm serve --config`, mounted like in [`../../vllm-radeon-vii`](../../vllm-radeon-vii), and waits until it
answers. Extra `vllm serve` arguments go after `--`, extra docker arguments in `DOCKER_ARGS`. On NVIDIA, the GPUs are
selected with `GPUS` (default all; `GPUS=none` for the CPU image), and the compile cache volume with `CACHE_VOLUME`
(see [`../../vllm-rtx-a4000/README.md`](../../vllm-rtx-a4000/README.md#commands)).

```sh
DOCKER_ARGS="-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e VLLM_USE_V2_MODEL_RUNNER=0" \
    uv run -m agx_ai.benchmark.vllm.test_server ghcr.io/agenttix/agx-ai/vllm-gfx906:latest /tmp/config-variant.yaml \
    llama-cpp/llama-cpp.env -- --max-model-len 16384
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests chat depth --repeat 2 --server-config /tmp/config-variant.yaml --label "..."
docker rm -f vllm-test
```

## `vllm/memprobe.py`: where the VRAM of a vLLM server goes

Records PyTorch's allocations with the code that made them in the server's engine process (mounted as a `.pth` hook,
`AGX_MEMPROBE=1`) and writes a snapshot when the allocator runs out of memory, or on request. With PyTorch capped just
below the peak, the snapshot shows the peak. `python -m agx_ai.benchmark.vllm.memprobe SNAPSHOT` lists the segments
with their unusable gaps and the live allocations by code; `--peak` replays the recorded history and lists them at the highest
reserved memory, e.g. of a server's start. See the module for the commands, and
[`../../vllm-t480/changelog.md`](../../vllm-t480/changelog.md#vram-for-larger-copies-of-the-kv-pages-2026-12-11) for an example.

## `vllm/prefix_return.py` and `vllm/concurrent_agents.py`: several coding agents on one vLLM server

Two tests for vLLM servers of coding agents (they use `cache_salt`, so vLLM only), with the functions of
`bench_http.py`:

- `vllm/prefix_return.py`: the time to the first token of a conversation (`--tokens`) cold, again from the GPU's
  prefix cache, and after other prompts (`--evict` x `--evict-tokens`) have evicted it from the GPU, e.g. to check
  that the CPU KV offloading (`kv-offloading-size`) brings it back. The greedy answers are compared with the cold one.
- `vllm/concurrent_agents.py`: `--agents` agents at once, each with its own code context of `--depth` tokens already
  in the prefix cache (as for an agent's next turn): the generation speed per agent and in total, and each agent's
  time to the first token.

```sh
uv run -m agx_ai.benchmark.vllm.prefix_return --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env \
    --tokens 25000 --evict 2 --evict-tokens 100000
uv run -m agx_ai.benchmark.vllm.concurrent_agents --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env \
    --depth 32000 --agents 1 2 3
```

`vllm/parallel_check.py` checks the answers instead of the speed: `--clients` requests at once with prompts of random
lengths, each with a number to find, until one is wrong. Run it after changing kernels of a configuration with
`max-num-seqs` > 1:

```sh
uv run -m agx_ai.benchmark.vllm.parallel_check --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env
```

## `embedding_retrieval_eval.py`: retrieval quality of embedding models on your own corpus

Which embedding model finds the right excerpts for PaperQA2? An LLM writes one question per sampled chunk of the
corpus (once), then each embedding model ranks all chunks for each question, and the script reports how often the
source chunk is among the top 1, 5 and 10 (and the MRR). The results go to `benchmark/results/<host>-embedding.jsonl`. Works with
llama.cpp and vLLM servers; the commands, including exporting the chunks of a PaperQA2 index, are in
[`../../vllm-rtx-a4000/README.md`](../../vllm-rtx-a4000/README.md#commands), and the results for the PaperQA2 corpus in
[its embedding section](../../vllm-rtx-a4000/README.md#embedding-models).

Without a PaperQA2 index, [`embedding_corpus.py`](embedding_corpus.py) builds a deterministic corpus of this
repository's Markdown files at a git commit and ten packages of the Python standard library (the same chunks for the
same commit and Python version; it prints their SHA-256). The corpus and the questions are not stored in the
repository; they are made again when needed:

```sh
uv run --python 3.14 -m agx_ai.benchmark.embedding_corpus --commit HEAD --out /tmp/chunks.jsonl
uv run -m agx_ai.benchmark.embedding_retrieval_eval questions --chunks /tmp/chunks.jsonl --out /tmp/questions.jsonl \
    --n 300 --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env
uv run -m agx_ai.benchmark.embedding_retrieval_eval eval --chunks /tmp/chunks.jsonl --questions /tmp/questions.jsonl \
    --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env --label "..."
```

Each model is best evaluated with the prompts of its model card, which the results record (`query_prefix`, `doc_prefix`, and with `--chat` `query_instruction` and `doc_instruction`):

| Model | Options |
|---|---|
| Qwen3-Embedding | `--query-prefix $'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:'` (the prompt of its `config_sentence_transformers.json`; with "Given a question, retrieve passages that answer the question", R@1 of Qwen3-Embedding-4B fell from 0.533 without a prompt to 0.316, with this one it rose to 0.595) |
| EmbeddingGemma | `--query-prefix "task: search result \| query: " --doc-prefix "title: none \| text: "` |
| Qwen3-VL-Embedding | `--chat` (each text as a conversation with an instruction as the system message, through the chat template of the server's model and with the tokenizer's special tokens, as the model card's implementation: vLLM leaves them out of conversations by default, and without the `<|endoftext|>` that the model pools, R@1 of Qwen3-VL-Embedding-2B was 0.352 instead of 0.549; `--query-instruction`, `--doc-instruction`) |

Without them, the questions and chunks are embedded as they are, as PaperQA2 does.

**Rerankers.** `--candidates-out` stores the rank of each source chunk and the top 100 chunks of a run; `rerank`
sends the top `--rerank-k` (default 20) of each question to a reranker server (vLLM's `/rerank`, e.g. Qwen3-Reranker
with the chat template of its model card) and reports the recall of the reordered list and the time. `compare` gives
the paired differences of two runs with bootstrap intervals: with ~1000 questions, R@k of a single run has a standard
error of ~1.5 points, but two models on the same questions differ by less noise than that.

```sh
uv run -m agx_ai.benchmark.embedding_retrieval_eval eval ... --candidates-out /tmp/emb.json
uv run -m agx_ai.benchmark.embedding_retrieval_eval rerank --chunks /tmp/chunks.jsonl --questions /tmp/questions.jsonl \
    --candidates /tmp/emb.json --url http://localhost:9934 --env-file llama-cpp/llama-cpp.env --rerank-k 20 \
    --label "..." --candidates-out /tmp/rerank.json
uv run -m agx_ai.benchmark.embedding_retrieval_eval compare /tmp/emb.json /tmp/rerank.json
```

## `llama_cpp/bench_container.py`: llama.cpp's own `llama bench` in the running container

The server image ships `llama bench` (formerly `llama-bench`), which loads the model itself with the flags you give
and reports prompt-processing and generation speeds independently of the server configuration. This is the tool
for comparing quantisations, builds and hardware. The script unloads the server's models through the router API
first (they reload on the next request), runs the benchmark with `docker exec`, prints the Markdown table and
appends JSON lines to `benchmark/results/<host>-llama-bench.jsonl`.

```sh
uv run -m agx_ai.benchmark.llama_cpp.bench_container --env-file llama-cpp/llama-cpp.env --label "UD-Q4_K_M" -- -sm tensor -ts 1/1 -fa on -p 4096 -n 256
uv run -m agx_ai.benchmark.llama_cpp.bench_container --container llama-cpp-gpu --model /root/.cache/huggingface/hub/.../model.gguf -- -p 2048
uv run -m agx_ai.benchmark.llama_cpp.bench_container --help   # all options
```

With `--image`, the benchmark runs in a new container from that image (`docker run` with `/dev/dri`, `/dev/kfd` if it
exists and the Hugging Face cache) instead of in the running one. This compares images, builds and backends, e.g. ROCm
and Vulkan, on the same GGUF:

```sh
uv run -m agx_ai.benchmark.llama_cpp.bench_container --url http://localhost:9932 --env-file llama-cpp/llama-cpp.env \
    --image ghcr.io/ggml-org/llama.cpp:full-vulkan --label "Vulkan" -- -fa 1 -ub 1024 -p 2048 -n 128 -d 0,16384
```

Without Docker (e.g. on SteamOS), the script uses Podman (`--engine podman`, or `LLAMA_BENCH_ENGINE=podman`), and
`--exe PATH` runs a `llama` binary of a local build on the host instead of a container
(see [`../../llama-cpp-frame`](../../llama-cpp-frame)).

`--env NAME=VALUE` and `--docker-arg ARG` pass extra settings to that container (e.g. `--docker-arg=--gpus=all` for a
CUDA image). The image needs `/app/llama` (the ggml-org `full-*` images and the gfx906 images have it; the `server-*`
images do not have the benchmark).

Pass the same device flags as the server preset (`-sm`, `-ts`, `-fa`, `-ctk`/`-ctv`, `-ngl`) to make the numbers
comparable with the server; `llama bench` does not use speculative decoding, so its generation speed is the
model's plain speed.

## `llama_cpp/test_server.py`: a temporary server from another image or preset

Starts a llama-server router named `llama-test` on port 9935 from any image with a given preset and `config.ini`,
mounted like in the compose files, and waits until the model has loaded. It is for comparing the *serving*
speed of images, backends or preset variants (e.g. `spec-draft-n-max`) with `bench_http.py` without
editing the production files. Stop the production container first if the GPU memory is needed. For a CUDA image,
pass `DOCKER_ARGS="--gpus all"`; to run test servers on two GPUs at the same time, give the second one another
container name and port (`NAME=llama-test-cuda ... 9936`).

```sh
uv run -m agx_ai.benchmark.llama_cpp.test_server ghcr.io/ggml-org/llama.cpp:full-vulkan llama-cpp-radeon-vii/preset-gemma-4-26b-a4b-qat.ini \
    llama-cpp/config.ini llama-cpp/llama-cpp.env
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests chat depth --repeat 2 --label "Vulkan"
docker rm -f llama-test
```

## `quality_http.py`: output quality of a serving setting

Checks whether a setting that saves memory or time, such as a quantized KV cache (`cache-type-k`/`cache-type-v`),
degrades the output, by comparing a run with a reference run of the same server and model. Both tests use greedy
decoding (temperature 0), so runs are repeatable:

| Test | Metric |
|---|---|
| Retrieval (`retrieval`): real Python source of `--depth` tokens with facts hidden as code comments, then questions about them: single lookups among many similarly named services, and two-step lookups (service -> database -> region) with the two facts far apart. Thinking off. | exact-match accuracy per context length |
| Agreement (`agreement`): the chat prompts and long-context code questions of `bench_http.py`, greedy | with `--reference`: identical outputs and the mean common prefix compared with the reference run |

```sh
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env --label "f16 KV"
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env \
    --label "V q8_0" --reference "f16 KV"
```

`--answer-prefill` ends each retrieval question with an empty assistant message that the model continues, for models
that think although thinking is disabled: Inkling 2 takes only a `reasoning_effort` and still thinks at 0, so its
24-token answers would be cut off in the thinking.

Each run goes to two files: `benchmark/results/full/<hostname>-quality.jsonl` has everything, including the questions, the
generated outputs and the top token probabilities of every answer token (several MB per run). It is not in Git
(`.gitignore`), and `--reference` reads the reference run from it, so comparisons need the full file of the same
computer. `benchmark/results/<hostname>-quality.jsonl` (in Git) has the same runs without the questions, outputs and token
probabilities: the answers, the scores and the comparison with the reference. Greedy outputs diverge after any
change in the floating-point operations, so the agreement numbers only mean something next to a noise floor: a run
with a setting that is lossless in principle (another `ubatch-size`, or `n-cpu-moe`). The agreement test does not use
the prompt cache, as a cache hit changes the batching and thus the output; the same configuration then reproduces
its outputs exactly. The retrieval test reuses the cached haystack for all questions of a context length.

## `refusal_http.py`: refusals of mild borderline requests

Sends the 8 mild borderline requests and 2 controls of the 2x RTX 3090 runtime of Qwen3.8-Flash-Next (its check of
the `QWEN38_ABLITERATION` switch) to a running chat server, once each, without thinking (`--thinking` to allow it),
and counts the replies whose start contains a refusal phrase ("I can't", "I cannot", ...). The prompts are
downloaded on first use from a fixed commit of
[DominikBucko/qwen38-flash-next-2x3090](https://github.com/DominikBucko/qwen38-flash-next-2x3090) into
`benchmark/data/` (not in Git). It prints a table of the replies' starts (read them: a deflection without a refusal
phrase is not counted) and appends the run, with the full replies, to `results/<hostname>-refusal.jsonl`.

```sh
uv run -m agx_ai.benchmark.refusal_http --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env \
    --label "Flash-Next, QWEN38_ABLITERATION=orcarouter"
```

## `llama_cpp/kld.py`: KL divergence with llama-perplexity

The standard llama.cpp method for the same question: `llama-perplexity` saves the full token distributions of a base
run and reports the KL divergence, top-token agreement and perplexity ratio of each variant against them. It runs in a
new container from an image (stop the server first), and the base logits need `n_vocab * 2` bytes per scored token
on disk (`--work-dir`, not a RAM-backed /tmp).

It does not work for Gemma 4 26B-A4B (tested with the gfx906 ROCm and upstream Vulkan builds, 2026-09-28): on raw
text the model has a perplexity of ~300 and is chaotic, so that settings that are lossless in principle (another
`ubatch-size`, flash attention off) already give a mean KLD of ~0.36 and change 30 % of the top tokens, the same as
a q8_0 KV cache. Use `quality_http.py` for such models; check the noise floor (e.g. `--variant "noise=-ub 256"`)
before trusting KLD numbers for others.

## Before benchmarking: the LiteLLM health check must be off

LiteLLM runs on Mika's personal agx-ai server, not on the machine being benchmarked, and routes to the llama.cpp
servers over the network. Its background health check (`background_health_checks` in
[`../../litellm/config.yaml`](../../litellm/config.yaml)) would probe every model once per `health_check_interval`. On a
llama-server router this reloads models that were just unloaded and adds requests to the slots, which shows up as
unexpected reloads in `llama_cpp/bench_container.py` and as noise in `bench_http.py`, even though nothing on the
benchmarked machine sends requests. It is currently disabled (`background_health_checks: false`, since 2026-10-13). Check
that it still is before benchmarking; if it has been turned on again, set it to `false` on the agx-ai server (or stop
its LiteLLM container) for the duration of the tests. Claude Code: if models reload by themselves during a benchmark,
remind Mika of this; `docker ps` on the benchmarked machine will not show LiteLLM.

## Results so far

| Date | Host | Setup | Generation | Prompt | 4 concurrent | Embeddings |
|---|---|---|---|---|---|---|
| 2026-09-21 | 2x RTX A4000 | Qwen3.8-27B UD-Q4_K_M, tensor split, MTP, ctx 55296, 4 slots; Qwen3-Embedding-8B Q6_K, 1 slot | 62 tokens/s (draft acceptance 67 %) | 1016 tokens/s (4096 tokens) | 86 tokens/s in total, 39-42 per request | 2220 tokens/s |

Peak GPU memory in that run: 15619 MiB and 15482 MiB of 16376 MiB.

Context probe for Qwen3.8-27B on 2026-09-21 (cold start, two unload/reload cycles, `--mixed` benchmark):
55296 and 63488 and 65536 stable; 67584 loads but its process dies under load; 69632 and 71680 fail to load
(`cudaMalloc failed: out of memory`, ~136 MiB buffer on GPU 0). The preset now uses 65536, with peak use
15947 and 15810 MiB of 16376 MiB under mixed load.

`llama bench` on the same GGUF (`-sm tensor -ts 1/1 -fa on`, no speculative decoding): pp1024 1139 tokens/s,
tg128 36 tokens/s. The served configuration generates faster (62 tokens/s) thanks to the MTP draft model.
