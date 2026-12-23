# AgenttiX AI configs

[Structure of the setup](structure/README.md) as an SVG figure, and interactive figures of the models by release date

## Server software stack
- [Claude Code](https://code.claude.com/)
  - [claude2pdf](agx_ai/claude2pdf/README.md): convert sessions to PDF
- [GPT Researcher](https://docs.gptr.dev/)
- [LiteLLM](https://www.litellm.ai/)
  - Routes requests to multiple backends, including both cloud services and local models on multiple devices.
- [LiteLLM Claude](https://github.com/cabinlab/litellm-claude-code)
  - Use Claude Pro or Max subscription instead of an API key
- [Nginx](https://nginx.org/)
  - Reverse proxy (=HTTPS encryption etc.)
  - Using custom [nginx-server](https://github.com/AgenttiX/nginx-server) config
- [Open Terminal](https://github.com/open-webui/open-terminal)
  - Docker container for LLM terminal access
- [Open WebUI](https://openwebui.com/)
  - User interface for chats
  - [owui2pdf](agx_ai/owui2pdf/README.md): convert chats exported as JSON to PDF
  - Android client: [Conduit](https://conduit.mobile/)


## Backends
These are the configurations that run the local LLMs.

- [Benchmarks](agx_ai/benchmark/README.md): measure the served configuration over HTTP, or run `llama bench` in the container
- [Ranking of the models by intelligence](models.yaml) (update it with `uv run -m agx_ai.utils.model_index`)
- [llama.cpp](https://llama-cpp.com/)
  - [Shared server settings (config.ini)](llama-cpp/README.md)
  - [Optimizations tried in this repository](llama-cpp/OPTIMIZATIONS.md) (Claude Code skill: `/optimize-llama-cpp`)
  - [Native Windows config](llama-cpp-windows/README.md)
  - [AMD Radeon VII (16 GB): custom ROCm container](llama-cpp-radeon-vii/README.md)
  - [NVIDIA RTX 3090 (24 GB): Muse Glimmer 1.5 30B with Meta's INT4 checkpoint and custom kernels](vllm-rtx3090-muse-glimmer/README.md)
  - [NVIDIA RTX A4000 (2x 16 GB): PaperQA2 RAG](llama-cpp-rtx-a4000/README.md)
  - [NVIDIA RTX 3070 (8 GB)](llama-cpp-rtx3070/README.md)
  - [NVIDIA RTX 3090 (24 GB)](llama-cpp-rtx3090/README.md)
  - [DiffusionGemma (draft pull request) for the RTX 3090 and the Radeon VII: custom containers](llama-cpp-diffusion-gemma/README.md)
  - [NVIDIA T550 Laptop GPU (4 GB) with for Docker Desktop on Windows](llama-cpp-t550/README.md)
  - [ThinkPad L14 Gen 5 (Intel Core Ultra 5 125U) iGPU](llama-cpp-l14/README.md)
  - [ThinkPad T480 (Intel Core i7-8550U, NVIDIA GeForce MX150 2 GB) CPU + dGPU config](llama-cpp-t480/README.md)
    (the alternative to the default [vLLM config](vllm-t480/README.md))
- [LM Studio](https://lmstudio.ai/)
  - Much easier to set up than llama.cpp or vLLM, but not as optimized.
    Depending on the hardware, you may get multiple times the performance (tokens/s)
    using llama.cpp or vLLM with proper configuration.
- [OpenVINO](https://github.com/openvinotoolkit/openvino)
  - [ThinkPad L14 Gen 5 iGPU or NPU: Qwen3.5-9B or Qwen3-8B with OpenVINO (Intel Core Ultra 5 125U, Meteor Lake NPU 3720), and how to use the CPU, iGPU and NPU together](openvino-l14/README.md)
  - [ThinkPad L14 Gen 5 NPU: EmbeddingGemma 2 with OpenVINO](openvino-l14-embeddinggemma2/README.md)
  - [ThinkPad L14 Gen 5 iGPU or NPU: Gemma 4 E4B with OpenVINO](openvino-l14-e4b/README.md)
  - [Converter container for the NPU configurations](openvino-npu-convert/README.md)
- [vLLM](https://vllm.ai/)
  - [Optimizations tried in this repository](vllm/OPTIMIZATIONS.md) (Claude Code skills: `/optimize-vllm`, `/update-vllm` for updating vLLM, and `/optimize-vllm-kernel-cuda`, `/optimize-vllm-kernel-vulkan` and `/optimize-vllm-kernel-cpu` for profiling and replacing kernels)
  - [AMD Radeon VII (16 GB): custom ROCm container](vllm-radeon-vii/README.md)
  - [NVIDIA RTX 3070 (8 GB)](vllm-rtx3070/README.md)
  - [NVIDIA RTX 3090 (24 GB)](vllm-rtx3090/README.md)
  - [NVIDIA RTX 3090 (24 GB): HyperQwen (Qwen3.8-27B)](vllm-rtx3090-hyperqwen/README.md)
  - [NVIDIA RTX 3090 (24 GB): HyperQwen (Qwen4-35B-A3B)](vllm-rtx3090-hyperqwen-qwen4/README.md)
  - [NVIDIA RTX 3090 (24 GB): Qwen3.8-Flash-Next with custom container](vllm-rtx3090-flash-next)
  - [NVIDIA RTX 3090 (24 GB) + AMD Radeon VII: Mistral 5 Nano (NemoChonk 95B-A7B) with Mistral's vLLM fork](vllm-rtx3090-mistral5/README.md)
  - [NVIDIA RTX A4000 (2x 16 GB): PaperQA2 RAG](vllm-rtx-a4000/README.md)
  - [NVIDIA RTX A4000 (2x 16 GB): Mistral 5 Nano (NemoChonk 95B-A7B) with tensor parallelism](vllm-rtx-a4000-mistral5/README.md)
  - [Shared image of the HyperQwen configurations of Qwen4-35B-A3B](vllm-hyperqwen-qwen4/README.md)
  - [Shared image of the Mistral 5 Nano configurations](vllm-mistral5/README.md)
  - [ThinkPad T480 (NVIDIA GeForce MX150 2 GB, Pascal): custom container, MoE experts in RAM](vllm-t480/README.md)
  - [ThinkPad T480 (NVIDIA GeForce MX150 2 GB, Pascal): embedding models](vllm-t480-embedding/README.md)


## Cloud providers
- [Claude](https://claude.ai/login)


## Other software
- [Claude Desktop for Linux](https://github.com/aaddrick/claude-desktop-debian)


## The attitudes this setup is built with
<a href="https://www.smbc-comics.com/comic/2011-02-17">
<img src="https://www.smbc-comics.com/comics/20110217.gif" width="500">
</a>
<br>
Image source:
<a href="https://www.smbc-comics.com/comic/2011-02-17">SMBC</a>
<br><br>
<a href="https://www.reddit.com/r/BrandNewSentence/comments/1wgya3y/we_made_runes_so_complex_that_sand_started/">
<img src="https://i.redd.it/r2ts99qzaoph1.jpeg" width="500">
</a>
<br>
Image source:
<a href="https://www.reddit.com/r/BrandNewSentence/comments/1wgya3y/we_made_runes_so_complex_that_sand_started/">Reddit</a>

These images reflect quite well the duality of emotions when starting a local LLM for the first time.
Witnessing your computer think in natural language can be both a humbling and a greatly rewarding experience,
and even more so than with the cloud, as you get to physically see the thing doing the thinking.
To be a bit poetic, these are both aliens, intricate clockwork, and children we are building in our own image.


## Notes
- Host ports of the llama.cpp, vLLM and OpenVINO servers: 9931 for the LLM on the primary GPU, 9932 for the LLM on a
  secondary GPU, the CPU or the NPU, 9933 for the embedding model, 9934 for the reranker, and 9935 for temporary test servers.
- Start, stop and check a configuration with `uv run agx-ai {start,stop,status} [DIRECTORY]`
  ([`agx_ai/setups.py`](agx_ai/setups.py)), e.g. `uv run agx-ai start vllm-rtx3090-hyperqwen`.
  The default directory depends on the computer (agx-z2e: [`vllm-rtx3090-hyperqwen-qwen4`](vllm-rtx3090-hyperqwen-qwen4) with the embedding model and the reranker of
  [`vllm-radeon-vii-embedding`](vllm-radeon-vii-embedding),
  agx-t480: [`vllm-t480`](vllm-t480)).
  `start` pulls the latest images, stops the running containers of other configurations on the same host ports
  (for Flash-Next, also all other RTX 3090 and Radeon VII configurations), defragments the RAM with
  `sudo sysctl vm.compact_memory=1` (only for users in the group `sudo` and without `AI_AGENT` set, as AI agents cannot
  enter the password), and starts the configuration with `--remove-orphans`
  (`--no-pull`, `--no-compact-memory` and `--keep-orphans` turn these off).
  `uv run agx-ai compact` only defragments the RAM, with the same conditions.
  For Flash-Next, `start` also reserves the 1 GiB huge pages of the expert arena (with sudo), which `stop` releases.
  `stop` without a directory stops all configurations that run on the computer, except on agx-z2e those of the
  Radeon VII (the embedding model and the reranker of [`vllm-radeon-vii-embedding`](vllm-radeon-vii-embedding),
  `vllm-radeon-vii` and `llama-cpp-radeon-vii`); `--all` stops them too.
  With a directory, `stop` also leaves those companions running (e.g. the embedding pair of Mistral 5 Nano), unless
  `--all`; the expert workers of the RTX 3090 configurations on the Radeon VII are stopped with their configuration.
- Free up the disk space of leftovers from LLM work with `uv run -m agx_ai.utils.clean` ([`agx_ai/utils/clean.py`](agx_ai/utils/clean.py),
  `--dry-run` to only list): Docker's build cache and dangling images, the core dumps of crashed llama.cpp and vLLM
  servers (`sudo rm`; one llama-server dump was 23.5 GB) and partial Hugging Face downloads.
- [Don't oversaturate the CPU with too many threads](https://github.com/ggml-org/llama.cpp/blob/master/docs/development/token_generation_performance_tips.md#verifying-that-the-cpu-is-not-oversaturated)


### Connecting LiteLLM to a remote LLM backend server over SSH
This can be done using the SSH sidecar container in [`docker-compose.yml`](./docker-compose.yml).
First, create `./ssh/config/private.conf` based on `./ssh/config/private-template.conf`,
and run `chown root:root ./ssh/config/private.conf`.
Start the SSH container with `cd ./ssh && sudo docker compose run --rm ssh-debug`.
Create an SSH key from within the container with `ssh-keygen -t ed25519 -C "YOUR_COMMENT"`.
Your public key is now in `./ssh/config/id_ed25519.pub`.
On the jump host, set in `~/.ssh/authorized_keys` to allow the SSH key to be used only for SSH JumpHost to the target server:
```
restrict,port-forwarding,command="/bin/false",permitlisten="127.0.0.1:1",permitopen="LLAMA_HOSTNAME:22" YOUR_PUBLIC_KEY
```
On the llama.cpp server, set in `~/.ssh/authorized_keys` to allow the SSH key to be used only for forwarding the LLM backend port:
```
restrict,port-forwarding,command="/bin/false",permitlisten="127.0.0.1:1",permitopen="127.0.0.1:9931" YOUR_PUBLIC_KEY
```
Either populate `./ssh/config/known_hosts` manually,
or disable `StrictHostKeyChecking yes` in `./ssh/config` and run
`ssh -N -F /ssh/config -L 0.0.0.0:9931:127.0.0.1:9931 remote`.
