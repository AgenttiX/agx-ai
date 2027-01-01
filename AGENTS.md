# AGENTS.md

## Project description
This repository contains the configs of the personal AI server and other AI tools of Mika "AgenttiX" Mäki,
abbreviated as `agx` in the hostnames.


## General instructions
- Before starting your work, run `git pull --rebase` to ensure you have the latest changes.
- This is a public repository.
  Do not write sensitive information such as security configuration (e.g. Secure Boot status) in this repository.
- Run `uv run agx-ai info` to get information about this computer, such as the hostname to be used in the repository,
  the default configuration, the OS, the kernel and whether profiling needs a kernel setting changed first.
  If the repository hostname is "censored", don't write the hostname in this repository.
  Instead, use its hardware model in place of the hostname for e.g. the benchmark files.
- Committing directly to main is OK in this project.
- Prefer to commit the results of long-running work before providing the final report to the user.
  (This is to ensure that the commit message is written before automatic context compaction.)
- Do not run `git push` unless requested by the user.
- You may install additional tools in the Docker images as needed,
  if the change in the size of the Docker image is not over 30 %.
- Whenever disk space is low, you may at your discretion:
  - Remove older local images of the containers of this repository
    (not those that a container uses, and not base images that a Dockerfile pins and that may no longer be available
    in their registry)
  - Clean the Docker build cache
- Keep the Docker image versions up to date.
  If there is a performance regression, report it, and use the latest version before the regression.
- If a command is denied by your permission settings, give the user the exact command so that they can run it manually.
  Give the command to the user straight away, so that they can run it while you are still working on other things.
- Set a RAM limit for Docker containers to avoid unexpected RAM use,
  both in `docker-compose.yml` and when starting containers manually, e.g. with `docker run`.


## Commands
- Run the unit tests: `uv run pytest` (add `--run-slow` for the slow tests, such as LaTeX builds)
  - The tests of the converters of `./agx_ai/openvino/` need the versions of their container:
    `uv run --project openvino-npu-convert --isolated --with pytest pytest -o addopts= tests/openvino`
- Run all lints and type checks: `./lint.sh`
  - Run this after creating or modifying Python code.
  - This runs `ruff check`, `pyrefly check` and `pyrefly coverage check` in `.venv`,
    with the `vllm` extra installed (vLLM and Triton for `./agx_ai/vllm/`),
    and type-checks the converters in `./agx_ai/openvino/` against the `openvino` extra
    in the separate environment `.venv-openvino`, as the `vllm` and `openvino` extras conflict.
    (A plain `uv sync` removes the `vllm` extra from `.venv`; `./lint.sh` installs it again.)
    All checks are run even if some of them fail. The exit code is 0 if all checks pass,
    the exit code of the failed check if exactly one check fails, and 100 if multiple checks fail.
  - On Windows, it leaves out the `vllm` extra (Triton has no wheels for it),
    so the uses of vLLM and Triton are type-checked only by the CI.
- Run the kernel tests of `./tests/vllm/patches/` in a vLLM image with the GPU
  (~10 min the first time and after a change of the kernels, as they are compiled; `uv run pytest` skips them):
  `uv run -m agx_ai.vllm.kernel_tests`
  (`--image`, `--run-slow`, single test files, and arguments of pytest after `--`)
- `./.github/workflows/main.yml` (the workflow `CI`) runs the build, the lints, the type checks and the unit tests
  on every push. It has no GPU or LLM server, so it skips the tests that need them.
  Keep its type checks in sync with `./lint.sh`.


## Windows
- If Docker Desktop is not running, start it with `docker desktop start`. You may leave it running after your work.
  This does not apply to the containers: stop those that you started for testing, as usual.
- In Git Bash, `docker run -v ~/...:/...` mounts the wrong directory, as Git Bash converts the paths.
  Run it from PowerShell or with `MSYS_NO_PATHCONV=1` (then with Windows paths such as `C:/...` for the host).
- Containers read Windows folders, such as the Hugging Face cache, slowly (9P, ~100 MB/s, and far slower for programs
  that read many tensors in small pieces, e.g. checkpoint converters).
  Copy the model to a Docker volume first, and mount that in place of the cache:
  `uv run -m agx_ai.utils.hf_volume OWNER/MODEL hf-tmp`, then
  `docker run -v hf-tmp:/root/.cache/huggingface/hub:ro -e HF_HUB_OFFLINE=1 ...`, and finally `docker volume rm hf-tmp`.
  Do not copy the `models--*` directory by hand: its links point to the shared `hub/blobs` directory.
  The same command copies local checkpoints to the volume that a server reads.
- `uv run pytest` needs `--continue-on-collection-errors`, as some of the tests are for Linux-only modules
  (2 collection errors and 9 failures on 2026-12-23). The CI runs all of them.


## Creating a new LLM backend configuration
- Use the directory naming convention of `BACKEND-ACCELERATOR`, e.g. `vllm-rtx3090` by default.
  If the configuration is specific to a particular computer (e.g. multi-GPU),
  use the naming convention of `BACKEND-HOSTNAME`,
  unless `uv run agx-ai info` shows the repository hostname as "censored".
  (Many of the existing configurations intentionally deviate from these naming conventions.)
- Publish the servers of llama.cpp, vLLM and OpenVINO on these host ports:
  - 9931: LLM on the primary GPU (also an iGPU, or all GPUs together)
  - 9932: LLM on a secondary GPU (e.g. the Radeon VII), the CPU or the NPU
  - 9933: embedding model
  - 9934: reranker
  - 9935: test servers (the default of the `test_server.py` scripts), so that they don't collide with the above
- Create `README.md` and `TODO.md` in the configuration directory.
- If the model is not yet in `./models.yaml` (the ranking of the models by intelligence), add it there as described
  at the start of that file, update the ranking with `uv run -m agx_ai.utils.model_index`,
  and then the figures with `uv run structure/generate.py`.
- Document at least the following: OS name and version, CPU model, RAM size, RAM type, RAM frequency, NPU model (if any), GPU model, GPU architecture, VRAM size, VRAM type.
  For laptops with a discrete GPU (dGPU), also document the following: specifications of both iGPU and dGPU, dGPU power limit, dGPU PCIe link width.
  For computers for which `uv run agx-ai info` does not show the repository hostname as "censored", document also the computer/motherboard/laptop model.
- For setups that require a custom Docker container that is not already available in a container registry,
  create a workflow in `./.github/workflows/` for building the container.
- For setups that modify the vLLM Docker image but don't use a different base image,
  prefer to modify the generic image in e.g. `./vllm/` instead of creating a new container.
  Its new Python modules are in `./agx_ai/vllm/patches/`, its new CUDA and C++ files in `./vllm/patches/`,
  and `./vllm/vX.XX.patch` has only the changes to vLLM's own files.
  You may update the version of the base image as needed.
  However, keep that image compatible with the other configurations.


## Updating an LLM backend configuration
- Maintain a clear summary table of the current configuration in the start of its `README.md`.
  For each model in the configuration, include the model, context size, VRAM use, RAM use,
  token generation speed, prompt processing speed, and notes (if there are any significant remarks).
  If the same model works significantly better on the same hardware with a different backend, mention this.
- When achieving a new performance record, check whether the computer is listed in `./structure/generate.py`, and whether it has the LLM model listed.
  If yes, then update the performance numbers in it.
  If the computer is listed but the LLM model is not, then mention this to the user.
- When changing the input types of a model (e.g. images, video, audio), update its entry in the LiteLLM configuration
  (`./litellm/config.yaml`) accordingly, if the model is included there.
- If you encounter a bug in the LLM backend or its libraries,
  investigate whether the bug has been reported or fixed upstream.
  If it has been fixed, check whether there is a newer tag of the Docker base image (including beta and nightly versions) that includes the fix.
  If yes, then update the base image to it. In the case of vLLM, use the `update-vllm` skill for the update.
  If the bug has not yet been reported upstream, then create a bug report as a Markdown file in this repository.
- Update the global configuration as needed
    - When changing the input types of a model (e.g. vision, video, audio), update its entry in `./litellm/config.yaml` accordingly.
    - When changing the maximum context size of a model, update its `max_input_tokens:` in `./litellm/config.yaml` accordingly.
      However, if there are configurations with different context sizes for the model on this host,
      and if none of them is a clear default, then don't add `max_input_tokens:` if it doesn't already exist.
      (LiteLLM will then fetch it from vLLM automatically.
      The `max_input_tokens:` is for keeping the information available even when the corresponding vLLM is offline.)
- Update the documentation as needed
  - Repository-wide files
    - `llama-cpp/OPTIMIZATIONS.md` with llama.cpp optimizations
    - `vllm/OPTIMIZATIONS.md` with vLLM optimizations
  - Per-configuration files (create them if they don't exist yet)
    - `README.md` with the current configuration only
    - `TODO.md` with next tasks and improvement ideas in order of priority
    - `changelog.md` with performance results and notes of each major change, newest first:
      the dated sections of experiments, and the README's results that are no longer current
      (move whole sections with a script, so that no number changes, and fix the links to them)


## Benchmarking
- Use the modules in `./agx_ai/benchmark/` for benchmarking (see its `README.md`),
  e.g. `uv run -m agx_ai.benchmark.bench_http`.
  The results are stored in `./benchmark/results/`.
  You may update the benchmarks as needed, but keep them compatible with the other backends.
- If you create new benchmark scripts, store them in `./agx_ai/benchmark/`:
  in `llama_cpp/` if they work only with llama.cpp, in `vllm/` if they work only with vLLM,
  and in `./agx_ai/benchmark/` itself if they work with both.
  However, if they are specific to a particular backend configuration, store them in its directory instead.
- Write unit tests for the code in `./agx_ai/` in `./tests/`, and keep them fast.
  The subdirectories of `./tests/` correspond to those of `./agx_ai/`, e.g. the tests of `agx_ai/vllm/intel/` are in
  `tests/vllm/intel/` (each with an `__init__.py`). The tests of `agx_ai`'s top-level modules and of code outside
  `./agx_ai/` are in `./tests/` itself.
  The tests that need an LLM backend use the local servers and are skipped if there are none.
- Run benchmarks and other commands that may take more than ~2 minutes as background commands,
  so that the user can chat with you in the meantime if needed.
  Do not block the chat by waiting for them in the foreground.
  - Set a time limit for each run (e.g. `timeout 2h ...`), about 2-3 times the expected duration.
  - Start a watcher as a separate background command.
    It must exit, and thereby notify you, when a benchmark finishes,
    when its process or the server's container exits,
    when there has been no progress for e.g. 15 minutes,
    or when 55 minutes have elapsed since the start of the benchmark.
    Do not wait only for a success message, as it never comes if the benchmark crashes.
    The 55-minute limit is for keeping the 1 h prompt cache of the session alive.
  - If a benchmark gets stuck, save the logs, and find out the cause (e.g. `docker logs`, `journalctl`),
    stop the leftover processes and containers that you started.
    Fix the cause of the issue, and then restart the benchmark.
  - Keep the memory pressure of the clients low, or `systemd-oomd` kills terminals with other agents in them:
    set `NUMPY_MADVISE_HUGEPAGE=0` for programs with large NumPy arrays (also test suites of other repositories),
    in loops, reuse large buffers such as NumPy arrays instead of allocating new ones, and generate large inputs
    (e.g. videos) before starting the server (`./agx_ai/benchmark/README.md`).
    To check image and video input, use `agx_ai.benchmark.media_check` with `--save` and `--load`.
  - Run only one benchmark at a time on the same hardware, and discard the results of disturbed runs.
    The benchmarks of `./agx_ai/benchmark/` refuse to start if another one is running or if the CPU is busy.
    Right after the start of a server or another benchmark, use `--wait-idle 300`.
    Use `--allow-parallel` and `--allow-busy-cpu` only if the disturbance does not matter for the result.
    New benchmarks there need the same checks (`guard.add_arguments()` and `guard.start()`).
- When starting benchmarks, provide a time estimate on how long they will take, if that information is easily available.


## Reporting
When you finish your work, include this list in your report in the chat:

- Commits
  - For each commit, the hash and the included changes
- Uncommitted changes: whether there are remaining uncommitted changes
- Unit tests run: yes/no, or which tests
- Affected configurations
  - Which devices and models are affected by the changes
    (Either directly, or indirectly by e.g. changes in the Docker image that they use.)
- Unaffected configurations (if applicable)
  - Which devices are not affected by the changes, even though their Docker image will be rebuilt
    (e.g. if they don't have a configuration for the model affected by the changes)
- Next tasks (if applicable)
  - E.g. optimizations that should be tried next


## Related repositories
If the repositories below are not available locally when you need them,
`git clone` them in the same parent directory as this repository using SSH.
If you develop generic scripts, place them in a suitable sub-directory of these repositories.

- [Linux scripts](https://github.com/AgenttiX/linux-scripts): `../linux-scripts`
  - This includes also OS-independent scripts.
- [Windows scripts](https://github.com/AgenttiX/windows-scripts): `../windows-scripts`
- [Overclocking](https://github.com/AgenttiX/overclocking): `../overclocking`
  - Overclocking, undervolting, power limits and fan control, e.g. `t480/throttled.conf` and `t480/thinkfan.yaml`.
