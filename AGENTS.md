# AGENTS.md

## Project description
This repository contains the configs of the personal AI server and other AI tools of Mika "AgenttiX" Mäki,
abbreviated as `agx` in the hostnames.

## General instructions
- Before starting your work, run `git pull --rebase` to ensure you have the latest changes.
- Use `uv run -m agx_ai.hostname` to get the hostname of this computer to be used in the repository.
  If it returns "censored", don't write the hostname in this repository.
  Instead, use its hardware model in place of the hostname for e.g. the benchmark files.
- Committing directly to main is OK in this project.
- This is a public repository.
  Do not write sensitive information such as security configuration (e.g. Secure Boot status) in this repository.
- You may install additional tools in the Docker images as needed,
  if the change in the size of the Docker image is not over 30 %.
- Keep the Docker image versions up to date.
  If there is a performance regression, report it, and use the latest version before the regression.
- If a command is denied by your permission settings, give the user the exact command so that they can run it manually.

## Creating a new LLM backend configuration
- Use the directory naming convention of `BACKEND-ACCELERATOR`, e.g. `vllm-radeon-vii` by default.
  If the configuration is specific to a particular computer (e.g. multi-GPU),
  use the naming convention of `BACKEND-HOSTNAME`,
  unless `uv run -m agx_ai.hostname` returns "censored".
  (Many of the existing configurations intentionally deviate from these naming conventions.)
- Create a `README.md` in the configuration directory.
- Document at least the following: OS name and version, CPU model, RAM size, RAM type, RAM frequency, NPU model (if any), GPU model, GPU architecture, VRAM size, VRAM type.
  For laptops with a discrete GPU (dGPU), also document the following: specifications of both iGPU and dGPU, dGPU power limit, dGPU PCIe link width.
  For computers for which `uv run -m agx_ai.hostname` does not return "censored", document also the computer/motherboard/laptop model.
- For setups that require a custom Docker container that is not already available in a container registry,
  create a workflow in `./.github/workflows/` for building the container.
- For setups that modify the vLLM Docker image but don't use a different base image,
  prefer to modify the generic image in `./vllm` instead of creating a new container.
  Its new Python modules are in `./agx_ai/vllm/patches/`, its new CUDA and C++ files in `./vllm/patches/`,
  and `./vllm/v0.34.patch` has only the changes to vLLM's own files.
  You may update the version of its base image as needed.
  However, keep that image compatible with the other configurations.

## Updating an LLM backend configuration
- Maintain a clear summary table of the current configuration in the start of its `README.md`.
  For each model in the configuration, include the model, context size, VRAM use, RAM use,
  token generation speed, prompt processing speed, and notes (if there are any significant remarks).
  If the same model works significantly better on the same hardware with a different backend, mention this.
- Keep `./llama-cpp/OPTIMIZATIONS.md` up to date with all llama.cpp optimizations, and `./vllm/OPTIMIZATIONS.md` with all vLLM optimizations.
- When achieving a new performance record, check whether the computer is listed in `./structure/generate.py`, and whether it has the LLM model listed.
  If yes, then update the performance numbers in it.
  If the computer is listed but the LLM model is not, then mention this to the user.

## Benchmarking
- Use the modules in `./agx_ai/benchmark/` for benchmarking (see its `README.md`),
  e.g. `uv run -m agx_ai.benchmark.bench_http`.
  The results are stored in `./benchmark/results/`.
  You may update the modules as needed, but keep them compatible with the other backends.
- If you create new benchmark scripts, store them in `./agx_ai/benchmark/`:
  in `llama_cpp/` if they work only with llama.cpp, in `vllm/` if they work only with vLLM,
  and in `./agx_ai/benchmark/` itself if they work with both.
  However, if they are specific to a particular backend configuration, store them in its directory instead.
- Keep the benchmark modules usable with only the Python standard library where possible,
  so that they can be run on computers without uv.
- Write unit tests for the code in `./agx_ai/` in `./tests/`, and keep them fast.
  The tests that need an LLM backend use the local servers and are skipped if there are none.

## Commands
- Run the unit tests: `uv run pytest` (add `--run-slow` for the slow tests, such as LaTeX builds)
- Run all lints and type checks: `./lint.sh`
  - Run this after creating or modifying Python code.
  - This runs `ruff check`, `pyrefly check` and `pyrefly coverage check`,
    with the `openvino` extra installed for the converters in `./agx_ai/openvino/`.
    With `--vllm`, it also type-checks `./agx_ai/vllm/` against vLLM and Triton (the `vllm` extra) in the
    separate environment `.venv-vllm`, as the `vllm` and `openvino` extras conflict.
    All checks are run even if some of them fail. The exit code is 0 if all checks pass,
    the exit code of the failed check if exactly one check fails, and 100 if multiple checks fail.
