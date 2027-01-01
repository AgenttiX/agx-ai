---
name: update-vllm
description: Update the vLLM version of this repository's configurations - release images to the latest release, nightly, beta and special-tag images (e.g. vllm/vllm-openai:qwen4) to a release that has their functionality or else to the newest build of the same type - by porting the patches, benchmarking speed, quality, RAM and VRAM before and after, fixing regressions or keeping the old version, and removing the old Docker images. Use when asked to update or upgrade vLLM or the vLLM images. Optional argument, a model name or the directory of a configuration in the repository root (default, all vLLM configurations of this computer).
---

# Update vLLM

The goal: every configuration in scope on the newest vLLM version that suits it, with no unexplained loss of speed,
quality or memory. A version is adopted because it was measured, not because it is newer.

## 1. Scope

1. Follow [`AGENTS.md`](../../../AGENTS.md): `git pull --rebase`, `uv run -m agx_ai.hostname`.
2. Resolve the argument:
   - **None:** all vLLM configurations that run on this computer. Match the hostname and the hardware against the
     "Hardware" sections of the READMEs of `vllm*/` (directories are named after the host or the GPU) and against
     `docker ps -a`. Say which ones you found.
   - **A directory** (e.g. `vllm-l14`): the configurations in it.
   - **A model name:** the configurations on this computer whose `model` or `served-model-name` matches.
   Do not update configurations of other computers: they cannot be tested here.
3. For each configuration, follow the image to its base: compose file -> `ghcr.io/agenttix/agx-ai/...` -> Dockerfile ->
   `FROM` (tag or digest). Several configurations can share an image, and an image can be shared with **other
   computers** (`git grep` for its name). Never move a shared tag that other computers use: build a new tag instead
   (as `vllm:v0.35` next to `vllm:latest`), and list the configurations that were left behind in its README.

## 2. Choose the version

List the releases (`https://api.github.com/repos/vllm-project/vllm/releases`) and the images with their dates
(`https://hub.docker.com/v2/repositories/vllm/<repository>/tags?page_size=100&ordering=last_updated`;
`vllm-openai`, `-xpu`, `-rocm`, `-cpu`). A release can exist before its image for a platform does.

- **Release version in use:** the latest release (no release candidates).
- **Nightly, beta or special tag in use:** find out *why* it was chosen (the comments of the Dockerfile and the
  README name the pull request or feature), and check whether the latest release has it. If yes, move to the release,
  and merge the special image into the normal one if nothing else needs it. If not, use the newest build of the same
  type (a nightly: the newest nightly; a special tag such as `qwen4`: its newest push, or a nightly if the feature
  has been merged to main since).
- **Never decide this from version numbers or dates.** Releases are cut from a branch: v0.35.0 (2026-12-08) lacks
  commits that the older nightly `0.35.0rc1.dev290` (2026-12-05) has. Check the code at the release's tag:
  download `https://github.com/vllm-project/vllm/archive/<tag>.tar.gz` and grep for the model type or function, and see
  `https://api.github.com/repos/vllm-project/vllm/compare/<commit>...<tag>` (`behind_by` > 0: the release lacks
  commits; its `commits` are the backports).
- Third-party base images (e.g. mobydick, hyperqwen): the same, from their own registry.

For embedding models, compare the embeddings with sentence-transformers: v0.33.0 gave wrong ones for EmbeddingGemma 2 on the
CPU, at full speed.

Pin nightlies by tag with the commit **and** digest. Docker Hub deletes old nightly tags, so a configuration on an old
nightly may no longer be buildable: its local image is then the only copy, do not remove it before the new one works.
Check the disk space too: the old and the new base images (15-30 GB each) have to fit side by side.

Read the release notes and the commits between the versions for changes to the models, kernels, flags and defaults in
use, and for removed flags. Upstream may now do what a patch does: then drop that part of the patch, if it is as fast.

## 3. Build the new image

Before the benchmarks, as downloads and builds disturb them.

1. Keep the old image until the end under its own tag (`docker tag <image>:latest <image>:before-update`), and build the
   new one with a test tag.
2. Check whether another configuration has already ported the generic patch (`vllm/v0.3X.patch` of the new version).
3. Port the patches with a three-way merge per file (base: the old version's file, ours: patched, theirs: the new
   version's file) with `git merge-file`. `patch` with fuzz can put a hunk in the wrong place without an error. Then
   write the patch again from the result, and check that it applies without fuzz or offsets.
4. Check the things that a clean merge does not show:
   - the Python version and `site-packages` path of the new image, and the working directory (a source checkout there
     shadows the patched package in subprocesses);
   - signatures and return values of the functions that the patches and the modules of `agx_ai/vllm` call;
   - new platform-specific implementations of a model (`vllm/models/<model>/{nvidia,amd,xpu}`), which replace the file
     that the patch changes. The patch then applies and does nothing (HyperQwen on v0.34: the vision tower was back in the
     VRAM, seen only as +700 MiB and faster images);
   - buffers that upstream now shares between requests or micro-batches;
   - new warm-ups and other startup work for kernels that the patch replaces;
   - changed lines that a merge lost: for each line that the old patch added, check whether the new tree has it (v0.36.patch
     had lost two roundings to FP16);
   - for GPUs older than vLLM supports: new `torch.compile` calls, new checks of the GPU's age, and kernels enabled only
     from a certain GPU on, which fall back to something slow without an error (v0.36.0 on Pascal had all three);
   - changed defaults that decide whether a kernel of ours is used: v0.36.0's KV blocks of 64 instead of 16 tokens made the gfx906
     attention kernel decline without a message (embeddings 11 % slower). Compare the GPU time per kernel of both images
     (`torch.profiler`) if the speed differs;
   - environment variables of the compose files that vLLM has removed (`VLLM_USE_V2_MODEL_RUNNER=0` stops v0.36.0 at the start);
   - other images that take a file or a part of a patch from the one that changes (`git grep` for its name in the Dockerfiles);
   - the version of transformers, if a tower of ours uses its classes (5.27 renamed an attribute, seen only with the
     first image).
5. Run the kernel tests in the new image: `uv run -m agx_ai.vllm.kernel_tests --image <image>`.
6. **Smoke-test every model** with its configuration before the long comparison: it starts, a short answer, an image if
   it is served, a tool call, the same KV cache size in tokens as before, no errors in the log. For a new or replaced
   implementation of a model, also send prompts of every length from 1 to 200 tokens, and read the answers to the chat
   prompts of `bench_http.py`: a miscompiled kernel gave garbage only for 65-80 tokens, and the retrieval test did not
   show it.

If both images share the volume of the kernels that PyTorch compiles (`TORCH_EXTENSIONS_DIR`), give the new one another
directory for the comparison: ninja rebuilds them by the date of the source, so the old image could run the new kernels.

The first start after an update can take much longer than usual (Triton autotuning, JIT compilation, empty caches).
Before calling it a hang, see what it does: `py-spy dump --pid <engine core>` in the container
(`docker exec --privileged`).

## 4. Compare

Use [`agx_ai/benchmark/vllm/test_server.py`](../../../agx_ai/benchmark/vllm/test_server.py) with the environment,
devices and memory limits of the compose file (see the "Commands" section of the configuration's README and the
[`optimize-vllm`](../optimize-vllm/SKILL.md) skill, "Work on test servers").

### Quick comparison (the default)

Its purpose is to find regressions, not to measure records. For each model, one server start with the old image and
one with the new image, **back to back with exactly the same tests**:

```sh
uv run -m agx_ai.benchmark.bench_http --url ... --wait-idle 300 --no-embedding --tests chat depth --repeat 1 --chat-n-predict 256 \
  --depth 32000 --long-requests 1 --server-config <yaml> --label "<configuration>, <driver>, <version>, quick"
uv run -m agx_ai.benchmark.quality_http --url ... --wait-idle 300 --tests retrieval --depth 8000 --logprobs 20 \
  --label "<configuration>, <driver>, <version>, quick" --reference "<label of the old version's quick run>"
```

- `--depth 32000` (or the largest that fits the context) covers both the prompt speed and the attention over a long
  context, so the separate `prompt` test and a second depth add nothing. `--long-requests 1` sends one request
  instead of three, which differ by only 1-2 %.
- Add `image` if images are served, and `edit` with speculative decoding, whose speed in the other tests depends on the
  accepted tokens: compare the draft acceptance too. A drop of
  it, or a single very slow request, can be garbled text: read it. The benchmark's seed is fixed, so repeats give the same
  text and the same acceptance: to tell a lower acceptance from another sample, send ~60 requests with different seeds
  (the same prompts) and compare the tokens per step and the time per step (`vllm:spec_decode_num_drafts_total` and
  `..._accepted_tokens_total` of `/metrics`). On agx-z2e, the code context differed by up to 21 % between images whose steps were equally fast.
- Keep speculative decoding on in the quality test if the server returns log-probabilities with it, instead of
  starting the server again without it.
- RAM: not with `docker stats`, which counts the page cache of the checkpoint (13 instead of 6 GiB after a start), but `anon` + `shmem` of
  `/sys/fs/cgroup/memory.stat` in the container, after a fresh start of both images.
- Memory: the least available RAM or the peak VRAM during the 32k prompt, the memory of the weights and the size of the
  KV cache in the startup log.
- **Never compare a quick result with a full one, or with a run of another day.** With the same image, the quick test
  measured chat 17 % and a 32k prompt 11 % faster than the full one (shorter answers, and a laptop that had not been
  hot for as long), which would hide a regression of that size. For the same reason, do not put quick results in
  the README's summary table.
- The old image's speed can be skipped only if its quick run is from the same session. Its quality run can be
  reused from an earlier day if the model is deterministic and the file in `benchmark/results/full/` still exists.
- A difference over 5 %, more memory, or more changed answers than the noise floor: repeat that test alternately (old,
  new, old, new), and go on to the full comparison only if it remains.

On the ThinkPad L14's iGPU (2026-12-11), Gemma 4 E4B took 8.4 min per image (2 min start, 4.5 min speed with an image,
2 min quality), ~19 min for both, against ~70 min for the full comparison. vLLM v0.34.0 and v0.35.0 differed by 0-2 %
in every speed, the same conclusion as the full comparison. Qwen4-35B-A3B took 22 min per image with three long
requests and edits each (6 min of it the start), so less with one.

### Full comparison

Only for a model with a suspected regression, a replaced kernel or a large rewrite of its implementation, for new
numbers for the README, or if the user asks for it: `chat`, `depth` at 2 depths, `edit`, `prompt` and `image` with
`--repeat 2`, the retrieval at 8k and 32k tokens, both images back to back, speculative decoding off in the quality
test. Repeat only the test in question where possible.

### Running the benchmarks

The full comparison of six configurations took 6 hours on a laptop's iGPU (~35 min per model and image). Run the models
with a script in the background, and make it hard to get wrong numbers unnoticed:

- Only one benchmark at a time (the benchmarks take a lock themselves): start the next model from the same script, not from a
  second waiting script. Two overlapping runs look like a 2-4 times slower new version.
- The benchmarks check the CPU load only at the start. Log the CPU use of the other sessions during each run (the difference of `usage_usec` in `/sys/fs/cgroup/user.slice/cpu.stat`, which
  has the client but not the containers). Models with experts on the CPU slow down by 10-70 % with 20-60 busy cores (Mistral 5 on
  agx-z2e), models on the GPU do not (Qwen4: the same speed with 11 and 32).
- Before each run, compare the server's `/version` with the image, and check that the container did not change during
  it.
- Look at the first results after a few minutes: a server that refused to start (e.g. `gpu-memory-utilization` too high
  for the memory that is free now) otherwise costs the whole night.
- Nothing else that loads the CPU, GPU, RAM or disk meanwhile: no builds, downloads or test suites. Do not edit the
  YAML files or the script that the runs read.
- Remove the results of invalid runs from `benchmark/results/`, also those in `full/`.

A single run varies by ±5-10 %, more on laptops: repeat a difference near that, alternating the old and the new image
(A, B, A, B). Judge the quality against the noise floor: with deterministic kernels, a new PyTorch or compiler version
alone changes the logits slightly (mean KLD 0.0003-0.004), while some models change answers between identical runs.
The mean KLD depends on a few answers (Qwen4 on the MX150: 0.022-0.037 between runs of the same version, 0.033-0.073 between
v0.35.0 and v0.36.0). The median KLD of the answers' first tokens separates two versions better (0.011-0.019 against
0.022-0.057), and the probability of the right answers shows whether a difference is a loss.

Start each model at least once with its final YAML file exactly as it is, without overrides. A prompt of
`max-model-len - 1500` tokens is needed only if the memory use, the KV cache size in tokens or the prefill chunk
changed, or if less than ~1 GiB was left before. It can take longer than the 15-min `--timeout` of `bench_http.py`
(129.5k tokens on the iGPU: up to 25 min), so raise that.

## 5. Regressions

- Check first that the old image is the same apart from vLLM: it may have older kernels of this repository.
- If single requests are as fast as before but a benchmark is slower, compare the mean clocks, the temperatures and the CPU time
  per thread under load (`/proc/PID/task/*/stat`): on laptops, a busy-waiting thread slows the GPU through the shared cooling
  (v0.35.0: `torch.Event(blocking=True)` does not sleep on CUDA).
- Find the cause: the commits between the versions for the files involved, a nightly in the middle (bisect), a
  profile, or vLLM's changed defaults. Fix it in the patch or the configuration, and measure again.
- Not feasible to fix and more than minor: keep the previous version for that configuration, and write in the README
  what regressed, by how much, and in which version, so that the next update can check just that.
- Minor (within ~5 %, no loss of quality, the context still fits): use the new version and note the difference.

## 6. Finish

1. Update the Dockerfile, the workflow, the compose file, comments that name the old version, the READMEs (summary
   table and the version; they describe only the current configuration), the `changelog.md` of each configuration (a
   dated section with the comparison), the `TODO.md`, `vllm/OPTIMIZATIONS.md` and `structure/generate.py` per
   AGENTS.md.
2. `./lint.sh` and `uv run pytest`, then commit. Push only if the user asks for it. If commits came in meanwhile,
   rebase before the final build: files that the Dockerfiles copy may have moved.
3. Remove the old images: the previous versions of the images in scope and their base images, the test tags, and the
   build cache they leave. List first (`docker images`, `docker ps -a`), and remove by name with `docker rmi`. Earlier
   builds of the images stay behind untagged (`docker images -f dangling=true`; ten of them after this update): check
   with `docker history` whose they are, and remove them by ID. In zsh, write `${IMAGE}:latest`, as `$IMAGE:l` is a
   modifier. Keep images that a container uses, that another configuration needs or that are not from vLLM. Never
   `docker system prune` or `docker volume prune`: the volumes have compile caches and other projects' data.
4. Report per configuration: old and new version, the speed, quality and memory before and after, what regressed and
   what was done about it, and the list of the "Reporting" section of AGENTS.md.
