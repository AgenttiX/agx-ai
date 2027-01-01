# vLLM base image for gfx906

The base image `ghcr.io/agenttix/agx-ai/vllm-gfx906-base` of the vLLM images for gfx906 (Radeon VII, MI50, MI60):
vLLM v0.36.0 from the branch `gfx906/v0.36.0` of
[KIntegrated/vllm-gfx906-mobydick](https://github.com/KIntegrated/vllm-gfx906-mobydick) (commit `21a5dc65cd7c`,
2026-12-26, the one of the fork's own image; v0.33.0 until 2027-01-01), a fork of [ai-infos/vllm-gfx906-mobydick](https://github.com/ai-infos/vllm-gfx906-mobydick), whose last
version is v0.30.0 (2026-10-08). Official vLLM and the official ROCm builds of PyTorch do not support gfx906.

[`Dockerfile`](Dockerfile) is ai-infos's `docker/Dockerfile.gfx906` of v0.30.0 with its pins, which the v0.36.0 branch
of the fork no longer has:

| Component | Version |
|---|---|
| Base | `mixa3607/pytorch-gfx906:v2.13.0-rocm-7.14` (by digest): PyTorch 2.13.0 for gfx906, ROCm 7.14, Python 3.12 |
| Triton | v3.8.0 (`c01b6774`), built with the AMD backend only |
| flash-attention | [ai-infos/flash-attention-gfx906](https://github.com/ai-infos/flash-attention-gfx906) `0ac8e77b` |
| vLLM | `0.36.0+gfx906.21a5dc65cd7c`, in the virtual environment `/opt/vllm-venv` |

Upstream v0.36.0 asks for PyTorch 2.14.0, but the fork keeps 2.13.0 (`UV_EXCLUDE` keeps the base image's gfx906 builds of
torch, torchvision and torchaudio). The later commits of the branch (until 2026-12-29) change only Mistral 5's sparse attention.

Used by [`../vllm-radeon-vii/Dockerfile`](../vllm-radeon-vii/Dockerfile) (the image `vllm-gfx906:latest`, also
tagged `v0.36`), and through that image by [`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding) and by the
expert workers and the vision service of the Radeon VII in [`../vllm-rtx3090/qwen4.md`](../vllm-rtx3090/qwen4.md) and
[`../vllm-rtx3090-flash-next`](../vllm-rtx3090-flash-next).

Five problems on gfx906 that the images built on it must fix (`../vllm-radeon-vii` does, see
[its README](../vllm-radeon-vii/README.md#vllm-v0330-2026-12-12-and-2026-12-13)):

- v0.36.0 makes KV blocks of 64 tokens by default (16 until v0.35), which the attention kernel of `../vllm-radeon-vii` does not
  take: 16 again there.
- vLLM sets `max_split_size_mb:20` while it loads the model, which makes PyTorch release cached `expandable_segments`
  memory during the loading; on ROCm 7.14 that corrupted the weights of the later layers.
- vLLM empties PyTorch's cache several times during its startup; with `expandable_segments`, that corrupted Gemma 4's
  MTP drafter in 8 of 12 starts (no `empty_cache()` on gfx906).
- The fork leaves the output buffer of the Gated DeltaNet layers uninitialized in decode steps
  (`GFX906_GDN_EMPTY_CORE_OUT=0` turns that off), which changed Qwen3.8's answers.
- The fork's top-k sampler for k <= 64 made sampling with top-k 33 % slower (`VLLM_GFX906_SORT_FREE_SMALL_K=0`).

## Building

[`../.github/workflows/deploy-docker-vllm-radeon-vii.yml`](../.github/workflows/deploy-docker-vllm-radeon-vii.yml)
builds and publishes the image when [`Dockerfile`](Dockerfile) changes (or when started by hand with "Rebuild the base
image"), and then the image of [`../vllm-radeon-vii`](../vllm-radeon-vii) on it, by the digest of the new build.
A change of only the files of `../vllm-radeon-vii` rebuilds only that image. The base image is tagged with the vLLM
version of its `ARG VLLM_VERSION` (`v0.36.0`) and the commit. The HIP kernels of vLLM, Triton and flash-attention are compiled from
source: an estimated 1.5-2.5 h on the runner's 4 vCPUs with `MAX_JOBS=4` (2-3 GB of RAM per compiler), with the build
stages cached in `vllm-gfx906-base:buildcache` on ghcr.io, as for the Pascal image of `../vllm-t480`.

Locally, from the root of the repository (~25 min with `MAX_JOBS=12` on the Threadripper 3970X of agx-z2e):

```sh
docker build --build-arg MAX_JOBS=12 -t ghcr.io/agenttix/agx-ai/vllm-gfx906-base:v0.36.0 vllm-gfx906
```

`MAX_JOBS` limits the parallel compiler processes (default 16). A rebuild of the same version overwrites its tag, so
[`../vllm-radeon-vii/Dockerfile`](../vllm-radeon-vii/Dockerfile) pins the digest of the published image in its
`ARG BASE_IMAGE` (the summary of the workflow run shows it).
Give a new version of the fork a new `VLLM_VERSION`, and with it a new tag.

A package that a workflow of this repository creates is linked to the repository (also by the label
`org.opencontainers.image.source`), so the job of `../vllm-radeon-vii` can pull it with its `GITHUB_TOKEN`. If the
package was first pushed by hand, grant the repository read access in the package settings on GitHub ("Manage Actions
access"), or make it public.
