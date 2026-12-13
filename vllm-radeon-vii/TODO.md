# TODO

- Fix Gemma 4's MTP drafter on vLLM v0.33.0 with more than one drafted token (0 % acceptance; the drafting steps after
  the first get zeros or NaN as hidden states, README.md "vLLM v0.33.0"). Suspect: the attention metadata of the
  drafting steps (`build_metadata_for_drafting`) over the target's shared KV layers. Then move `vllm-gfx906:latest` to
  the v0.33 build (the workflow tag), after testing the Qwen4 expert worker and vision service images, which build
  `FROM vllm-gfx906:latest`.
- Qwen3.8-27B is 5-8 % slower on v0.33.0 (chat 38.6 vs 41.9 t/s); profile against v0.30.0.
- Pin the digest of `vllm-gfx906-base:v0.33.0` in `ARG BASE_IMAGE` of the Dockerfile once
  `../.github/workflows/deploy-docker-vllm-radeon-vii.yml` has published it (the run's summary shows it).
- Report the `max_split_size_mb` corruption of expandable_segments memory to KIntegrated/vllm-gfx906-mobydick, and the
  uninitialized Gated DeltaNet output (`GFX906_GDN_EMPTY_CORE_OUT`).
