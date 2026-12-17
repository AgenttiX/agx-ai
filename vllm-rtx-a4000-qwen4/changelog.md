# Changelog

The changes of this configuration with their measurements, newest first. Those before 2026-12-17 are in
[`README.md`](README.md).

## 2026-12-17: the vision tower on the GPUs with its weights in RAM

- All variants compute the vision tower on the GPUs (`QWEN4_VISION_DEVICE=stream`, the default) instead of the CPU (`cpu`): an
  image 0.5-1.2 instead of 8-11 s, 16 images 6-11 instead of 117-126 s, videos 1.6-5.1 instead of 24-133 s. The same KV cache,
  context and text speed ([`README.md`](README.md#images-and-videos-2026-12-17)).
- `streamed_vision.py` takes 193 instead of 362 MiB of temporary VRAM for a 1280x960 image, so that it fits next to the embedding
  server; `VLLM_ENCODER_EMPTY_CACHE=1` and, in HyperQwen's image, `VLLM_ENCODER_OUTPUTS_CPU=1` (new in
  `hyperqwen-qwen4-vision.patch`).
- Peak of `tp2-embedding` 15973 MiB on GPU 0 with images, videos, long prompts and embeddings at the same time (~10 MiB free).
