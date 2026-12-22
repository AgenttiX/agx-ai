# OpenVINO converter for the Intel NPU

A container image with the converters of [`../agx_ai/openvino`](../agx_ai/openvino),
which prepare models for OpenVINO Model Server (OVMS), originally for the Intel NPU.
It is used by these configurations, whose `docker-compose.yml` runs it as a `convert` service before OVMS:

| Configuration | Converter | What it does |
|---|---|---|
| [`../openvino-l14-e4b`](../openvino-l14-e4b) (`convert-qat` and `convert`) | [`convert_gemma4_qat.py`](../agx_ai/openvino/convert_gemma4_qat.py) | The QAT version of Gemma 4 E4B for the iGPU and the NPU: the QAT weights in the FP16 IR of the original model, compressed to symmetric INT4 with a group size of 64 or 128 (~2-4 min, up to ~19 GB of RAM, 32 GB of downloads) |
| (not used; tested in [`../openvino-l14`](../openvino-l14/README.md#symmetric-int4-2026-12-01)) | [`convert_int4_sym.py`](../agx_ai/openvino/convert_int4_sym.py) | The language model of an OpenVINO INT4 model recompressed to symmetric INT4 from its FP16 version |
| [`../openvino-l14-embeddinggemma2`](../openvino-l14-embeddinggemma2) | [`convert_embeddinggemma2.py`](../agx_ai/openvino/convert_embeddinggemma2.py) | Export of the text model of EmbeddingGemma 2 to OpenVINO IR |

- The converter and its arguments (e.g. the model revisions) are given as the `command` in the `docker-compose.yml`
  of the configuration, e.g. `python -m agx_ai.openvino.convert_gemma4_qat /models/... --fp16-revision ...`.
- The models are downloaded to the Hugging Face cache of the host, and the result is written to a Docker volume
  that OVMS reads. The conversion is skipped if the volume already contains a conversion of the same revisions with
  the same settings and library versions (`export.json`, see [`export.py`](../agx_ai/openvino/export.py)).
- The image is based on Ubuntu 26.04 (Python 3.14), with the dependencies installed by uv from [`uv.lock`](uv.lock)
  (OpenVINO, openvino-tokenizers, NNCF, PyTorch for the CPU and transformers, which brings safetensors).
  The same dependencies are in the `openvino` extra of [`../pyproject.toml`](../pyproject.toml), so that the
  converters can be run, linted and type-checked on the host in their own environment, as the extra conflicts with
  the `vllm` extra of `.venv`: `UV_PROJECT_ENVIRONMENT=.venv-openvino uv run --extra openvino ...`
  ([`../lint.sh`](../lint.sh) type-checks them there).
- OpenVINO and openvino-tokenizers should match the OpenVINO version of the OVMS images,
  so Dependabot does not update them (see [`../.github/dependabot.yml`](../.github/dependabot.yml)).
  The OVMS images are currently a weekly build of 2026.5.0, and the converter uses the 2026.5.0 release from PyPI.

The image is built by
[`deploy-docker-openvino-npu-convert.yml`](../.github/workflows/deploy-docker-openvino-npu-convert.yml).
The build context is the root of the repository, which [`Dockerfile.dockerignore`](Dockerfile.dockerignore)
limits to the needed files. To build it locally instead, run in the root of the repository:
```sh
docker build -f openvino-npu-convert/Dockerfile -t ghcr.io/agenttix/agx-ai/openvino-npu-convert:latest .
```
To update the lock file, run in this directory in Ubuntu 26.04 with its system Python (see [`pyproject.toml`](pyproject.toml)):
```sh
uv lock
```
