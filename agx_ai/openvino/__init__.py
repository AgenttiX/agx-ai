"""Converters that prepare models for OpenVINO Model Server (OVMS) on the Intel NPU.

They are run in the converter container of ``openvino-npu-convert``, which has the dependencies of the ``openvino``
extra of this project. The modules do not depend on the rest of :mod:`agx_ai`.

Modules:
  convert_embeddinggemma2 - export of the text model of google/embeddinggemma-2
  convert_gemma4_qat      - the QAT version of Gemma 4 E4B, from its weights and the FP16 IR of the original model
  convert_int4_sym        - the language model of an OpenVINO IR recompressed to symmetric INT4
  export                  - skipping up-to-date conversions and replacing the old ones atomically
"""
