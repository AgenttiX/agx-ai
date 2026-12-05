#!/bin/sh
# Packs the experts of the layers Q4R_LAYERS into the cache (once per set of layers, ~1 s per layer from the page
# cache) and runs the worker. See README.md.
#   Q4R_LAYERS  the layers whose routed experts the worker keeps, e.g. 0-39 (all, 15.5 GiB) or 0-5; vLLM computes
#               those of QWEN4_RVII_LAYERS here, which must be the same or a subset
#   Q4R_CACHE   the cache directory, default /root/.cache/vllm-models/qwen4-rvii
set -e
LAYERS="${Q4R_LAYERS:?set Q4R_LAYERS, e.g. 0-39}"
CACHE="${Q4R_CACHE:-/root/.cache/vllm-models/qwen4-rvii}"
DIR=$(python /opt/q4rvii/q4r_prepare.py --layers "$LAYERS" --out "$CACHE")
exec qwen4_rvii_worker "$DIR"
