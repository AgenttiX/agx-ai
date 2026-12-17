#!/bin/sh
# Choose the experts (rvii_prepare.py) and run the worker. See README.md.
#   RVII_CHECKPOINT  the checkpoint's snapshot directory (required)
#   RVII_HOT         experts per block on the RTX 3090 (NEMOCHONK_HOT of the vLLM container; the worker takes the next)
#   RVII_PER_BLOCK   experts per block on the Radeon VII; default: as many as fit in the free VRAM
#   RVII_RANKINGS    the ranking of the experts (the same as the vLLM container's), default: the image's
set -e
N="${RVII_PER_BLOCK:-$(nemochonk_rvii --max-per-block)}"
python /opt/nemochonk-rvii/rvii_prepare.py --checkpoint "$RVII_CHECKPOINT" --rankings "${RVII_RANKINGS:-/opt/nemochonk-rvii/rankings.json}" \
  --hot "${RVII_HOT:-64}" --per-block "$N" --out /tmp/index.txt
exec nemochonk_rvii /tmp/index.txt
