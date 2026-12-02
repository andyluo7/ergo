#!/bin/bash
# DSpark draft-length sweep on the recommended config (InstructCoder only, no GSM8K).
HERE=$(cd "$(dirname "$0")" && pwd)
# The draft-length results were measured on ROCM_AITER_FA without adaptive verification.
export ATTN=${ATTN:-ROCM_AITER_FA} ADAPTIVE=${ADAPTIVE:-0}
for k in ${KS:-4 6 8}; do
  echo "=== k=$k"
  K=$k TAG=${TAG_PREFIX:-tep8-recommended}-k$k SKIP_GSM8K=1 "$HERE/run_config.sh" "$@"
done
