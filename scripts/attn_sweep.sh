#!/bin/bash
# Attention backend comparison on TP8+EP8 without speculative decoding: for each backend,
# restart, smoke test, then decode probes at 1K and 16K input (256 output tokens, c=1 and 8).
# EXTRA adds serve flags (e.g. the FP8 KV ones) and TAGSUF suffixes the result names.
HERE=$(cd "$(dirname "$0")" && pwd)
export DATA=${DATA:-/data} NAME=ergo-tep8
export RESULTS=${RESULTS:-$DATA/ergo-results} OSL=256 MIN_PROMPTS=4
for be in ${BACKENDS:-ROCM_ATTN TRITON_ATTN ROCM_AITER_UNIFIED_ATTN ROCM_AITER_FA}; do
  echo "=== $be"
  docker ps --format "{{.Names}}" | grep "^ergo-" | xargs -r docker rm -f >/dev/null
  # shellcheck disable=SC2086
  "$HERE/serve_tep8.sh" --attention-backend "$be" $EXTRA >/dev/null
  "$HERE/wait_ready.sh" "$NAME" || continue
  docker logs "$NAME" 2>&1 | grep -m1 "GPU KV cache size" | sed "s/.*GPU KV/GPU KV/"
  "$HERE/smoke.sh" 2>&1 | grep -E "^CONTENT|^TOOL|decode" | cut -c1-120
  ISL=1024 "$HERE/bench.sh" "attn-$be$TAGSUF-1k" 1 8 >/dev/null 2>&1
  ISL=16384 "$HERE/bench.sh" "attn-$be$TAGSUF-16k" 1 8 >/dev/null 2>&1
  python3 "$HERE/summarize.py" "$RESULTS/attn-$be$TAGSUF-1k" "$RESULTS/attn-$be$TAGSUF-16k"
done
