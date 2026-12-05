#!/bin/bash
# Profile steady-state decode of the recommended config (env as in serve_recommended.sh):
# start an InstructCoder load at each concurrency, wait past the prefill burst, record a
# short torch-profiler window, then bucket rank 0's kernels with analyze_trace.py.
# usage: TAG=rec-k6 [CONCS="1 64"] scripts/prof_run.sh [extra serve args]
# DATASET=random (with ISL/OSL, see bench.sh) profiles long-context decode; WARM_S must then
# cover the prefill.
HERE=$(cd "$(dirname "$0")" && pwd)
export DATA=${DATA:-/data} NAME=${NAME:-ergo-best}
export RESULTS=${RESULTS:-$DATA/ergo-results}
TAG=${TAG:-rec-k6}
OUT=${PROF_DIR:-$DATA/ergo-prof}/$TAG
mkdir -p "$OUT"
docker ps --format "{{.Names}}" | grep "^ergo-" | xargs -r docker rm -f >/dev/null
"$HERE/serve_recommended.sh" \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$OUT/raw\",\"torch_profiler_with_stack\":false}" \
  "$@" >/dev/null
"$HERE/wait_ready.sh" "$NAME" || exit 1
DATASET=${DATASET:-instructcoder} MIN_PROMPTS=4 "$HERE/bench.sh" "prof-$TAG-warm" 1 >/dev/null 2>&1
for c in ${CONCS:-1 64}; do
  rm -rf "$OUT/raw"
  DATASET=${DATASET:-instructcoder} MIN_PROMPTS=$c "$HERE/bench.sh" "prof-$TAG-c$c" "$c" >/dev/null 2>&1 &
  sleep "${WARM_S:-8}"
  curl -sf -X POST "localhost:${PORT:-8000}/start_profile" >/dev/null
  sleep "${WINDOW_S:-2}"
  curl -sf -X POST "localhost:${PORT:-8000}/stop_profile" >/dev/null
  wait
  mkdir -p "$OUT/c$c" && mv "$OUT"/raw/* "$OUT/c$c/" 2>/dev/null
  trace=$(ls "$OUT/c$c"/*rank0* "$OUT/c$c"/*TP0* "$OUT/c$c"/*.pt.trace.json* 2>/dev/null | head -1)
  echo "=== c=$c ($trace)"
  [ -n "$trace" ] && python3 "$HERE/analyze_trace.py" "$trace"
done
