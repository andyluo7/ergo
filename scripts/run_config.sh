#!/bin/bash
# Launch serve_recommended.sh (same env: K, ATTN, DRAFT_ATTN, MAX_SEQS, ...), then run the
# smoke test, the InstructCoder sweep and GSM8K.
# usage: TAG=my-run [CONCS="1 8 32 64"] [SKIP_GSM8K=1] scripts/run_config.sh [extra serve args]
# Stops every running container named ergo-*: only one server can own the port.
HERE=$(cd "$(dirname "$0")" && pwd)
export DATA=${DATA:-/data} NAME=${NAME:-ergo-best}
export RESULTS=${RESULTS:-$DATA/ergo-results}
TAG=${TAG:-tep8-recommended}
docker ps --format "{{.Names}}" | grep "^ergo-" | xargs -r docker rm -f >/dev/null
"$HERE/serve_recommended.sh" "$@" >/dev/null
"$HERE/wait_ready.sh" "$NAME" || exit 1
docker logs "$NAME" 2>&1 | grep -E "Worker_(TP0|DP0)_" | grep -E "  attention |  moe " | sed "s/.*utils.py:[0-9]*\] //"
docker logs "$NAME" 2>&1 | grep -m1 "GPU KV cache size" | sed "s/.*GPU KV/GPU KV/"
if docker logs "$NAME" 2>&1 | grep -q "fused expert-parallel kernel"; then
  echo "MoE: fused expert-parallel (amd-kernels)"
elif docker logs "$NAME" 2>&1 | grep -q "RMSNorm fused (amd-kernels)"; then
  echo "MoE: ReLU² + RMSNorm experts (amd-kernels)"
elif docker logs "$NAME" 2>&1 | grep -q "split AITER stages"; then
  echo "MoE: split AITER stages"
else
  echo "MoE: expanding path"
fi
"$HERE/smoke.sh" 2>&1 | grep -E "^CONTENT|^TOOL|decode" | cut -c1-120
# shellcheck disable=SC2086
DATASET=instructcoder MIN_PROMPTS=16 "$HERE/bench.sh" "$TAG-ic" ${CONCS:-1 8 32 64} >/dev/null 2>&1
python3 "$HERE/summarize.py" "$RESULTS/$TAG-ic"
[ -n "$SKIP_GSM8K" ] || docker run --rm --network host -v "$HERE:/scripts" -v "$RESULTS:/results" \
  --entrypoint python3 "${IMG:-vllm-rocm-ergo:aiter}" /scripts/gsm8k_eval.py \
  --concurrency 64 --out "/results/gsm8k_$TAG.jsonl" 2>&1 | grep "^GSM8K"
