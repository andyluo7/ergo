#!/bin/bash
# Random-dataset throughput sweep with `vllm bench serve`, run inside the server container.
# usage: NAME=ergo-tep8 bench.sh <tag> [concurrencies...]   (default 1 8 32 64)
# RESULTS must be under a path mounted in the container (DATA).
TAG=$1; shift; CONCS=${*:-1 8 32 64}
DATA=${DATA:-/data}
OUT=${RESULTS:-$DATA/ergo-results}/$TAG; mkdir -p "$OUT"
for c in $CONCS; do
  n=$(( c*4 < 8 ? 8 : c*4 ))
  docker exec "${NAME:-ergo-tep8}" vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
    --model Amazon-FMR/Ergo --tokenizer "${MODEL:-$DATA/Ergo}" --port "${PORT:-8000}" \
    --dataset-name random --random-input-len "${ISL:-1024}" --random-output-len "${OSL:-1024}" --ignore-eos \
    --num-prompts "$n" --max-concurrency "$c" --num-warmups 2 \
    --save-result --result-dir "$OUT" --result-filename "c$c.json" > "$OUT/c$c.log" 2>&1
  grep -E "Output token throughput|Mean TTFT|Mean TPOT|Median TPOT" "$OUT/c$c.log" | sed "s/^/c=$c /"
done
