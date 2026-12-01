#!/bin/bash
# Throughput sweep with `vllm bench serve`, run inside the server container.
# usage: NAME=ergo-tep8 bench.sh <tag> [concurrencies...]   (default 1 8 32 64)
#   DATASET=random (default): ISL/OSL random tokens with --ignore-eos.
#   DATASET=instructcoder: likaixin/InstructCoder prompts, stop at EOS, capped at
#     OSL tokens. Use this for speculative decoding: random tokens make
#     acceptance meaningless.
# Sampling is the model's generation_config default (temperature 1.0, top_p 0.99).
# RESULTS must be under a path mounted in the container (DATA).
TAG=$1; shift; CONCS=${*:-1 8 32 64}
DATA=${DATA:-/data}
OUT=${RESULTS:-$DATA/ergo-results}/$TAG; mkdir -p "$OUT"
case ${DATASET:-random} in
  random) DS_ARGS=(--dataset-name random --random-input-len "${ISL:-1024}" --random-output-len "${OSL:-1024}" --ignore-eos) ;;
  instructcoder) DS_ARGS=(--dataset-name hf --dataset-path likaixin/InstructCoder --hf-output-len "${OSL:-1024}" --seed 0) ;;
  *) echo "unknown DATASET=$DATASET" >&2; exit 1 ;;
esac
for c in $CONCS; do
  n=$(( c*4 < ${MIN_PROMPTS:-8} ? ${MIN_PROMPTS:-8} : c*4 ))
  docker exec "${NAME:-ergo-tep8}" vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
    --model Amazon-FMR/Ergo --tokenizer "${MODEL:-$DATA/Ergo}" --port "${PORT:-8000}" \
    "${DS_ARGS[@]}" --num-prompts "$n" --max-concurrency "$c" --num-warmups 2 \
    --save-result --result-dir "$OUT" --result-filename "c$c.json" > "$OUT/c$c.log" 2>&1
  grep -E "Output token throughput|Mean TTFT|Mean TPOT|Acceptance length" "$OUT/c$c.log" | sed "s/^/c=$c /"
done
