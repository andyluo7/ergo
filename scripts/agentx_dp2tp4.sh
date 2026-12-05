#!/bin/bash
# AgentX on two TP4 + EP4 instances (GPUs 0-3 and 4-7), each replaying half the sessions, i.e. DP2 x TP4 with
# perfect session affinity (each conversation stays on one instance). Writes $RESULTS/agentx-$TAG-c$CONC-{a,b}.
# Half b uses another client seed (SEED_B, 1234) so the two halves replay different sessions.
# usage: TAG=x CONC=64 [K=8] [SYNTH_AL=4.28] [MBT=16384] [AGENTX=...] scripts/agentx_dp2tp4.sh [extra serve args]
HERE=$(cd "$(dirname "$0")" && pwd)
export DATA=${DATA:-/data} TP=4
RESULTS=${RESULTS:-$DATA/ergo-results}
TAG=${TAG:?}; CONC=${CONC:?}; HALF=$((CONC / 2))
export MAX_LEN=${MAX_LEN:-1048576} MAX_SEQS=${MAX_SEQS:-$((HALF * 2 > 8 ? HALF * 2 : 8))} MBT=${MBT:-16384} ADAPTIVE=${ADAPTIVE:-0}
SYNTH_AL=${SYNTH_AL-4.28}
[ -n "$SYNTH_AL" ] && export SPEC_EXTRA="\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":$SYNTH_AL"
docker ps --format "{{.Names}}" | grep "^ergo-" | xargs -r docker rm -f >/dev/null
NAME=ergo-tp4a GPUS=0,1,2,3 PORT=8000 "$HERE/serve_recommended.sh" "$@" >/dev/null
NAME=ergo-tp4b GPUS=4,5,6,7 PORT=8001 "$HERE/serve_recommended.sh" "$@" >/dev/null
"$HERE/wait_ready.sh" ergo-tp4a 8000 && "$HERE/wait_ready.sh" ergo-tp4b 8001 || exit 1
for half in a b; do
  PORT=$([ $half = a ] && echo 8000 || echo 8001)
  OUT=$RESULTS/agentx-$TAG-c$CONC-$half; mkdir -p "$OUT"
  curl -s "localhost:$PORT/metrics" | grep -E "^vllm:(prefix_cache_(queries|hits)_total|spec_decode_num_(accepted_tokens|drafts)_total|num_preemptions_total)" > "$OUT/metrics_before.txt"
  env HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} "$AGENTX/bin/agentx" profile --url "http://localhost:$PORT" \
    --model Amazon-FMR/Ergo --tokenizer "$DATA/Ergo" --concurrency "$HALF" --benchmark-duration "${DURATION:-1200}" \
    --warmup-requests-per-lane 1 --tokenizer-trust-remote-code --server-metrics "http://localhost:$PORT/metrics" \
    --output-artifact-dir "$OUT/aiperf_artifacts" --public-dataset semianalysis_cc_traces_weka_062126 \
    $([ $half = b ] && echo --random-seed "${SEED_B:-1234}") > "$OUT/benchmark.log" 2>&1 &
done
wait
for half in a b; do
  PORT=$([ $half = a ] && echo 8000 || echo 8001)
  OUT=$RESULTS/agentx-$TAG-c$CONC-$half
  curl -s "localhost:$PORT/metrics" | grep -E "^vllm:(prefix_cache_(queries|hits)_total|spec_decode_num_(accepted_tokens|drafts)_total|num_preemptions_total)" > "$OUT/metrics_after.txt"
  python3 "$HERE/agentx_summary.py" "$OUT"
done
