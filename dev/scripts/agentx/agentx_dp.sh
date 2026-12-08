#!/bin/bash
# One AgentX point on a data-parallel layout behind a session-sticky proxy: vLLM runs one API server per DP rank
# (--data-parallel-multi-port-external-lb, ports 8100 + rank) and scripts/sticky_proxy.py on PORT (8000) keeps each
# conversation on one rank (the AgentX client's X-Correlation-ID is per conversation), new ones on the least-loaded
# rank. Otherwise as agentx_point.sh.
# usage: TAG=x CONC=64 [DP=8] [TP=1] [FUSED_EP=1] [MAX_SEQS=per rank] [MBT=per rank] [AGENTX=...] scripts/agentx_dp.sh [serve args]
HERE=$(cd "$(dirname "$0")" && pwd)
export DATA=${DATA:-/data} NAME=${NAME:-ergo-best}
PORT=${PORT:-8000}; BASE_PORT=${BASE_PORT:-8100}
RESULTS=${RESULTS:-$DATA/ergo-results}
AGENTX=${AGENTX:?set AGENTX to the agentx-harness venv}
TAG=${TAG:?}; CONC=${CONC:?}
DP=${DP:-8}; TP=${TP:-1}
OUT=$RESULTS/agentx-$TAG-c$CONC; mkdir -p "$OUT"
PER_RANK=$(( (CONC + DP - 1) / DP ))
export MAX_LEN=${MAX_LEN:-1048576} MAX_SEQS=${MAX_SEQS:-$((PER_RANK * 2 > 8 ? PER_RANK * 2 : 8))} MBT=${MBT:-16384}
export ADAPTIVE=${ADAPTIVE:-0} LAYOUT=dep8 FUSED_EP=${FUSED_EP:-1}
SYNTH_AL=${SYNTH_AL-4.28}
if [ -n "$SYNTH_AL" ]; then
  export SPEC_EXTRA="\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":$SYNTH_AL${SPEC_EXTRA:+,$SPEC_EXTRA}"
fi
docker ps --format "{{.Names}}" | grep "^ergo-" | xargs -r docker rm -f >/dev/null
[ -f "$OUT/proxy.pid" ] && kill "$(cat "$OUT/proxy.pid")" 2>/dev/null
PORT=$BASE_PORT "$HERE/serve_recommended.sh" --data-parallel-size "$DP" --tensor-parallel-size "$TP" \
  --data-parallel-size-local "$DP" --data-parallel-multi-port-external-lb "$@" >/dev/null
BACKENDS=$(seq -s, "$BASE_PORT" $((BASE_PORT + DP - 1)))
"$AGENTX/bin/python" "$HERE/sticky_proxy.py" --port "$PORT" --backends "$BACKENDS" > "$OUT/proxy.log" 2>&1 &
echo $! > "$OUT/proxy.pid"
"$HERE/wait_ready.sh" "$NAME" "$PORT" || { kill "$(cat "$OUT/proxy.pid")"; exit 1; }
for p in $(seq "$BASE_PORT" $((BASE_PORT + DP - 1))); do  # every rank up, not just rank 0
  until curl -sf "localhost:$p/health" >/dev/null; do sleep 5; done
done
scrape() { curl -s "localhost:$PORT/metrics" | grep -E "^vllm:(prefix_cache_(queries|hits)_total|spec_decode_num_(accepted_tokens|drafts)_total|kv_cache_usage_perc|prompt_tokens_total|generation_tokens_total|num_preemptions_total)" > "$1"; }
scrape "$OUT/metrics_before.txt"
env HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} "$AGENTX/bin/agentx" profile --url "http://localhost:$PORT" \
  --model Amazon-FMR/Ergo --tokenizer "$DATA/Ergo" --concurrency "$CONC" --benchmark-duration "${DURATION:-1200}" \
  --warmup-requests-per-lane 1 --tokenizer-trust-remote-code --server-metrics "http://localhost:$PORT/metrics" \
  --output-artifact-dir "$OUT/aiperf_artifacts" --public-dataset semianalysis_cc_traces_weka_062126 \
  > "$OUT/benchmark.log" 2>&1
echo "agentx rc=$?"
scrape "$OUT/metrics_after.txt"
kill "$(cat "$OUT/proxy.pid")" 2>/dev/null
python3 "$HERE/agentx_summary.py" "$OUT"
