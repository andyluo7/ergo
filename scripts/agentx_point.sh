#!/bin/bash
# One AgentX point (SemiAnalysis InferenceX agentic coding replay) against a fresh Ergo server:
# serve with AgentX settings, replay the cc-traces-weka corpus with the agentx-harness client in FAST
# mode (1200 s, one warm-up request per lane), and record vLLM's prefix-cache, KV and spec-decode counters.
# usage: TAG=x CONC=8 [LAYOUT=tep8] [K=8] [SYNTH_AL=4.28] [MAX_LEN=1048576] [MBT=16384] [AGENTX=/path/venv]
#        scripts/agentx_point.sh [extra serve args]
# SYNTH_AL empty: real (block) acceptance; ADAPTIVE=1 keeps adaptive verification (which disables the golden AL
# substitution in InferenceX). SEED sets the client's --random-seed (unset by default, as in InferenceX; the
# session mix was the same across unseeded runs here).
HERE=$(cd "$(dirname "$0")" && pwd)
export DATA=${DATA:-/data} NAME=${NAME:-ergo-best} PORT=${PORT:-8000}
RESULTS=${RESULTS:-$DATA/ergo-results}
AGENTX=${AGENTX:?set AGENTX to the agentx-harness venv}
TAG=${TAG:?}; CONC=${CONC:?}
OUT=$RESULTS/agentx-$TAG-c$CONC; mkdir -p "$OUT"
export MAX_LEN=${MAX_LEN:-1048576} MAX_SEQS=${MAX_SEQS:-$((CONC * 2 > 8 ? CONC * 2 : 8))} MBT=${MBT:-16384}
export ADAPTIVE=${ADAPTIVE:-0}
SEED=${SEED-}
SYNTH_AL=${SYNTH_AL-4.28}
if [ -n "$SYNTH_AL" ]; then
  export SPEC_EXTRA="\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":$SYNTH_AL${SPEC_EXTRA:+,$SPEC_EXTRA}"
fi
docker ps --format "{{.Names}}" | grep "^ergo-" | xargs -r docker rm -f >/dev/null
"$HERE/serve_recommended.sh" "$@" >/dev/null
"$HERE/wait_ready.sh" "$NAME" "$PORT" || exit 1
scrape() { curl -s "localhost:$PORT/metrics" | grep -E "^vllm:(prefix_cache_(queries|hits)_total|spec_decode_num_(accepted_tokens|drafts)_total|kv_cache_usage_perc|prompt_tokens_total|generation_tokens_total|num_preemptions_total)" > "$1"; }
scrape "$OUT/metrics_before.txt"
env HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} "$AGENTX/bin/agentx" profile --url "http://localhost:$PORT" \
  --model Amazon-FMR/Ergo --tokenizer "$DATA/Ergo" --concurrency "$CONC" --benchmark-duration "${DURATION:-1200}" \
  --warmup-requests-per-lane 1 --tokenizer-trust-remote-code --server-metrics "http://localhost:$PORT/metrics" \
  --output-artifact-dir "$OUT/aiperf_artifacts" --public-dataset semianalysis_cc_traces_weka_062126 \
  ${SEED:+--random-seed "$SEED"} > "$OUT/benchmark.log" 2>&1
echo "agentx rc=$?"
scrape "$OUT/metrics_after.txt"
python3 "$HERE/agentx_summary.py" "$OUT"
