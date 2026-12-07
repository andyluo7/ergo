#!/bin/bash
# One AgentX point on 8x B200 with SGLang's Ergo image (cookbook Balanced MegaMoE or Low Latency + DSpark + FP8 KV),
# golden acceptance length injected the InferenceX way (SGLANG_SIMULATE_ACC_*).
# usage: TAG=x CONC=16 [MODE=balanced|lowlat] [BLOCK=8] [AL=4.28] [MRR=] [PDI=] [HICACHE=] ./b200_sglang_point.sh
set -u
TAG=${TAG:?}; CONC=${CONC:?}; MODE=${MODE:-balanced}; BLOCK=${BLOCK:-8}; AL=${AL-4.28}
OUT=$HOME/results/agentx-$TAG-c$CONC; mkdir -p "$OUT"
NAME=sgl-ergo; PORT=30000
# AL= (empty): real acceptance
SIM=""; [ -n "$AL" ] && SIM="-e SGLANG_SIMULATE_ACC_LEN=$AL -e SGLANG_SIMULATE_ACC_METHOD=match-expected -e SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token"
docker rm -f $NAME >/dev/null 2>&1
if [ "$MODE" = lowlat ]; then MOE="--moe-runner-backend flashinfer_mxfp4 --moe-a2a-backend none"; else MOE="--moe-a2a-backend megamoe"; fi
EXTRA=""
[ -n "${MRR:-}" ] && EXTRA="$EXTRA --max-running-requests $MRR"
[ -n "${PDI:-}" ] && EXTRA="$EXTRA --prefill-decode-interval $PDI --prefill-decode-interval-min-bs 8"
[ -n "${HICACHE:-}" ] && EXTRA="$EXTRA --enable-hierarchical-cache --hicache-size $HICACHE --hicache-io-backend kernel --hicache-mem-layout page_first --hicache-write-policy write_through"
docker run -d --name $NAME --gpus all --network host --ipc host --shm-size 64g -v $HOME/models:/models \
  -e SGLANG_ERGO_FUSE_QK_NORM=1 -e SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV=1 -e SGLANG_ERGO_FUSE_ROUTE_PAD_MASK=1 \
  -e SGLANG_DSPARK_OVERLAP_COMMIT_PROJ=1 -e SGLANG_ERGO_MEGAMOE_IMPL=deepgemm \
  $SIM \
  --entrypoint sglang lmsysorg/sglang:ergo serve --model-path /models/Ergo --served-model-name Amazon-FMR/Ergo \
  --tp-size 8 --ep-size 8 $MOE --enable-shared-experts-attn-tp --enable-fp32-lm-head \
  --mem-fraction-static 0.85 --swa-full-tokens-ratio 0.03 --kv-cache-dtype fp8_e4m3 \
  --attention-backend trtllm_mha --speculative-algorithm DSPARK --speculative-draft-model-path /models/Ergo-dspark \
  --speculative-dspark-block-size $BLOCK --enable-metrics --host 0.0.0.0 --port $PORT $EXTRA > /dev/null
for i in $(seq 360); do
  docker ps --filter "name=^$NAME$" --format x | grep -q x || { echo "SERVER EXITED"; docker logs $NAME 2>&1 | tail -20; exit 1; }
  curl -sf localhost:$PORT/health >/dev/null && break; sleep 10
done
echo "ready after $((i * 10))s"
docker logs $NAME > "$OUT/server_start.log" 2>&1
env HF_HOME=$HOME/hf $HOME/agentx/venv/bin/agentx profile --url http://localhost:$PORT --model Amazon-FMR/Ergo \
  --tokenizer $HOME/models/Ergo --concurrency "$CONC" --benchmark-duration "${DURATION:-1200}" \
  --warmup-requests-per-lane 1 --tokenizer-trust-remote-code --server-metrics http://localhost:$PORT/metrics \
  --output-artifact-dir "$OUT/aiperf_artifacts" --public-dataset semianalysis_cc_traces_weka_062126 > "$OUT/benchmark.log" 2>&1
echo "agentx rc=$?"
docker logs $NAME > "$OUT/server.log" 2>&1
python3 - "$OUT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1] + "/aiperf_artifacts/profile_export_aiperf.json"))
g = lambda k, s="avg": (d.get(k) or {}).get(s)
print(f"{sys.argv[1].split('/')[-1]:34s} total/GPU={g('total_token_throughput')/8:.0f} out={g('output_token_throughput'):.0f} "
      f"P90intvty={1000/g('full_response_inter_token_latency','p90'):.1f} p50intvty={g('output_token_throughput_per_user','p50'):.0f} "
      f"TTFT p50/p90={g('time_to_first_token','p50'):.0f}/{g('time_to_first_token','p90'):.0f} req={g('request_count'):.0f} "
      f"err={g('request_error_rate'):.1f}%")
PY
