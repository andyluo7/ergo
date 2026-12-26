#!/usr/bin/env bash
set -euo pipefail

TAG=${1:?tag}
DUR=${2:-3600}
shift 2

BASE=/media/NVME/var/tmp/andy_luo_3v7/ergo
R17="$BASE/r18"
DATA="$BASE/models"
AGENTX="$BASE/agentx-1014"
HF_HOME="$BASE/hf"
OUT="$R17/results/${TAG}-${DUR}s"
NAME="ergo-r18-bench"
export PATH="$BASE/bin:$PATH"

IMG="${IMG:-localhost/ergo-r18:latest}"
EXTRA_DOCKER="${EXTRA_DOCKER:-}"
FA_CP="${FA_CP:-262144}"
if [ -z "${SPEC_JSON:-}" ]; then
  SPEC_JSON="{\"method\":\"dspark\",\"model\":\"$DATA/Ergo-dspark\",\"num_speculative_tokens\":8,\"attention_backend\":\"TRITON_ATTN\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":4.28}"
fi

rm -rf "$OUT" && mkdir -p "$OUT"
cleanup_container() {
  for cname in $(docker ps -a --format "{{.Names}}" | grep "^ergo-" || true); do
    docker stop -t 60 "$cname" >/dev/null 2>&1 || true
    docker rm -f "$cname" >/dev/null 2>&1 || true
  done
  for _i in $(seq 1 30); do
    docker ps -a --format "{{.Names}}" | grep -q "^ergo-" || break
    sleep 2
  done
}
cleanup_container

echo "=== [$(date -u +%H:%M:%S)] Starting ${TAG} (dur=${DUR}s, conc=${CONC:-64}, img=${IMG}) ==="
echo "EXTRA_ARGS: $*" | tee "$OUT/cmd.txt"
echo "EXTRA_DOCKER: ${EXTRA_DOCKER}" >> "$OUT/cmd.txt"
echo "SPEC_JSON: ${SPEC_JSON}" >> "$OUT/cmd.txt"

docker run -d --name "$NAME" --network host --ipc host --shm-size 64g \
  --device /dev/kfd --device /dev/dri --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -v "$DATA:$DATA" \
  -v "$R17/cache/triton:/root/.triton" \
  -v "$R17/cache/vllm:/root/.cache/vllm" \
  -v "$R17/cache/flydsl:/root/.flydsl" \
  -v "$R17:$R17" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_ROCM_USE_AITER=1 \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE \
  -e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
  -e VLLM_ROCM_AITER_FA_CP_TOKENS_PER_ITER="$FA_CP" \
  -e VLLM_HTTP_TIMEOUT_KEEP_ALIVE=300 \
  -e PYTHONUNBUFFERED=1 \
  ${EXTRA_DOCKER} \
  --entrypoint vllm "$IMG" serve "$DATA/Ergo" \
  --served-model-name Amazon-FMR/Ergo --port 8000 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --moe-backend "${MOE_BACKEND:-aiter}" \
  --attention-backend "${ATTN_BACKEND:-ROCM_AITER_FA}" \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
  --enable-prefix-caching --async-scheduling \
  --max-model-len 1048576 \
  --override-generation-config '{"max_new_tokens": 131072}' \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo \
  --disable-uvicorn-access-log \
  --speculative-config "$SPEC_JSON" \
  "$@" > "$OUT/container_id.txt"

# Wait for server ready (up to 900s)
t0=$(date +%s)
for i in $(seq 1 180); do
  if curl -sf http://localhost:8000/health >/dev/null 2>&1; then
    dt=$(( $(date +%s) - t0 ))
    echo "READY after ${dt}s"
    break
  fi
  if ! docker ps --format "{{.Names}}" | grep -q "^${NAME}$"; then
    echo "CONTAINER EXITED EARLY!"
    docker logs "$NAME" > "$OUT/server.log" 2>&1 || true
    grep -n -C 8 -E "Error:|Exception:|Traceback" "$OUT/server.log" | tail -n 60 || tail -n 80 "$OUT/server.log"
    exit 1
  fi
  sleep 5
done

if ! curl -sf http://localhost:8000/health >/dev/null 2>&1; then
  echo "TIMEOUT waiting for health!"
  docker logs "$NAME" > "$OUT/server.log" 2>&1 || true
  tail -n 80 "$OUT/server.log"
  exit 1
fi

# Warmup ping
curl -sf http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Amazon-FMR/Ergo","messages":[{"role":"user","content":"Hi"}],"max_tokens":4}' >/dev/null

BENCH_RC=0
env HF_HOME="$HF_HOME" "$AGENTX/bin/agentx" profile \
  --url "http://localhost:8000" \
  --model Amazon-FMR/Ergo --tokenizer "$DATA/Ergo" --tokenizer-trust-remote-code \
  --concurrency "${CONC:-64}" --benchmark-duration "$DUR" $( [ "$DUR" -lt 900 ] && echo --unsafe-override ) \
  --server-metrics "http://localhost:8000/metrics" \
  --output-artifact-dir "$OUT/aiperf_artifacts" \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  > "$OUT/benchmark.log" 2>&1 || BENCH_RC=$?

docker logs "$NAME" > "$OUT/server.log" 2>&1 || true
if [ "$BENCH_RC" -ne 0 ]; then
  echo "BENCHMARK EXITED WITH RC=$BENCH_RC (server.log saved to $OUT/server.log)"
  cleanup_container
  exit "$BENCH_RC"
fi

python3 - "$TAG" "$OUT" "${CONC:-64}" <<'PY'
import json, os, sys
tag, out_dir, conc = sys.argv[1], sys.argv[2], int(sys.argv[3])
jp = os.path.join(out_dir, "aiperf_artifacts", "profile_export_aiperf.json")
j = json.load(open(jp))
out_s = j["output_token_throughput"]["avg"]
in_s = j.get("input_token_throughput", {}).get("avg", j["request_throughput"]["avg"] * j["input_sequence_length"]["avg"])
tot_g = (in_s + out_s) / 8.0
out_g = out_s / 8.0
tco_m = tot_g * 3600.0 / 1.50 / 1e6
itl = j["inter_token_latency"]
fr = j.get("full_response_inter_token_latency", itl)
ttft = j["time_to_first_token"]
e2e = j["request_latency"]
ok = j.get("request_count", {}).get("avg", 0)
err = j.get("error_request_count", {}).get("avg", 0)
dur = j.get("benchmark_duration", {}).get("avg", 0)
p90 = 1000.0 / itl["p90"]
fr50 = 1000.0 / fr["p50"]
fr90 = 1000.0 / fr["p90"]

sm_json = os.path.join(out_dir, "aiperf_artifacts", "server_metrics_export.json")
hbm_pct = mc_pct = 0.0
preempts = 0.0
if os.path.exists(sm_json):
    sm = json.load(open(sm_json)).get("metrics", {})
    pq = sm.get("vllm:prefix_cache_queries", {}).get("series", [{}])[0].get("stats", {}).get("total", 0.0)
    ph = sm.get("vllm:prefix_cache_hits", {}).get("series", [{}])[0].get("stats", {}).get("total", 0.0)
    eh = sm.get("vllm:external_prefix_cache_hits", {}).get("series", [{}])[0].get("stats", {}).get("total", 0.0)
    if pq > 0:
        hbm_pct = 100.0 * ph / pq
        mc_pct = 100.0 * eh / pq
    preempts = sm.get("vllm:num_preemptions_total", {}).get("series", [{}])[0].get("stats", {}).get("total", 0.0)

print(f"OFFICIAL_R18 {tag} (c{conc}, {dur:.0f}s): tot/g={tot_g:.1f} | TCO={tco_m:.2f}M | out/g={out_g:.1f} | FR50={fr50:.1f} | FR90={fr90:.2f} | ITL90={p90:.2f} ({itl['p90']:.2f}ms) | TTFT={ttft['p50']:.0f}/{ttft['p90']:.0f}ms | E2E={e2e['p50']/1000:.2f}/{e2e['p90']/1000:.1f}s | KV={hbm_pct+mc_pct:.2f}% (HBM={hbm_pct:.2f}% MC={mc_pct:.2f}%) | ok={ok:.0f} err={err:.0f} pre={preempts:.0f}")
PY

cleanup_container
