#!/bin/bash
# Two independent TP4 + EP4 AgentX points on one node (GPUs 0-3 and 4-7), each a fresh server with its own
# client: TAG_A/CA/EXTRA_A and TAG_B/CB/EXTRA_B. Per-GPU throughput = total / 4.
# usage: TAG_A=x CA=8 TAG_B=y CB=16 [EXTRA_A=...] [EXTRA_B=...] [IMG=...] tp4_pair.sh
cd ${REPO:-/scratch/work/ergo-repo}
export DATA=${DATA:-/scratch/work/models} RESULTS=${RESULTS:-/scratch/work/ergo-results} IMG=${IMG:-vllm-rocm-ergo:mono4} \
  RUST_FRONTEND=1 TP=4 AGENTX=${AGENTX:-/scratch/work/agentx-1014} HF_HOME=${HF_HOME:-/scratch/work/hf} \
  DOCKER_ENV="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16 ${EXTRA_ENV}"
export MAX_LEN=1048576 ADAPTIVE=0 K=${K:-6} MBT=${MBT:-16384}
export SPEC_EXTRA="\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":${SYNTH_AL:-3.96}"
docker ps --format "{{.Names}}" | grep "^ergo-" | xargs -r docker rm -f >/dev/null
for h in a b; do
  if [ $h = a ]; then C=$CA; G=0,1,2,3; P=8000; X=$EXTRA_A; else C=$CB; G=4,5,6,7; P=8001; X=$EXTRA_B; fi
  [ -z "$C" ] && continue
  MAX_SEQS=$((C * 2 > 8 ? C * 2 : 8)) NAME=ergo-tp4$h GPUS=$G PORT=$P scripts/serve_recommended.sh \
    --prefill-schedule-interval ${PSI:-96} $X >/dev/null
done
scrape() { curl -s "localhost:$1/metrics" | grep -E "^vllm:(prefix_cache_(queries|hits)_total|spec_decode_num_(accepted_tokens|drafts)_total|kv_cache_usage_perc|prompt_tokens_total|generation_tokens_total|num_preemptions_total)" > "$2"; }
for h in a b; do
  if [ $h = a ]; then C=$CA; P=8000; T=$TAG_A; else C=$CB; P=8001; T=$TAG_B; fi
  [ -z "$C" ] && continue
  (
    scripts/wait_ready.sh ergo-tp4$h $P || exit 1
    OUT=$RESULTS/agentx-$T-c$C; mkdir -p "$OUT"
    docker logs ergo-tp4$h 2>&1 | grep -E "KV cache size|Maximum concurrency|num_gpu_blocks|Available KV" > "$OUT/kv.txt"
    scrape $P "$OUT/metrics_before.txt"
    env HF_HOME=$HF_HOME "$AGENTX/bin/agentx" profile --url "http://localhost:$P" \
      --model Amazon-FMR/Ergo --tokenizer "$DATA/Ergo" --concurrency "$C" --benchmark-duration "${DURATION:-1200}" \
      --warmup-requests-per-lane 1 --tokenizer-trust-remote-code --server-metrics "http://localhost:$P/metrics" \
      --output-artifact-dir "$OUT/aiperf_artifacts" --public-dataset semianalysis_cc_traces_weka_062126 \
      > "$OUT/benchmark.log" 2>&1
    scrape $P "$OUT/metrics_after.txt"
    python3 scripts/agentx_summary.py "$OUT"
  ) &
done
wait
docker ps --format "{{.Names}}" | grep "^ergo-tp4" | xargs -r docker rm -f >/dev/null
echo "=== DONE"
