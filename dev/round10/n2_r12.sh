#!/bin/bash
# Item 8: DP8 + EP8 with fused EP behind a session-affine router (X-data-parallel-rank by conversation hash), AgentX c64
while ps -eo args | grep -q "^bash /scratch/anluo/ergo-mono/n2_r11b.sh"; do sleep 30; done
cd /scratch/anluo/ergo-repo
export DATA=/scratch/anluo/models RESULTS=/scratch/anluo/ergo-results NAME=ergo-best RUST_FRONTEND=1 HF_HOME=/scratch/anluo/hf
export K=6 ADAPTIVE=0 MAX_LEN=1048576 MBT=8192 LAYOUT=dep8 IMG=vllm-rocm-ergo:rtB
export SPEC_EXTRA="\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":3.96"
export DOCKER_ENV="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1"
AG=/scratch/anluo/agentx-1014
for c in 64; do
  OUT=$RESULTS/agentx-r12-dep8-affinity-c$c; mkdir -p $OUT
  docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
  MAX_SEQS=$((c / 8 * 2)) scripts/serve_recommended.sh --prefill-schedule-interval 96 >/dev/null
  scripts/wait_ready.sh ergo-best 8000 || { echo "=== serve failed"; continue; }
  $AG/bin/python /scratch/anluo/ergo-mono/scripts/dp_affinity_proxy.py --listen 8001 --backend http://localhost:8000 --ranks 8 > $OUT/proxy.log 2>&1 &
  PX=$!; sleep 5
  echo "=== r12-dep8-affinity c$c $(date +%H:%M)"
  curl -s localhost:8000/metrics | grep -E "^vllm:prefix_cache_(queries|hits)_total" > $OUT/metrics_before.txt
  env HF_HOME=$HF_HOME $AG/bin/agentx profile --url http://localhost:8001 --model Amazon-FMR/Ergo --tokenizer $DATA/Ergo \
    --concurrency $c --benchmark-duration 1200 --warmup-requests-per-lane 1 --tokenizer-trust-remote-code \
    --server-metrics http://localhost:8000/metrics --output-artifact-dir $OUT/aiperf_artifacts \
    --public-dataset semianalysis_cc_traces_weka_062126 > $OUT/benchmark.log 2>&1
  curl -s localhost:8000/metrics | grep -E "^vllm:prefix_cache_(queries|hits)_total" > $OUT/metrics_after.txt
  curl -s localhost:8001/proxy_stats > $OUT/proxy_stats.json; kill $PX
  python3 scripts/agentx_summary.py $OUT | tail -1 | cut -c1-260; cat $OUT/proxy_stats.json; echo
done
docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
echo "=== R12 DONE $(date +%H:%M)"
