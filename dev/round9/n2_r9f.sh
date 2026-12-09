#!/bin/bash
# Item 3: profile under the AgentX replay itself (TP8 c16), main3 vs the round-7 base, 3 s window 10 min in
while pgrep -f "n2_r9d.sh|n2_r9e.sh" >/dev/null; do sleep 30; done
cd /scratch/anluo/ergo-repo
export DATA=/scratch/anluo/models RESULTS=/scratch/anluo/ergo-results NAME=ergo-best RUST_FRONTEND=1 HF_HOME=/scratch/anluo/hf
export K=6 ADAPTIVE=0 MAX_LEN=1048576 MAX_SEQS=32 MBT=32768
export SPEC_EXTRA="\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":3.96"
ENVSW="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16"
for img in main3 tp4ar; do
  OUT=/scratch/anluo/models/prof/r9f-$img; rm -rf $OUT; mkdir -p $OUT
  docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
  IMG=vllm-rocm-ergo:$img DOCKER_ENV="$ENVSW" scripts/serve_recommended.sh --prefill-schedule-interval 96 \
    --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$OUT/raw\",\"torch_profiler_with_stack\":false}" >/dev/null
  scripts/wait_ready.sh ergo-best 8000 || continue
  env HF_HOME=$HF_HOME /scratch/anluo/agentx-1014/bin/agentx profile --url http://localhost:8000 --model Amazon-FMR/Ergo \
    --tokenizer $DATA/Ergo --concurrency 16 --benchmark-duration 900 --warmup-requests-per-lane 1 --tokenizer-trust-remote-code \
    --output-artifact-dir $OUT/aiperf --public-dataset semianalysis_cc_traces_weka_062126 > $OUT/agentx.log 2>&1 &
  sleep 600
  curl -sf -X POST localhost:8000/start_profile >/dev/null; sleep 3; curl -sf -X POST localhost:8000/stop_profile >/dev/null
  wait
  t=$(ls -S $OUT/raw/*rank0*.pt.trace.json.gz 2>/dev/null | head -1)
  echo "=== $img $t"
  [ -n "$t" ] && python3 /scratch/anluo/ergo-mono/scripts/step_overlap.py $t && python3 /scratch/anluo/ergo-mono/scripts/gap_analysis.py $t 100 | head -12
  python3 /tmp/p90.py $OUT/aiperf 2>/dev/null | sed "s#^#$img #"
done
docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
echo "=== R9F DONE"
