#!/bin/bash
# Original node: AgentX points. usage: TAG=x CONCS="16 24" [IMG=...] agentx1.sh [extra serve args]
cd /data/work/ergo-934
export DATA=/data RESULTS=/data/work/ergo/results IMG=${IMG:-vllm-rocm-ergo:mono3} NAME=ergo-best \
  RUST_FRONTEND=1 AGENTX=/data/work/agentx/venv HF_HOME=/data/work/hf \
  DOCKER_ENV="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16"
for c in ${CONCS:-16}; do
  echo "=== $TAG c$c"
  K=${K:-6} SYNTH_AL=${SYNTH_AL:-3.96} MBT=${MBT:-32768} TAG=$TAG CONC=$c scripts/agentx_point.sh \
    --prefill-schedule-interval ${PSI:-96} "$@"
done
docker rm -f ergo-best >/dev/null 2>&1
echo "=== DONE"
