#!/bin/bash
# Node -2: AgentX points. usage: TAG=x CONCS="16 24 32" [MONO=0|1] agentx2.sh [extra serve args]
cd /scratch/work/ergo-repo
export DATA=/scratch/work/models RESULTS=/scratch/work/ergo-results IMG=${IMG:-vllm-rocm-ergo:mono} NAME=ergo-best \
  RUST_FRONTEND=1 AGENTX=/scratch/work/agentx-1014 HF_HOME=/scratch/work/hf \
  DOCKER_ENV="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16"
EXTRA=""; [ "${MONO:-0}" = 1 ] && EXTRA="--monokernel"
for c in ${CONCS:-16}; do
  echo "=== $TAG c$c"
  K=${K:-6} SYNTH_AL=${SYNTH_AL:-3.96} MBT=${MBT:-32768} TAG=$TAG CONC=$c scripts/agentx_point.sh \
    --prefill-schedule-interval ${PSI:-96} $EXTRA "$@"
done
docker rm -f ergo-best >/dev/null 2>&1
echo "=== DONE"
