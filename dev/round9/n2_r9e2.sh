#!/bin/bash
# Precision-compliant reruns: no INT4 QuickReduce (chip-to-chip reductions must be BF16 in, FP32 accumulation)
while ps -eo args | grep -q "^bash /scratch/anluo/ergo-mono/n2_r9f.sh"; do sleep 30; done
cd /scratch/anluo/ergo-repo
export DATA=/scratch/anluo/models RESULTS=/scratch/anluo/ergo-results NAME=ergo-best RUST_FRONTEND=1 \
  AGENTX=/scratch/anluo/agentx-1014 HF_HOME=/scratch/anluo/hf K=6 SYNTH_AL=3.96 MBT=32768
ENVNQ="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1"
DBO="--enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536"
for c in 16 24; do
  echo "=== r9e-tp8-dbo-noqr c$c $(date +%H:%M)"
  IMG=vllm-rocm-ergo:main4 DOCKER_ENV="$ENVNQ" TAG=r9e-tp8-dbo-noqr CONC=$c scripts/agentx_point.sh --prefill-schedule-interval 96 $DBO 2>&1 | tail -2
done
for c in 8 12; do
  echo "=== tp4 pair noqr c$c $(date +%H:%M)"
  IMG=vllm-rocm-ergo:main4 MBT=16384 EXTRA_ENV="-e VLLM_ROCM_ERGO_FUSED_AR_NORM=1" TAG_A=r9e-tp4-noqr CA=$c \
    TAG_B=r9e-tp4-noqr-b CB=$c bash /scratch/anluo/ergo-mono/scripts/tp4_pair-noqr.sh 2>&1 | tail -4
done
docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
echo "=== R9E DONE $(date +%H:%M)"
