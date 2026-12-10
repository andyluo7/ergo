#!/bin/bash
# Item 6: retune the prefill throttle for main (compliant, TP8 + EP8 c16 with DBO; psi 96 is r13-tp8 c16)
while ps -eo args | grep -q "^bash /scratch/anluo/ergo-mono/n2_r13.sh"; do sleep 30; done
cd /scratch/anluo/ergo-repo
export DATA=/scratch/anluo/models RESULTS=/scratch/anluo/ergo-results NAME=ergo-best RUST_FRONTEND=1 \
  AGENTX=/scratch/anluo/agentx-1014 HF_HOME=/scratch/anluo/hf K=6 SYNTH_AL=3.96 MBT=16384
ENVNQ="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1"
DBO="--enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536"
for psi in 64 128 192; do
  echo "=== r14-tp8-psi$psi c16 $(date +%H:%M)"
  IMG=vllm-rocm-ergo:main4 DOCKER_ENV="$ENVNQ" TAG=r14-tp8-psi$psi CONC=16 scripts/agentx_point.sh --prefill-schedule-interval $psi $DBO 2>&1 | tail -1 | cut -c1-240
done
docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
echo "=== R14 DONE $(date +%H:%M)"
