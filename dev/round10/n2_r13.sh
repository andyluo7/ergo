#!/bin/bash
# Item 5: precision-compliant AgentX Pareto sweep (no INT4 QuickReduce; DBO at TP8 from c16), image main4
while ps -eo args | grep -q "^bash /scratch/anluo/ergo-mono/n2_r12.sh"; do sleep 30; done
cd /scratch/anluo/ergo-repo
export DATA=/scratch/anluo/models RESULTS=/scratch/anluo/ergo-results NAME=ergo-best RUST_FRONTEND=1 \
  AGENTX=/scratch/anluo/agentx-1014 HF_HOME=/scratch/anluo/hf K=6 SYNTH_AL=3.96
ENVNQ="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1"
DBO="--enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536"
for c in 1 2 4 8 16 24 32 64; do
  X=""; MBT=16384; [ $c -ge 16 ] && X="$DBO"; [ $c -ge 32 ] && MBT=32768
  echo "=== r13-tp8 c$c $(date +%H:%M)"
  IMG=vllm-rocm-ergo:main4 DOCKER_ENV="$ENVNQ" MBT=$MBT TAG=r13-tp8 CONC=$c scripts/agentx_point.sh --prefill-schedule-interval 96 $X 2>&1 | tail -1 | cut -c1-240
done
for p in "6 10" "14 16"; do set -- $p
  echo "=== r13-tp4 c$1 / c$2 $(date +%H:%M)"
  IMG=vllm-rocm-ergo:main4 MBT=16384 EXTRA_ENV="-e VLLM_ROCM_ERGO_FUSED_AR_NORM=1" TAG_A=r13-tp4 CA=$1 TAG_B=r13-tp4 CB=$2 \
    bash /scratch/anluo/ergo-mono/scripts/tp4_pair2.sh 2>&1 | grep agentx-r13 | cut -c1-200
done
docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
echo "=== R13 DONE $(date +%H:%M)"
