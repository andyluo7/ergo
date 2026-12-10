#!/bin/bash
# Item 7: monokernel v2 up to 16 rows at c4 and c16 (image mono-r9b, compliant env; compare stock on the same image)
while ps -eo args | grep -q "^bash /scratch/anluo/ergo-mono/n2_r14.sh"; do sleep 30; done
cd /scratch/anluo/ergo-repo
export DATA=/scratch/anluo/models RESULTS=/scratch/anluo/ergo-results NAME=ergo-best RUST_FRONTEND=1 \
  AGENTX=/scratch/anluo/agentx-1014 HF_HOME=/scratch/anluo/hf K=6 SYNTH_AL=3.96 MBT=32768
ENVNQ="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ERGO_MONO_MAX_ROWS=16"
for c in 4 16; do
  for arm in mono16 stock; do X=""; [ $arm = mono16 ] && X="--monokernel"
    echo "=== r15-$arm c$c $(date +%H:%M)"
    IMG=vllm-rocm-ergo:mono-r9b DOCKER_ENV="$ENVNQ" TAG=r15-$arm CONC=$c scripts/agentx_point.sh --prefill-schedule-interval 96 $X 2>&1 | tail -1 | cut -c1-240
  done
done
docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
echo "=== R15 DONE $(date +%H:%M)"
