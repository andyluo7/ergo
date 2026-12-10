#!/bin/bash
# Item 5: the c64 point (the DBO run lost its server during warm-up); keep the server log, then without DBO
while ps -eo args | grep -q "^bash /scratch/anluo/ergo-mono/n2_r15.sh"; do sleep 30; done
cd /scratch/anluo/ergo-repo
export DATA=/scratch/anluo/models RESULTS=/scratch/anluo/ergo-results NAME=ergo-best RUST_FRONTEND=1 \
  AGENTX=/scratch/anluo/agentx-1014 HF_HOME=/scratch/anluo/hf K=6 SYNTH_AL=3.96 MBT=32768
ENVNQ="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1"
DBO="--enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536"
for arm in dbo nodbo; do X=""; [ $arm = dbo ] && X="$DBO"
  echo "=== r16-tp8-$arm c64 $(date +%H:%M)"
  ( while sleep 20; do docker logs ergo-best > /scratch/anluo/ergo-mono/r16-$arm-server.log 2>&1 || break; done ) &
  LP=$!
  IMG=vllm-rocm-ergo:main4 DOCKER_ENV="$ENVNQ" TAG=r16-tp8-$arm CONC=64 scripts/agentx_point.sh --prefill-schedule-interval 96 $X 2>&1 | tail -1 | cut -c1-240
  kill $LP 2>/dev/null
  grep -E "Error|rror:|Traceback|out of memory|Fault" /scratch/anluo/ergo-mono/r16-$arm-server.log | head -5 | cut -c1-250
done
docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
echo "=== R16 DONE $(date +%H:%M)"
