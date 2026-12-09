#!/bin/bash
# Item 7 serving on node -2 (node -1 is taken by another job): monokernel with front v2 + KV insert
while pgrep -f "n2_r9b.sh|n2_r9c.sh" >/dev/null; do sleep 30; done
SP=/usr/local/lib/python3.14/dist-packages
rm -rf /tmp/monoimg && mkdir -p /tmp/monoimg/src && cd /tmp/monoimg && tar -xzf /scratch/anluo/ergo-mono/ergo-mono-src.tgz -C src
mkdir -p vllm/models && cp -r src/vllm/models/ergo vllm/models/
printf 'FROM vllm-rocm-ergo:tp4ar\nCOPY vllm /tmp/ov\nRUN SP=%s && cp -r /tmp/ov/. $SP/vllm/ && rm -rf /tmp/ov && find $SP/vllm -name __pycache__ -prune -exec rm -rf {} +\n' $SP > Dockerfile
docker build -q -t vllm-rocm-ergo:mono-r9b . | tail -1
cd /scratch/anluo/ergo-repo
export DATA=/scratch/anluo/models RESULTS=/scratch/anluo/ergo-results NAME=ergo-best RUST_FRONTEND=1 AGENTX=/scratch/anluo/agentx-1014 HF_HOME=/scratch/anluo/hf
ENVSW="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16"
IMG=vllm-rocm-ergo:mono-r9b
docker rm -f ergo-best >/dev/null 2>&1
IMG=$IMG DOCKER_ENV="$ENVSW" ADAPTIVE=0 K=6 MAX_LEN=65536 MAX_SEQS=64 scripts/serve_recommended.sh --monokernel >/dev/null
if scripts/wait_ready.sh ergo-best 8000; then
  docker logs ergo-best 2>&1 | grep -E "Ergo monokernel" | head -2 | cut -c1-200
  echo "=== mono-r9b gsm8k"
  docker run --rm --network host -v $PWD:/w -v /scratch/anluo/hf:/hf -e HF_HOME=/hf --entrypoint python3 $IMG /w/scripts/gsm8k_eval.py --limit 400 --out /tmp/g.jsonl 2>&1 | tail -1
else echo "=== mono-r9b SERVE FAILED"; docker logs ergo-best 2>&1 | grep -E "Error|Traceback" | tail -8 | cut -c1-300; fi
docker rm -f ergo-best >/dev/null 2>&1
export SPEC_EXTRA="\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":3.96"
for arm in mono mono-nokv stock; do
  EXTRA="--monokernel"; X=""
  [ $arm = stock ] && EXTRA=""; [ $arm = mono-nokv ] && X="-e VLLM_ERGO_MONO_KV=0"
  IMG=$IMG DOCKER_ENV="$ENVSW $X" ADAPTIVE=0 K=6 MAX_LEN=65536 MAX_SEQS=64 scripts/serve_recommended.sh $EXTRA >/dev/null
  scripts/wait_ready.sh ergo-best 8000 || { echo "=== $arm SERVE FAILED"; continue; }
  echo "=== speed $arm"
  DATASET=random ISL=4096 OSL=1024 MIN_PROMPTS=6 NAME=ergo-best scripts/bench.sh r9b-$arm 1 2 4 | grep -E "Output token|TPOT"
  docker rm -f ergo-best >/dev/null
done
unset SPEC_EXTRA
for c in 4 8; do
  for arm in mono stock; do
    EXTRA=""; [ $arm = mono ] && EXTRA="--monokernel"
    echo "=== r9b-$arm c$c $(date +%H:%M)"
    IMG=$IMG DOCKER_ENV="$ENVSW" K=6 SYNTH_AL=3.96 MBT=32768 TAG=r9b-$arm CONC=$c scripts/agentx_point.sh --prefill-schedule-interval 96 $EXTRA 2>&1 | tail -2
  done
done
docker rm -f ergo-best >/dev/null 2>&1
echo "=== R9D DONE $(date +%H:%M)"
