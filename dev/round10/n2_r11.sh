#!/bin/bash
# Round 11 (after r10): (4) BF16-query A/B on the FP8-KV layers; (6) main vs base with the prefill throttle off;
# (7) monokernel v2 up to 16 rows. All without INT4 QuickReduce.
while ps -eo args | grep -q "^bash /scratch/anluo/ergo-mono/n2_r10.sh"; do sleep 30; done
cd /scratch/anluo/ergo-repo
export DATA=/scratch/anluo/models RESULTS=/scratch/anluo/ergo-results NAME=ergo-best RUST_FRONTEND=1 \
  AGENTX=/scratch/anluo/agentx-1014 HF_HOME=/scratch/anluo/hf K=6 SYNTH_AL=3.96 MBT=32768
ENVNQ="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1"
DBO="--enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536"
point() { local tag=$1 c=$2 img=$3 psi=$4; shift 4
  echo "=== $tag c$c $(date +%H:%M)"
  IMG=$img DOCKER_ENV="$ENVNQ $XENV" TAG=$tag CONC=$c scripts/agentx_point.sh --prefill-schedule-interval $psi "$@" 2>&1 | tail -1 | cut -c1-260
}
# (4) BF16 queries: GSM8K, then AgentX TP8 c16 with DBO (compare r9e-tp8-dbo-noqr-c16)
docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
IMG=vllm-rocm-ergo:main4-bf16q DOCKER_ENV="$ENVNQ" ADAPTIVE=0 MAX_LEN=65536 MAX_SEQS=64 scripts/serve_recommended.sh >/dev/null
if scripts/wait_ready.sh ergo-best 8000; then
  echo "=== bf16q gsm8k"
  docker run --rm --network host -v $PWD:/w -v /scratch/anluo/hf:/hf -e HF_HOME=/hf --entrypoint python3 vllm-rocm-ergo:main4-bf16q /w/scripts/gsm8k_eval.py --limit 400 --out /tmp/g.jsonl 2>&1 | tail -1
else echo "=== bf16q SERVE FAILED"; docker logs ergo-best 2>&1 | grep -E "Error|rror:" | tail -6 | cut -c1-300; fi
docker rm -f ergo-best >/dev/null 2>&1
point r11-tp8-dbo-noqr-bf16q 16 vllm-rocm-ergo:main4-bf16q 96 $DBO
# (6) prefill throttle off on both images (compare r9-main3-c16 / r9-old-c16 at psi 96)
point r11-main3-psi1 16 vllm-rocm-ergo:main3 1
point r11-old-psi1 16 vllm-rocm-ergo:tp4ar 1
# (7) monokernel v2 up to 16 rows (compare r9b-mono-c8 <= 8 rows and r9b-stock-c8)
XENV="-e VLLM_ERGO_MONO_MAX_ROWS=16" point r11-mono16 8 vllm-rocm-ergo:mono-r9b 96 --monokernel
docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
echo "=== R11 DONE $(date +%H:%M)"
