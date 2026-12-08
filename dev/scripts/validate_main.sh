#!/bin/bash
# Node -2: validate an image built from vLLM main + the split branches (TP8 + EP8, recommended env):
# smoke + GSM8K with real acceptance, then AgentX points with synthetic acceptance (k6, 3.96).
# usage: IMG=vllm-rocm-ergo:main1 TAG=n2-main1 CONCS="16" validate_main.sh
while docker ps --format "{{.Names}}" | grep -q "^ergo-tp4"; do sleep 30; done
cd /scratch/work/ergo-repo
export DATA=/scratch/work/models RESULTS=/scratch/work/ergo-results IMG=${IMG:-vllm-rocm-ergo:main1} NAME=ergo-best \
  RUST_FRONTEND=1 AGENTX=/scratch/work/agentx-1014 HF_HOME=/scratch/work/hf \
  DOCKER_ENV="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16"
TAG=${TAG:-n2-main1}
OUT=$RESULTS/$TAG-gsm8k; mkdir -p "$OUT"
docker ps --format "{{.Names}}" | grep "^ergo-" | xargs -r docker rm -f >/dev/null
K=6 ADAPTIVE=0 MAX_LEN=131072 MAX_SEQS=64 MBT=16384 scripts/serve_recommended.sh >/dev/null
if ! scripts/wait_ready.sh ergo-best 8000; then docker logs ergo-best > "$OUT/server.log" 2>&1; echo "=== SERVE FAILED"; exit 1; fi
docker logs ergo-best 2>&1 | grep -E "KV cache size|Ergo|amd-kernels|ReLU|AITER" | head -20 > "$OUT/startup.txt"
PORT=8000 scripts/smoke.sh > "$OUT/smoke.txt" 2>&1
docker run --rm --network host -v $PWD:/w -v "$OUT":/out -v /scratch/work/hf:/hf -e HF_HOME=/hf --entrypoint python3 "$IMG" \
  /w/scripts/gsm8k_eval.py --out /out/gsm8k.jsonl > "$OUT/gsm8k.log" 2>&1
tail -3 "$OUT/gsm8k.log"
docker logs ergo-best > "$OUT/server.log" 2>&1
docker rm -f ergo-best >/dev/null
for c in ${CONCS:-16}; do
  echo "=== $TAG c$c"
  K=6 SYNTH_AL=3.96 MBT=32768 TAG=$TAG CONC=$c scripts/agentx_point.sh --prefill-schedule-interval 96
done
docker rm -f ergo-best >/dev/null 2>&1
echo "=== DONE"
