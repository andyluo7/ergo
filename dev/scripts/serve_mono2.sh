#!/bin/bash
# Node -2: serve Ergo (recommended config) with or without --monokernel, then GSM8K.
# usage: MONO=1|0 IMG=... TAG=... serve_mono2.sh [extra serve args]
cd /scratch/work/ergo-repo
export DATA=/scratch/work/models RESULTS=/scratch/work/ergo-results IMG=${IMG:-vllm-rocm-ergo:mono} NAME=ergo-best RUST_FRONTEND=1 \
  HF_HOME=/scratch/work/hf \
  DOCKER_ENV="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16 $DOCKER_ENV_EXTRA"
mkdir -p $RESULTS
EXTRA=""; [ "${MONO:-1}" = 1 ] && EXTRA="--monokernel"
docker ps --format "{{.Names}}" | grep "^ergo-" | xargs -r docker rm -f >/dev/null
K=${K:-6} MAX_LEN=${MAX_LEN:-65536} MAX_SEQS=${MAX_SEQS:-64} scripts/serve_recommended.sh $EXTRA "$@" >/dev/null
if scripts/wait_ready.sh ergo-best; then
  docker logs ergo-best 2>&1 | grep -E "Ergo monokernel" | head -3
  if [ "${GSM8K:-1}" = 1 ]; then
    docker run --rm --network host -v "$PWD/scripts:/scripts" -v "$RESULTS:/results" --entrypoint python3 $IMG \
      /scripts/gsm8k_eval.py --concurrency ${GSM_CONC:-64} ${GSM_LIMIT:+--limit $GSM_LIMIT} --out /results/gsm8k_${TAG:-x}.jsonl 2>&1 | grep "^GSM8K"
  fi
else
  docker logs ergo-best 2>&1 | grep -E "Error|error|Traceback" | grep -v -i mooncake | tail -15 | cut -c1-400; exit 1
fi
