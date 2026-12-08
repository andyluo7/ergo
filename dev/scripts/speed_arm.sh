#!/bin/bash
# Node -2: one arm of the decode-speed A/B: serve (MONO=1|0, golden synthetic AL), then
# `vllm bench serve` random ISL/OSL at CONCS; prints TPOT and throughput.
# usage: MONO=1 TAG=x [CONCS="1 2"] [ISL=4096] [OSL=1024] speed_arm.sh
cd /scratch/work/ergo-repo
export DATA=/scratch/work/models RESULTS=/scratch/work/ergo-results IMG=${IMG:-vllm-rocm-ergo:mono} NAME=ergo-best RUST_FRONTEND=1 \
  DOCKER_ENV="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16"
EXTRA=""; [ "${MONO:-1}" = 1 ] && EXTRA="--monokernel"
docker ps --format "{{.Names}}" | grep "^ergo-" | xargs -r docker rm -f >/dev/null
export ADAPTIVE=0 SPEC_EXTRA="\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":${SYNTH_AL:-3.96}"
K=${K:-6} MAX_LEN=${MAX_LEN:-65536} MAX_SEQS=${MAX_SEQS:-64} scripts/serve_recommended.sh $EXTRA >/dev/null
scripts/wait_ready.sh ergo-best || { docker logs ergo-best 2>&1 | grep -E "Error|Traceback" | grep -v -i mooncake | tail -10; exit 1; }
docker logs ergo-best 2>&1 | grep -E "Ergo monokernel: [0-9]" | head -1
DATASET=random ISL=${ISL:-4096} OSL=${OSL:-1024} MIN_PROMPTS=${MIN_PROMPTS:-6} NAME=ergo-best scripts/bench.sh speed-$TAG ${CONCS:-1 2}
