#!/bin/bash
# Node -2: profile one arm (MONO=1|0) at CONCS, golden synthetic AL, random ISL/OSL.
cd /scratch/work/ergo-repo
export DATA=/scratch/work/models IMG=${IMG:-vllm-rocm-ergo:mono} NAME=ergo-best RUST_FRONTEND=1 \
  DOCKER_ENV="-e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16"
export ADAPTIVE=0 SPEC_EXTRA="\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":3.96"
export K=6 MAX_LEN=65536 DATASET=random ISL=${ISL:-4096} OSL=${OSL:-1024} WARM_S=${WARM_S:-20} CONCS=${CONCS:-1 2} \
  PROF_DIR=/scratch/work/models/prof RESULTS=/scratch/work/ergo-results
EXTRA=""; [ "${MONO:-0}" = 1 ] && EXTRA="--monokernel"
TAG=${TAG:?} scripts/prof_run.sh $EXTRA
