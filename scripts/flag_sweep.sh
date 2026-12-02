#!/bin/bash
# Spec-decode / sampling flag experiments on the recommended config (InstructCoder only).
HERE=$(cd "$(dirname "$0")" && pwd)
export MAX_SEQS=${MAX_SEQS:-256} SKIP_GSM8K=1 CONCS=${CONCS:-1 8 64 256}
# Measured on ROCM_AITER_FA without adaptive verification unless an experiment sets it.
export ATTN=${ATTN:-ROCM_AITER_FA} ADAPTIVE=0
SCHED="\"num_speculative_tokens_per_batch_size\":[[1,4,8],[5,48,6],[49,1024,4]]"
run() { echo "=== $1"; TAG=$1 "$HERE/run_config.sh" "${@:2}" 2>&1 | grep -v -E "attention |  moe |CONTENT|TOOL"; }
for e in ${EXPS:-E1 E2 E3 E4}; do
  case $e in
    E1) K=8 SPEC_EXTRA="\"enable_adaptive_verification\":true" run tep8-rec-k8-adaptive ;;
    E2) K=8 SPEC_EXTRA="$SCHED" run tep8-rec-k8-sched ;;
    E3) K=8 SPEC_EXTRA="\"enable_adaptive_verification\":true,$SCHED" run tep8-rec-k8-adaptive-sched ;;
    E4) K=6 run tep8-rec-k6-bss --enable-batch-sharded-sampling ;;
  esac
done
