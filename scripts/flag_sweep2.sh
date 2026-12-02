#!/bin/bash
# Second round: adaptive verification needs a backend that replays varlen decode
# graphs (ROCM_AITER_UNIFIED_ATTN, TRITON_ATTN; not ROCM_AITER_FA); FP8 draft KV.
HERE=$(cd "$(dirname "$0")" && pwd)
export MAX_SEQS=${MAX_SEQS:-256} SKIP_GSM8K=1 CONCS=${CONCS:-1 8 64 256}
# Adaptive verification only where an experiment passes it in SPEC_EXTRA.
export ADAPTIVE=0
SCHED="\"num_speculative_tokens_per_batch_size\":[[1,4,8],[5,48,6],[49,1024,4]]"
run() { echo "=== $1"; TAG=$1 "$HERE/run_config.sh" "${@:2}" 2>&1 | grep -v -E "  moe |CONTENT|TOOL"; }
for e in ${EXPS:-E5 E6 E7 E8 E9 E10}; do
  case $e in
    E5) ATTN=ROCM_AITER_UNIFIED_ATTN K=6 run tep8-rec-unified-k6 ;;
    E6) ATTN=ROCM_AITER_UNIFIED_ATTN K=8 SPEC_EXTRA="\"enable_adaptive_verification\":true" run tep8-rec-unified-k8-adaptive ;;
    E7) ATTN=ROCM_AITER_UNIFIED_ATTN K=8 SPEC_EXTRA="\"enable_adaptive_verification\":true,$SCHED" run tep8-rec-unified-k8-adaptive-sched ;;
    E8) IMG=vllm-rocm-ergo:aiter-fp8draft K=6 SPEC_EXTRA="\"kv_cache_dtype_skip_layers\":[]" run tep8-rec-k6-fp8draft ;;
    E9) K=6 run tep8-rec-k6-sp-agrs --all2all-backend allgather_reducescatter ;;
    E10) K=6 run tep8-rec-k6-sp-mori --all2all-backend mori ;;
  esac
done
