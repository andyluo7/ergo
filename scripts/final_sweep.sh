#!/bin/bash
# Third round on the recommended defaults (ROCM_AITER_UNIFIED_ATTN, k=8,
# adaptive verification): the candidate end to end, sequence-parallel MoE on
# TP4 x DP2 x EP8, and long-context decode with DSpark per attention backend.
# usage: IMG=vllm-rocm-ergo:aiter-w4a8 [EXPS="F1 F2 F3"] scripts/final_sweep.sh
HERE=$(cd "$(dirname "$0")" && pwd)
export DATA=${DATA:-/data} RESULTS=${RESULTS:-${DATA:-/data}/ergo-results} NAME=ergo-best
export IMG=${IMG:-vllm-rocm-ergo:aiter}
for e in ${EXPS:-F1 F2 F3}; do
  case $e in
    F1)  # candidate: sweep to 256, 8K prefill probe, GSM8K
      MAX_SEQS=256 IMAGES="$IMG=tep8-final" "$HERE/ab_images.sh" ;;
    F2)  # sequence-parallel MoE needs TP > 1 and DP > 1: TP4 x DP2 x EP8
      for a2a in allgather_reducescatter mori; do
        MAX_SEQS=128 SKIP_GSM8K=1 TAG=tp4dp2-sp-$a2a "$HERE/run_config.sh" \
          --tensor-parallel-size 4 --data-parallel-size 2 --all2all-backend $a2a
      done ;;
    F3)  # long-context decode with DSpark, per target attention backend
      for attn in ROCM_AITER_UNIFIED_ATTN ROCM_AITER_FA; do
        docker ps --format "{{.Names}}" | grep "^ergo-" | xargs -r docker rm -f >/dev/null
        ATTN=$attn MAX_SEQS=256 "$HERE/serve_recommended.sh" >/dev/null
        "$HERE/wait_ready.sh" "$NAME" || continue
        ISL=16384 OSL=256 MIN_PROMPTS=4 "$HERE/bench.sh" "longctx16k-$attn" 1 8 >/dev/null 2>&1
        python3 "$HERE/summarize.py" "$RESULTS/longctx16k-$attn"
      done ;;
  esac
done
