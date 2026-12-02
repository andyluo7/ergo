#!/bin/bash
# Recommended Ergo config on 8x MI350X: AITER MXFP4 experts on EP8, ROCM_AITER_UNIFIED_ATTN
# attention, FP8 KV on the 16 global-attention layers (the sliding-window layers stay bf16),
# DSpark speculative decoding (k=8, adaptive verification) with the draft on TRITON_ATTN.
# LAYOUT = tep8 (TP8 attention, default) or dep8 (DP8 attention; MAX_SEQS is then per rank).
# K = draft tokens (8). ADAPTIVE=0 turns adaptive verification off; it needs an attention
# backend that replays varlen decode graphs, so it is off for ROCM_AITER_FA.
# SPEC_EXTRA = extra speculative-config JSON members.
# Other env and extra args as in serve_tep8.sh / serve_dep8.sh.
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=${DATA:-/data}
DRAFT=${DRAFT:-$DATA/Ergo-dspark}
LAYOUT=${LAYOUT:-tep8}
ATTN=${ATTN:-ROCM_AITER_UNIFIED_ATTN}
export NAME=${NAME:-ergo-best}
EXTRA=$SPEC_EXTRA
if [ "${ADAPTIVE:-1}" = 1 ] && [ "$ATTN" != ROCM_AITER_FA ]; then
  EXTRA="\"enable_adaptive_verification\":true${EXTRA:+,$EXTRA}"
fi
SPEC="{\"method\":\"dspark\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":${K:-8},\
\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\
\"attention_backend\":\"${DRAFT_ATTN:-TRITON_ATTN}\"${EXTRA:+,$EXTRA}}"
"$HERE/serve_$LAYOUT.sh" \
  --attention-backend "$ATTN" \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
  --speculative-config "$SPEC" \
  "$@"
