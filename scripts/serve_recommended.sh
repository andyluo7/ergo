#!/bin/bash
# Recommended Ergo config on 8x MI350X: AITER MXFP4 experts on EP8, ROCM_AITER_FA attention,
# FP8 KV on the 16 global-attention layers (the sliding-window layers stay bf16), DSpark
# speculative decoding with the draft on TRITON_ATTN.
# LAYOUT = tep8 (TP8 attention, default) or dep8 (DP8 attention; MAX_SEQS is then per rank).
# K = draft tokens: 6 balanced (default), 8 for mostly single users, 4 above 64 concurrent.
# Other env and extra args as in serve_tep8.sh / serve_dep8.sh.
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=${DATA:-/data}
DRAFT=${DRAFT:-$DATA/Ergo-dspark}
LAYOUT=${LAYOUT:-tep8}
export NAME=${NAME:-ergo-best}
SPEC="{\"method\":\"dspark\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":${K:-6},\
\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\
\"attention_backend\":\"${DRAFT_ATTN:-TRITON_ATTN}\"}"
"$HERE/serve_$LAYOUT.sh" \
  --attention-backend "${ATTN:-ROCM_AITER_FA}" \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
  --speculative-config "$SPEC" \
  "$@"
