#!/bin/bash
# Ergo MXFP4 on 8x MI355X with SGLang, run inside the SGLang ROCm container:
# attention TP8 + experts EP8 with all-reduce EP (each rank runs its 32 experts on
# every token; one all-reduce combines them) and the MoE on AITER.
# Ergo cannot shard experts by TP (per-expert output RMSNorm before the top-k
# sum), so --ep-size must equal --tp-size.
# OVERLAY=<tar from docker/build_overlay.sh> is extracted over the image's SGLang
# first; leave it unset on an image that already carries Ergo.
# Extra arguments go to sglang.launch_server.
set -euo pipefail
MODEL=${MODEL:-/data/Ergo}
PORT=${PORT:-30000}
if [ -n "${OVERLAY:-}" ]; then
  tar -xf "$OVERLAY" -C /sgl-workspace/sglang
  find /sgl-workspace/sglang/python/sglang -name __pycache__ -prune -exec rm -rf {} +
fi
export SGLANG_USE_AITER=1
exec python3 -m sglang.launch_server --model-path "$MODEL" --served-model-name Amazon-FMR/Ergo \
  --host 0.0.0.0 --port "$PORT" \
  --tp-size 8 --ep-size 8 --moe-a2a-backend none --moe-runner-backend aiter \
  --attention-backend "${ATTN_BACKEND:-triton}" \
  --enable-shared-experts-attn-tp --enable-fp32-lm-head \
  --context-length "${MAX_LEN:-65536}" --mem-fraction-static "${MEM_FRACTION:-0.85}" \
  --max-running-requests "${MAX_SEQS:-64}" --swa-full-tokens-ratio 0.03 \
  --disable-prefill-cuda-graph --watchdog-timeout 3600 \
  "$@"
