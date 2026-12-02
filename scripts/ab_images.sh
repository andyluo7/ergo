#!/bin/bash
# A/B the recommended config across images: InstructCoder decode sweep, then an
# 8K-input prefill probe (TTFT) on the same server. GSM8K unless SKIP_GSM8K.
# usage: IMAGES="imgA=tagA imgB=tagB" scripts/ab_images.sh
HERE=$(cd "$(dirname "$0")" && pwd)
export DATA=${DATA:-/data} RESULTS=${RESULTS:-${DATA:-/data}/ergo-results} NAME=ergo-best
for pair in $IMAGES; do
  img=${pair%%=*}; tag=${pair#*=}
  [ "$img" = "$pair" ] && { echo "IMAGES entries are image=tag" >&2; exit 1; }
  echo "=== $img -> $tag"
  IMG=$img TAG=$tag CONCS="${CONCS:-1 8 64 256}" "$HERE/run_config.sh"
  ISL=8192 OSL=16 MIN_PROMPTS=8 "$HERE/bench.sh" "$tag-prefill8k" 1 4 16 >/dev/null 2>&1
  python3 "$HERE/summarize.py" "$RESULTS/$tag-prefill8k"
done
