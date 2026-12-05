#!/bin/bash
# Serve Ergo on one exclusive 8x MI355X Slurm node (enroot squash of the SGLang
# ROCm image + the Ergo overlay) and run smoke.sh against it.
# usage: SQUASH=<enroot import of lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201> \
#   MODEL_DIR=<Ergo checkpoint> [SGLANG_SRC=<local sglang clone>] \
#   [SERVE_ARGS="--disable-decode-cuda-graph"] scripts/slurm_smoke.sh
# OUT (server.log, smoke.log, job.out) must be on storage the compute node sees.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
SQUASH=${SQUASH:?set SQUASH to the enroot squash file of the SGLang ROCm image}
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the Ergo checkpoint directory}
OUT=${OUT:-$HOME/ergo-logs/sglang_smoke_$(date +%Y%m%d_%H%M%S)}
SERVE_ARGS=${SERVE_ARGS:-}
# Server readiness polls, 10 s apart: loading 626 GB of weights from shared storage is slow.
HEALTH_TRIES=${HEALTH_TRIES:-360}
mkdir -p "$OUT"
[[ -f "$SQUASH" ]] || { echo "squash not found: $SQUASH" >&2; exit 1; }

OUT="$OUT/ergo-overlay.tar" SGLANG_SRC="${SGLANG_SRC:-}" "$HERE/docker/build_overlay.sh"

port=$((20000 + RANDOM % 30000))
cat > "$OUT/job.sh" <<EOF
set -x
OVERLAY=/out/ergo-overlay.tar MODEL=/model PORT=$port bash /ergo/scripts/serve_tep8.sh \\
  --model-loader-extra-config '{"enable_multithread_load": true}' $SERVE_ARGS > /out/server.log 2>&1 &
SERVER=\$!
for i in \$(seq $HEALTH_TRIES); do
  curl -sf http://127.0.0.1:$port/health >/dev/null && break
  kill -0 \$SERVER 2>/dev/null || { echo SERVER_EXITED; tail -40 /out/server.log; exit 1; }
  sleep 10
done
curl -sf http://127.0.0.1:$port/health >/dev/null || { echo SERVER_NOT_READY; exit 1; }
echo "READY after \$((i * 10))s"
PORT=$port bash /ergo/scripts/smoke.sh 2>&1 | tee /out/smoke.log
kill \$SERVER
EOF

sbatch --parsable --partition=compute --nodes=1 --gres=gpu:8 --exclusive --mem=0 \
  --time="${JOB_TIME:-03:00:00}" --job-name=ergo-sglang-smoke ${NODELIST:+--nodelist=$NODELIST} \
  --output="$OUT/job.out" \
  --wrap="srun --container-image=$SQUASH --container-mounts=$MODEL_DIR:/model,$OUT:/out,$HERE:/ergo \
--container-writable --container-remap-root --no-container-entrypoint bash /out/job.sh" \
  | sed 's/^/job: /'
echo "logs: $OUT"
