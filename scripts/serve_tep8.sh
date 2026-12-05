#!/bin/bash
# Ergo MXFP4 on 8x MI350X/MI355X: attention TP8 + experts EP8.
# Ergo cannot shard experts by TP (per-expert output RMSNorm before the top-k
# sum), so --enable-expert-parallel is required with TP8.
# MOE_BACKEND=emulation reproduces the slow default path for comparison.
NAME=${NAME:-ergo-tep8}
IMG=${IMG:-vllm-rocm-ergo:aiter}
DATA=${DATA:-/data}
MODEL=${MODEL:-$DATA/Ergo}
PORT=${PORT:-8000}
docker rm -f "$NAME" 2>/dev/null
docker run -d --name "$NAME" --network host --ipc host --shm-size 64g \
  --device /dev/kfd --device /dev/dri --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -v "$DATA:$DATA" -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e VLLM_ROCM_USE_AITER=1 \
  -e VLLM_USE_RUST_FRONTEND="${RUST_FRONTEND:-0}" \
  ${DOCKER_ENV} \
  --entrypoint vllm "$IMG" serve "$MODEL" --served-model-name Amazon-FMR/Ergo --port "$PORT" \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --moe-backend "${MOE_BACKEND:-aiter}" \
  --max-model-len "${MAX_LEN:-65536}" --max-num-seqs "${MAX_SEQS:-64}" --max-num-batched-tokens "${MBT:-8192}" \
  --enable-prefix-caching --async-scheduling \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo \
  "$@"
