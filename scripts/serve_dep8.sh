#!/bin/bash
# Ergo MXFP4 on 8x MI350X/MI355X: attention DP8 + experts EP8 (recipe single_node_dep).
# MAX_SEQS is per DP rank. FUSED_EP=1 runs the routed experts as one comm-fused EP kernel
# (amd-kernels, patch 0005); FUSED_EP_FP8=1 also returns the expert outputs as MXFP8.
NAME=${NAME:-ergo-dep8}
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
  -e VLLM_ROCM_ERGO_FUSED_EP="${FUSED_EP:-0}" \
  -e VLLM_ROCM_ERGO_FUSED_EP_FP8_RETURN="${FUSED_EP_FP8:-0}" \
  --entrypoint vllm "$IMG" serve "$MODEL" --served-model-name Amazon-FMR/Ergo --port "$PORT" \
  --data-parallel-size 8 --enable-expert-parallel \
  --moe-backend "${MOE_BACKEND:-aiter}" \
  --max-model-len "${MAX_LEN:-65536}" --max-num-seqs "${MAX_SEQS:-64}" --max-num-batched-tokens "${MBT:-8192}" \
  --enable-prefix-caching --async-scheduling \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo \
  "$@"
