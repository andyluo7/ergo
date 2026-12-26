#!/usr/bin/env bash
set -euo pipefail

BASE=/media/NVME/var/tmp/andy_luo_3v7/ergo
R18="$BASE/r18"
OPT="$BASE/c64_opt"
WORK="$BASE/p2_mooncake"
DATA="$BASE/models"
IMG="localhost/ergo-r18:latest"
OUT="$R18/results/gsm8k-gates"
export PATH="$BASE/bin:$PATH"
rm -rf "$OUT" && mkdir -p "$OUT"

SPEC_REAL="{\"method\":\"dspark\",\"model\":\"$DATA/Ergo-dspark\",\"num_speculative_tokens\":6,\"attention_backend\":\"TRITON_ATTN\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\"}"
KC_LOW='{"ring_expert_copies":8,"amd_kernels":{"ergo_prefill_fp8kv_max_query_len":8192,"ergo_attn_proj_dual_weights":true,"ergo_replicated_vocab_table":true,"ergo_fused_ep_prefill":true,"ergo_fused_ep_shared_mxfp8":true,"ergo_draft_context_full_weights":true,"ergo_relu2_row_skip":true}}'
KC_HIGH='{"amd_kernels":{"ergo_prefill_fp8kv_max_query_len":8192,"ergo_attn_proj_dual_weights":false,"ergo_replicated_vocab_table":false,"ergo_fused_ep_prefill":true,"ergo_fused_ep_shared_mxfp8":true,"ergo_draft_context_full_weights":true,"ergo_relu2_row_skip":true}}'
KV_MC='{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"load_async":true,"lookup_async":true,"enable_offload":false,"lookup_timeout_s":3600.0,"lookup_prefetch_ttl_s":120.0,"lookup_from_local_hit":true,"lookup_sparse_tails":true,"lookup_one_namespace":true}}'
EPLB_CFG='{"policy":"lpt_2d","max_moved_experts_per_layer":4,"window_size":100,"step_interval":100,"communicator":"torch_gloo"}'

cleanup_all() {
  for cname in $(docker ps -a --format "{{.Names}}" | grep -E "^(ergo-|mooncake-)" || true); do
    docker rm -f "$cname" >/dev/null 2>&1 || true
  done
}
trap cleanup_all EXIT

wait_ready() {
  local name="$1"
  local logf="$2"
  local t0=$(date +%s)
  for i in $(seq 1 300); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "READY ($name) after $(( $(date +%s) - t0 ))s" | tee -a "$OUT/summary.txt"
      return 0
    fi
    if ! docker ps --format "{{.Names}}" | grep -q "^${name}$"; then
      echo "CONTAINER $name EXITED EARLY!" | tee -a "$OUT/summary.txt"
      docker logs "$name" > "$logf" 2>&1 || true
      tail -n 80 "$logf" | tee -a "$OUT/summary.txt"
      return 1
    fi
    sleep 3
  done
  echo "TIMEOUT waiting for $name" | tee -a "$OUT/summary.txt"
  docker logs "$name" > "$logf" 2>&1 || true
  tail -n 80 "$logf" | tee -a "$OUT/summary.txt"
  return 1
}

# ==============================================================================
# GATE A: c1-c32 config (monokernel + ring8 + relu2_row_skip + breakable CG)
# ==============================================================================
echo "=== [$(date -u +%H:%M:%S)] GATE A: R18 c1-c32 mono+ring8+rskip+peer-pull (400q, K=6 real block) ===" | tee "$OUT/summary.txt"
cleanup_all

docker run -d --name ergo-r18-gateA --network host --ipc host --shm-size 64g \
  --device /dev/kfd --device /dev/dri --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -v "$DATA:$DATA" \
  -v "$R18/cache/triton:/root/.triton" \
  -v "$R18/cache/vllm:/root/.cache/vllm" \
  -v "$R18/cache/flydsl:/root/.flydsl" \
  -v "$OPT:$OPT" -v "$R18:$R18" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_ROCM_USE_AITER=1 \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE \
  -e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
  -e VLLM_ROCM_AITER_FA_CP_TOKENS_PER_ITER=262144 \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  -e PYTHONUNBUFFERED=1 \
  --entrypoint vllm "$IMG" serve "$DATA/Ergo" \
  --served-model-name Amazon-FMR/Ergo --port 8000 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --moe-backend aiter --attention-backend ROCM_AITER_FA \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
  --enable-prefix-caching --async-scheduling \
  --max-model-len 1048576 \
  --override-generation-config '{"max_new_tokens": 131072}' \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo \
  --disable-uvicorn-access-log \
  --speculative-config "$SPEC_REAL" \
  --monokernel \
  --enable-batch-sharded-sampling \
  --max-num-batched-tokens 8192 --max-num-seqs 24 \
  --additional-config '{"ulysses_prefill":"full"}' \
  --kernel-config "$KC_LOW" >/dev/null

wait_ready ergo-r18-gateA "$OUT/gateA_server.log"

docker run --rm --network host --entrypoint python3 -v "$OPT:$OPT" -v "$R18:$R18" -v "$BASE/hf:/root/.cache/huggingface" "$IMG" \
  "$OPT/gsm8k_eval.py" --concurrency 24 --limit 400 --out "$OUT/gateA_400q.jsonl" 2>&1 | tee -a "$OUT/summary.txt"

docker logs ergo-r18-gateA > "$OUT/gateA_server.log" 2>&1 || true
grep -E "Ergo |monokernel|ring|Ulysses|moe_fused_ep|row_skip|pdraft|lm_head" "$OUT/gateA_server.log" | head -n 40 | tee -a "$OUT/summary.txt" || true
cleanup_all

# ==============================================================================
# GATE B: c64-c128 config (live EPLB + draft-kv-pool + peer-pull Ulysses +
#         Phase 2 Staged Unpinned Mooncake DDR5 2-pass forced reload, 400q x 2)
# ==============================================================================
echo "" | tee -a "$OUT/summary.txt"
echo "=== [$(date -u +%H:%M:%S)] GATE B: R18 c64-c128 live-EPLB + dkv + Mooncake 2-pass reload (400q x 2, K=6 real block) ===" | tee -a "$OUT/summary.txt"

docker run -d --name mooncake-master --network host --ipc host \
  --entrypoint /usr/local/bin/mooncake_master "$IMG" \
  --rpc_port=50051 --http_metadata_server_port=8089 --enable_http_metadata_server=true \
  --metrics_port=9003 --default_kv_lease_ttl=60000 --eviction_high_watermark_ratio=0.95 \
  --eviction_ratio=0.03 --rpc_thread_num=32 >/dev/null
sleep 2

docker run -d --name ergo-r18-gateB --network host --ipc host --shm-size 64g \
  --device /dev/kfd --device /dev/dri --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -v "$DATA:$DATA" \
  -v "$R18/cache/triton:/root/.triton" \
  -v "$R18/cache/vllm:/root/.cache/vllm" \
  -v "$R18/cache/flydsl:/root/.flydsl" \
  -v "$WORK:$WORK" -v "$OPT:$OPT" -v "$R18:$R18" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_ROCM_USE_AITER=1 \
  -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_SERVER_DEV_MODE=1 \
  -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE \
  -e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
  -e VLLM_ROCM_AITER_FA_CP_TOKENS_PER_ITER=262144 \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
  -e PYTHONUNBUFFERED=1 \
  -e VLLM_HTTP_TIMEOUT_KEEP_ALIVE=300 \
  -e MOONCAKE_CONFIG_PATH="$WORK/mooncake_config_256g.json" \
  -e MC_STORE_MEMCPY=1 -e MC_SLICE_SIZE=1048576 \
  -e VLLM_ROCM_MOONCAKE_STAGED=1 -e VLLM_MOONCAKE_LOCAL_PREFERRED_SEGMENT=1 \
  -e VLLM_MOONCAKE_LOAD_RECV_THREADS=2 -e VLLM_MOONCAKE_STORE_SELECTIVE_LEASE=0 \
  -e VLLM_ROCM_MOONCAKE_PUT_STAGE_MB=256 -e VLLM_ROCM_MOONCAKE_GET_STAGE_MB=256 \
  --entrypoint vllm "$IMG" serve "$DATA/Ergo" \
  --served-model-name Amazon-FMR/Ergo --port 8000 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --moe-backend aiter --attention-backend ROCM_AITER_FA \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
  --enable-prefix-caching --async-scheduling \
  --max-model-len 1048576 \
  --override-generation-config '{"max_new_tokens": 131072}' \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo \
  --disable-uvicorn-access-log \
  --speculative-config "$SPEC_REAL" \
  --enable-batch-sharded-sampling --max-num-seqs 64 \
  --compilation-config '{"max_cudagraph_capture_size":576}' \
  --gpu-memory-utilization 0.91 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 8 \
  --draft-kv-pool --draft-kv-pool-cache-fraction 4.5 \
  --enable-eplb --eplb-config "$EPLB_CFG" \
  --max-num-inflight-kv-loads 12 --max-async-kv-loads-per-step 8 \
  --kv-transfer-config "$KV_MC" \
  --additional-config '{"ulysses_prefill":"full"}' \
  --kernel-config "$KC_HIGH" >/dev/null

wait_ready ergo-r18-gateB "$OUT/gateB_server.log"

echo "--- GTT memory check ---" | tee -a "$OUT/summary.txt"
rocm-smi --showmeminfo gtt 2>/dev/null | grep -E "GPU\[|GTT" | head -n 20 | tee -a "$OUT/summary.txt" || true

echo "--- Gate B Pass 1 (fresh -> save to Mooncake DDR5) ---" | tee -a "$OUT/summary.txt"
docker run --rm --network host --entrypoint python3 -v "$OPT:$OPT" -v "$R18:$R18" -v "$BASE/hf:/root/.cache/huggingface" "$IMG" \
  "$OPT/gsm8k_eval.py" --concurrency 64 --limit 400 --out "$OUT/gateB_pass1_400q.jsonl" 2>&1 | tee -a "$OUT/summary.txt"

sleep 3
echo "--- Reset HBM prefix cache (keep Mooncake DDR5) ---" | tee -a "$OUT/summary.txt"
curl -sS -X POST "http://127.0.0.1:8000/reset_prefix_cache?reset_external_cache=false" | tee -a "$OUT/summary.txt"
echo "" | tee -a "$OUT/summary.txt"

echo "--- Gate B Pass 2 (reload from Mooncake DDR5) ---" | tee -a "$OUT/summary.txt"
docker run --rm --network host --entrypoint python3 -v "$OPT:$OPT" -v "$R18:$R18" -v "$BASE/hf:/root/.cache/huggingface" "$IMG" \
  "$OPT/gsm8k_eval.py" --concurrency 64 --limit 400 --out "$OUT/gateB_pass2_mc_reload_400q.jsonl" 2>&1 | tee -a "$OUT/summary.txt"

echo "--- Mooncake metrics snapshot ---" | tee -a "$OUT/summary.txt"
curl -sS http://127.0.0.1:8000/metrics | grep -E "external_prefix_cache|mooncake_store_operation" | head -n 30 | tee -a "$OUT/summary.txt" || true

docker logs ergo-r18-gateB > "$OUT/gateB_server.log" 2>&1 || true
docker logs mooncake-master > "$OUT/gateB_master.log" 2>&1 || true
grep -E "Ergo |EPLB|lpt_2d|Ulysses|moe_fused_ep|draft-kv|pool" "$OUT/gateB_server.log" | head -n 40 | tee -a "$OUT/summary.txt" || true

echo "=== ALL ROUND 18 GSM8K GATES COMPLETE $(date -u) ===" | tee -a "$OUT/summary.txt"
