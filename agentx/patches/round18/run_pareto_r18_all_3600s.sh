#!/usr/bin/env bash
set -euo pipefail

BASE=/media/NVME/var/tmp/andy_luo_3v7/ergo
R18="$BASE/r18"
WORK="$BASE/p2_mooncake"
DATA="$BASE/models"
IMG="localhost/ergo-r18:latest"
DUR="${DUR:-3600}"
ONLY="${ONLY:-all}"
SUMMARY="$R18/results/pareto-r18-all-${DUR}s-summary.txt"
export PATH="$BASE/bin:$PATH"

SPEC_K4="{\"method\":\"dspark\",\"model\":\"$DATA/Ergo-dspark\",\"num_speculative_tokens\":4,\"attention_backend\":\"TRITON_ATTN\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":3.44}"
SPEC_K6="{\"method\":\"dspark\",\"model\":\"$DATA/Ergo-dspark\",\"num_speculative_tokens\":6,\"attention_backend\":\"TRITON_ATTN\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":3.96}"
SPEC_K8="{\"method\":\"dspark\",\"model\":\"$DATA/Ergo-dspark\",\"num_speculative_tokens\":8,\"attention_backend\":\"TRITON_ATTN\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":4.28}"

KC_LOW="{\"ring_expert_copies\":8,\"amd_kernels\":{\"ergo_prefill_fp8kv_max_query_len\":8192,\"ergo_attn_proj_dual_weights\":true,\"ergo_replicated_vocab_table\":true,\"ergo_fused_ep_prefill\":true,\"ergo_fused_ep_shared_mxfp8\":true,\"ergo_draft_context_full_weights\":true,\"ergo_relu2_row_skip\":true}}"
KC_HIGH="{\"amd_kernels\":{\"ergo_prefill_fp8kv_max_query_len\":8192,\"ergo_attn_proj_dual_weights\":false,\"ergo_replicated_vocab_table\":false,\"ergo_fused_ep_prefill\":true,\"ergo_fused_ep_shared_mxfp8\":true,\"ergo_draft_context_full_weights\":true,\"ergo_relu2_row_skip\":true}}"
EPLB_CFG="{\"policy\":\"lpt_2d\",\"max_moved_experts_per_layer\":4,\"window_size\":400,\"step_interval\":400,\"communicator\":\"torch_gloo\"}"

KV_MC="{\"kv_connector\":\"MooncakeStoreConnector\",\"kv_role\":\"kv_both\",\"kv_load_failure_policy\":\"recompute\",\"kv_connector_extra_config\":{\"load_async\":true,\"lookup_async\":true,\"enable_offload\":false,\"lookup_timeout_s\":3600.0,\"lookup_prefetch_ttl_s\":120.0,\"lookup_from_local_hit\":true,\"lookup_sparse_tails\":true,\"lookup_one_namespace\":true}}"

ENV_LOW="-e VLLM_USE_BREAKABLE_CUDAGRAPH=1"
ENV_HIGH="-e VLLM_USE_BREAKABLE_CUDAGRAPH=0"
MC_ENV_2T="-v $WORK:$WORK -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 -e VLLM_STRICT_PREFILL_INTERVAL=0 -e MOONCAKE_CONFIG_PATH=$WORK/mooncake_config_256g.json -e MC_STORE_MEMCPY=1 -e MC_SLICE_SIZE=1048576 -e VLLM_ROCM_MOONCAKE_STAGED=1 -e VLLM_MOONCAKE_LOCAL_PREFERRED_SEGMENT=1 -e VLLM_MOONCAKE_LOAD_RECV_THREADS=2 -e VLLM_MOONCAKE_STORE_SELECTIVE_LEASE=0 -e VLLM_ROCM_MOONCAKE_PUT_STAGE_MB=256 -e VLLM_ROCM_MOONCAKE_GET_STAGE_MB=256"

start_master() {
  docker rm -f mooncake-master >/dev/null 2>&1 || true
  docker run -d --name mooncake-master --network host --ipc host \
    --entrypoint /usr/local/bin/mooncake_master "$IMG" \
    --rpc_port=50051 --http_metadata_server_port=8089 --enable_http_metadata_server=true \
    --metrics_port=9003 --default_kv_lease_ttl=15000 --eviction_high_watermark_ratio=0.95 \
    --eviction_ratio=0.03 --rpc_thread_num=32 >/dev/null
  sleep 2
}

stop_master() {
  docker rm -f mooncake-master >/dev/null 2>&1 || true
}
trap stop_master EXIT

should_run() {
  local tag="$1"
  [ "$ONLY" = "all" ] && return 0
  [[ ",$ONLY," == *",$tag,"* ]] && return 0
  return 1
}

run_hbm_point() {
  local tag="$1"
  local conc="$2"
  local spec="$3"
  local env="$4"
  shift 4
  should_run "$tag" || return 0
  local out_dir="$R18/results/${tag}-${DUR}s"
  if [ "${RESUME:-1}" = "1" ] && [ -f "$out_dir/aiperf_artifacts/profile_export_aiperf.json" ]; then
    echo ">>> [$(date -u +%H:%M:%S)] Skipping ${tag} CONC=${conc} (already complete)" | tee -a "$SUMMARY"
    return 0
  fi
  echo "" | tee -a "$SUMMARY"
  echo ">>> [$(date -u +%H:%M:%S)] Launching ${tag} (CONC=${conc}, ${DUR}s)..." | tee -a "$SUMMARY"
  if ! IMG="$IMG" CONC="$conc" SPEC_JSON="$spec" EXTRA_DOCKER="$env" \
      "$R18/run_r18_probe.sh" "$tag" "$DUR" "$@" 2>&1 | tee -a "$SUMMARY"; then
    echo "!!! FAILED: ${tag} (CONC=${conc})" | tee -a "$SUMMARY"
    tail -n 30 "$out_dir/server.log" 2>/dev/null | tee -a "$SUMMARY" || true
    return 0
  fi
}

run_mc_point() {
  local tag="$1"
  local conc="$2"
  local spec="$3"
  shift 3
  should_run "$tag" || return 0
  local out_dir="$R18/results/${tag}-${DUR}s"
  if [ "${RESUME:-1}" = "1" ] && [ -f "$out_dir/aiperf_artifacts/profile_export_aiperf.json" ]; then
    echo ">>> [$(date -u +%H:%M:%S)] Skipping ${tag} CONC=${conc} (already complete)" | tee -a "$SUMMARY"
    return 0
  fi
  echo "" | tee -a "$SUMMARY"
  echo ">>> [$(date -u +%H:%M:%S)] Launching ${tag} (CONC=${conc}, ${DUR}s)..." | tee -a "$SUMMARY"
  start_master
  if ! IMG="$IMG" CONC="$conc" SPEC_JSON="$spec" EXTRA_DOCKER="${MC_ENV_2T}" \
      "$R18/run_r18_probe.sh" "$tag" "$DUR" "$@" 2>&1 | tee -a "$SUMMARY"; then
    echo "!!! FAILED: ${tag} (CONC=${conc})" | tee -a "$SUMMARY"
    docker logs mooncake-master > "$out_dir/master.log" 2>&1 || true
    stop_master
    return 0
  fi
  docker logs mooncake-master > "$out_dir/master.log" 2>&1 || true
  stop_master
}

echo "=== OFFICIAL ${DUR}s Round 18 Frontier Sweep (${IMG}, ONLY=${ONLY}) started $(date -u) ===" | tee -a "$SUMMARY"

# === STAGE B: Phase 2 Mooncake DDR5 (2 TiB, inflight=12, rskip=true + live EPLB) ===
# 1. c112 MC (K=4 [3.44], pi=14, s80, dkv=3.4, 2TiB MC, inflight=12)
run_mc_point "r18-mc-c112-s80-k4" 112 "$SPEC_K4" \
  --enable-batch-sharded-sampling --max-num-seqs 80 \
  --compilation-config "{\"max_cudagraph_capture_size\":576}" \
  --gpu-memory-utilization 0.91 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 14 \
  --draft-kv-pool --draft-kv-pool-cache-fraction 3.4 \
  --enable-eplb --eplb-config "$EPLB_CFG" \
  --max-num-inflight-kv-loads 12 --max-async-kv-loads-per-step 8 \
  --kv-transfer-config "$KV_MC" \
  --additional-config "{\"ulysses_prefill\":\"full\"}" \
  --kernel-config "$KC_HIGH"

# 2. c96 MC (K=6 [3.96], pi=14, s73, dkv=3.5, 2TiB MC, inflight=12)
run_mc_point "r18-mc-c96-s73-k6" 96 "$SPEC_K6" \
  --enable-batch-sharded-sampling --max-num-seqs 73 \
  --compilation-config "{\"max_cudagraph_capture_size\":576}" \
  --gpu-memory-utilization 0.91 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 14 \
  --draft-kv-pool --draft-kv-pool-cache-fraction 3.5 \
  --enable-eplb --eplb-config "$EPLB_CFG" \
  --max-num-inflight-kv-loads 12 --max-async-kv-loads-per-step 8 \
  --kv-transfer-config "$KV_MC" \
  --additional-config "{\"ulysses_prefill\":\"full\"}" \
  --kernel-config "$KC_HIGH"

# 3. c128 MC (K=4 [3.44], pi=14, s88 [88*5=440 <= 576 CG], dkv=3.4, 2TiB MC, inflight=12)
run_mc_point "r18-mc-c128-s88-k4" 128 "$SPEC_K4" \
  --enable-batch-sharded-sampling --max-num-seqs 88 \
  --compilation-config "{\"max_cudagraph_capture_size\":576}" \
  --gpu-memory-utilization 0.91 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 14 \
  --draft-kv-pool --draft-kv-pool-cache-fraction 3.4 \
  --enable-eplb --eplb-config "$EPLB_CFG" \
  --max-num-inflight-kv-loads 12 --max-async-kv-loads-per-step 8 \
  --kv-transfer-config "$KV_MC" \
  --additional-config "{\"ulysses_prefill\":\"full\"}" \
  --kernel-config "$KC_HIGH"

# === STAGE A: HBM-Only (c1-c80, rskip=true everywhere + live EPLB c48-c80) ===
# 4. c80 HBM (K=6 [3.96], pi=14, s64, dkv=4.5, live EPLB, rskip=true)
run_hbm_point "r18-hbm-c80" 80 "$SPEC_K6" "$ENV_HIGH" \
  --enable-batch-sharded-sampling --max-num-seqs 64 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 14 \
  --compilation-config "{\"max_cudagraph_capture_size\":576}" \
  --draft-kv-pool --draft-kv-pool-cache-fraction 4.5 \
  --enable-eplb --eplb-config "$EPLB_CFG" \
  --additional-config "{\"ulysses_prefill\":\"full\"}" \
  --kernel-config "$KC_HIGH"

# 5. c64 HBM (K=8 [4.28], pi=8, s64, dkv=4.6, live EPLB, rskip=true)
run_hbm_point "r18-hbm-c64" 64 "$SPEC_K8" "$ENV_HIGH" \
  --enable-batch-sharded-sampling --max-num-seqs 64 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 8 \
  --compilation-config "{\"max_cudagraph_capture_size\":576}" \
  --draft-kv-pool --draft-kv-pool-cache-fraction 4.6 \
  --enable-eplb --eplb-config "$EPLB_CFG" \
  --additional-config "{\"ulysses_prefill\":\"full\"}" \
  --kernel-config "$KC_HIGH"

# 6. c48 HBM (K=8 [4.28], pi=12, s48, dkv=4.6, live EPLB, rskip=true)
run_hbm_point "r18-hbm-c48" 48 "$SPEC_K8" "$ENV_HIGH" \
  --enable-batch-sharded-sampling --max-num-seqs 48 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 12 \
  --compilation-config "{\"max_cudagraph_capture_size\":576}" \
  --draft-kv-pool --draft-kv-pool-cache-fraction 4.6 \
  --enable-eplb --eplb-config "$EPLB_CFG" \
  --additional-config "{\"ulysses_prefill\":\"full\"}" \
  --kernel-config "$KC_HIGH"

# 7. c32 HBM (K=8 [4.28], pi=24, s24, mono+ring8+rskip, breakable CG)
run_hbm_point "r18-hbm-c32" 32 "$SPEC_K8" "$ENV_LOW" \
  --monokernel --enable-batch-sharded-sampling --max-num-seqs 24 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 24 \
  --additional-config "{\"ulysses_prefill\":\"full\"}" \
  --kernel-config "$KC_LOW"

# 8. c16 HBM (K=8 [4.28], pi=64, s24, mono+ring8+rskip, breakable CG)
run_hbm_point "r18-hbm-c16" 16 "$SPEC_K8" "$ENV_LOW" \
  --monokernel --enable-batch-sharded-sampling --max-num-seqs 24 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 64 \
  --additional-config "{\"ulysses_prefill\":\"full\"}" \
  --kernel-config "$KC_LOW"

# 9. c8 HBM (K=6 [3.96], pi=32, s16, mono+ring8+rskip, breakable CG)
run_hbm_point "r18-hbm-c8" 8 "$SPEC_K6" "$ENV_LOW" \
  --monokernel --max-num-seqs 16 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 32 \
  --additional-config "{\"ulysses_prefill\":\"full\"}" \
  --kernel-config "$KC_LOW"

# 10. c4 HBM (K=6 [3.96], pi=24, s16, mono+ring8+rskip, breakable CG)
run_hbm_point "r18-hbm-c4" 4 "$SPEC_K6" "$ENV_LOW" \
  --monokernel --max-num-seqs 16 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 24 \
  --additional-config "{\"ulysses_prefill\":\"full\"}" \
  --kernel-config "$KC_LOW"

# 11. c1 HBM (K=6 [3.96], pi=96, s16, mono+ring8+rskip, breakable CG)
run_hbm_point "r18-hbm-c1" 1 "$SPEC_K6" "$ENV_LOW" \
  --monokernel --max-num-seqs 16 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 96 \
  --additional-config "{\"ulysses_prefill\":\"full\"}" \
  --kernel-config "$KC_LOW"

echo "" | tee -a "$SUMMARY"
echo "=== OFFICIAL ${DUR}s Round 18 Frontier Sweep COMPLETE $(date -u) ===" | tee -a "$SUMMARY"
