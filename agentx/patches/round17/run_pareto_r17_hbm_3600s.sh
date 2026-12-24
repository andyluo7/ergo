#!/usr/bin/env bash
set -euo pipefail

BASE=/media/NVME/var/tmp/andy_luo_3v7/ergo
R17="$BASE/r17"
DATA="$BASE/models"
IMG="localhost/ergo-r17:latest"
DUR="${DUR:-3600}"
SUMMARY="$R17/results/pareto-r17-hbm-${DUR}s-summary.txt"

SPEC_K6="{\"method\":\"dspark\",\"model\":\"$DATA/Ergo-dspark\",\"num_speculative_tokens\":6,\"attention_backend\":\"TRITON_ATTN\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":3.96}"
SPEC_K8="{\"method\":\"dspark\",\"model\":\"$DATA/Ergo-dspark\",\"num_speculative_tokens\":8,\"attention_backend\":\"TRITON_ATTN\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":4.28}"

KC_LOW='{"ring_expert_copies":8,"amd_kernels":{"ergo_prefill_fp8kv_max_query_len":8192,"ergo_attn_proj_dual_weights":true,"ergo_replicated_vocab_table":true,"ergo_fused_ep_prefill":true,"ergo_fused_ep_shared_mxfp8":true,"ergo_draft_context_full_weights":true,"ergo_relu2_row_skip":true}}'
KC_HIGH='{"amd_kernels":{"ergo_prefill_fp8kv_max_query_len":8192,"ergo_attn_proj_dual_weights":false,"ergo_replicated_vocab_table":false,"ergo_fused_ep_prefill":true,"ergo_fused_ep_shared_mxfp8":true,"ergo_draft_context_full_weights":true}}'
EPLB_CFG='{"policy":"lpt_2d","max_moved_experts_per_layer":4,"window_size":400,"step_interval":400,"communicator":"torch_gloo"}'

ENV_LOW="-e VLLM_USE_BREAKABLE_CUDAGRAPH=1"
ENV_HIGH="-e VLLM_USE_BREAKABLE_CUDAGRAPH=0"

echo "=== OFFICIAL ${DUR}s Round 17 HBM-Only Frontier Sweep (${IMG}) started $(date -u) ===" | tee -a "$SUMMARY"

run_point() {
  local tag="$1"
  local conc="$2"
  local spec="$3"
  local env="$4"
  shift 4
  local out_dir="$R17/results/${tag}-${DUR}s"
  if [ "${RESUME:-1}" = "1" ] && [ -f "$out_dir/aiperf_artifacts/profile_export_aiperf.json" ]; then
    echo ">>> [$(date -u +%H:%M:%S)] Skipping ${tag} CONC=${conc} (already complete)" | tee -a "$SUMMARY"
    return 0
  fi
  echo "" | tee -a "$SUMMARY"
  echo ">>> [$(date -u +%H:%M:%S)] Launching ${tag} (CONC=${conc}, ${DUR}s)..." | tee -a "$SUMMARY"
  if ! IMG="$IMG" CONC="$conc" SPEC_JSON="$spec" EXTRA_DOCKER="$env" \
      "$R17/run_r17_probe.sh" "$tag" "$DUR" "$@" 2>&1 | tee -a "$SUMMARY"; then
    echo "!!! [$(date -u +%H:%M:%S)] POINT FAILED: ${tag} (CONC=${conc}) -- continuing sweep" | tee -a "$SUMMARY"
    tail -n 30 "$out_dir/server.log" 2>/dev/null | tee -a "$SUMMARY" || true
    tail -n 20 "$out_dir/benchmark.log" 2>/dev/null | tee -a "$SUMMARY" || true
    return 0
  fi
}

# 1. c80 HBM (exact mawong-amd: K=6, psi=14, s64, BSS, dkv=4.5, live EPLB lpt_2d, MBT=8192)
run_point "r17-hbm-c80" 80 "$SPEC_K6" "$ENV_HIGH" \
  --enable-batch-sharded-sampling --max-num-seqs 64 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 14 \
  --compilation-config '{"max_cudagraph_capture_size":576}' \
  --draft-kv-pool --draft-kv-pool-cache-fraction 4.5 \
  --enable-eplb --eplb-config "$EPLB_CFG" \
  --additional-config '{"ulysses_prefill":"full"}' \
  --kernel-config "$KC_HIGH"

# 2. c64 HBM (exact mawong-amd: K=8, psi=8, s64, BSS, dkv=4.6, live EPLB lpt_2d, MBT=8192)
run_point "r17-hbm-c64" 64 "$SPEC_K8" "$ENV_HIGH" \
  --enable-batch-sharded-sampling --max-num-seqs 64 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 8 \
  --compilation-config '{"max_cudagraph_capture_size":576}' \
  --draft-kv-pool --draft-kv-pool-cache-fraction 4.6 \
  --enable-eplb --eplb-config "$EPLB_CFG" \
  --additional-config '{"ulysses_prefill":"full"}' \
  --kernel-config "$KC_HIGH"

# 3. c1 HBM (exact mawong-amd: K=6, psi=96, s16, mono+ring8+rskip, breakable CG)
run_point "r17-hbm-c1" 1 "$SPEC_K6" "$ENV_LOW" \
  --monokernel --max-num-seqs 16 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 96 \
  --additional-config '{"ulysses_prefill":"full"}' \
  --kernel-config "$KC_LOW"

# 4. c32 HBM (exact mawong-amd: K=8, psi=24, s24, BSS, mono+ring8+rskip, breakable CG)
run_point "r17-hbm-c32" 32 "$SPEC_K8" "$ENV_LOW" \
  --monokernel --enable-batch-sharded-sampling --max-num-seqs 24 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 24 \
  --additional-config '{"ulysses_prefill":"full"}' \
  --kernel-config "$KC_LOW"

# 5. c16 HBM (exact mawong-amd: K=8, psi=64, s24, BSS, mono+ring8+rskip, breakable CG)
run_point "r17-hbm-c16" 16 "$SPEC_K8" "$ENV_LOW" \
  --monokernel --enable-batch-sharded-sampling --max-num-seqs 24 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 64 \
  --additional-config '{"ulysses_prefill":"full"}' \
  --kernel-config "$KC_LOW"

# 6. c8 HBM (exact mawong-amd: K=6, psi=32, s16, mono+ring8+rskip, breakable CG)
run_point "r17-hbm-c8" 8 "$SPEC_K6" "$ENV_LOW" \
  --monokernel --max-num-seqs 16 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 32 \
  --additional-config '{"ulysses_prefill":"full"}' \
  --kernel-config "$KC_LOW"

# 7. c4 HBM (exact mawong-amd: K=6, psi=24, s16, mono+ring8+rskip, breakable CG)
run_point "r17-hbm-c4" 4 "$SPEC_K6" "$ENV_LOW" \
  --monokernel --max-num-seqs 16 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 24 \
  --additional-config '{"ulysses_prefill":"full"}' \
  --kernel-config "$KC_LOW"

# 8. c48 HBM (mid-curve bridge: K=8, psi=12, s48, BSS, dkv=4.6, live EPLB lpt_2d, MBT=8192)
run_point "r17-hbm-c48" 48 "$SPEC_K8" "$ENV_HIGH" \
  --enable-batch-sharded-sampling --max-num-seqs 48 \
  --max-num-batched-tokens 8192 --prefill-schedule-interval 12 \
  --compilation-config '{"max_cudagraph_capture_size":576}' \
  --draft-kv-pool --draft-kv-pool-cache-fraction 4.6 \
  --enable-eplb --eplb-config "$EPLB_CFG" \
  --additional-config '{"ulysses_prefill":"full"}' \
  --kernel-config "$KC_HIGH"

echo "" | tee -a "$SUMMARY"
echo "=== OFFICIAL ${DUR}s Round 17 HBM-Only Frontier Sweep COMPLETE $(date -u) ===" | tee -a "$SUMMARY"
