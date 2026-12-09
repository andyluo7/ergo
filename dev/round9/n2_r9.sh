#!/bin/bash
# Round 9 on node -2: (1) AgentX with DBO on/off at TP8 and TP4, (4) DP8 + EP8 fused EP at c64 / c128 vs TP8,
# (5) EPLB at TP8. Results: /scratch/anluo/ergo-results/agentx-r9-*.
cd /scratch/anluo/ergo-repo
export DATA=/scratch/anluo/models RESULTS=/scratch/anluo/ergo-results NAME=ergo-best RUST_FRONTEND=1 \
  AGENTX=/scratch/anluo/agentx-1014 HF_HOME=/scratch/anluo/hf K=6 SYNTH_AL=3.96 MBT=32768
ENVSW="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16"
ROUTES="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16"
DBO="--enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536"
point() { # tag conc img env layout [serve args]
  local tag=$1 c=$2 img=$3 env=$4 lay=$5; shift 5
  echo "=== $tag c$c $(date +%H:%M)"
  IMG=$img DOCKER_ENV="$env" LAYOUT=$lay TAG=$tag CONC=$c scripts/agentx_point.sh --prefill-schedule-interval 96 "$@" 2>&1 | tail -4
}
# (1) DBO at TP8
for c in 16 24; do
  point r9-tp8-dbo $c vllm-rocm-ergo:main4 "$ENVSW" tep8 $DBO
  point r9-tp8-nodbo $c vllm-rocm-ergo:main4 "$ENVSW" tep8
done
# (1) DBO at TP4: two 4-GPU servers a run (GPUs 0-3 DBO, 4-7 no DBO)
for c in 8 12; do
  echo "=== tp4 pair c$c $(date +%H:%M)"
  IMG=vllm-rocm-ergo:main4 MBT=16384 EXTRA_ENV="-e VLLM_ROCM_ERGO_FUSED_AR_NORM=1" TAG_A=r9-tp4-dbo CA=$c EXTRA_A="$DBO" \
    TAG_B=r9-tp4-nodbo CB=$c bash /scratch/anluo/ergo-mono/scripts/tp4_pair.sh 2>&1 | tail -8
done
# (4) DP8 + EP8 with the fused EP route (MAX_SEQS per rank) vs TP8 + EP8, routes image
for c in 64 128; do
  MAX_SEQS=$((c / 8 * 2)) point r9-dep8-fusedep $c vllm-rocm-ergo:rtB "$ROUTES" dep8
done
point r9-tp8-routes 64 vllm-rocm-ergo:rtB "$ROUTES" tep8
MAX_SEQS=16 point r9-dep8-staged 64 vllm-rocm-ergo:rtB "$ROUTES" dep8 --kernel-config '{"amd_kernels": {"disabled_routes": ["fused_ep"]}}'
# (5) EPLB at TP8: 32 redundant experts (4 a rank)
for c in 32 64; do
  point r9-tp8-eplb $c vllm-rocm-ergo:rtB "$ROUTES" tep8 --enable-eplb --eplb-config '{"num_redundant_experts": 32, "window_size": 1000, "step_interval": 3000}'
done
point r9-tp8-routes 32 vllm-rocm-ergo:rtB "$ROUTES" tep8
docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
echo "=== R9 N2 DONE $(date +%H:%M)"
