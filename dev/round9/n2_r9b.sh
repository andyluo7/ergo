#!/bin/bash
# Item 4 again: DP8 + EP8 with 8K batched tokens a rank (32K left no KV memory)
cd /scratch/anluo/ergo-repo
export DATA=/scratch/anluo/models RESULTS=/scratch/anluo/ergo-results NAME=ergo-best RUST_FRONTEND=1 \
  AGENTX=/scratch/anluo/agentx-1014 HF_HOME=/scratch/anluo/hf K=6 SYNTH_AL=3.96 MBT=8192
ROUTES="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16"
point() { local tag=$1 c=$2; shift 2
  echo "=== $tag c$c $(date +%H:%M)"
  IMG=vllm-rocm-ergo:rtB DOCKER_ENV="$ROUTES" LAYOUT=dep8 TAG=$tag CONC=$c scripts/agentx_point.sh --prefill-schedule-interval 96 "$@" 2>&1 | tail -3
}
MAX_SEQS=16 point r9-dep8-fusedep 64
MAX_SEQS=32 point r9-dep8-fusedep 128
MAX_SEQS=16 point r9-dep8-staged 64 --kernel-config '{"amd_kernels": {"disabled_routes": ["fused_ep"]}}'
docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
echo "=== R9B N2 DONE $(date +%H:%M)"
