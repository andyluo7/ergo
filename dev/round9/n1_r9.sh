#!/bin/bash
# Round 9 on node -1: (2) AgentX with the monokernel (attention front) limited to steps <= 8 rows vs stock, TP8;
# (3) image main3 with AITER 0.1.29.post1 (JIT modules rebuilt for torch 2.14) for the main-branch gap.
SP=/usr/local/lib/python3.14/dist-packages
# images
mkdir -p /tmp/monoimg3 && cd /tmp/monoimg3 && rm -rf vllm && mkdir -p vllm/models && cp -r /data/anluo/ergo-mono/src/vllm/models/ergo vllm/models/
printf 'FROM vllm-rocm-ergo:tp4ar\nCOPY vllm /tmp/ov\nRUN SP=%s && cp -r /tmp/ov/. $SP/vllm/ && rm -rf /tmp/ov && find $SP/vllm -name __pycache__ -prune -exec rm -rf {} +\n' $SP > Dockerfile
docker build -q -t vllm-rocm-ergo:mono-r9 . | tail -1
rm -rf /tmp/aiter129 && mkdir -p /tmp/aiter129/sp && cd /tmp/aiter129
id=$(docker create vllm-rocm-ergo:tp4ar)
for d in aiter aiter_meta amd_aiter-0.1.29.post1.dist-info; do docker cp $id:$SP/$d sp/; done
docker rm $id >/dev/null
# the prebuilt JIT modules link against torch 2.13: drop them, AITER rebuilds them on first use
find sp/aiter/jit -maxdepth 1 -name "*.so" -delete
ls sp; ls sp/aiter/jit | head -5
printf 'FROM vllm-rocm-ergo:main3\nRUN rm -rf %s/aiter %s/aiter_meta %s/amd_aiter*\nCOPY sp/ %s/\n' $SP $SP $SP $SP > Dockerfile
docker build -q -t vllm-rocm-ergo:main3-aiter129 . | tail -1
cd /data/anluo/ergo-934
export DATA=/data RESULTS=/data/anluo/ergo/results NAME=ergo-best RUST_FRONTEND=1 AGENTX=/data/anluo/agentx/venv \
  HF_HOME=/data/anluo/hf K=6 SYNTH_AL=3.96 MBT=32768
ENVSW="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16"
point() { local tag=$1 c=$2 img=$3 env=$4; shift 4
  echo "=== $tag c$c $(date +%H:%M)"
  IMG=$img DOCKER_ENV="$env" TAG=$tag CONC=$c scripts/agentx_point.sh --prefill-schedule-interval 96 "$@" 2>&1 | tail -4
}
# (2) monokernel <= 8 rows vs stock, same image
for c in 4 8; do
  point r9-mono8 $c vllm-rocm-ergo:mono-r9 "$ENVSW" --monokernel
  point r9-stock $c vllm-rocm-ergo:mono-r9 "$ENVSW"
done
point r9-mono16 8 vllm-rocm-ergo:mono-r9 "$ENVSW -e VLLM_ERGO_MONO_MAX_ROWS=16" --monokernel
# (3) main3 with AITER 0.1.29: a first start builds the JIT modules (cached in the container's aiter/jit), then AgentX
point r9-main3-aiter129 16 vllm-rocm-ergo:main3-aiter129 "$ENVSW"
docker logs ergo-best 2>&1 | grep -E "Error|undefined symbol" | head -3 | cut -c1-250
point r9-main3 16 vllm-rocm-ergo:main3 "$ENVSW"
point r9-old 16 vllm-rocm-ergo:tp4ar "$ENVSW"
docker rm -f ergo-best >/dev/null 2>&1
echo "=== R9 N1 DONE $(date +%H:%M)"
