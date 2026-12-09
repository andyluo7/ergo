#!/bin/bash
# Item 7: front v2 (32-row tasks, K split 4, one hand-off) + k / v into the paged cache; checks, timing, serving
cd /data/anluo/ergo-mono
export IMG=vllm-rocm-ergo:tp4ar
for args in "--front --rope" "--front --rope --kv 1" "--front --kv 2"; do
  echo "=== check $args"
  TIMEOUT=1500 bash scripts/check.sh --upto all --widths 1 5 16 --hot 64 $args | grep -E "step=|PASS|FAIL|Error|error" | tail -8
done
for args in "" "--front --rope" "--front --rope --kv 1"; do
  echo "=== bench $args"
  TIMEOUT=1500 bash scripts/check.sh --upto all --widths 1 8 16 --hot 64 --bench 32 $args | grep -E "a launch|PASS|FAIL" | tail -5
done
SP=/usr/local/lib/python3.14/dist-packages
mkdir -p /tmp/monoimg4 && cd /tmp/monoimg4 && rm -rf vllm && mkdir -p vllm/models && cp -r /data/anluo/ergo-mono/src/vllm/models/ergo vllm/models/
printf 'FROM vllm-rocm-ergo:tp4ar\nCOPY vllm /tmp/ov\nRUN SP=%s && cp -r /tmp/ov/. $SP/vllm/ && rm -rf /tmp/ov && find $SP/vllm -name __pycache__ -prune -exec rm -rf {} +\n' $SP > Dockerfile
docker build -q -t vllm-rocm-ergo:mono-r9b . | tail -1
cd /data/anluo/ergo-934
export DATA=/data RESULTS=/data/anluo/ergo/results NAME=ergo-best RUST_FRONTEND=1 AGENTX=/data/anluo/agentx/venv HF_HOME=/data/anluo/hf
ENVSW="-e HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 -e VLLM_ROCM_ERGO_FUSED_AR_NORM=1 -e VLLM_ROCM_ERGO_SHARED_EXPERT_STREAM=1 -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16"
docker rm -f ergo-best >/dev/null 2>&1
IMG=vllm-rocm-ergo:mono-r9b DOCKER_ENV="$ENVSW" ADAPTIVE=0 K=6 MAX_LEN=65536 MAX_SEQS=64 scripts/serve_recommended.sh --monokernel >/dev/null
if scripts/wait_ready.sh ergo-best 8000; then
  echo "=== mono-r9b gsm8k"
  docker run --rm --network host -v $PWD:/w -v /data/anluo/hf:/hf -e HF_HOME=/hf --entrypoint python3 vllm-rocm-ergo:mono-r9b /w/scripts/gsm8k_eval.py --limit 400 --out /tmp/g.jsonl 2>&1 | tail -1
  docker rm -f ergo-best >/dev/null
  export SPEC_EXTRA="\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":3.96"
  for arm in mono stock; do
    EXTRA=""; [ $arm = mono ] && EXTRA="--monokernel"
    IMG=vllm-rocm-ergo:mono-r9b DOCKER_ENV="$ENVSW" ADAPTIVE=0 K=6 MAX_LEN=65536 MAX_SEQS=64 scripts/serve_recommended.sh $EXTRA >/dev/null
    scripts/wait_ready.sh ergo-best 8000 || continue
    echo "=== speed $arm"
    DATASET=random ISL=4096 OSL=1024 MIN_PROMPTS=6 NAME=ergo-best scripts/bench.sh r9b-$arm 1 2 4 | grep -E "Output token|TPOT"
    docker rm -f ergo-best >/dev/null
  done
  unset SPEC_EXTRA
  for c in 4 8; do
    echo "=== r9b-mono8 c$c $(date +%H:%M)"
    IMG=vllm-rocm-ergo:mono-r9b DOCKER_ENV="$ENVSW" K=6 SYNTH_AL=3.96 MBT=32768 TAG=r9b-mono8 CONC=$c scripts/agentx_point.sh --prefill-schedule-interval 96 --monokernel 2>&1 | tail -2
  done
else echo "=== mono-r9b SERVE FAILED"; docker logs ergo-best 2>&1 | grep -E "Error|Traceback" | tail -8 | cut -c1-300; fi
docker rm -f ergo-best >/dev/null 2>&1
echo "=== R9B N1 DONE $(date +%H:%M)"
