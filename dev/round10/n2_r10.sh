#!/bin/bash
# Item 11: win back what INT4 QuickReduce gave at TP4 with compliant knobs (native reductions only)
cd /scratch/anluo/ergo-repo
P=/scratch/anluo/ergo-mono/scripts/tp4_pair2.sh
DBO="--enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536"
DBO1K="--enable-dbo --dbo-prefill-token-threshold 1024 --dbo-decode-token-threshold 65536"
export IMG=vllm-rocm-ergo:main4 MBT=16384 EXTRA_ENV="-e VLLM_ROCM_ERGO_FUSED_AR_NORM=1"
run() { echo "=== $1 / $2 c$3 $(date +%H:%M)"; TAG_A=r10-tp4-$1 CA=$3 EXTRA_A="$4" TAG_B=r10-tp4-$2 CB=$3 EXTRA_B="$5" bash $P 2>&1 | grep agentx-r10 | cut -c1-200; }
run dbo mbt8k 12 "$DBO" "--max-num-batched-tokens 8192"
run dbo-mbt8k dbo1k 12 "$DBO --max-num-batched-tokens 8192" "$DBO1K"
run dbo mbt8k 8 "$DBO" "--max-num-batched-tokens 8192"
docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
echo "=== R10 DONE $(date +%H:%M)"
