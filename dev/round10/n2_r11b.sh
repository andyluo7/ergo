#!/bin/bash
# Item 1 / 10, compliant: AITER custom all-reduce for prefill-size all-reduces at TP4 (fp32 accumulation, no codec)
while ps -eo args | grep -q "^bash /scratch/anluo/ergo-mono/n2_r11.sh"; do sleep 30; done
cd /scratch/anluo/ergo-repo
export IMG=vllm-rocm-ergo:main4-car1g MBT=16384 EXTRA_ENV="-e VLLM_ROCM_ERGO_FUSED_AR_NORM=1"
DBO="--enable-dbo --dbo-prefill-token-threshold 2048 --dbo-decode-token-threshold 65536"
for c in 12 8; do
  echo "=== car1g / car1g+dbo c$c $(date +%H:%M)"
  TAG_A=r11-tp4-car1g CA=$c TAG_B=r11-tp4-car1g-dbo CB=$c EXTRA_B="$DBO" bash /scratch/anluo/ergo-mono/scripts/tp4_pair2.sh 2>&1 | grep agentx-r11 | cut -c1-200
done
docker ps -aq --filter name=ergo- | xargs -r docker rm -f >/dev/null
echo "=== R11B DONE $(date +%H:%M)"
