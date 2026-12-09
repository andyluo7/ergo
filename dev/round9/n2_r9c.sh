#!/bin/bash
# Item 3: where the main image's extra step time goes: torch-profiler traces of main3 vs the round-7 base at
# c8, 32K prompts, then GPU idle gaps and the CPU ops that span them (rank 0)
while pgrep -f "n2_r9b.sh" >/dev/null; do sleep 30; done
for img in main3 tp4ar; do
  IMG=vllm-rocm-ergo:$img ISL=32768 OSL=4096 WARM_S=60 WINDOW_S=3 CONCS="8" TAG=r9-gap-$img bash /scratch/anluo/ergo-mono/scripts/prof_arm.sh 2>&1 | grep -E "kernels=|idle|===" | head -6
done
docker rm -f ergo-best >/dev/null 2>&1
for img in main3 tp4ar; do
  t=$(ls -S /scratch/anluo/models/prof/r9-gap-$img/c8/*rank0*.pt.trace.json.gz 2>/dev/null | head -1)
  echo "=== gaps $img $t"; [ -n "$t" ] && python3 /scratch/anluo/ergo-mono/scripts/gap_analysis.py "$t" 100 | head -22
done
echo "=== R9C DONE"
