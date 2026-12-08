#!/bin/bash
# Pull this round's AgentX result dirs from both nodes into the ergo repo (scrubbed: no input_config / run_info).
set -e
DST=$HOME/code/_pr_work/ergo-repo/agentx/results
T=$(mktemp -d)
/tmp/n.sh 'cd /data/work/ergo/results && tar -cf - agentx-n1-*/metrics_*.txt agentx-n1-*/aiperf_artifacts/profile_export_aiperf.json' | tar -xf - -C $T
/tmp/n2.sh 'cd /scratch/work/ergo-results && tar -cf - agentx-n2-*/metrics_*.txt agentx-n2-*/aiperf_artifacts/profile_export_aiperf.json' | tar -xf - -C $T
for d in $T/agentx-*; do
  n=$(basename $d); [ -f $d/aiperf_artifacts/profile_export_aiperf.json ] || continue
  mkdir -p $DST/$n
  cp $d/metrics_*.txt $DST/$n/
  python3 - $d/aiperf_artifacts/profile_export_aiperf.json $DST/$n/profile_export_aiperf.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for k in ("input_config", "run_info"):
    d.pop(k, None)
json.dump(d, open(sys.argv[2], "w"), indent=1)
PY
  mkdir -p $T/s/$n/aiperf_artifacts && cp $DST/$n/profile_export_aiperf.json $T/s/$n/aiperf_artifacts/ && cp $DST/$n/metrics_*.txt $T/s/$n/
  python3 $HOME/code/_pr_work/ergo-repo/scripts/agentx_summary.py $T/s/$n > $DST/$n/summary.txt 2>/dev/null || true
done
grep -rlE "134\.199|129\.212|165\.245|/data/work|/scratch/work" $DST && echo "LEAK" || echo "clean"
rm -rf $T
