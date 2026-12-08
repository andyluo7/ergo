"""GPU idle gaps in a torch-profiler trace (one rank) and the CPU annotations that span them.
usage: gap_analysis.py trace.json.gz [min_gap_us]"""

import collections
import gzip
import json
import sys

path = sys.argv[1]
min_gap = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0
ev = json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))["traceEvents"]
kern = sorted((e["ts"], e["ts"] + e.get("dur", 0)) for e in ev if e.get("cat") == "kernel")
gaps = []
end = kern[0][1]
for s, e in kern[1:]:
    if s - end > min_gap:
        gaps.append((end, s))
    end = max(end, e)
tot = sum(b - a for a, b in gaps)
span = kern[-1][1] - kern[0][0]
print(f"span {span / 1e3:.1f} ms, gaps > {min_gap:.0f} us: {len(gaps)}, {tot / 1e3:.1f} ms ({tot / span:.1%})")
hist = collections.Counter()
for a, b in gaps:
    d = b - a
    hist["<0.5ms" if d < 500 else "<1ms" if d < 1000 else "<2ms" if d < 2000 else "<5ms" if d < 5000 else ">=5ms"] += 1
print(dict(hist))
# CPU-side annotations / ops covering the gaps: time inside gaps by name
cpu = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("user_annotation", "cpu_op", "python_function")]
import bisect

starts = [a for a, _ in gaps]
cover = collections.Counter()
for e in cpu:
    s, t = e["ts"], e["ts"] + e.get("dur", 0)
    i = max(bisect.bisect_right(starts, s) - 1, 0)
    while i < len(gaps) and gaps[i][0] < t:
        a, b = gaps[i]
        if b > s:
            cover[(e.get("cat"), e["name"][:80])] += min(t, b) - max(s, a)
        i += 1
for (cat, name), us in cover.most_common(25):
    print(f"{us / 1e3:9.1f} ms  {cat:16s} {name}")
