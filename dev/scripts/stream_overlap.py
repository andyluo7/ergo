"""Per-stream kernel time and how much of it overlaps other streams (torch-profiler trace, one rank)."""
import collections, gzip, json, sys
for path in sys.argv[1:]:
    ev = json.load(gzip.open(path, "rt"))["traceEvents"]
    k = [e for e in ev if e.get("cat") == "kernel"]
    by = collections.defaultdict(list)
    for e in k:
        by[e.get("tid")].append((e["ts"], e["ts"] + e.get("dur", 0), e["name"]))
    print(path.split("/")[-3])
    tot = collections.Counter()
    for tid, ks in sorted(by.items(), key=lambda x: -sum(b - a for a, b, _ in x[1])):
        s = sum(b - a for a, b, _ in ks)
        names = collections.Counter()
        for a, b, n in ks:
            names[n[:50]] += b - a
        print(f"  stream {tid}: {len(ks)} kernels {s/1e3:8.1f} ms  top: " + ", ".join(f"{n} {v/1e3:.0f}" for n, v in names.most_common(3)))
