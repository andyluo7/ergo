"""GPU idle within a torch-profiler window (all streams merged), bucketed by gap length, and kernels per forward."""
import collections, gzip, json, sys
for path in sys.argv[1:]:
    ev = json.load(gzip.open(path, "rt"))["traceEvents"]
    k = sorted((e["ts"], e["ts"] + e.get("dur", 0), e["name"]) for e in ev if e.get("cat") == "kernel")
    gaps = collections.Counter(); cnt = collections.Counter(); end = k[0][1]
    for a, b, _ in k[1:]:
        g = a - end
        if g > 0:
            key = "<5us" if g < 5 else "5-20us" if g < 20 else "20-50us" if g < 50 else "50-100us" if g < 100 else ">=100us"
            gaps[key] += g; cnt[key] += 1
        end = max(end, b)
    span = k[-1][1] - k[0][0]; fwd = sum(1 for *_, n in k if n.startswith("allreduce_ergo_residual_rmsnorm")) / 63
    idle = sum(gaps.values())
    print(f"{path.split('/')[-3]}: span {span/1e3:.0f} ms, idle {idle/1e3:.0f} ms ({idle/span:.0%}), forwards~{fwd:.0f}, kernels/fwd {len(k)/max(fwd,1):.0f}")
    for key in ("<5us", "5-20us", "20-50us", "50-100us", ">=100us"):
        print(f"   {key:9s} {cnt[key]:7d} gaps {gaps[key]/1e3:7.1f} ms")
