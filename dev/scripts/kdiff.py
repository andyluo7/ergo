"""Kernel time per forward pass by kernel name, two traces side by side (largest differences first)."""
import collections, gzip, json, sys
def load(p):
    ev = json.load(gzip.open(p, "rt"))["traceEvents"]
    k = [e for e in ev if e.get("cat") == "kernel"]
    fwd = sum(1 for e in k if e["name"].startswith("allreduce_ergo_residual_rmsnorm")) / 63
    c = collections.Counter(); n = collections.Counter()
    for e in k:
        nm = e["name"][:60]; c[nm] += e.get("dur", 0); n[nm] += 1
    return {x: v / fwd for x, v in c.items()}, {x: v / fwd for x, v in n.items()}, fwd
a, an, fa = load(sys.argv[1]); b, bn, fb = load(sys.argv[2])
print(f"forwards {fa:.0f} vs {fb:.0f}; us per forward: {sum(a.values()):.0f} vs {sum(b.values()):.0f}")
keys = sorted(set(a) | set(b), key=lambda x: -abs(a.get(x, 0) - b.get(x, 0)))
for x in keys[:22]:
    print(f"{a.get(x,0):9.0f} {b.get(x,0):9.0f} {a.get(x,0)-b.get(x,0):+9.0f}  n {an.get(x,0):6.1f} {bn.get(x,0):6.1f}  {x}")
