"""Forward passes in the window and how much of the side stream (routed experts) hides under the main stream."""
import collections, gzip, json, sys
for path in sys.argv[1:]:
    ev = json.load(gzip.open(path, "rt"))["traceEvents"]
    k = sorted((e["ts"], e["ts"] + e.get("dur", 0), e.get("tid"), e["name"]) for e in ev if e.get("cat") == "kernel")
    streams = collections.Counter(t for *_, t, _ in k)
    main = streams.most_common(1)[0][0]
    side = [x for x in streams if x != main and streams[x] > 1000][0]
    def union(iv):
        iv = sorted(iv); tot = 0; cur = None
        for a, b in iv:
            if cur is None or a > cur[1]:
                if cur: tot += cur[1] - cur[0]
                cur = [a, b]
            else:
                cur[1] = max(cur[1], b)
        return tot + (cur[1] - cur[0] if cur else 0), iv
    m = [(a, b) for a, b, t, _ in k if t == main]; s = [(a, b) for a, b, t, _ in k if t == side]
    um, _ = union(m); us, _ = union(s); ua, _ = union(m + s)
    fwd = sum(1 for *_, n in k if n.startswith("allreduce_ergo_residual_rmsnorm")) / 63
    span = k[-1][1] - k[0][0]
    print(f"{path.split('/')[-3]}: forwards~{fwd:.0f} span {span/1e3:.0f} ms -> {span/1e3/max(fwd,1):.2f} ms/fwd; main {um/1e3:.0f} ms, side {us/1e3:.0f} ms, union {ua/1e3:.0f} ms, side hidden {(um+us-ua)/1e3:.0f} ms ({(um+us-ua)/us:.0%})")
