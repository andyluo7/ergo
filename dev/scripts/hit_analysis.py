"""Attribute prefix-cache misses from VLLM_PREFIX_HIT_LOG records (the scheduler's hits.<pid> file).

Per lookup: n (request tokens), max (hit cap), hit (joint), groups ({manager/block: independent hit}), hb (hash
block), hashes (prompt block hashes). Theory = longest prefix whose last block hash appeared in an earlier lookup
(an unbounded cache that keeps every prompt block). Reports token-weighted totals and what cut each miss.
usage: hit_analysis.py hits.<pid> [more files]
"""

import collections
import json
import sys

recs = []
for path in sys.argv[1:]:
    for line in open(path):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            pass
recs = [r for r in recs if r.get("hashes")]
# a waiting request is looked up on every scheduling attempt: keep its first position, its last lookup's result
uniq: dict[tuple, dict] = {}
for r in recs:
    key = (r["n"], r["hashes"][-1])
    if key in uniq:
        uniq[key].update(hit=r["hit"], groups=r["groups"])
    else:
        uniq[key] = r
print(f"lookups {len(recs)}, requests {len(uniq)}")
recs = list(uniq.values())
seen: set[str] = set()
tot = collections.Counter()
cut = collections.Counter()
last_lookup: dict[str, int] = {}
for r in recs:
    hb, hashes = r["hb"], r["hashes"]
    th = 0
    for i, h in enumerate(hashes):
        if h in seen:
            th = i + 1
        else:
            break
    theory = min(th * hb, r["max"])
    groups = r["groups"]
    full = min((v for k, v in groups.items() if k.startswith("FullAttention")), default=r["max"])
    tot["queries"] += r["n"]
    tot["max"] += r["max"]
    tot["hit"] += r["hit"]
    tot["theory"] += theory
    tot["full"] += min(full, theory)
    if r["hit"] < theory:
        lost = theory - r["hit"]
        if full < theory:
            cut["full attention (evicted)"] += theory - full
            lost -= theory - full
        if lost > 0:
            limiter = min(groups, key=groups.get)
            cut[f"limited by {limiter}"] += lost
    seen.update(hashes)
print({k: f"{v / tot['queries']:.4f}" for k, v in tot.items() if k != "queries"}, f"queries={tot['queries']}")
for k, v in cut.most_common():
    print(f"  {k:55s} {v:12d} tokens  {v / tot['queries']:.4f} of queries")
