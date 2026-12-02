"""Bucket GPU kernel time in a torch profiler trace (one rank) and report GPU idle.

usage: analyze_trace.py <trace.json[.gz]> [--top N]

Buckets are by kernel-name regex, first match wins. "idle" is the wall span from
the first to the last kernel minus the union of kernel intervals on all streams.
"""

import argparse
import collections
import gzip
import json
import re

BUCKETS = [
    ("moe", r"moe|cktile|fmoe|MoeFlatmm|sorting|expert|topk"),
    ("attention", r"attn|attention|fmha|paged|flash|unified|mha_|_fwd_kernel|kernel_unified"),
    ("communication", r"all_reduce|allreduce|reduce_scatter|all_gather|allgather|nccl|rccl|cross_device|ncclDevKernel"),
    ("gemm", r"gemm|Cijk|matmul|_mm_|bf16gemm|wvSplitK|hipblaslt|tensile|skinny"),
    ("sampling", r"sample|softmax|argmax|rejection|logits|vocab|gumbel|multinomial|cumsum|sort"),
    ("norm_elementwise", r"norm|rope|rotary|silu|relu|act|elementwise|vectorized|copy|fill|cat|index|scatter|gather"),
]


def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--top", type=int, default=15)
    a = p.parse_args()
    events = load(a.trace)
    events = events["traceEvents"] if isinstance(events, dict) else events
    kernels = [
        e
        for e in events
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    ]
    if not kernels:
        cats = collections.Counter(e.get("cat") for e in events)
        print("no kernel events; categories:", cats.most_common(10))
        return
    by_bucket = collections.Counter()
    by_name = collections.Counter()
    compiled = [(b, re.compile(r, re.I)) for b, r in BUCKETS]
    for e in kernels:
        name, dur = e.get("name", ""), float(e.get("dur", 0))
        by_name[name[:110]] += dur
        bucket = next((b for b, rx in compiled if rx.search(name)), "other")
        by_bucket[bucket] += dur
    # Union of kernel intervals across streams, for idle time.
    ivs = sorted((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0))) for e in kernels)
    busy, cur_s, cur_e = 0.0, *ivs[0]
    for s, e in ivs[1:]:
        if s > cur_e:
            busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    span = ivs[-1][1] - ivs[0][0]
    total = sum(by_bucket.values())
    print(f"kernels={len(kernels)} span={span / 1e3:.1f} ms busy={busy / 1e3:.1f} ms "
          f"idle={(span - busy) / span * 100:.1f}% kernel_sum={total / 1e3:.1f} ms")
    for b, t in by_bucket.most_common():
        print(f"  {b:18s} {t / 1e3:9.2f} ms  {t / total * 100:5.1f}%")
    print(f"top {a.top} kernels:")
    for n, t in by_name.most_common(a.top):
        print(f"  {t / 1e3:8.2f} ms {t / total * 100:5.1f}%  {n}")


if __name__ == "__main__":
    main()
