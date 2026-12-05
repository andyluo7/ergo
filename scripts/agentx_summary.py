"""One line per AgentX point: client throughput and latency (aiperf), and the server's prefix-cache hit rate,
acceptance length and preemptions over the run (vLLM counters before and after)."""
import glob
import json
import os
import re
import sys


def counters(path):
    out = {}
    for line in open(path):
        m = re.match(r"^(vllm:[a-z_]+)(\{[^}]*\})? ([0-9.eE+-]+)$", line.strip())
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


def main(d):
    b, a = counters(f"{d}/metrics_before.txt"), counters(f"{d}/metrics_after.txt")
    dv = {k: a.get(k, 0) - b.get(k, 0) for k in a}
    hit = dv.get("vllm:prefix_cache_hits_total", 0) / max(dv.get("vllm:prefix_cache_queries_total", 0), 1)
    drafts = dv.get("vllm:spec_decode_num_drafts_total", 0)
    al = 1 + dv.get("vllm:spec_decode_num_accepted_tokens_total", 0) / drafts if drafts else float("nan")
    files = glob.glob(f"{d}/aiperf_artifacts/**/profile_export_aiperf.json", recursive=True)
    stats = json.load(open(files[0])) if files else {}

    def pick(name, stat="avg"):
        v = stats.get(name, {}).get(stat)
        return float("nan") if v is None else v

    print(f"{os.path.basename(d):30s} out={pick('output_token_throughput'):.0f} tok/s "
          f"in={pick('input_token_throughput'):.0f} tok/s req={pick('request_count'):.0f} "
          f"err={pick('request_error_rate'):.1f}% "
          f"TTFT p50/p90/p99={pick('time_to_first_token', 'p50'):.0f}/{pick('time_to_first_token', 'p90'):.0f}/"
          f"{pick('time_to_first_token', 'p99'):.0f} ms "
          f"ITL p50/p99={pick('inter_token_latency', 'p50'):.2f}/{pick('inter_token_latency', 'p99'):.1f} ms "
          f"intvty p50={pick('output_token_throughput_per_user', 'p50'):.0f} "
          f"e2e p50/p99={pick('request_latency', 'p50') / 1e3:.1f}/{pick('request_latency', 'p99') / 1e3:.1f} s "
          f"prefix_hit={hit:.3f} (theory {pick('theoretical_prefix_cache_hit') / 100:.3f}) AL={al:.2f} "
          f"preempt={dv.get('vllm:num_preemptions_total', 0):.0f}")


if __name__ == "__main__":
    main(sys.argv[1])
