"""Per-step token histogram from aiperf's server_metrics_export.json (vllm:iteration_tokens_total) for each run."""
import json, sys
for d in sys.argv[1:]:
    j = json.load(open(d + "/aiperf_artifacts/server_metrics_export.json"))
    s = j["metrics"]["vllm:iteration_tokens_total"]["series"][0]["stats"]
    b = j["metrics"]["vllm:iteration_tokens_total"]["series"][0]["buckets"]
    tot = b["+Inf"]
    le = {k: v / tot for k, v in b.items()}
    print(f"{d:30s} steps {s['count']:.0f} ({s['count_rate']:.1f}/s) tokens/step avg {s['avg']:.1f} p50 {s['p50_estimate']:.1f} p90 {s['p90_estimate']:.1f} "
          f"<=8 {le['8.0']:.2f} <=16 {le['16.0']:.2f} <=128 {le['128.0']:.3f} >1024 {1-le['1024.0']:.4f}")
