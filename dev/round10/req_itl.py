"""Per-request token delivery from aiperf's profile_export.jsonl (profiling phase only): output tokens, decode time,
tokens per streamed chunk, per-request mean inter-token latency (decode time / (tokens - 1)) percentiles."""
import json, sys, statistics as st
for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(d + "/aiperf_artifacts/profile_export.jsonl")]
    rows = [r for r in rows if r["metadata"].get("benchmark_phase") == "profiling" and not r["metadata"].get("was_cancelled")]
    itl, chunk, osl, dec = [], [], [], []
    for r in rows:
        m = r["metrics"]; n = m.get("output_sequence_length", {}).get("value", 0)
        dd = m.get("decode_duration", {}).get("value", 0); ch = m.get("http_req_chunks_received", {}).get("value", 0)
        if n > 16 and dd > 0:
            itl.append(dd / (n - 1)); osl.append(n); dec.append(dd)
            if ch: chunk.append(n / ch)
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
    print(f"{d.split('/')[-1]:32s} reqs {len(itl)} osl p50 {q(osl,.5):.0f}  ITL/req p50 {q(itl,.5):.2f} p90 {q(itl,.9):.2f} ms  tokens/chunk p50 {q(chunk,.5):.2f} mean {st.mean(chunk):.2f}")
