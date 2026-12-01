"""Print one line per `vllm bench serve` result: throughput, latency, acceptance.

usage: summarize.py <results_dir> [<results_dir> ...]
"""

import json
import pathlib
import sys

for d in sys.argv[1:]:
    files = sorted(pathlib.Path(d).glob("c*.json"), key=lambda p: int(p.stem[1:]))
    for f in files:
        r = json.loads(f.read_text())
        n = r["completed"]
        out = r["output_throughput"]
        tpot = r["mean_tpot_ms"]
        acc = r.get("spec_decode_acceptance_length")
        acc_s = f"  AL={acc:.2f}" if acc else ""
        print(
            f"{pathlib.Path(d).name:28s} c={f.stem[1:]:>3s} n={n:<4d} "
            f"out={out:7.0f} tok/s ({out / 8:5.0f}/GPU)  TTFT={r['mean_ttft_ms']:6.0f} ms  "
            f"TPOT={tpot:5.1f} ms ({1000 / tpot:5.1f} tok/s/user)  "
            f"mean_out={r['total_output_tokens'] / n:5.0f}{acc_s}"
        )
