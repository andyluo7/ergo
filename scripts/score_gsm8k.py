"""Summarize a gsm8k_eval.py results file: accuracy, truncations, sample failures."""
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
n = len(rows)
ok = sum(r["ok"] for r in rows)
truncated = sum(r["finish"] == "length" for r in rows)
mean_toks = sum(r["ctoks"] for r in rows) / n
print(f"GSM8K {ok}/{n} = {ok / n:.4f}  truncated={truncated}  mean_completion_toks={mean_toks:.0f}")
for r in [r for r in rows if not r["ok"]][: int(sys.argv[2]) if len(sys.argv) > 2 else 8]:
    tail = r["content"][-160:].replace("\n", " ")
    print(f"  #{r['i']} pred={r['pred']} gold={r['gold']} finish={r['finish']} | {tail}")
