"""Append tuned AITER bf16 GEMM rows to AITER's table, skipping shapes any of AITER's bf16 tables already holds."""
import csv
import glob
import importlib.util
import os
import sys

# the package directory without importing aiter (its import probes the GPU)
base = os.path.join(os.path.dirname(importlib.util.find_spec("aiter").origin), "configs")
KEY = ("gfx", "cu_num", "M", "N", "K", "bias", "dtype", "outdtype", "scaleAB", "bpreshuffle")
have = set()
for f in [os.path.join(base, "bf16_tuned_gemm.csv")] + glob.glob(os.path.join(base, "model_configs", "*bf16_tuned_gemm*.csv")):
    for r in csv.DictReader(open(f)):
        if r.get("gfx"):
            have.add(tuple(r[k] for k in KEY))
rows = [r for r in csv.DictReader(open(sys.argv[1])) if tuple(r[k] for k in KEY) not in have]
table = os.path.join(base, "bf16_tuned_gemm.csv")
fields = next(csv.reader(open(table)))
with open(table, "a", newline="") as f:
    csv.DictWriter(f, fieldnames=fields, extrasaction="ignore").writerows(rows)
print(f"added {len(rows)} tuned GEMM rows to {table}")
