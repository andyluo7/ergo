"""Ergo AgentX Pareto: MI350X (vLLM) measured points vs SGLang B200 measured points.
usage: python3 pareto.py points.csv out.png [title]   (csv: system,label,conc,tput_per_gpu,p90_intvty)
System "MI350X mono" (optional) is drawn as unconnected hollow markers: monokernel points, not part of the recipe."""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open(sys.argv[1])))
COLORS = {"MI350X": "#d62728", "B200": "#1f77b4"}


def frontier(pts):
    pts = sorted(pts, key=lambda p: -p[0])  # by interactivity desc
    out, best = [], -1
    for x, y, lab in pts:
        if y > best:
            out.append((x, y, lab))
            best = y
    return out


fig, ax = plt.subplots(figsize=(10, 6.5))
for system in ("MI350X", "B200"):
    pts = [(float(r["p90_intvty"]), float(r["tput_per_gpu"]), r["label"]) for r in rows if r["system"] == system]
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=22, color=COLORS[system], alpha=0.35)
    fr = frontier(pts)
    ax.plot([p[0] for p in fr], [p[1] for p in fr], "-o", color=COLORS[system], ms=6, lw=2,
            label=f"{system} ({'vLLM, Ergo MXFP4, 8x MI350X' if system == 'MI350X' else 'SGLang, Ergo, 8x B200'})")
    for x, y, lab in fr:
        mi = system == "MI350X"  # MI350X labels up-left, B200 down-right, so the two frontiers' labels don't collide
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=(-5, 6) if mi else (6, -12),
                    ha="right" if mi else "left", fontsize=7.5, color=COLORS[system])
ax.set_xlabel("P90 interactivity (tok/s/user)")
ax.set_ylabel("Total throughput per GPU (tok/s)")
mono = [(float(r["p90_intvty"]), float(r["tput_per_gpu"]), r["label"]) for r in rows if r["system"] == "MI350X mono"]
if mono:
    ax.scatter([p[0] for p in mono], [p[1] for p in mono], s=60, facecolors="none", edgecolors=COLORS["MI350X"], lw=1.5,
               label="MI350X + MoE-layer monokernel (WIP, not in the recipe)")
    for x, y, lab in mono:
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=(5, -12), fontsize=7.5, color=COLORS["MI350X"])
ax.set_title(sys.argv[3] if len(sys.argv) > 3 else
             "Ergo AgentX (cc-traces-weka, golden AL k6 3.96): MI350X vLLM vs B200 SGLang, measured")
ax.grid(alpha=0.3)
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=150)
print("saved", sys.argv[2])
