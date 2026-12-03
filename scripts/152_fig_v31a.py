#!/usr/bin/env python
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

I, OUT = Path("results/interventions"), Path("paper/figs")
rng = np.random.default_rng(0)
NAMES = {"r7": "R1-Distill-Qwen-7B", "q4": "Qwen3-4B"}
COND = [("N0", "no mask", "#9e9e9e"), ("MS", "explicit answer\nstatements hidden", "#d62728"), ("MI", "matched intermediate\nconclusions hidden", "#ff9896"),
        ("MC", "ordinary text\nhidden", "#bdbdbd"), ("MB", "all broad-marker\nspans hidden", "#8c564b")]
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
eff = []
for j, m in enumerate(("r7", "q4")):
    D = pd.concat([pd.DataFrame([json.loads(l) for l in open(f)]) for f in (I / f"confirm_v31_strict_{m}.jsonl", I / f"confirm_v31_strict_{m}_rev.jsonl") if f.exists()])
    W = D.drop_duplicates(["traj", "condition"]).pivot_table(index="traj", columns="condition", values="close_within_256").dropna()
    for i, (c, lab, col) in enumerate(COND):
        x = W[c].to_numpy(); b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
        ax[j].bar(i, x.mean(), color=col, yerr=[[x.mean() - np.quantile(b, .025)], [np.quantile(b, .975) - x.mean()]], capsize=2)
    ax[j].set_xticks(range(len(COND))); ax[j].set_xticklabels([lab for _, lab, _ in COND], rotation=35, ha="right", fontsize=8)
    ax[j].set_ylabel("closure within 256 steps", fontsize=9); ax[j].set_title(f"{'ab'[j]}  {NAMES[m]} (n={len(W)})", fontsize=10, loc="left")
    for a_, b_, lab in (("N0", "MS", "no mask - statements hidden"), ("MI", "MS", "conclusions hidden - statements hidden"), ("MC", "MS", "text hidden - statements hidden")):
        d = (W[a_] - W[b_]).to_numpy(); b = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        eff.append((m, lab, d.mean(), np.quantile(b, .025), np.quantile(b, .975)))
labs = list(dict.fromkeys(e[1] for e in eff))
for k, m in enumerate(("r7", "q4")):
    E = [e for e in eff if e[0] == m]
    for e in E:
        y = labs.index(e[1]) + (0.15 if k == 0 else -0.15)
        ax[2].errorbar(e[2], y, xerr=[[e[2] - e[3]], [e[4] - e[2]]], fmt="o" if k == 0 else "s", color=["#1f77b4", "#ff7f0e"][k], ms=5, capsize=2,
                       label=NAMES[m] if e is E[0] else None)
ax[2].axvline(0, color="k", lw=0.6); ax[2].set_yticks(range(len(labs))); ax[2].set_yticklabels(labs, fontsize=8); ax[2].invert_yaxis()
ax[2].set_xlabel("paired difference in closure (95% CI)", fontsize=9); ax[2].set_title("c  Pre-registered contrasts (H1-H3)", fontsize=10, loc="left")
ax[2].legend(fontsize=8, frameon=False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_m5b_strict.{ext}", dpi=300, bbox_inches="tight")
print("fig_m5b_strict.png")
