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
COND = [("N", "no insertion"), ("U", "neutral sentence"), ("A", "committed answer"), ("A_KVlo", "A, early-middle K/V neutral"),
        ("A_KVloeq", "A, equal-size early-middle K/V neutral"), ("A_KVhi", "A, late K/V neutral"), ("A_KVall", "A, all-layer K/V neutral")]
COL = {"N": "#9e9e9e", "U": "#bdbdbd", "A": "#1f77b4", "A_KVlo": "#d62728", "A_KVloeq": "#ff9896", "A_KVhi": "#2ca02c", "A_KVall": "#7f7f7f"}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
eff = []
for j, m in enumerate(("r7", "q4")):
    D = pd.concat([pd.DataFrame([json.loads(l) for l in open(f)]) for f in (I / f"confirm_v30_inskv_{m}.jsonl", I / f"confirm_v31_loeq_{m}.jsonl") if f.exists()])
    W = D.pivot_table(index="rid", columns="condition", values="close_within_512")
    cs = [(c, lab) for c, lab in COND if c in W]
    for i, (c, lab) in enumerate(cs):
        x = W[c].dropna().to_numpy(); b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
        ax[j].bar(i, x.mean(), color=COL[c], yerr=[[x.mean() - np.quantile(b, .025)], [np.quantile(b, .975) - x.mean()]], capsize=2)
    ax[j].set_xticks(range(len(cs))); ax[j].set_xticklabels([lab for _, lab in cs], rotation=40, ha="right", fontsize=7)
    ax[j].set_ylabel("closure within 512 steps"); ax[j].set_title(f"{'ab'[j]}  {NAMES[m]} (n={len(W.dropna(subset=['A']))})", fontsize=9, loc="left")
    for a_, b_, lab in (("A", "N", "A - N"), ("A", "A_KVlo", "A - A(early-middle K/V)"), ("A_KVhi", "A_KVlo", "late - early-middle"),
                        ("A_KVhi", "A", "A(late K/V) - A"), ("A", "A_KVloeq", "A - A(equal-size early-middle)")):
        if a_ in W and b_ in W:
            d = (W[a_] - W[b_]).dropna().to_numpy(); b = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            eff.append((m, lab, d.mean(), np.quantile(b, .025), np.quantile(b, .975)))
labs = list(dict.fromkeys(e[1] for e in eff))
for k, m in enumerate(("r7", "q4")):
    E = [e for e in eff if e[0] == m]
    for e in E:
        y = labs.index(e[1]) + (0.18 if k == 0 else -0.18)
        ax[2].errorbar(e[2], y, xerr=[[e[2] - e[3]], [e[4] - e[2]]], fmt="o" if k == 0 else "s", color=["#1f77b4", "#ff7f0e"][k], ms=4, capsize=2,
                       label=NAMES[m] if e is E[0] else None)
ax[2].axvline(0, color="k", lw=0.6); ax[2].axvspan(-0.08, 0.08, color="0.92", zorder=0)
ax[2].set_yticks(range(len(labs))); ax[2].set_yticklabels(labs, fontsize=7); ax[2].invert_yaxis()
ax[2].set_xlabel("paired difference in closure (95% CI)"); ax[2].set_title("c  Paired effects", fontsize=9, loc="left"); ax[2].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig_m9_v30.png", dpi=200, bbox_inches="tight"); print("fig_m9_v30.png")
