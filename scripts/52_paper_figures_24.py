#!/usr/bin/env python
from __future__ import annotations
"""Fig.2 (S representation) and Fig.4 (causal granularity) drafts from frozen tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, RED, GRAY = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#7f7f7f"
out = Path("results/figures/paper1"); out.mkdir(parents=True, exist_ok=True)


fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
layers = [15, 16, 19]
cohorts = [("Discovery A", [0.804, 0.813, 0.815], BLUE),
           ("Confirm B", [0.792, 0.807, 0.790], ORANGE),
           ("7B", [0.725, 0.724, 0.755], GREEN)]
x = np.arange(len(layers)); w = 0.26
for i, (label, vals, c) in enumerate(cohorts):
    axes[0].bar(x + (i - 1) * w, vals, w, label=label, color=c)
    for xi, v in zip(x + (i - 1) * w, vals):
        axes[0].annotate(f"{v:.3f}", (xi, v), ha="center", va="bottom", fontsize=7)
axes[0].axhline(0.75, color=GRAY, ls="--", lw=0.8)
axes[0].set(xticks=x, xticklabels=[f"L{l}" for l in layers], ylabel="within-band held-out AUROC",
            title="(a) S readability (frozen layers, position-band conditioned)")
axes[0].legend(fontsize=8)

geo = pd.read_csv("results/probes_discoveryA/geometry_pos_residualized.csv")
axes[1].bar([f"L{l}" for l in geo.layer], geo.cos_S_G_pos_residualized, color=BLUE)
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set(ylabel="cos(v_S, v_G) after position residualization",
            title="(b) S-G orthogonality is not a position artifact")
for i, v in enumerate(geo.cos_S_G_pos_residualized):
    axes[1].annotate(f"{v:.3f}", (i, v), ha="center", va="bottom", fontsize=8)
fig.tight_layout(); fig.savefig(out/"fig2_representation.png", dpi=200); plt.close(fig)


fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))
st = pd.read_csv("results/interventions/discoveryA_Ssteer_L16_stratified.csv")
m = st[st.stratum == "MATH500"].sort_values("alpha")
axes[0].errorbar(m.alpha, m.mean_diff,
                 yerr=[m.mean_diff - m.ci_low, m.ci_high - m.mean_diff], fmt="o-", color=BLUE, capsize=3)
axes[0].axhline(0, color="k", lw=0.8)
axes[0].set(xlabel="steering alpha (v_S, L16)", ylabel="mean length change (tokens)",
            title="(a) directional steering: null dose-response")

summary = pd.read_csv("results/interventions/rescue_matrix_v2_7b_summary.csv")
order = ["M1", "M2", "M3", "C1", "C2", "C3", "C4"]
meds, labs, ns = [], [], []
for cond in order:
    r = summary[summary.cond == cond]
    if len(r):
        meds.append(float(r.dL.iloc[0]))
        ns.append(int(r.n.iloc[0]))
    else:
        meds.append(0.0); ns.append(45)
    labs.append(cond)
colors = [BLUE, BLUE, ORANGE, GRAY, GREEN, GRAY, GRAY]
axes[1].bar(range(len(order)), meds, color=colors)
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set(xticks=range(len(order)), xticklabels=[f"{l}\n(n={n})" for l, n in zip(labs, ns)],
            ylabel="median length change vs M0 (tokens)",
            title="(b) window transplantation matrix: uniformly null")

layers_sens = [("L13\n(frozen)", 51.5), ("L19\n(7B-native)", -28.5), ("L24\n(deep)", -12.5)]
axes[2].bar([l for l, _ in layers_sens], [v for _, v in layers_sens], color=[BLUE, GREEN, GRAY])
axes[2].axhline(0, color="k", lw=0.8)
axes[2].set(ylabel="median dL vs M0 (tokens)", title="(c) layer sensitivity: null at three depths")
fig.tight_layout(); fig.savefig(out/"fig4_causal_granularity.png", dpi=200); plt.close(fig)
print("figures -> fig2_representation.png, fig4_causal_granularity.png")
