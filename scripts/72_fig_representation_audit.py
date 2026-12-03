#!/usr/bin/env python
from __future__ import annotations
"""Fig.2 and Fig.6(c) rebuilt from results/probes_audit (66_band_probe.py outputs) instead of hard-coded values.

Fig.2 (a) progress bands, (b) absolute-position bands: within-band held-out AUROC at layer 19 for the sufficiency probe
against position-only (progress + absolute checkpoint) and position + final length baselines evaluated in the same bands,
all trajectories; (c) S-G orthogonality after position residualisation (Discovery A).
Fig.6: (a)(b) phenotype summary, (c) probe minus position-only increment with problem-clustered 95% CI (layer 19).
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, RED, GRAY = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#7f7f7f"
A = Path("results/probes_audit")
COH = [("discA", "A (1.5B)"), ("confB", "B (1.5B)"), ("s7b", "7B sentinel"), ("s7bB", "7B-B")]
LAYER = "19"


def load(name, sub, bands):
    d = pd.read_csv(A / f"band_{name}_{sub}_{bands}.csv")
    d["layer"] = d.layer.astype(str)
    base = d.set_index("layer").band_auc
    r = d[d.layer == LAYER].iloc[0]
    return dict(probe=r.band_auc, pos=base["pos_only"], poslen=base["pos_plus_final_len"],
                d=r.band_auc - base["pos_only"], lo=r.minus_pos_lo, hi=r.minus_pos_hi)


def main():
    outs = [Path("results/figures/paper1"), Path("paper/figs")]
    for o in outs:
        o.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 4, figsize=(19, 3.8), gridspec_kw={"width_ratios": [1.25, 1.25, 1, 1.15]})
    x = np.arange(len(COH)); w = 0.26
    for ax, bands, title in ((axes[0], "progress", "(a) bands of normalised progress"),
                             (axes[1], "abs", "(b) bands of absolute position (online)")):
        vals = [load(n, "all", bands) for n, _ in COH]
        for i, (key, lab, c) in enumerate((("probe", "S probe (L19)", BLUE), ("pos", "position only", GRAY),
                                           ("poslen", "position + final length", "#bbbbbb"))):
            ys = [v[key] for v in vals]
            ax.bar(x + (i - 1) * w, ys, w, label=lab, color=c)
            if key == "probe":
                for xi, v in zip(x + (i - 1) * w, vals):
                    ax.annotate(f"+{v['d']:.2f}" if v["d"] >= 0 else f"{v['d']:.2f}", (xi, v["probe"]),
                                ha="center", va="bottom", fontsize=7)
        ax.set(xticks=x, xticklabels=[l for _, l in COH], ylim=(0.45, 0.9), ylabel="within-band held-out AUROC", title=title)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].legend(fontsize=7, loc="upper right")
    geo = pd.read_csv("results/probes_discoveryA/geometry_pos_residualized.csv")
    axes[2].bar([f"L{l}" for l in geo.layer], geo.cos_S_G_pos_residualized, color=BLUE)
    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set(ylabel="cos(v_S, v_G), position-residualised", title="(c) S-G orthogonality (Discovery A)")
    for i, v in enumerate(geo.cos_S_G_pos_residualized):
        axes[2].annotate(f"{v:.3f}", (i, v), ha="center", va="bottom", fontsize=8)
    global A
    keep = A
    for j, (src, lab, c) in enumerate(((Path("results/probes_audit"), "all checkpoints", BLUE), (Path("results/probes_R8"), "refined checkpoints (R=8)", ORANGE))):
        A = src
        vals = [load(n, "all", "abs") for n, _ in COH]
        xs = x + (j - 0.5) * 0.34
        axes[3].errorbar(xs, [v["d"] for v in vals], yerr=[[v["d"] - v["lo"] for v in vals], [v["hi"] - v["d"] for v in vals]],
                         fmt="o", color=c, capsize=3, label=lab)
    A = keep
    axes[3].axhline(0, color="k", lw=0.8)
    axes[3].set(xticks=x, xticklabels=[l for _, l in COH], ylabel="probe minus position-only AUROC",
                title="(d) increment over position, 95% problem-clustered CI")
    axes[3].tick_params(axis="x", labelsize=8); axes[3].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for o in outs:
        fig.savefig(o / "fig2_representation.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.4))
    cohorts = ["A (1.5B)", "B (1.5B)", "7B-B"]
    for ax, vals, title, ylab in ((axes[0], [0.530, 0.684, 0.771], "(a) correct trajectories with OGap>128", "share"),
                                  (axes[1], [137, 695, 693], "(b) median OGap", "tokens")):
        ax.bar(cohorts, vals, color=[BLUE, ORANGE, GREEN]); ax.set(title=title, ylabel=ylab)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.3f}" if v < 1 else f"{v:.0f}", (i, v), ha="center", va="bottom", fontsize=9)
    labs, ds, err_lo, err_hi, cols = [], [], [], [], []
    for (n, lab), c in zip(COH, [BLUE, ORANGE, GREEN, RED]):
        for sub, mk in (("all", ""), ("completed", " (compl.)")):
            v = load(n, sub, "progress")
            labs.append(lab + mk); ds.append(v["d"]); err_lo.append(v["d"] - v["lo"]); err_hi.append(v["hi"] - v["d"]); cols.append(c)
    axes[2].bar(range(len(ds)), ds, color=cols, yerr=[err_lo, err_hi], capsize=3)
    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set(xticks=range(len(ds)), ylabel="probe - position AUROC", title="(c) S readability beyond position (L19, 95% CI)")
    axes[2].set_xticklabels(labs, rotation=45, ha="right", fontsize=7)
    fig.tight_layout()
    for o in outs:
        fig.savefig(o / "fig6_cross_scale.png", dpi=200)
    plt.close(fig)
    print("figures -> fig2_representation.png, fig6_cross_scale.png")


if __name__ == "__main__":
    main()
