#!/usr/bin/env python
from __future__ import annotations
"""Paper 1 Fig. 4 (v3): positive controls and the gap design. Reads 58_analyze_v3.py summaries."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

I = "results/interventions"


def get(df, cond, ep, col="cond_mean"):
    r = df[(df.condition == cond) & (df.endpoint == ep)]
    return np.nan if r.empty else float(r.iloc[0][col])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/paper1/fig4_v3_causal.png")
    ap.add_argument("--with-7b-gap", action="store_true")
    args = ap.parse_args()
    pc15 = pd.read_csv(f"{I}/positive_controls_v3_1p5b_summary.csv")
    pc7 = pd.read_csv(f"{I}/positive_controls_v3_7b_summary.csv")
    m0 = pd.read_csv(f"{I}/rescue_matrix_v3_1p5b_L19_summary.csv")
    g32 = pd.read_csv(f"{I}/rescue_matrix_v3_1p5b_L19_gap32_summary.csv")
    g128 = pd.read_csv(f"{I}/rescue_matrix_v3_1p5b_L19_gap128_summary.csv")

    fig, ax = plt.subplots(1, 4, figsize=(19, 4.8))

    for pc, lab, c in ((pc15, "1.5B", "#2166ac"), (pc7, "7B", "#b2182b")):
        for layer, ls in (("L27", "-"), ("L19", "--")):
            alphas = [a for a in (0.05, 0.1, 0.2, 0.4, 0.8)]
            y = [get(pc, f"PC1_{layer}_a{a}", "g_rel_mean_at_32", "diff_mean") for a in alphas]
            ax[0].plot(alphas, y, ls, marker="o", color=c, label=f"{lab} {layer}")
    ax[0].set_xscale("log")
    ax[0].set_xticks([0.05, 0.1, 0.2, 0.4, 0.8])
    ax[0].set_xticklabels(["0.05", "0.1", "0.2", "0.4", "0.8"])
    ax[0].minorticks_off()
    ax[0].set_xlabel("alpha (units of mean residual norm)")
    ax[0].set_ylabel("g_rel shift at free step 32 vs M0")
    ax[0].set_title("(a) Writing along the </think> unembedding direction raises g_rel", fontsize=9)
    ax[0].legend(fontsize=8)

    conds = ["PC1_L27_a0.2", "PC1_L27_a0.4", "PC1_L19_a0.8", "PC3_L19_replace", "PC3_L13_replace",
             "PC3_L19_interp", "PC2_L19_a0.2", "NCdir_L19_a0.2", "NCraw_L19"]
    x = np.arange(len(conds))
    ax[1].bar(x - 0.2, [get(pc15, c, "close_within_128") for c in conds], 0.4, label="1.5B", color="#2166ac")
    ax[1].bar(x + 0.2, [get(pc7, c, "close_within_128") for c in conds], 0.4, label="7B", color="#b2182b")
    ax[1].axhline(get(pc15, conds[0], "close_within_128", "baseline_mean"), color="#2166ac", ls=":", lw=1)
    ax[1].axhline(get(pc7, conds[0], "close_within_128", "baseline_mean"), color="#b2182b", ls=":", lw=1)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(conds, rotation=60, ha="right", fontsize=7)
    ax[1].set_ylabel("P(close within 128 free steps)")
    ax[1].set_title("(b) Positive controls (dotted: no-write baseline)", fontsize=9)
    ax[1].legend(fontsize=8)

    mc = ["M1", "M4", "M1i", "C1", "C2", "C4", "C5", "NC"]
    w = 0.26
    xs = np.arange(len(mc))
    for k, (df, lab, col) in enumerate(((m0, "gap 0", "#4d4d4d"), (g32, "gap 32", "#fdae61"), (g128, "gap 128", "#d7191c"))):
        ax[2].bar(xs + (k - 1) * w, [get(df, c, "close_within_128") for c in mc], w, label=lab, color=col)
    ax[2].axhline(get(m0, "M1", "close_within_128", "baseline_mean"), color="k", ls=":", lw=1)
    ax[2].set_xticks(xs)
    ax[2].set_xticklabels(mc)
    ax[2].set_ylabel("P(close within 128 free steps)")
    ax[2].set_title("(c) 1.5B donor-window matrix: effect vanishes with a gap\n"
                    "(gap = natural tokens forced after the window)", fontsize=9)
    ax[2].legend(fontsize=8)
    b32 = pd.read_csv(f"{I}/rescue_matrix_v3_1p5b_blk_gap32_summary.csv")
    b128 = pd.read_csv(f"{I}/rescue_matrix_v3_1p5b_blk_gap128_summary.csv")
    bc = ["M1", "M4", "C1", "C2", "C5"]
    xb = np.arange(len(bc))
    base32 = get(b32, "M1", "close_within_256", "baseline_mean")
    base128 = get(b128, "M1", "close_within_256", "baseline_mean")
    ax[3].bar(xb - 0.2, [get(b32, c, "close_within_256") for c in bc], 0.4, label="gap 32", color="#fdae61")
    ax[3].bar(xb + 0.2, [get(b128, c, "close_within_256") for c in bc], 0.4, label="gap 128", color="#d7191c")
    ax[3].axhline(base32, color="#fdae61", ls=":", lw=1)
    ax[3].axhline(base128, color="#d7191c", ls=":", lw=1)
    ax[3].set_xticks(xb)
    ax[3].set_xticklabels(bc)
    ax[3].set_ylabel("P(close within 256 free steps)")
    ax[3].set_title("(d) 1.5B, write at all layers 13-27: the effect persists\n"
                    "(M1 vs C1 = donor-problem specific part; dotted: no write)", fontsize=9)
    ax[3].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print("saved", args.out)


if __name__ == "__main__":
    main()
