#!/usr/bin/env python
from __future__ import annotations
"""Revised Paper 1 Fig. 3b: q x progress interaction under alternative specifications.

Reads the table written by 59_gate_interaction_online.py. Specifications (progress variable):
  original            pos = checkpoint / final length, all checkpoints (historical headline)
  no ck0              same, prompt-end checkpoint (t=0) removed
  online, no ck0      absolute position (per 1000 tokens), t=0 removed
  online, cut128      absolute position, t=0 removed and last 128 tokens before </think> removed (exploratory)
  within, cut128      same with trajectory fixed effects (exploratory)
Error bars are 95% intervals from problem-clustered SEs. The two panels use different units
(unit-length progress vs per-1000-token), so each panel has its own axis.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SPECS = [
    ("Ma_pos_final", "original (all checkpoints)", "#b2182b"),
    ("Ma_pos_final_no_ck0", "original, t=0 removed", "#ef8a62"),
    ("Mb_pos_abs", "online position, t=0 removed", "#67a9cf"),
    ("Me_pos_abs_cut128", "online, t=0 + last 128 removed*", "#2166ac"),
    ("Me_pos_abs_within_cut128", "within-traj., same removal*", "#053061"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="gate_interaction_online_robustness.csv")
    ap.add_argument("--out", default="fig3b_interaction_revised.png")
    args = ap.parse_args()
    d = pd.read_csv(args.table)
    cohorts = ["A_1.5B", "B_1.5B", "7B_sent", "7B_B"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1, 1]})
    for ax, subset, title in ((axes[0], SPECS[:2], "progress = t / final length (unit scale)"),
                              (axes[1], SPECS[2:], "progress = absolute position (per 1000 tokens)")):
        for si, (key, label, color) in enumerate(subset):
            for ci, c in enumerate(cohorts):
                r = d[(d.cohort == c) & (d.model == key)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = ci + (si - (len(subset) - 1) / 2) * 0.2
                ax.errorbar(r.interaction, y, xerr=1.96 * r.interaction_se, fmt="o", color=color, ms=5, capsize=2,
                            label=label if ci == 0 else None)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(range(len(cohorts)))
        ax.set_yticklabels(cohorts)
        ax.invert_yaxis()
        ax.set_xlabel("q x progress interaction on g_rel (95% CI, problem-clustered)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False)
    fig.suptitle("The interaction collapses when the prompt-end checkpoint is removed; a small effect remains\n"
                 "under post-hoc windows (*exploratory)", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print("saved", args.out)


if __name__ == "__main__":
    main()
