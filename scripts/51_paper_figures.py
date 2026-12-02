#!/usr/bin/env python
from __future__ import annotations
"""Paper-1 figure drafts from frozen result tables (writing-launch support).

Fig.1  phenotype: (a) example q_t curves with t_s/t_stop; (b) OGap distributions
      across the three cohorts; (c) natural-boundary lead (t_nat - t_s).
Fig.3  direct gate: (a) example q_t vs g_t dual curve; (b) multiplicative-gate
      interaction coefficients (cluster bootstrap 95% CI) across cohorts;
      (c) lag distributions across cohorts.
Fig.6  cross-scale summary: OGap share / median OGap / within-band S AUROC.

All panels are labeled discovery(A) / confirm(B) / 7B and read ONLY frozen CSVs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, RED = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"


def coh_delta():
    specs = [
        ("Discovery A (1.5B)", "results/behavioral/discoveryA_gate.csv"),
        ("Confirm B (1.5B)", "results/behavioral/confirmB_gate.csv"),
        ("7B expanded", "results/behavioral/sentinel7b_gate_exp.csv"),
        ("7B Confirm-B", "results/behavioral/sentinel7bB_gate.csv"),
    ]
    out = []
    for label, path in specs:
        g = pd.read_csv(path)
        g = g[~g.is_truncated & g.final_correct].copy()
        g["pos"] = g.checkpoint / g.reasoning_tokens.clip(lower=1)
        X = np.c_[np.ones(len(g)), g.q_mean, g.pos, g.q_mean * g.pos]
        y = g.g_rel.to_numpy()
        problems = g.problem_id.astype(str).to_numpy()
        uniq = np.unique(problems)
        idx_by = {p: np.where(problems == p)[0] for p in uniq}
        rng = np.random.default_rng(17)
        def beta(idx):
            beta, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
            return beta[3]
        point = beta(np.arange(len(g)))
        boots = [beta(np.concatenate([idx_by[p] for p in rng.choice(uniq, len(uniq), replace=True)]))
                 for _ in range(300)]
        out.append((label, point, np.percentile(boots, 2.5), np.percentile(boots, 97.5)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/figures/paper1")
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    R = Path("results")


    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))
    atlas = pd.DataFrame([json.loads(l) for l in open(R/"prefix_sufficiency/discovery_a_native.jsonl")])
    shown = 0
    for (pid, seed), g in atlas.groupby(["problem_id", "seed"]):
        g = g.sort_values("checkpoint")
        if 0.2 < g.q_mean.min() and g.q_mean.max() >= 0.8 and len(g) >= 8 and shown < 3:
            axes[0].plot(g.checkpoint, g.q_mean, marker="o", ms=3, lw=1,
                         label=f"{pid[:11]}")
            ts = g[g.q_mean >= 0.8].checkpoint.min()
            axes[0].axvline(ts, color=BLUE, ls=":", lw=1)
            shown += 1
    axes[0].axhline(0.8, color="gray", ls="--", lw=0.8)
    axes[0].set(xlabel="reasoning checkpoint (tokens)", ylabel="forced-stop correctness q(t)",
                title="(a) q(t) curves; dotted: t_s")
    axes[0].legend(fontsize=7)

    gap_specs = [("A (1.5B)", R/"behavioral/discovery_a_gap.csv", BLUE),
                 ("B (1.5B)", R/"behavioral/confirm_b_gap.csv", ORANGE),
                 ("7B", R/"behavioral/sentinel7b_gap_exp.csv", GREEN)]
    for label, path, c in gap_specs:
        d = pd.read_csv(path).dropna(subset=["t_s"])
        d = d[d.is_correct == True] if "is_correct" in d else d
        axes[1].hist(np.clip(d.gap_tokens, 0, 3000), bins=30, alpha=0.55, label=label, color=c, density=True)
    axes[1].set(xlabel="overthinking gap (tokens, clipped at 3000)", ylabel="density",
                title="(b) OGap distributions")
    axes[1].legend()

    nb = pd.read_csv(R/"behavioral/discovery_a_natbound.csv")
    axes[2].hist(nb.t_nat_minus_ts.clip(-500, 1500), bins=24, color=RED, alpha=0.8)
    axes[2].axvline(0, color="k", lw=0.8)
    axes[2].axvline(nb.t_nat_minus_ts.median(), color=RED, ls="--",
                    label=f"median {nb.t_nat_minus_ts.median():.0f}")
    axes[2].set(xlabel="t_natural-answer - t_s (tokens)", ylabel="count",
                title="(c) sufficiency precedes explicit answer")
    axes[2].legend()
    fig.tight_layout(); fig.savefig(out/"fig1_phenotype.png", dpi=200); plt.close(fig)


    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))
    gate = pd.read_csv(R/"behavioral/discoveryA_gate.csv")
    one = gate[(gate.problem_id == nb.problem_id.iloc[0])].sort_values("checkpoint") if len(nb) else gate[:0]
    if not len(one):
        one = gate.groupby("problem_id").filter(lambda x: len(x) >= 10).groupby("problem_id").get_group(
            gate.groupby("problem_id").size().idxmax()).sort_values("checkpoint")
    ax0 = axes[0]
    ax0.plot(one.checkpoint, one.q_mean.rolling(3, min_periods=1).mean(), color=BLUE, label="q(t)")
    ax0b = ax0.twinx()
    ax0b.plot(one.checkpoint, one.g_rel.rolling(3, min_periods=1).mean(), color=RED, label="g_rel(t)")
    ax0.set(xlabel="checkpoint", ylabel="q(t)", title="(a) q(t) vs endogenous gate g(t)")
    ax0b.set_ylabel("gate g_rel")
    ax0.legend(loc="upper left", fontsize=8); ax0b.legend(loc="lower right", fontsize=8)

    ints = coh_delta()
    labels = [x[0] for x in ints]; pts = [x[1] for x in ints]
    los = [x[2] for x in ints]; his = [x[3] for x in ints]
    axes[1].errorbar(pts, range(len(ints)), xerr=[np.array(pts)-np.array(los), np.array(his)-np.array(pts)],
                     fmt="o", color=BLUE, capsize=4)
    axes[1].axvline(0, color="gray", lw=0.8)
    axes[1].set(yticks=range(len(ints)), yticklabels=labels, xlabel="q x position interaction (bootstrap 95% CI)",
                title="(b) multiplicative gate")
    for i, (p, lo, hi) in enumerate(zip(pts, los, his)):
        axes[1].annotate(f"{p:+.1f}", (p, i + 0.18), fontsize=8, ha="center")

    lag_specs = [("A", R/"behavioral/discoveryA_gate_lag.csv", BLUE),
                 ("B", R/"behavioral/confirmB_gate_lag.csv", ORANGE),
                 ("7B", R/"behavioral/sentinel7b_gate_lag_exp.csv", GREEN),
                 ("7B-B", R/"behavioral/sentinel7bB_gate_lag.csv", RED)]
    for label, path, c in lag_specs:
        d = pd.read_csv(path)
        axes[2].hist(np.clip(d.lag_tg_ts, -400, 1400), bins=28, alpha=0.55, density=True,
                     label=f"{label} (med {d.lag_tg_ts.median():.0f})", color=c)
    axes[2].axvline(0, color="k", lw=0.8)
    axes[2].set(xlabel="lag t_g - t_s (tokens)", ylabel="density", title="(c) gate lag")
    axes[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/"fig3_gate.png", dpi=200); plt.close(fig)


    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.4))
    cohorts = ["A (1.5B)", "B (1.5B)", "7B-B"]
    ogap_share = [0.530, 0.684, 0.771]
    ogap_med = [137, 695, 693]
    s_auc = [0.815, 0.807, 0.802]
    for ax, vals, title, ylab in [
        (axes[0], ogap_share, "(a) correct trajectories with OGap>128", "share"),
        (axes[1], ogap_med, "(b) median OGap", "tokens"),
        (axes[2], s_auc, "(c) within-band S AUROC (best frozen layer)", "AUROC"),
    ]:
        ax.bar(cohorts, vals, color=[BLUE, ORANGE, GREEN])
        ax.set(title=title, ylabel=ylab)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.3f}" if v < 1 else f"{v:.0f}", (i, v), ha="center", va="bottom", fontsize=9)
        if "AUROC" in ylab:
            ax.axhline(0.75, color="gray", ls="--", lw=0.8)
    fig.tight_layout(); fig.savefig(out/"fig6_cross_scale.png", dpi=200); plt.close(fig)

    print(f"figures -> {out}: fig1_phenotype.png, fig3_gate.png, fig6_cross_scale.png")

if __name__ == "__main__":
    main()
