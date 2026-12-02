#!/usr/bin/env python
from __future__ import annotations
"""Fig.5: all pre-registered tests, drawn from the result files (no hard-coded values).
Top row (R1-Distill, MATH, closure within 256 steps): (a) plan v4 persistence; (b) plan v7 cache route; (c) plan v5 stated
answer; (d) plan v6 masking. Bottom row: (e) plan v9 answer insertion and (f) plan v10 phrasing (MATH, 512 steps);
(g) plans v11+v12 on GSM8K (512 steps); (h) plan v13 insertion in Qwen3 (512 steps); (i) plan v14 masking all answer
statements in Qwen3 (256 steps). Bars: mean over recipients; error bars: 95% bootstrap CI of the mean."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

I = Path("results/interventions")
C15, C7, Q4, Q8 = "#1f77b4", "#d62728", "#2ca02c", "#9467bd"


def piv(path, key="pair_id", ep="close_within_256"):
    df = pd.DataFrame([json.loads(l) for l in open(I / path)])
    return df.pivot_table(index=key, columns="condition", values=ep, aggfunc="mean")


def mci(v, seed=0):
    v = np.asarray(v.dropna(), float)
    b = np.random.default_rng(seed).choice(v, size=(3000, len(v))).mean(1)
    return v.mean(), v.mean() - np.quantile(b, .025), np.quantile(b, .975) - v.mean()


def panel(ax, data, conds, labels, title, ylab="closure within 256 steps", ymax=0.75):
    x = np.arange(len(conds)); w = 0.8 / len(data)
    for i, (name, p, c) in enumerate(data):
        ms = [mci(p[k]) if k in p else (np.nan, 0, 0) for k in conds]
        ax.bar(x + (i - (len(data) - 1) / 2) * w, [m[0] for m in ms], w, yerr=[[m[1] for m in ms], [m[2] for m in ms]],
               color=c, label=name, capsize=1.5)
    ax.set_xticks(x, labels, fontsize=7, rotation=35, ha="right")
    ax.set_ylabel(ylab, fontsize=7.5); ax.set_title(title, fontsize=8.5); ax.set_ylim(0, ymax); ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")


def n(p):
    return len(p.dropna(how="all"))


def main():
    fig = plt.figure(figsize=(17, 8.2))
    top, bot = fig.subfigures(2, 1)
    ax = top.subplots(1, 5, gridspec_kw={"width_ratios": [1.5, 1.4, 0.9, 0.75, 1.6]})
    d = []
    for lab, m, c in (("1.5B", "15", C15), ("7B", "7", C7)):
        p = piv(f"confirm_v4_{m}_L13-14.jsonl"); q = piv(f"confirm_v4_{m}_L20-27.jsonl")
        p["M1_20_27"] = q["M1"].reindex(p.index); d.append((f"{lab} ({n(p)})", p, c))
    panel(ax[0], d, ["M0", "M1", "C1", "C4", "C2", "C5", "M1_20_27"],
          ["no write", "same-problem\npre-close (M1)", "other problem", "M1 shuffled", "same problem,\nlong", "sufficiency\nonset", "M1 at L20-27"],
          "(a) v4: persistent write (L13-14)")
    d = [(f"{lab} ({n(p)})", p, c) for lab, p, c in (("1.5B", piv("confirm_v7_route_15.jsonl"), C15), ("7B", piv("confirm_v7_route_7.jsonl"), C7))]
    panel(ax[1], d, ["M0", "KVwin", "KVgap", "KVwinLo", "KVwinHi", "KVwinK", "KVwinV"],
          ["no write", "window K/V", "gap tokens\nonly", "window K/V\nL14-19", "window K/V\nL20-27", "keys only", "values only"],
          "(b) v7: read-out route (cache edits)")
    d = [(f"{lab} ({n(p)})", p, c) for lab, p, c in (("1.5B", piv("confirm_v5_cf_15.jsonl"), C15), ("7B", piv("confirm_v5_cf_7.jsonl"), C7))]
    panel(ax[2], d, ["M0", "M1", "MW", "C1"], ["no write", "true answer", "answer + 7", "other problem"], "(c) v5: stated answer")
    d = [(f"{lab} ({n(p)})", p, c) for lab, p, c in (("1.5B", piv("confirm_v6_mask_15.jsonl", "traj"), C15), ("7B", piv("confirm_v6_mask_7.jsonl", "traj"), C7))]
    panel(ax[3], d, ["N0", "MA", "MC"], ["no mask", "own answer\nhidden", "control\nhidden"], "(d) v6: necessity", ymax=0.35)
    p = piv("confirm_v15_A_q4.jsonl"); q = piv("confirm_v15_B_q4.jsonl"); r = piv("confirm_v15_C_q4.jsonl")
    p["M1_late"] = q["M1"].reindex(p.index)
    for k in ("KVwin", "KVgap", "KVwinLo", "KVwinHi", "KVwinK", "KVwinV"):
        p[k] = r[k].reindex(p.index)
    panel(ax[4], [(f"Qwen3-4B ({n(p)})", p, Q4)], ["M0", "M1", "C1", "C4", "M1_late", "KVwin", "KVgap", "KVwinLo", "KVwinHi", "KVwinK", "KVwinV"],
          ["no write", "write L6-7", "other problem", "shuffled", "write L26-35", "window K/V", "gap only", "K/V L<22", "K/V L>=22",
           "keys only", "values only"], "(e) v15: write and route, Qwen3-4B", ymax=1.0)

    ax = bot.subplots(1, 5, gridspec_kw={"width_ratios": [1, 1, 1.4, 1, 1.2]})
    L512 = "closure within 512 steps"
    ins = ["N", "A", "U", "W"]; insl = ["none", "own answer\n(boxed)", "neutral", "answer + 7"]
    d = [(f"{lab} ({n(p)})", p, c) for lab, p, c in (("1.5B", piv("confirm_v9_insert_15.jsonl", "rid", "close_within_512"), C15),
                                                    ("7B", piv("confirm_v9_insert_7.jsonl", "rid", "close_within_512"), C7))]
    panel(ax[0], d, ins, insl, "(f) v9: answer insertion (MATH)", L512, 0.65)
    ph = ["N", "A", "A2", "A3"]; phl = ["none", "boxed", "committed,\nunboxed", "hedged"]
    d = [(f"{lab} ({n(p)})", p, c) for lab, p, c in (("1.5B", piv("confirm_v10_tmpl_15.jsonl", "rid", "close_within_512"), C15),
                                                    ("7B", piv("confirm_v10_tmpl_7.jsonl", "rid", "close_within_512"), C7))]
    panel(ax[1], d, ph, phl, "(g) v10: phrasing (MATH)", L512, 0.65)
    d = []
    for lab, m, c in (("1.5B", "15", C15), ("7B", "7", C7)):
        p = piv(f"confirm_v11_insert_{m}.jsonl", "rid", "close_within_512"); q = piv(f"confirm_v12_tmpl_{m}.jsonl", "rid", "close_within_512")
        for k in ("A2", "A3"):
            p[k] = q[k].reindex(p.index)
        d.append((f"{lab} ({n(p)})", p, c))
    panel(ax[2], d, ["N", "A", "A2", "A3", "U", "W"], ["none", "boxed", "committed,\nunboxed", "hedged", "neutral", "answer + 7"],
          "(h) v11 + v12: GSM8K", L512, 0.9)
    d = [(f"{lab} ({n(p)})", p, c) for lab, p, c in (("Qwen3-4B", piv("confirm_v13_insert_q4.jsonl", "rid", "close_within_512"), Q4),
                                                    ("Qwen3-8B", piv("confirm_v13_insert_q8.jsonl", "rid", "close_within_512"), Q8))]
    panel(ax[3], d, ins, insl, "(i) v13: insertion, Qwen3", L512, 0.3)
    d = [(f"{lab} ({n(p)})", p, c) for lab, p, c in (("Qwen3-4B", piv("confirm_v14_maskall_q4.jsonl", "traj"), Q4),
                                                    ("Qwen3-8B", piv("confirm_v14_maskall_q8.jsonl", "traj"), Q8))]
    panel(ax[4], d, ["N0", "MA", "MAall", "MCall"], ["no mask", "last answer\nhidden", "all answers\nhidden", "control\nhidden"],
          "(j) v14: masking all statements, Qwen3", ymax=0.7)
    for o in (Path("paper/figs"), Path("results/figures/paper1")):
        o.mkdir(parents=True, exist_ok=True); fig.savefig(o / "fig5_confirmatory.png", dpi=200, bbox_inches="tight")
    print("fig5_confirmatory.png")


if __name__ == "__main__":
    main()
