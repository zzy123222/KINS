#!/usr/bin/env python
from __future__ import annotations
"""Aggregate the rewiring robustness grid (69_rewiring_grid.sh): how often is distill > base, distill > position,
and how large is the Procrustes transfer loss across cues / thresholds / subsets / band counts / CV seeds / C."""
import glob
import sys

import pandas as pd

pd.set_option("display.width", 240)
cue = sys.argv[1] if len(sys.argv) > 1 else "nl"
fs = sorted(glob.glob(f"results/probes_paper3/grid_{cue}/r_*.csv"))
d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
print(f"cue={cue}: {len(fs)} runs, {len(d)} (run, layer) rows")
d["d_gt_b_sig"] = d.d_minus_b_lo > 0
d["b_gt_d_sig"] = d.d_minus_b_hi < 0
d["d_gt_pos_sig"] = d.d_minus_pos_lo > 0
d["d_lt_pos_sig"] = d.d_minus_pos_hi < 0
d["transfer_loss_sig"] = d.b_minus_transfer_lo > 0
g = d.groupby(["tau", "completed_only"]).agg(
    runs=("layer", "size"), pos_rate=("pos_rate", "mean"), pos_only=("pos_only", "mean"),
    distill=("distill_probe", "mean"), base=("base_probe", "mean"), transfer=("distill_probe_on_base_procrustes", "mean"),
    d_minus_b=("d_minus_b", "mean"), frac_d_gt_b_sig=("d_gt_b_sig", "mean"), frac_b_gt_d_sig=("b_gt_d_sig", "mean"),
    d_minus_pos=("d_minus_pos", "mean"), frac_d_gt_pos_sig=("d_gt_pos_sig", "mean"), frac_d_lt_pos_sig=("d_lt_pos_sig", "mean"),
    b_minus_transfer=("b_minus_transfer", "mean"), cka=("cka", "mean")).round(3)
print(g.to_string())
print("\nby n_bands:")
print(d.groupby("n_bands").agg(d_minus_b=("d_minus_b", "mean"), d_minus_pos=("d_minus_pos", "mean"),
                                 frac_d_gt_b_sig=("d_gt_b_sig", "mean")).round(3).to_string())
print("\nby C (central setting only: tau=0.5, 5 bands, fold_seed=0):")
c = d[(d.tau == 0.5) & (d.n_bands == 5) & (d.fold_seed == 0)]
print(c.groupby(["C", "completed_only"]).agg(distill=("distill_probe", "mean"), base=("base_probe", "mean"),
                                              d_minus_b=("d_minus_b", "mean"), d_minus_pos=("d_minus_pos", "mean")).round(3).to_string())
print("\nby fold seed (tau=0.5, 5 bands, C=0.1):")
c = d[(d.tau == 0.5) & (d.n_bands == 5) & (d.C == 0.1)]
print(c.groupby(["fold_seed", "completed_only"]).agg(d_minus_b=("d_minus_b", "mean"), d_minus_pos=("d_minus_pos", "mean")).round(3).to_string())
print("\nby layer (all settings):")
print(d.groupby("layer").agg(d_minus_b=("d_minus_b", "mean"), frac_d_gt_b_sig=("d_gt_b_sig", "mean"), d_minus_pos=("d_minus_pos", "mean"),
                              b_minus_transfer=("b_minus_transfer", "mean"), cka=("cka", "mean")).round(3).to_string())
d.to_csv(f"results/probes_paper3/grid_{cue}_all.csv", index=False)
