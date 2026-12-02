#!/usr/bin/env python
from __future__ import annotations
"""Gate-lag analysis (KNS causal-reassessment §4.2-4.3): does the endogenous </think>
gate open long AFTER sufficiency onset?

  t_g  : gate onset = first checkpoint where g_rel crosses traj-specific baseline + margin
         AND holds for `hold` consecutive checkpoints (baseline = median of first 3 cks)
  Lag  = t_g - t_s   (positive = gate opens after sufficiency)

Outputs: per-trajectory lag table, aggregate stats + Spearman(lag, OGap), and the
mixed-style regression  g_t ~ q_t + position + q_t*position  (cluster-robust by problem).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from llm_mech.utils import read_jsonl


def gate_onset(g, cks, margin=2.0, hold=2):
    base = float(np.median(g[:3])) if len(g) >= 3 else float(g[0])
    thr = base + margin
    for i in range(len(g) - hold + 1):
        if all(g[i + j] >= thr for j in range(hold)):
            return int(cks[i])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True, help="termination_gate.csv from 43")
    ap.add_argument("--prefix-atlas", required=True)
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--hold", type=int, default=2)
    ap.add_argument("--out", default="results/behavioral/gate_lag.csv")
    args = ap.parse_args()

    from llm_mech.behavior import add_sufficiency_onset
    gate = pd.read_csv(args.gate)
    gate = gate[~gate["is_truncated"] & gate["final_correct"]]
    atlas = pd.DataFrame(read_jsonl(args.prefix_atlas))
    ts = add_sufficiency_onset(atlas)

    rows = []
    for (pid, seed), gdf in gate.groupby(["problem_id", "seed"]):
        gdf = gdf.sort_values("checkpoint")
        t_g = gate_onset(gdf["g_rel"].to_numpy(), gdf["checkpoint"].to_numpy(),
                         margin=args.margin, hold=args.hold)
        t_s_row = ts[(ts.problem_id == pid) & (ts.seed == seed)]
        t_s = None if (t_s_row.empty or pd.isna(t_s_row.iloc[0]["t_s"])) else int(t_s_row.iloc[0]["t_s"])
        if t_g is None or t_s is None:
            continue
        rows.append({
            "problem_id": pid, "seed": int(seed), "t_s": t_s, "t_g": t_g,
            "lag_tg_ts": t_g - t_s, "reasoning_tokens": int(gdf["reasoning_tokens"].iloc[0]),
            "ogap": int(gdf["reasoning_tokens"].iloc[0]) - t_s,
        })
    df = pd.DataFrame(rows)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    if df.empty:
        print("no comparable trajectories"); return
    lag = df["lag_tg_ts"].to_numpy(float)
    print(f"n={len(df)} | lag percentiles p25/50/75/90 = "
          f"{np.percentile(lag,25):.0f}/{np.percentile(lag,50):.0f}/{np.percentile(lag,75):.0f}/{np.percentile(lag,90):.0f}")
    print(f"frac lag>128: {(lag>128).mean():.2f} | frac lag>0: {(lag>0).mean():.2f}")
    rho = spearmanr(df["lag_tg_ts"], df["ogap"]).statistic
    print(f"Spearman(lag, OGap) = {rho:.3f}  (H3 requires positive correlation)")


    import statsmodels.api as sm
    m = gate.merge(atlas[["problem_id", "seed", "checkpoint", "q_mean"]],
                   on=["problem_id", "seed", "checkpoint"], how="inner",
                   suffixes=("", "_atlas")).dropna(subset=["q_mean"])
    m = m.rename(columns={"q_mean_atlas": "q"})
    m["pos"] = m["checkpoint"] / m["reasoning_tokens"].clip(lower=1)
    X = sm.add_constant(m[["q", "pos", ]].assign(qxpos=m["q"] * m["pos"]))
    res = sm.GLM(m["g_rel"], X, family=sm.families.Gaussian()).fit(
        cov_type="cluster", cov_kwds={"groups": m["problem_id"].astype(str)})
    print("\ng_rel ~ q + pos + q:pos (cluster-robust):")
    for term, coef, p in zip(res.params.index, res.params.values, res.pvalues.values):
        print(f"  {term:8s} coef={coef:+8.3f} p={p:.2e}")

if __name__ == "__main__":
    main()
