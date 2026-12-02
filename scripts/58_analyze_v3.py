#!/usr/bin/env python
from __future__ import annotations
"""Paired analysis of protocol-v3 runs (positive controls or the v3 matrix).

Unit of analysis = recipient (one row per recipient x condition, each row already
averaging K continuations). Each condition is compared with M0 on the same recipient:
paired difference, problem-clustered sign-flip permutation p (two-sided, +1 corrected),
problem bootstrap CI, BH across conditions per endpoint. Also flags silent failures.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.statistics import benjamini_hochberg
from llm_mech.utils import read_jsonl, write_sidecar_metadata

ENDPOINTS = ["close_within_64", "close_within_128", "close_within_256", "g_rel_mean_at_0",
             "g_rel_mean_at_16", "g_rel_mean_at_32", "g_rel_mean_at_64"]


def signflip(diff: np.ndarray, groups: np.ndarray, reps: int, rng) -> float:
    g = pd.Series(diff).groupby(groups).sum()
    obs = abs(g.sum())
    if obs == 0:
        return 1.0
    flips = rng.choice([-1.0, 1.0], size=(reps, len(g)))
    null = np.abs(flips @ g.to_numpy())
    return float((np.sum(null >= obs - 1e-12) + 1) / (reps + 1))


def boot_ci(diff: np.ndarray, groups: np.ndarray, reps: int, rng) -> tuple[float, float]:
    by = pd.Series(diff).groupby(groups)
    sums, counts = by.sum().to_numpy(), by.size().to_numpy()
    idx = rng.integers(0, len(sums), size=(reps, len(sums)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--baseline", default="M0")
    ap.add_argument("--reps", type=int, default=5000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    df = pd.DataFrame(read_jsonl(args.runs))
    unit = "pair_id" if "pair_id" in df.columns else "rid"
    rng = np.random.default_rng(7)
    base = df[df.condition == args.baseline].set_index(unit)
    rows, alarms = [], []
    for cond, d in df.groupby("condition"):
        if cond == args.baseline:
            continue
        d = d.set_index(unit)
        common = d.index.intersection(base.index)
        if "fired_steps" in d and (d.loc[common, "fired_steps"] == 0).any():
            alarms.append(f"{cond}: {(d.loc[common, 'fired_steps'] == 0).sum()} rows never fired")
        for ep in ENDPOINTS:
            if ep not in d:
                continue
            x = pd.to_numeric(d.loc[common, ep], errors="coerce")
            y = pd.to_numeric(base.loc[common, ep], errors="coerce")
            ok = x.notna() & y.notna()
            if ok.sum() < 3:
                continue
            diff = (x[ok] - y[ok]).to_numpy(float)
            groups = d.loc[common][ok]["problem_id"].astype(str).to_numpy()
            if np.allclose(diff, 0) and ep.startswith("g_rel"):
                alarms.append(f"{cond}/{ep}: identical to {args.baseline} on every unit")
            lo, hi = boot_ci(diff, groups, args.reps, rng)
            rows.append({"condition": cond, "endpoint": ep, "n_units": int(ok.sum()),
                         "n_problems": int(len(set(groups))), "baseline_mean": float(y[ok].mean()),
                         "cond_mean": float(x[ok].mean()), "diff_mean": float(diff.mean()),
                         "diff_median": float(np.median(diff)), "ci_low": lo, "ci_high": hi,
                         "frac_pos": float((diff > 0).mean()), "frac_neg": float((diff < 0).mean()),
                         "p_signflip": signflip(diff, groups, args.reps, rng)})
    res = pd.DataFrame(rows)
    if len(res):
        res["q_bh"] = np.nan
        for ep, idx in res.groupby("endpoint").groups.items():
            res.loc[idx, "q_bh"] = benjamini_hochberg(res.loc[idx, "p_signflip"].to_numpy())
    out = Path(args.out or str(Path(args.runs).with_suffix("")) + "_summary.csv")
    res.to_csv(out, index=False)
    write_sidecar_metadata(out, unit=unit, baseline=args.baseline, reps=args.reps,
                           test="problem-clustered sign-flip, two-sided, +1 corrected; BH per endpoint")
    pd.set_option("display.width", 220)
    for ep in ("close_within_128", "g_rel_mean_at_16"):
        sub = res[res.endpoint == ep].sort_values("diff_mean", ascending=False)
        print(f"\n== {ep}")
        print(sub[["condition", "n_units", "baseline_mean", "cond_mean", "diff_mean", "ci_low", "ci_high",
                   "p_signflip", "q_bh"]].round(4).to_string(index=False))
    print("\nalarms:", alarms or "none")


if __name__ == "__main__":
    main()
