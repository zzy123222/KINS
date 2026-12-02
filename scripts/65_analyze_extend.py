#!/usr/bin/env python
from __future__ import annotations
"""Summarise 62_extend_budget.py outputs (all shards). Unit = trajectory (K continuations averaged);
Wilson CIs on pooled continuation counts, problem-clustered bootstrap CI on the trajectory-level rate."""
import glob
import json

import numpy as np
import pandas as pd


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot(vals, groups, reps=3000, seed=0):
    rng = np.random.default_rng(seed)
    s = pd.Series(vals).groupby(groups)
    sums, cnt = s.sum().to_numpy(), s.size().to_numpy()
    idx = rng.integers(0, len(sums), size=(reps, len(sums)))
    m = sums[idx].sum(1) / cnt[idx].sum(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main():
    rows = []
    for f in sorted(glob.glob("results/behavioral/extend_budget_1p5b_s*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            ks = r["rows"]
            rows.append({"problem_id": r["problem_id"], "seed": r["seed"], "group": r["group"],
                         "dataset": r["dataset"], "k": len(ks),
                         "n_closed": sum(x["closed"] for x in ks),
                         "n_correct": sum(1 for x in ks if x["correct"]),
                         "lat": [x["close_latency"] for x in ks if x["close_latency"] is not None]})
    d = pd.DataFrame(rows)
    d["closed_rate"] = d.n_closed / d.k
    d["correct_rate"] = d.n_correct / d.k
    print(f"trajectories: {len(d)}  ({d.group.value_counts().to_dict()})")
    out = []
    for g, s in list(d.groupby("group")) + [("all", d)]:
        K, C, R = int(s.k.sum()), int(s.n_closed.sum()), int(s.n_correct.sum())
        lo, hi = wilson(C, K)
        blo, bhi = boot(s.closed_rate.to_numpy(), s.problem_id.to_numpy())
        clo, chi = boot(s.correct_rate.to_numpy(), s.problem_id.to_numpy())
        lat = [x for l in s.lat for x in l]
        out.append({"group": g, "n_traj": len(s), "n_cont": K, "closed": C / K, "closed_wilson": f"[{lo:.2f},{hi:.2f}]",
                    "closed_boot": f"[{blo:.2f},{bhi:.2f}]", "correct_overall": R / K, "correct_boot": f"[{clo:.2f},{chi:.2f}]",
                    "correct_given_closed": R / C if C else np.nan, "median_close_latency": np.median(lat) if lat else np.nan})
    res = pd.DataFrame(out)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))
    res.to_csv("results/behavioral/extend_budget_summary.csv", index=False)
    by = d.groupby(["group", "dataset"]).agg(n=("k", "size"), closed=("closed_rate", "mean"), correct=("correct_rate", "mean")).round(3)
    print(by)


if __name__ == "__main__":
    main()
