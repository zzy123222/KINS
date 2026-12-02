#!/usr/bin/env python
from __future__ import annotations
"""Analysis of 80_counterfactual_answer_donor.py.
Per recipient (mean over K): close_within_128/256; among continuations that closed within the free window, the share whose
final answer equals the donor's counterfactual value (copy), equals the gold answer (correct). Paired sign-flip."""
import json
import sys

import numpy as np
import pandas as pd


def sf(d, reps=20000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    null = np.abs((rng.choice([-1.0, 1.0], size=(reps, len(d))) * d).mean(1))
    return float((1 + (null >= abs(d.mean()) - 1e-12).sum()) / (reps + 1))


def ci(d, seed=0):
    rng = np.random.default_rng(seed)
    return np.quantile(rng.choice(d, size=(5000, len(d))).mean(1), [0.025, 0.975])


for f in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f)]
    for r in rows:
        cp = [x for x in r["copy_cf"] if x is not None]; co = [x for x in r["correct"] if x is not None]
        r["n_closed"] = len(cp)
        r["copy_rate"] = np.mean(cp) if cp else np.nan
        r["correct_rate"] = np.mean(co) if co else np.nan
        r["copy_any"] = float(sum(bool(x) for x in cp)) / r["k"]
    df = pd.DataFrame(rows)
    print(f"== {f}: recipients {df.pair_id.nunique()}; median replacements of the answer in the donor tail {df.n_replaced.median():.0f}")
    for ep in ("close_within_128", "close_within_256", "copy_any"):
        p = df.pivot_table(index="pair_id", columns="condition", values=ep, aggfunc="mean").dropna()
        print(f"  {ep}: n={len(p)} " + " ".join(f"{c}={p[c].mean():.3f}" for c in ("M0", "M1", "MW", "C1") if c in p))
        for a, b in (("M1", "M0"), ("MW", "M0"), ("MW", "M1"), ("M1", "C1"), ("MW", "C1")):
            d = (p[a] - p[b]).to_numpy(); lo, hi = ci(d)
            print(f"    {a}-{b} {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={sf(d):.4f}")
    g = df.groupby("condition").agg(closed=("n_closed", "sum"), copy=("copy_rate", "mean"), correct=("correct_rate", "mean"))
    tot = df.groupby("condition").apply(lambda s: pd.Series({
        "copy_among_closed": np.nansum([x for r in s.copy_cf for x in r if x is not None]) / max(1, sum(x is not None for r in s.copy_cf for x in r)),
        "correct_among_closed": np.nansum([x for r in s.correct for x in r if x is not None]) / max(1, sum(x is not None for r in s.correct for x in r)),
        "n_closed": sum(x is not None for r in s.copy_cf for x in r)}))
    print("  pooled over continuations that closed within the window:")
    print(tot.round(3).to_string())
