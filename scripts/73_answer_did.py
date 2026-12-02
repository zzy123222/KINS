#!/usr/bin/env python
from __future__ import annotations
"""Write-type-matched answer-subspace test (audit fix A3).

Per recipient: same-problem answer effect  a_M = M4 - M2   (full donor difference minus answer-projected difference)
               other-problem answer effect a_C = C1d - C1p (same for a different-problem donor)
               DiD = a_M - a_C   (> 0: the answer subspace carries the same-problem component)
Also M4 - C1d (donor specificity with matched write type) and M2 - C1p (specificity left after removing the subspace).
Paired sign-flip permutation over recipients; endpoints close_within_128 / close_within_256.
"""
import json
import sys

import numpy as np
import pandas as pd


def signflip(d, reps=20000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    null = np.abs((rng.choice([-1.0, 1.0], size=(reps, len(d))) * d).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (reps + 1))


def boot_ci(d, reps=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.choice(d, size=(reps, len(d))).mean(1)
    return np.quantile(m, [0.025, 0.975])


for f in sys.argv[1:]:
    df = pd.DataFrame([json.loads(l) for l in open(f)])
    print(f"== {f}")
    for ep in ("close_within_128", "close_within_256"):
        p = df.pivot_table(index="pair_id", columns="condition", values=ep, aggfunc="mean").dropna()
        means = " ".join(f"{c}={p[c].mean():.3f}" for c in ("M0", "M4", "M2", "C1d", "C1p") if c in p)
        print(f"  {ep}: n={len(p)}  {means}")
        tests = {"M4-M2 (same-problem answer effect)": p.M4 - p.M2, "C1d-C1p (other-problem answer effect)": p.C1d - p.C1p,
                 "DiD (M4-M2)-(C1d-C1p)": (p.M4 - p.M2) - (p.C1d - p.C1p), "M4-C1d (specificity, matched)": p.M4 - p.C1d,
                 "M2-C1p (specificity without answer subspace)": p.M2 - p.C1p}
        for name, d in tests.items():
            lo, hi = boot_ci(d.to_numpy())
            print(f"    {name:46s} {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={signflip(d.to_numpy()):.4f}")
