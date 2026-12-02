#!/usr/bin/env python
from __future__ import annotations
"""Plan v10 confirmatory analysis: H1 A2>N, H2 A2>A3, H3 A>A3 (one-sided paired sign-flip, BH); primary close_within_512."""
import json
import sys

import numpy as np
import pandas as pd

B = 20000


def one_sided(d, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    null = (rng.choice([-1.0, 1.0], size=(B, len(d))) * d).mean(1)
    return float((1 + (null >= d.mean() - 1e-12).sum()) / (B + 1))


def ci(d, seed=0):
    return np.quantile(np.random.default_rng(seed).choice(d, size=(5000, len(d))).mean(1), [0.025, 0.975])


for f in sys.argv[1:]:
    df = pd.DataFrame([json.loads(l) for l in open(f)])
    print(f"== {f}: recipients {df.rid.nunique()}")
    for ep in ("close_within_512", "close_within_256"):
        p = df.pivot_table(index="rid", columns="condition", values=ep, aggfunc="mean").dropna()
        print(f"  {ep}{' (PRIMARY)' if ep.endswith('512') else ''}: " + " ".join(f"{c}={p[c].mean():.3f}" for c in ("N", "A", "A2", "A3")))
        tests = [("H1 A2-N", p.A2 - p.N), ("H2 A2-A3", p.A2 - p.A3), ("H3 A-A3", p.A - p.A3)]
        ps = [one_sided(d.to_numpy()) for _, d in tests]
        o = np.argsort(ps); q = np.empty(3); q[o] = np.minimum(1, np.minimum.accumulate((np.array(ps)[o] * 3 / np.arange(1, 4))[::-1])[::-1])
        for (n, d), pv, qq in zip(tests, ps, q):
            lo, hi = ci(d.to_numpy())
            print(f"    {n} {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f} q={qq:.4f} {'PASS' if qq < .05 else 'fail'}")
