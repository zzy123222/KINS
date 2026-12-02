#!/usr/bin/env python
from __future__ import annotations
"""Plan v6 confirmatory analysis: H1 N0-MA > 0, H2 MC-MA > 0 (one-sided paired sign-flip), BH; primary close_within_256."""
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
    rng = np.random.default_rng(seed)
    return np.quantile(rng.choice(d, size=(5000, len(d))).mean(1), [0.025, 0.975])


for f in sys.argv[1:]:
    df = pd.DataFrame([json.loads(l) for l in open(f)])
    print(f"== {f}: trajectories {df.traj.nunique()}")
    for ep in ("close_within_256", "close_within_128", "close_within_64"):
        p = df.pivot_table(index="traj", columns="condition", values=ep, aggfunc="mean").dropna()
        res = [(n, d) for n, d in (("H1 N0-MA", p.N0 - p.MA), ("H2 MC-MA", p.MC - p.MA))]
        ps = [one_sided(d.to_numpy()) for _, d in res]
        o = np.argsort(ps); q = np.empty(2); q[o] = np.minimum(1, np.minimum.accumulate((np.array(ps)[o] * 2 / np.arange(1, 3))[::-1])[::-1])
        print(f"  {ep}{' (PRIMARY)' if ep.endswith('256') else ''}: n={len(p)} N0={p.N0.mean():.3f} MA={p.MA.mean():.3f} MC={p.MC.mean():.3f}")
        for (n, d), pv, qq in zip(res, ps, q):
            lo, hi = ci(d.to_numpy())
            print(f"    {n} {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f} q={qq:.4f} {'PASS' if qq < .05 else 'fail'}")
