#!/usr/bin/env python
from __future__ import annotations
"""Plan v7 confirmatory analysis (cache-editing route on Confirm-C). See configs/analysis_plan_v7.yaml."""
import json
import sys

import numpy as np
import pandas as pd

B = 20000; BOUND = 0.08


def one_sided(d, greater=True, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    null = (rng.choice([-1.0, 1.0], size=(B, len(d))) * d).mean(1)
    return float((1 + ((null >= d.mean() - 1e-12) if greater else (null <= d.mean() + 1e-12)).sum()) / (B + 1))


def tost(d):
    d = np.asarray(d, float)
    return max(one_sided(d + BOUND, True), one_sided(d - BOUND, False))


def ci(d, seed=0):
    return np.quantile(np.random.default_rng(seed).choice(d, size=(5000, len(d))).mean(1), [0.025, 0.975])


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out


for f in sys.argv[1:]:
    df = pd.DataFrame([json.loads(l) for l in open(f)])
    for ep in ("close_within_256", "close_within_128"):
        p = df.pivot_table(index="pair_id", columns="condition", values=ep, aggfunc="mean").dropna()
        print(f"== {f} {ep}{' (PRIMARY)' if ep.endswith('256') else ''}: n={len(p)} " + " ".join(f"{c}={p[c].mean():.3f}" for c in p.columns))
        tests = [("H1 KVwin-M0 >0", p.KVwin - p.M0, one_sided((p.KVwin - p.M0).to_numpy())),
                 ("H2 KVgap-M0 equiv", p.KVgap - p.M0, tost((p.KVgap - p.M0).to_numpy())),
                 ("H3 KVwinLo-M0 >0", p.KVwinLo - p.M0, one_sided((p.KVwinLo - p.M0).to_numpy())),
                 ("H4 KVwinHi-M0 equiv", p.KVwinHi - p.M0, tost((p.KVwinHi - p.M0).to_numpy())),
                 ("H5 KVwin > K-only and V-only", p.KVwin - p[["KVwinK", "KVwinV"]].max(axis=1),
                  max(one_sided((p.KVwin - p.KVwinK).to_numpy()), one_sided((p.KVwin - p.KVwinV).to_numpy())))]
        q = bh([t[2] for t in tests])
        for (n, d, pv), qq in zip(tests, q):
            lo, hi = ci(d.to_numpy())
            print(f"    {n:30s} {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f} q={qq:.4f} {'PASS' if qq < .05 else 'fail'}")
