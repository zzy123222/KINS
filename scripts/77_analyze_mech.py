#!/usr/bin/env python
from __future__ import annotations
"""Analysis of 75_persistence_mechanism.py: route (i) direct reading of the written window (KVwin, M1mF-blocked) vs
route (ii) relay through the gap tokens (KVgap, M1mF). Paired sign-flip over recipients; bootstrap CIs."""
import json
import sys

import numpy as np
import pandas as pd


def sf(d, reps=20000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    null = np.abs((rng.choice([-1.0, 1.0], size=(reps, len(d))) * d).mean(1))
    return float((1 + (null >= abs(d.mean()) - 1e-12).sum()) / (reps + 1))


def ci(d, reps=5000, seed=0):
    rng = np.random.default_rng(seed)
    return np.quantile(rng.choice(d, size=(reps, len(d))).mean(1), [0.025, 0.975])


CONTRASTS = [("M1", "M0", "total effect"), ("KVwin", "M0", "route (i): free tokens read written window KV only"),
             ("KVgap", "M0", "route (ii): relay through gap tokens only"), ("M1mF", "M0mF", "route (ii) via masking free->window"),
             ("KVwin", "M1", "route (i) vs total"), ("KVgap", "M1", "route (ii) vs total"),
             ("M0mF", "M0", "hiding the natural window from free tokens"), ("M1mA", "M0mA", "all routes blocked (must be 0)"),
             ("KVwinLo", "M0", "window KV swapped at layers < 20 only"), ("KVwinHi", "M0", "window KV swapped at layers >= 20 only"),
             ("KVwinK", "M0", "window keys only (all layers)"), ("KVwinV", "M0", "window values only (all layers)"),
             ("KVwinLo", "KVwin", "layers < 20 vs all"), ("KVwinV", "KVwin", "values only vs K+V")]
for f in sys.argv[1:]:
    df = pd.DataFrame([json.loads(l) for l in open(f)])
    print(f"== {f}")
    for ep in ("close_within_128", "close_within_256"):
        p = df.pivot_table(index="pair_id", columns="condition", values=ep, aggfunc="mean").dropna()
        print(f"  {ep}: n={len(p)}  " + " ".join(f"{c}={p[c].mean():.3f}" for c in p.columns))
        for a, b, lab in CONTRASTS:
            if a not in p or b not in p:
                continue
            d = (p[a] - p[b]).to_numpy()
            lo, hi = ci(d)
            print(f"    {a}-{b:5s} {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={sf(d):.4f}   {lab}")
        tot = (p.M1 - p.M0).mean()
        if abs(tot) > 1e-9:
            print("    share of total effect: " + "; ".join(f"{c} {(p[c] - p.M0).mean() / tot:.2f}" for c in
                  ("KVwin", "KVgap", "KVwinLo", "KVwinHi", "KVwinK", "KVwinV") if c in p))
