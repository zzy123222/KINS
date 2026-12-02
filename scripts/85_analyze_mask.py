#!/usr/bin/env python
from __future__ import annotations
"""Analysis of 84_answer_mask_necessity.py: N0 (no mask) vs MA (own answer statement hidden) vs MC (control span hidden).
Paired sign-flip over trajectories; bootstrap CIs; also restricted to trajectories whose natural latency after the forced
prefix is <= 256 (the free window can observe the natural close)."""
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
    df = pd.DataFrame([json.loads(l) for l in open(f)])
    lat = df.groupby("traj").natural_latency.first()
    print(f"== {f}: trajectories {df.traj.nunique()}; natural latency after prefix median {lat.median():.0f} (IQR {lat.quantile(.25):.0f}-{lat.quantile(.75):.0f})")
    for sub, keep in (("all", lat.index), ("natural latency <= 256", lat.index[lat <= 256])):
        s = df[df.traj.isin(keep)]
        for ep in ("close_within_64", "close_within_128", "close_within_256"):
            p = s.pivot_table(index="traj", columns="condition", values=ep, aggfunc="mean").dropna()
            line = f"  [{sub}, n={len(p)}] {ep}: N0={p.N0.mean():.3f} MA={p.MA.mean():.3f} MC={p.MC.mean():.3f}"
            for a, b in (("MA", "N0"), ("MC", "N0"), ("MA", "MC")):
                d = (p[a] - p[b]).to_numpy(); lo, hi = ci(d)
                line += f" | {a}-{b} {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={sf(d):.4f}"
            print(line)
