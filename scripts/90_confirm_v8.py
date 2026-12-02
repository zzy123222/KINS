#!/usr/bin/env python
from __future__ import annotations
"""Plan v8 confirmatory analysis (GSM8K): part A (answer-mask necessity) and part B (persistence + counterfactual answer).
Usage: 90_confirm_v8.py <mask.jsonl> <cf.jsonl> <label>   (either file may be missing)."""
import json
import os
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


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out


mask_f, cf_f, label = sys.argv[1], sys.argv[2], sys.argv[3]
for ep in ("close_within_256", "close_within_128"):
    tests = []
    if os.path.exists(mask_f):
        p = pd.DataFrame([json.loads(l) for l in open(mask_f)]).pivot_table(index="traj", columns="condition", values=ep, aggfunc="mean").dropna()
        print(f"== {label} {ep} part A: n={len(p)} N0={p.N0.mean():.3f} MA={p.MA.mean():.3f} MC={p.MC.mean():.3f}{'  (UNDERPOWERED, n<30)' if len(p) < 30 else ''}")
        tests += [("A1 N0-MA", p.N0 - p.MA), ("A2 MC-MA", p.MC - p.MA)]
    if os.path.exists(cf_f):
        df = pd.DataFrame([json.loads(l) for l in open(cf_f)])
        p = df.pivot_table(index="pair_id", columns="condition", values=ep, aggfunc="mean").dropna()
        print(f"== {label} {ep} part B: n={len(p)} M0={p.M0.mean():.3f} M1={p.M1.mean():.3f} MW={p.MW.mean():.3f} C1={p.C1.mean():.3f}{'  (UNDERPOWERED, n<30)' if len(p) < 30 else ''}")
        tests += [("B1 M1-M0", p.M1 - p.M0), ("B2 M1-C1", p.M1 - p.C1), ("B3 M1-MW", p.M1 - p.MW), ("B4 M0-MW", p.M0 - p.MW)]
        if ep.endswith("256"):
            for c in ("M0", "M1", "MW", "C1"):
                s = df[df.condition == c]
                cp = [x for r in s.copy_cf for x in r if x is not None]
                print(f"     {c}: closed {len(cp)}, copy of counterfactual {np.mean(cp) if cp else float('nan'):.3f}")
    if not tests:
        continue
    ps = [one_sided(d.to_numpy()) for _, d in tests]; qs = bh(ps)
    for (n, d), pv, qv in zip(tests, ps, qs):
        lo, hi = ci(d.to_numpy())
        print(f"    {n:9s} {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f} q={qv:.4f} {'PASS' if qv < .05 else 'fail'}")
