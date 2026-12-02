#!/usr/bin/env python
from __future__ import annotations
"""Plan v5 confirmatory analysis (configs/analysis_plan_v5.yaml): counterfactual-answer donor on Confirm-C.
Primary close_within_256; H1 M1-MW >0, H2 M0-MW >0, H3 M1-M0 >0 (one-sided paired sign-flip), BH over H1-H3.
Secondary: close_within_128; copy of the counterfactual value and accuracy among continuations that closed."""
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


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out


for f in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f)]
    df = pd.DataFrame(rows)
    print(f"== {f}: recipients {df.pair_id.nunique()}")
    for ep in ("close_within_256", "close_within_128"):
        p = df.pivot_table(index="pair_id", columns="condition", values=ep, aggfunc="mean").dropna()
        print(f"  {ep}{' (PRIMARY)' if ep.endswith('256') else ''}: n={len(p)} " + " ".join(f"{c}={p[c].mean():.3f}" for c in ("M0", "M1", "MW", "C1")))
        res = []
        for name, d in (("H1 M1-MW", p.M1 - p.MW), ("H2 M0-MW", p.M0 - p.MW), ("H3 M1-M0", p.M1 - p.M0)):
            lo, hi = ci(d.to_numpy()); res.append((name, d.mean(), lo, hi, one_sided(d.to_numpy())))
        q = bh([r[4] for r in res])
        for (name, m, lo, hi, pv), qq in zip(res, q):
            print(f"    {name} {m:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f} q={qq:.4f} {'PASS' if qq < .05 else 'fail'}")
        d = (p.M1 - p.C1).to_numpy(); lo, hi = ci(d)
        print(f"    (secondary) M1-C1 {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]; MW-C1 {(p.MW - p.C1).mean():+.3f}")
    for c in ("M0", "M1", "MW", "C1"):
        s = df[df.condition == c]
        cp = [x for r in s.copy_cf for x in r if x is not None]; co = [x for r in s.correct for x in r if x is not None]
        print(f"  {c}: closed continuations {len(cp)}; copy of counterfactual {np.mean(cp) if cp else float('nan'):.3f}; correct {np.mean(co) if co else float('nan'):.3f}")
