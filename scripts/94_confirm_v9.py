#!/usr/bin/env python
from __future__ import annotations
"""Plan v9 confirmatory analysis (answer insertion on Confirm-C). Primary close_within_512; H1 A>N, H2 A>U, H3 A>W; BH."""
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
    rows = [json.loads(l) for l in open(f)]
    for r in rows:
        r["tokens_to_close"] = float(np.mean([512 if l is None else l for l in r["latency"]]))
    df = pd.DataFrame(rows)
    print(f"== {f}: recipients {df.rid.nunique()}")
    for ep in ("close_within_512", "close_within_256", "tokens_to_close"):
        p = df.pivot_table(index="rid", columns="condition", values=ep, aggfunc="mean")
        print(f"  {ep}{' (PRIMARY)' if ep.endswith('512') else ''}: " + " ".join(f"{c}={p[c].mean():.3f}" for c in ("N", "A", "W", "U")))
        sign = -1 if ep == "tokens_to_close" else 1
        tests = [("H1 A-N", p.A - p.N), ("H2 A-U", p.A - p.U), ("H3 A-W", p.A - p.W)]
        ps = [one_sided(sign * d.dropna().to_numpy()) for _, d in tests]
        o = np.argsort(ps); q = np.empty(3); q[o] = np.minimum(1, np.minimum.accumulate((np.array(ps)[o] * 3 / np.arange(1, 4))[::-1])[::-1])
        for (n, d), pv, qq in zip(tests, ps, q):
            d = d.dropna().to_numpy(); lo, hi = ci(d)
            print(f"    {n} {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] n={len(d)} p={pv:.4f} q={qq:.4f} {'PASS' if qq < .05 else 'fail'}")
    for c in ("N", "A", "W", "U"):
        s = df[df.condition == c]
        co = [x for r in s.correct for x in r if x is not None]
        print(f"  {c}: closed continuations {len(co)}, accuracy among closed {np.mean(co) if co else float('nan'):.3f}")
    w = df[df.condition == "W"]; cp = [x for r in w.copy_wrong for x in r if x is not None]
    print(f"  W: copied inserted wrong value {sum(cp)} of {len(cp)} closed")
