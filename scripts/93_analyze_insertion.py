#!/usr/bin/env python
from __future__ import annotations
"""Analysis of 92_answer_insertion.py: N / A (own answer) / W (answer+7) / U (neutral) inserted at t_s."""
import json
import sys

import numpy as np
import pandas as pd


def sf(d, reps=20000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    null = np.abs((rng.choice([-1.0, 1.0], size=(reps, len(d))) * d).mean(1))
    return float((1 + (null >= abs(d.mean()) - 1e-12).sum()) / (reps + 1))


def ci(d, seed=0):
    return np.quantile(np.random.default_rng(seed).choice(d, size=(5000, len(d))).mean(1), [0.025, 0.975])


for f in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f)]
    for r in rows:
        lat = [512 if l is None else l for l in r["latency"]]
        r["tokens_to_close"] = float(np.mean(lat))
        co = [x for x in r["correct"] if x is not None]
        r["acc_closed"] = np.mean(co) if co else np.nan
        cp = [x for x in r["copy_wrong"] if x is not None]
        r["n_copy"] = sum(cp); r["n_cp"] = len(cp)
    df = pd.DataFrame(rows)
    nat = df.groupby("rid").natural_remaining.first()
    print(f"== {f}: recipients {df.rid.nunique()}; natural tokens from t_s to close: median {nat.median():.0f}")
    for ep in ("close_within_128", "close_within_256", "close_within_512", "tokens_to_close", "acc_closed"):
        p = df.pivot_table(index="rid", columns="condition", values=ep, aggfunc="mean")
        line = f"  {ep}: " + " ".join(f"{c}={p[c].mean():.3f}" for c in ("N", "A", "W", "U") if c in p)
        for a, b in (("A", "N"), ("A", "U"), ("W", "N"), ("A", "W"), ("U", "N")):
            d = (p[a] - p[b]).dropna().to_numpy()
            if len(d) >= 5:
                lo, hi = ci(d); line += f" | {a}-{b} {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={sf(d):.4f} n={len(d)}"
        print(line)
    w = df[df.condition == "W"]
    print(f"  W: continuations closed with an answer {int(w.n_cp.sum())}, copied the inserted wrong value {int(w.n_copy.sum())}")
