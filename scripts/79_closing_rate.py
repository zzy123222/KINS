#!/usr/bin/env python
from __future__ import annotations
"""E-O(e) without length bias: how often do truncated (non-converging) vs completed trajectories enter the closing-like
state? Per trajectory, over checkpoints in [512, min(end-128, 3968)) for completed and [512, 3968) for truncated:
  rate   = share of checkpoints with c >= 0.5
  entries per 1k tokens = number of upward crossings of 0.5 per 1000 tokens of the window
Also a length-matched comparison: truncated trajectories cut to the window length of a completed trajectory of
similar length (completed trajectories with window >= 1500 tokens vs truncated restricted to their first 1500-3968).
Problem-clustered bootstrap CI of the difference truncated - completed."""
import sys

import numpy as np
import pandas as pd


def per_traj(d, lo=512, hi_cap=3968):
    rows = []
    for (pid, sd), s in d.groupby(["pid", "seed"]):
        s = s.sort_values("ck")
        end = int(s.end.iloc[0]); tr = bool(s.trunc.iloc[0])
        hi = hi_cap if tr else min(end - 128, hi_cap)
        w = s[(s.ck >= lo) & (s.ck < hi)]
        if len(w) < 3 or hi - lo < 512:
            continue
        above = (w.c.to_numpy() >= 0.5).astype(int)
        entries = int(((above[1:] == 1) & (above[:-1] == 0)).sum())
        rows.append(dict(pid=pid, seed=sd, trunc=tr, span=hi - lo, rate=above.mean(), entries_per_1k=entries / ((hi - lo) / 1000)))
    return pd.DataFrame(rows)


def boot_diff(x, col, reps=3000, seed=0):
    rng = np.random.default_rng(seed)
    pids = x.pid.unique()
    idx = {p: x.index[x.pid == p].to_numpy() for p in pids}
    out = []
    for _ in range(reps):
        t = x.loc[np.concatenate([idx[p] for p in rng.choice(pids, len(pids))])]
        a, b = t[t.trunc][col].mean(), t[~t.trunc][col].mean()
        if np.isfinite([a, b]).all():
            out.append(a - b)
    return np.quantile(out, [0.025, 0.975])


for f in sys.argv[1:]:
    d0 = pd.read_csv(f)
    for l, d in d0.groupby("layer"):
        x = per_traj(d).reset_index(drop=True)
        m = x[x.span >= 1500].reset_index(drop=True)
        for name, y in (("all windows", x), ("windows >= 1500 tokens", m)):
            if y.trunc.sum() < 5 or (~y.trunc).sum() < 5:
                continue
            g = y.groupby("trunc")[["rate", "entries_per_1k", "span"]].mean()
            lo, hi = boot_diff(y, "rate"); lo2, hi2 = boot_diff(y, "entries_per_1k")
            print(f"{f.split('/')[-1]} L{l} [{name}] n_trunc={int(y.trunc.sum())} n_comp={int((~y.trunc).sum())} | "
                  f"rate trunc {g.loc[True, 'rate']:.3f} comp {g.loc[False, 'rate']:.3f} diff CI [{lo:+.3f},{hi:+.3f}] | "
                  f"entries/1k trunc {g.loc[True, 'entries_per_1k']:.2f} comp {g.loc[False, 'entries_per_1k']:.2f} diff CI [{lo2:+.2f},{hi2:+.2f}] | "
                  f"mean span trunc {g.loc[True, 'span']:.0f} comp {g.loc[False, 'span']:.0f}")
