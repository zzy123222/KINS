import json, sys
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
def test(x):
    x = np.asarray(x, float); m = x.mean()
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(10000)])
    f = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(10000)])
    return m, np.quantile(b, .025), np.quantile(b, .975), (np.sum(f >= m) + 1) / (len(f) + 1)
def bh(p):
    p = np.asarray(p); o = np.argsort(p); q = np.empty_like(p); r = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q[o] = np.minimum(r, 1); return q
for f in sys.argv[1:]:
    d = pd.DataFrame([json.loads(l) for l in open(f)])
    print(f"== {f}: trajectories {d.traj.nunique()}")
    for ep in ("close_within_256", "close_within_128"):
        p = d.pivot_table(index="traj", columns="condition", values=ep).dropna()
        print(f"  {ep}{' (PRIMARY)' if ep.endswith('256') else ''}: n={len(p)} " + " ".join(f"{c}={p[c].mean():.3f}" for c in ("N0", "MA", "MC", "MAall", "MCall")))
        H = [("H1 N0-MAall", p.N0 - p.MAall), ("H2 MCall-MAall", p.MCall - p.MAall), ("H3 MA-MAall", p.MA - p.MAall)]
        R = [test(x.values) for _, x in H]; Q = bh([r[3] for r in R])
        for (h, _), (m, lo, hi, pv), q in zip(H, R, Q):
            print(f"    {h:15s} {m:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f} q={q:.4f} {'PASS' if q < 0.05 and len(p) >= 30 else 'fail'}")
