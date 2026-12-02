import json, sys
import numpy as np, pandas as pd

rng = np.random.default_rng(0)


def test(x):
    x = np.asarray(x, float); m = x.mean()
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(4000)])
    f = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(4000)])
    return m, np.quantile(b, .025), np.quantile(b, .975), (np.sum(f >= m) + 1) / (len(f) + 1)


for f in sys.argv[1:]:
    d = pd.DataFrame([json.loads(l) for l in open(f)])
    print(f"== {f}")
    na = d[d.condition == "N0"].set_index("traj").n_all
    print(f"   trajectories {d.traj.nunique()}; answer markers up to anchor: median {na.map(lambda v: v[0]).median():.0f}; "
          f"masked tokens MAall median {na.map(lambda v: v[1]).median():.0f}, MCall {na.map(lambda v: v[2]).median():.0f}")
    for ep in ("close_within_256", "close_within_128", "close_within_64"):
        p = d.pivot_table(index="traj", columns="condition", values=ep).dropna()
        print(f"   {ep}: n={len(p)} " + " ".join(f"{c}={p[c].mean():.3f}" for c in ("N0", "MA", "MC", "MAall", "MCall")))
        for lab, x in (("N0-MA", p.N0 - p.MA), ("MC-MA", p.MC - p.MA), ("N0-MAall", p.N0 - p.MAall),
                       ("MCall-MAall", p.MCall - p.MAall), ("MA-MAall", p.MA - p.MAall)):
            m, lo, hi, pv = test(x.values)
            print(f"      {lab:12s} {m:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f}")
