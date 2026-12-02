import json, sys
import numpy as np, pandas as pd

rng = np.random.default_rng(0); B = 10000
def flip(x, two=False):
    m = x.mean(); f = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(B)])
    return (np.sum(np.abs(f) >= abs(m)) + 1) / (B + 1) if two else (np.sum(f >= m) + 1) / (B + 1)
def ci(x):
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(B)]); return np.quantile(b, .025), np.quantile(b, .975)
def bh(p):
    p = np.asarray(p); o = np.argsort(p); r = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.empty_like(p); q[o] = np.minimum(r, 1); return q
P = {n: pd.DataFrame([json.loads(l) for l in open(f)]) for n, f in zip(("thinking", "base"), sys.argv[1:3])}
for ep in ("g_rel_first16", "g_rel_mean_at_0", "close_within_512"):
    V = {n: d.pivot_table(index="rid", columns="condition", values=ep, aggfunc="mean") for n, d in P.items()}
    print(f"== {ep}{' (PRIMARY)' if ep == 'g_rel_first16' else ''}")
    for n, v in V.items():
        print(f"   {n:8s} n={len(v)} " + " ".join(f"{c}={v[c].mean():.3f}" for c in ("N", "A", "W", "U") if c in v))
    common = V["thinking"].index.intersection(V["base"].index)
    dt = (V["thinking"].A - V["thinking"].N).reindex(common); db = (V["base"].A - V["base"].N).reindex(common)
    H = [("H1 thinking A-N", dt.dropna().values, False), ("H2 base A-N", db.dropna().values, False),
         ("H3 interaction", (dt - db).dropna().values, True),
         ("H4 thinking A-W", (V["thinking"].A - V["thinking"].W).dropna().values, False),
         ("H5 base A-W", (V["base"].A - V["base"].W).dropna().values, False)]
    p = [flip(x, two) for _, x, two in H]; q = bh(p)
    for (h, x, two), pp, qq in zip(H, p, q):
        lo, hi = ci(x)
        print(f"   {h:16s} n={len(x):3d} {x.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={pp:.4f} q={qq:.4f} {'SIG' if qq < 0.05 else 'ns'}")
