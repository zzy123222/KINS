import json, sys
import numpy as np, pandas as pd

rng = np.random.default_rng(0); B = 10000
def flip(x):
    m = x.mean(); f = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(B)]); return (np.sum(f >= m) + 1) / (B + 1)
def ci(x):
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(B)]); return np.quantile(b, .025), np.quantile(b, .975)
def bh(p):
    p = np.asarray(p); o = np.argsort(p); r = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.empty_like(p); q[o] = np.minimum(r, 1); return q
for f in sys.argv[1:]:
    d = pd.DataFrame([json.loads(l) for l in open(f)])
    print(f"== {f}: n={len(d)}, budget {d.budget.iloc[0]}, forced {d.forced.mean():.2f}")
    print(f"   accuracy natural {d.natural_correct.astype(float).mean():.3f}  budget-forcing {d.correct.mean():.3f}  self-commit (v18) {d.v18_correct.mean():.3f}")
    print(f"   tokens budget-forcing {d.tokens.mean():.0f}  self-commit {d.v18_tokens.mean():.0f}")
    H = [("H1 v18 - budget", (d.v18_correct - d.correct).values), ("H2 budget - natural", (d.correct - d.natural_correct.astype(float)).values)]
    P = [flip(x) for _, x in H]; Q = bh(P)
    for (h, x), p, q in zip(H, P, Q):
        lo, hi = ci(x)
        print(f"   {h:22s} {x.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.4f} q={q:.4f} {'PASS' if q < 0.05 else 'fail'}")
