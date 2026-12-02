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
    d["ct"] = d.commit_tokens.map(np.mean); d["ca"] = d.commit_correct.map(np.mean); d["na"] = d.natural_correct.astype(float)
    tr = d[d.triggered]
    print(f"== {f}: n={len(d)}, triggered {d.triggered.mean():.2f}, truncated {d.truncated.mean():.2f}")
    print(f"   tokens natural {d.natural_tokens.mean():.0f} commit {d.ct.mean():.0f} (saving {100 * (1 - d.ct.sum() / d.natural_tokens.sum()):.1f}%; no overhead)")
    print(f"   accuracy natural {d.na.mean():.3f} commit {d.ca.mean():.3f} exit {d.exit_correct.astype(float).mean():.3f}")
    t = d[d.truncated]
    if len(t):
        print(f"   truncated ({len(t)}): commit accuracy {t.ca.mean():.3f}, tokens {t.ct.mean():.0f}")
    if len(tr):
        print(f"   triggered ({len(tr)}): commit acc {tr.ca.mean():.3f} vs exit {tr.exit_correct.astype(float).mean():.3f} vs natural {tr.na.mean():.3f}")
    H = [("H1 tokens natural-commit", (d.natural_tokens - d.ct).values, 0.0), ("H2 acc commit-natural > -0.05", (d.ca - d.na).values, 0.05),
         ("H3 acc commit-natural > 0", (d.ca - d.na).values, 0.0)]
    P = [flip(x + s) for _, x, s in H]; Q = bh(P)
    for (h, x, s), p, q in zip(H, P, Q):
        lo, hi = ci(x)
        print(f"   {h:30s} n={len(x):3d} {x.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.4f} q={q:.4f} {'PASS' if q < 0.05 else 'fail'}")
