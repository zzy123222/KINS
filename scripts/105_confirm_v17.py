import json, sys
import numpy as np, pandas as pd

rng = np.random.default_rng(0)
B = 10000


def flip(x):
    m = x.mean(); f = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(B)])
    return (np.sum(f >= m) + 1) / (B + 1)


def ci(x):
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(B)]); return np.quantile(b, .025), np.quantile(b, .975)


def bh(p):
    p = np.asarray(p); o = np.argsort(p); r = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.empty_like(p); q[o] = np.minimum(r, 1); return q


for f in sys.argv[1:]:
    d = pd.DataFrame([json.loads(l) for l in open(f)])
    d["commit_tok"] = d.commit_tokens.map(np.mean); d["commit_acc"] = d.commit_correct.map(np.mean)
    d["nat_acc"] = d.natural_correct.astype(float); d["exit_acc"] = d.exit_correct.astype(float)
    tr = d[d.triggered]
    print(f"== {f}: n={len(d)}, triggered {d.triggered.mean():.2f}, truncated {d.truncated.mean():.2f}")
    print(f"   tokens  natural {d.natural_tokens.mean():.0f}  commit {d.commit_tok.mean():.0f}  "
          f"(saving {100 * (1 - d.commit_tok.sum() / d.natural_tokens.sum()):.1f}%; rollout overhead {d.overhead_tokens.mean():.0f}/traj)")
    print(f"   accuracy natural {d.nat_acc.mean():.3f}  commit {d.commit_acc.mean():.3f}  early-exit {d.exit_acc.mean():.3f}")
    if d.truncated.any():
        t = d[d.truncated]
        print(f"   truncated ({len(t)}): commit accuracy {t.commit_acc.mean():.3f}, commit tokens {t.commit_tok.mean():.0f} (natural 0.000, 4096-cap)")
    H = [("H1 tokens natural-commit", (d.natural_tokens - d.commit_tok).values, 0.0),
         ("H2 acc commit-natural > -0.05", (d.commit_acc - d.nat_acc).values, 0.05),
         ("H3 acc commit-exit (triggered)", (tr.commit_acc - tr.exit_acc).values, 0.0)]
    P = [flip(x + s) for _, x, s in H]; Q = bh(P)
    for (h, x, s), p, q in zip(H, P, Q):
        lo, hi = ci(x)
        print(f"   {h:32s} n={len(x):3d} {x.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.4f} q={q:.4f} {'PASS' if q < 0.05 else 'fail'}")
    net = d.natural_tokens - d.commit_tok - d.overhead_tokens
    print(f"   net saving incl. rollout overhead: {net.mean():+.0f} tokens/traj ({100 * net.sum() / d.natural_tokens.sum():.1f}%)")
