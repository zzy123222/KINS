import json, sys
import numpy as np, pandas as pd

rng = np.random.default_rng(0); B = 10000
def flip(x):
    m = x.mean(); f = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(B)]); return (np.sum(f >= m) + 1) / (B + 1)
def ci(x):
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(B)]); return np.quantile(b, .025), np.quantile(b, .975)
for f in sys.argv[1:]:
    d = pd.DataFrame([json.loads(l) for l in open(f)])
    x = (d.v18_correct - d.correct).values
    lo, hi = ci(x); p_ni = flip(x + 0.05); p_sup = flip(x)
    print(f"== {f}: n={len(d)}, DEER exited {d.exited.mean():.2f}, mean checks {d.checks.mean():.1f}")
    print(f"   accuracy natural {d.natural_correct.astype(float).mean():.3f}  DEER {d.correct.mean():.3f}  self-commit {d.v18_correct.mean():.3f}")
    print(f"   tokens natural {d.natural_tokens.mean():.0f}  DEER {d.tokens.mean():.0f}  self-commit {d.v18_tokens.mean():.0f}")
    print(f"   H5 commit - DEER (non-inferiority -0.05): {x.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={p_ni:.4f} {'PASS' if p_ni < 0.05 else 'fail'};"
          f" superiority p={p_sup:.4f}")
    t = (d.tokens - d.v18_tokens).values; tl, th = ci(t)
    print(f"   tokens DEER - commit: {t.mean():+.0f} [{tl:+.0f},{th:+.0f}]")
