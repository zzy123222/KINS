import json, sys
import numpy as np, pandas as pd

rng = np.random.default_rng(0)
B, EQ = 10000, 0.08


def piv(f, ep):
    d = pd.DataFrame([json.loads(l) for l in open(f)])
    return d.pivot_table(index="pair_id", columns="condition", values=ep, aggfunc="mean")


def flip_p(x):
    m = x.mean(); f = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(B)])
    return (np.sum(f >= m) + 1) / (B + 1)


def ci(x):
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(B)]); return np.quantile(b, .025), np.quantile(b, .975)


def bh(p):
    p = np.asarray(p); o = np.argsort(p); r = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.empty_like(p); q[o] = np.minimum(r, 1); return q


m = sys.argv[1]; TAG = sys.argv[2] if len(sys.argv) > 2 else "v15"; I = "results/interventions/"
for ep in ("close_within_256", "close_within_128"):
    A, Bl, C = piv(f"{I}confirm_{TAG}_A_{m}.jsonl", ep), piv(f"{I}confirm_{TAG}_B_{m}.jsonl", ep), piv(f"{I}confirm_{TAG}_C_{m}.jsonl", ep)
    print(f"== {m} {ep}{' (PRIMARY)' if ep.endswith('256') else ''}: n A/B/C = {len(A)}/{len(Bl)}/{len(C)}")
    print("   A: " + " ".join(f"{c}={A[c].mean():.3f}" for c in A.columns))
    print("   B: " + " ".join(f"{c}={Bl[c].mean():.3f}" for c in Bl.columns))
    print("   C: " + " ".join(f"{c}={C[c].mean():.3f}" for c in C.columns))
    H = [("H1 M1-M0", A.M1 - A.M0, "sup"), ("H2 M1-C1", A.M1 - A.C1, "sup"), ("H3 C4-M1", A.C4 - A.M1, "eq"),
         ("H4 M1-M0 L26-35", Bl.M1 - Bl.M0, "eq"), ("H5 KVwin-M0", C.KVwin - C.M0, "sup"), ("H6 KVgap-M0", C.KVgap - C.M0, "eq"),
         ("H7 KVwinLo-M0", C.KVwinLo - C.M0, "sup"), ("H8 KVwinHi-M0", C.KVwinHi - C.M0, "eq"),
         ("H9 KVwin-max(K,V)", C.KVwin - C[["KVwinK", "KVwinV"]].max(axis=1), "sup")]
    rows = []
    for h, x, kind in H:
        x = x.dropna().values
        p = flip_p(x) if kind == "sup" else max(flip_p(x + EQ), flip_p(EQ - x))
        rows.append((h, kind, len(x), x.mean(), *ci(x), p))
    q = bh([r[-1] for r in rows])
    for (h, kind, n, mu, lo, hi, p), qq in zip(rows, q):
        ok = qq < 0.05 and n >= 30
        print(f"   {h:18s} {'>0' if kind == 'sup' else '~0':2s} n={n:3d} {mu:+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.4f} q={qq:.4f} "
              f"{'PASS' if ok else ('underpowered' if n < 30 else 'fail')}")
