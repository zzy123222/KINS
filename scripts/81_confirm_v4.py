#!/usr/bin/env python
from __future__ import annotations
"""Plan v4 confirmatory analysis (configs/analysis_plan_v4.yaml, frozen before data).

Primary endpoint close_within_256 (mean over K=8 per recipient). One BH family over H1-H5:
  H1 M1-M0 (13-14) one-sided >0;  H2 M1-C1 (13-14) one-sided >0;  H3 C4-M1 (13-14) TOST +-0.08;
  H4 C2-M0 and C5-M0 (13-14) TOST +-0.08 (both must pass; p = max);  H5 M1-M0 (20-27) TOST +-0.08.
Paired sign-flip permutation (20000 draws, (b+1)/(B+1)); TOST = max of two one-sided sign-flip tests on d+0.08 and d-0.08.
Secondary (not in the family): M4-C1d, M2-C1p, (M4-M2)-(C1d-C1p), and all contrasts on close_within_128.
"""
import argparse
import json

import numpy as np
import pandas as pd

B = 20000
BOUND = 0.08


def one_sided(d, greater=True, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    obs = d.mean()
    null = (rng.choice([-1.0, 1.0], size=(B, len(d))) * d).mean(1)
    return float((1 + ((null >= obs - 1e-12) if greater else (null <= obs + 1e-12)).sum()) / (B + 1))


def tost(d, bound=BOUND):
    d = np.asarray(d, float)
    return max(one_sided(d + bound, greater=True), one_sided(d - bound, greater=False))


def ci(d, seed=0):
    rng = np.random.default_rng(seed)
    return np.quantile(rng.choice(d, size=(5000, len(d))).mean(1), [0.025, 0.975])


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out


def piv(path, ep):
    df = pd.DataFrame([json.loads(l) for l in open(path)])
    return df.pivot_table(index="pair_id", columns="condition", values=ep, aggfunc="mean")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1314", required=True)
    ap.add_argument("--l2027", required=True)
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    for ep in ("close_within_256", "close_within_128"):
        P = piv(a.l1314, ep); Q = piv(a.l2027, ep)
        print(f"== {a.label} {ep}{' (PRIMARY)' if ep.endswith('256') else ' (secondary)'}: n(13-14)={len(P)} n(20-27)={len(Q)}")
        print("   means 13-14: " + " ".join(f"{c}={P[c].mean():.3f}" for c in P.columns) + " | 20-27: " + " ".join(f"{c}={Q[c].mean():.3f}" for c in Q.columns))
        rows = []
        def add(name, d, p, kind):
            d = np.asarray(d.dropna(), float); lo, hi = ci(d)
            rows.append(dict(H=name, kind=kind, n=len(d), diff=d.mean(), lo=lo, hi=hi, p=p))
        d = P.M1 - P.M0; add("H1 M1-M0 (13-14)", d, one_sided(d.dropna()), "superiority")
        d = P.M1 - P.C1; add("H2 M1-C1 (13-14)", d, one_sided(d.dropna()), "superiority")
        d = P.C4 - P.M1; add("H3 C4-M1 (13-14)", d, tost(d.dropna()), "equivalence +-0.08")
        d2 = (P.C2 - P.M0).dropna(); d5 = (P.C5 - P.M0).dropna()
        p4 = max(tost(d2), tost(d5))
        add("H4a C2-M0 (13-14)", P.C2 - P.M0, tost(d2), "equivalence +-0.08")
        add("H4b C5-M0 (13-14)", P.C5 - P.M0, tost(d5), "equivalence +-0.08")
        d = Q.M1 - Q.M0; add("H5 M1-M0 (20-27)", d, tost(d.dropna()), "equivalence +-0.08")
        r = pd.DataFrame(rows)
        fam = r[~r.H.str.startswith("H4")].copy()
        fam = pd.concat([fam, pd.DataFrame([dict(H="H4 (both)", kind="equivalence +-0.08", n=min(len(d2), len(d5)), diff=np.nan, lo=np.nan, hi=np.nan, p=p4)])])
        fam["q_BH"] = bh(fam.p.to_numpy()); fam["pass"] = fam.q_BH < 0.05
        print(r.round(4).to_string(index=False))
        print("   family (BH over H1-H5):")
        print(fam[["H", "kind", "p", "q_BH", "pass"]].round(4).to_string(index=False))
        print("   secondary:")
        for name, d in (("M4-C1d", P.M4 - P.C1d), ("M2-C1p", P.M2 - P.C1p), ("DiD (M4-M2)-(C1d-C1p)", (P.M4 - P.M2) - (P.C1d - P.C1p)),
                        ("C1-M0", P.C1 - P.M0), ("C4-C1", P.C4 - P.C1)):
            dd = d.dropna().to_numpy(); lo, hi = ci(dd)
            two = min(1.0, 2 * min(one_sided(dd, True), one_sided(dd, False)))
            print(f"     {name:24s} {dd.mean():+.3f} [{lo:+.3f},{hi:+.3f}] two-sided p={two:.4f} n={len(dd)}")


if __name__ == "__main__":
    main()
