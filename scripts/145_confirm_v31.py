#!/usr/bin/env python
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

I, O = Path("results/interventions"), Path("results/meta/revision")
rng = np.random.default_rng(31); T, C = [], []


def test(d):
    d = np.asarray(d, float); flips = np.array([(d * rng.choice([-1, 1], len(d))).mean() for _ in range(20000)])
    bs = np.array([rng.choice(d, len(d)).mean() for _ in range(4000)])
    return d.mean(), *np.quantile(bs, [.025, .975]), (1 + (flips >= d.mean()).sum()) / 20001


rd = lambda f: pd.DataFrame([json.loads(l) for l in open(f)]) if Path(f).exists() else pd.DataFrame()
for m in ("r7", "q4"):
    rows = []
    S = pd.concat([rd(I / f"confirm_v31_strict_{m}.jsonl"), rd(I / f"confirm_v31_strict_{m}_rev.jsonl")], ignore_index=True)
    S = S.drop_duplicates(["traj", "condition"]) if len(S) else S
    if len(S):
        W = S.pivot_table(index="traj", columns="condition", values="close_within_256").dropna()
        for c in ("N0", "MS", "MI", "MC", "MB"):
            C.append(dict(model=m, part="A", condition=c, n=len(W), close=W[c].mean() if c in W else np.nan))
        for h, a, b in (("H1", "N0", "MS"), ("H2", "MI", "MS"), ("H3", "MC", "MS")):
            rows.append(dict(model=m, hypothesis=f"{h} {a}-{b}", endpoint="close_within_256", n=len(W), **dict(zip(["mean", "lo", "hi", "p"], test(W[a] - W[b])))))
        mb = test(W["N0"] - W["MB"])
        C.append(dict(model=m, part="A", condition="N0-MB (descriptive)", n=len(W), close=mb[0]))
    B = rd(I / f"confirm_v31_loeq_{m}.jsonl"); V = rd(I / f"confirm_v30_inskv_{m}.jsonl")
    if len(B):
        W = pd.concat([V, B]).pivot_table(index="rid", columns="condition", values="close_within_512").dropna(subset=["A_KVloeq"])
        for c in ("A", "A_KVhi", "A_KVloeq", "A_KVlo", "U"):
            C.append(dict(model=m, part="B", condition=c, n=len(W), close=W[c].mean()))
        for h, a, b in (("H4", "A", "A_KVloeq"), ("H5", "A_KVhi", "A_KVloeq")):
            rows.append(dict(model=m, hypothesis=f"{h} {a}-{b}", endpoint="close_within_512", n=len(W), **dict(zip(["mean", "lo", "hi", "p"], test(W[a] - W[b])))))
    if rows:
        R = pd.DataFrame(rows); R["q"] = multipletests(R.p, method="fdr_bh")[1]; R["powered"] = R.n >= 30; T.append(R)
T = pd.concat(T); T.to_csv(O / "v31_tests.csv", index=False); pd.DataFrame(C).to_csv(O / "v31_conditions.csv", index=False)
print(pd.DataFrame(C).round(3).to_string(index=False)); print(T.round(4).to_string(index=False))
