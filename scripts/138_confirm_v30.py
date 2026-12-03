#!/usr/bin/env python
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0); rows = []


def flip(x):
    f = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(20000)]); return (np.sum(f >= x.mean()) + 1) / 20001


for m in ("r7", "q4"):
    f = Path(f"results/interventions/confirm_v30_inskv_{m}.jsonl")
    if not f.exists():
        continue
    p = pd.DataFrame([json.loads(l) for l in open(f)]).pivot_table(index="rid", columns="condition", values="close_within_512")
    p = p.dropna(); print(m, "recipients", len(p), "closure:", p.mean().round(3).to_dict())
    hs = [("H1 A-N", p.A - p.N, 0), ("H2 A-A_KVlo", p.A - p.A_KVlo, 0), ("H3 A_KVhi-A_KVlo", p.A_KVhi - p.A_KVlo, 0)]
    for h, x, _ in hs:
        x = x.values; b = np.array([rng.choice(x, len(x)).mean() for _ in range(5000)])
        rows.append(dict(model=m, hypothesis=h, n=len(x), mean=x.mean(), lo=np.quantile(b, .025), hi=np.quantile(b, .975), p=flip(x)))
    x = (p.A_KVhi - p.A).values; b = np.array([rng.choice(x, len(x)).mean() for _ in range(5000)])
    rows.append(dict(model=m, hypothesis="H4 A_KVhi-A ~0 (+-0.08)", n=len(x), mean=x.mean(), lo=np.quantile(b, .05), hi=np.quantile(b, .95),
                     p=max(flip(x + 0.08), flip(0.08 - x))))
R = pd.DataFrame(rows)
for m, g in R.groupby("model"):
    ps = g.p.to_numpy(); o = np.argsort(ps); q = ps[o] * len(ps) / (np.arange(len(ps)) + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    qq = np.empty_like(q); qq[o] = np.minimum(q, 1); R.loc[g.index, "q"] = qq
Path("results/meta/revision").mkdir(parents=True, exist_ok=True); R.to_csv("results/meta/revision/v30_tests.csv", index=False)
print(R.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
