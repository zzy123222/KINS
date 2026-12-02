#!/usr/bin/env python
import json
from pathlib import Path

import numpy as np
import pandas as pd

I = Path("results/interventions"); rng = np.random.default_rng(0)


def test(x, margin=0.0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; m = x.mean(); z = x + margin
    f = np.array([(z * rng.choice([-1, 1], len(z))).mean() for _ in range(20000)])
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(5000)])
    return dict(n=len(x), mean=m, lo=np.quantile(b, .025), hi=np.quantile(b, .975), p=(np.sum(f >= z.mean()) + 1) / 20001)


def bh(ps):
    ps = np.asarray(ps); o = np.argsort(ps); q = ps[o] * len(ps) / (np.arange(len(ps)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[o] = np.minimum(q, 1); return out


rows = []
for m, f in (("r7", I / "confirm_v22_commit_r7.jsonl"), ("q4", I / "confirm_v22_commit_q4.jsonl"), ("l8 (v25C)", I / "confirm_v25_commit_l8.jsonl")):
    if not f.exists():
        continue
    p = pd.DataFrame([json.loads(l) for l in open(f)]).pivot_table(index="rid", columns="condition", values="close_within_512")
    C, W = p[["C1", "C2", "C3"]].mean(1), p[["W1", "W2", "W3"]].mean(1)
    print(m, "closure:", p.mean().round(3).to_dict())
    hs = [("H1 committed - none", C - p.N), ("H2 committed - weak/hedged", C - W), ("H3 committed - continue", C - p.K1)]
    r = [dict(plan="v22", model=m, hypothesis=h, **test(x)) for h, x in hs]
    for x, q in zip(r, bh([x["p"] for x in r])):
        x["q"] = q
    rows += r
for m in ("q4", "q8"):
    f = I / f"confirm_v23_long_{m}.jsonl"
    if not f.exists():
        continue
    L = {r["tid"]: r for r in map(json.loads, open(f))}
    V = [json.loads(l) for l in open(I / f"confirm_v18_self_{m}.jsonl")]
    nat16, nat8, com, tok16, tokc = [], [], [], [], []
    for v in V:
        com.append(np.mean(v["commit_correct"])); tokc.append(np.mean(v["commit_tokens"]))
        if not v["truncated"]:
            nat16.append(float(v["natural_correct"])); nat8.append(float(v["natural_correct"])); tok16.append(v["natural_tokens"])
        elif v["tid"] in L:
            e = L[v["tid"]]; cp = e["close_pos"]
            nat16.append(float(cp is not None and e["correct_after_close"])); nat8.append(float(cp is not None and cp < 8192 and e["correct_after_close"]))
            tok16.append(cp if cp is not None else e["total_len"])
        else:
            nat16.append(np.nan); nat8.append(np.nan); tok16.append(np.nan)
    nat16, nat8, com, tok16, tokc = map(np.array, (nat16, nat8, com, tok16, tokc))
    print(m, f"accuracy natural@8192 {np.nanmean(nat8):.3f} natural@16384 {np.nanmean(nat16):.3f} self-commit {com.mean():.3f}; "
             f"tokens natural@16384 {np.nanmean(tok16):.0f} self-commit {tokc.mean():.0f}; continued {len(L)}")
    r = [dict(plan="v23", model=m, hypothesis="H1 commit - natural@16384 > -0.05", **test(com - nat16, 0.05)),
         dict(plan="v23", model=m, hypothesis="H2 tokens natural@16384 - commit > 0", **test(tok16 - tokc))]
    for x, q in zip(r, bh([x["p"] for x in r])):
        x["q"] = q
    rows += r
R = pd.DataFrame(rows); Path("results/meta/revision").mkdir(parents=True, exist_ok=True)
R.to_csv("results/meta/revision/v22_v23_tests.csv", index=False); print(R.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
