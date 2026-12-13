#!/usr/bin/env python
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

O, I, M = Path("results/meta/revision"), Path("results/interventions"), Path("results/meta")
rd = lambda f: [json.loads(l) for l in open(f)]


R = []
for f in sorted(I.glob("confirm_v*_insert_*.jsonl")):
    if "gpqa" in f.name:
        continue
    D = pd.DataFrame(rd(f))
    if "W" not in set(D.condition):
        continue
    P = D.pivot_table(index="rid", columns="condition", values="close_within_512")
    S = P.dropna(subset=["W"])
    R.append(dict(file=f.stem, recipients=len(P), A_all=P.A.mean(), recipients_W=len(S), A_on_W_recipients=S.A.mean(), W=S.W.mean(),
                  A_minus_W=(S.A - S.W).mean()))
R = pd.DataFrame(R); R.to_csv(O / "answer7_matched_subsets.csv", index=False); print(R.round(3).to_string(index=False))


rng = np.random.default_rng(0)


def piv(f, ep):
    return pd.DataFrame(rd(f)).pivot_table(index="pair_id", columns="condition", values=ep, aggfunc="mean")


E = []
for plan, m in (("v26", "q8"), ("v29", "l8")):
    for ep in ("close_within_256", "close_within_128"):
        A, Bl, C = (piv(I / f"confirm_{plan}_{k}_{m}.jsonl", ep) for k in "ABC")
        for h, x in (("H3 C4-M1", A.C4 - A.M1), ("H4 M1-M0 late layers", Bl.M1 - Bl.M0), ("H6 KVgap-M0", C.KVgap - C.M0),
                     ("H8 KVwinHi-M0", C.KVwinHi - C.M0)):
            x = x.dropna().values; b = np.array([rng.choice(x, len(x)).mean() for _ in range(10000)])
            E.append(dict(plan=plan, endpoint=ep, hypothesis=h, n=len(x), mean=x.mean(), lo90=np.quantile(b, .05), hi90=np.quantile(b, .95),
                          within_margin=bool(np.quantile(b, .05) > -0.08 and np.quantile(b, .95) < 0.08)))
E = pd.DataFrame(E); E.to_csv(O / "tost_90ci_v26_v29.csv", index=False); print(E.round(3).to_string(index=False))


T = pd.read_csv(M / "meta_tests.csv"); RC = pd.read_csv(M / "meta_recipient_contrasts.csv")
rng = np.random.default_rng(1); S = []
for r in T.itertuples():
    x = RC[(RC.claim == r.claim) & (RC.plan == r.plan) & (RC.data == r.data) & (RC.model == r.model)].value.values
    assert len(x) == r.n, (r.claim, r.plan, r.model, len(x), r.n)
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    p_t = stats.t.sf(t, len(x) - 1)
    bs = rng.choice(x, (10000, len(x))); se = bs.std(axis=1, ddof=1) / np.sqrt(len(x))
    tb = (bs.mean(axis=1) - x.mean()) / np.where(se > 0, se, np.inf)
    p_b = (1 + np.sum(tb >= t)) / (10000 + 1)
    S.append(dict(claim=r.claim, plan=r.plan, data=r.data, model=r.model, n=r.n, mean=x.mean(), p_signflip=r.p, p_t=p_t, p_studentized_bootstrap=p_b))
S = pd.DataFrame(S)
for c in ("p_signflip", "p_t", "p_studentized_bootstrap"):
    for meth, lab in (("fdr_bh", "BH"), ("fdr_by", "BY")):
        S[f"q_{lab}_{c[2:]}"] = multipletests(S[c], method=meth)[1]
S.to_csv(O / "synthesis_test_sensitivity.csv", index=False)
for c in ("signflip", "t", "studentized_bootstrap"):
    print(c, "BH", int((S[f"q_BH_{c}"] < 0.05).sum()), "BY", int((S[f"q_BY_{c}"] < 0.05).sum()), "of", len(S),
          "| not significant under BH:", S.loc[S[f"q_BH_{c}"] >= 0.05, ["plan", "model"]].values.tolist())
