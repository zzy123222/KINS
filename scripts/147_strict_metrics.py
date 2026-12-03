#!/usr/bin/env python
import json

import pandas as pd

FALSE = {5, 50}
QUERY = {44, 48, 58, 59, 66, 67, 73}
MISSED = {7, 11, 16, 23, 80, 81, 83, 84, 85, 87, 89, 92, 94, 95, 99}
S = pd.DataFrame([json.loads(l) for l in open("results/meta/revision/strict_sample.jsonl")])
S["det"] = S.n_strict > 0; S["tp"] = S.det & ~S.id.isin(FALSE); S["tp_commit"] = S.tp & ~S.id.isin(QUERY); S["missed"] = S.id.isin(MISSED)


def summ(g):
    tp, d, mi = int(g.tp.sum()), int(g.det.sum()), int(g.missed.sum())
    p, r = tp / d if d else float("nan"), tp / (tp + mi) if tp + mi else float("nan")
    return pd.Series(dict(n=len(g), detected=d, precision=p, precision_committed=g.tp_commit.sum() / d if d else float("nan"), missed=mi,
                          recall=r, f1=2 * p * r / (p + r), median_chars_missed=g[g.missed].n_chars.median()))
T = pd.concat([S.groupby("model").apply(summ).reset_index(), summ(S).to_frame().T.assign(model="all")])
print(T.to_string(index=False, float_format=lambda v: f"{v:.2f}")); T.to_csv("results/meta/revision/strict_validation.csv", index=False)
