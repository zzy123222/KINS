#!/usr/bin/env python
import json

import pandas as pd

YES = {1, 2, 3, 4, 7, 14, 15, 16, 22, 28, 34, 37, 39, 47, 49, 53, 56, 59, 66, 68, 75, 76, 78, 80, 81, 83, 84, 88, 89, 90, 93, 95, 97, 98, 99}
MISSED = {12, 91}
S = [json.loads(l) for l in open("results/meta/revision/marker_sample.jsonl")]
rows = []
for s in S:
    lab = None if s["first"] is None else int(s["id"] in YES)
    rows.append(dict(id=s["id"], model=s["model"], detected=s["first"] is not None, correct_statement=lab, missed=s["id"] in MISSED))
D = pd.DataFrame(rows); D.to_csv("results/meta/revision/marker_annotation.csv", index=False)
det = D[D.detected]
summ = D.groupby("model").apply(lambda g: pd.Series(dict(n=len(g), detected=int(g.detected.sum()),
                                                          precision=g[g.detected].correct_statement.mean(), missed=int(g.missed.sum()))))
tot = dict(n=len(D), detected=int(D.detected.sum()), precision=det.correct_statement.mean(), missed=int(D.missed.sum()))
print(summ.to_string(float_format=lambda v: f"{v:.2f}")); print("all", tot)
pd.concat([summ.reset_index(), pd.DataFrame([dict(model="all", **tot)])]).to_csv("results/meta/revision/marker_validation.csv", index=False)
