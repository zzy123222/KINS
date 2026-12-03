#!/usr/bin/env python
import json

import pandas as pd

MS_FALSE = {0, 45}
MI_ANSWER = {1, 9, 25, 37, 46, 47, 57, 63, 70}
LLAMA_ANSWER = {5, 6, 9, 13}
S = pd.DataFrame([json.loads(l) for l in open("results/meta/revision/v31A_span_sample.jsonl")]).reset_index().rename(columns={"index": "id"})
rows = []
for m, g in S.groupby("model", sort=False):
    ms, mi = g[g.kind == "MS"], g[g.kind == "MI"]
    rows.append(dict(model=m, ms_spans=len(ms), ms_answer=1 - ms.id.isin(MS_FALSE).mean(), mi_spans=len(mi), mi_clean=1 - mi.id.isin(MI_ANSWER).mean()))
pd.DataFrame(rows).to_csv("results/meta/revision/v31A_span_validation.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
n = sum(1 for _ in open("results/meta/revision/llama_before_onset_sample.jsonl"))
pd.DataFrame([dict(checked=n, answer_statement=len(LLAMA_ANSWER), intermediate=n - len(LLAMA_ANSWER))]).to_csv("results/meta/revision/llama_before_onset_check.csv", index=False)
print("llama:", n, "checked,", len(LLAMA_ANSWER), "answer statements")
