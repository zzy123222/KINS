#!/usr/bin/env python
import json
import random
import sys

import pandas as pd

d = pd.read_parquet(sys.argv[1]); print(d.shape, list(d.columns))
r0 = d.iloc[0]
for c in d.columns:
    print(c, "::", str(r0[c])[:200])
out = open(sys.argv[2], "w", encoding="utf-8")
col = {c.lower().replace(" ", "_"): c for c in d.columns}
for i, r in d.iterrows():
    q = r[col.get("question", "Question")]
    if "answer" in col and "correct_answer" not in col:
        prompt = ("Answer the following multiple-choice question carefully. Reason step by step, and when you are done, give the final "
                  "answer as the letter of the correct option in \\boxed{...}.\n\nQuestion:\n" + q.strip())
        out.write(json.dumps(dict(problem_id=f"gpqa-{i:04d}", dataset="GPQA-Diamond", prompt=prompt, gold=str(r[col["answer"]]).strip(),
                                  answer_type="choice", metadata={}), ensure_ascii=False) + "\n")
        continue
    if "correct_answer" in col:
        opts = [r[col["correct_answer"]], r[col["incorrect_answer_1"]], r[col["incorrect_answer_2"]], r[col["incorrect_answer_3"]]]
    else:
        raise SystemExit("unknown schema")
    opts = [str(o).strip() for o in opts]; order = list(range(4)); random.Random(1000 + int(i)).shuffle(order)
    letters = "ABCD"; gold = letters[order.index(0)]
    body = q.strip() + "\n\n" + "\n".join(f"({letters[k]}) {opts[order[k]]}" for k in range(4))
    prompt = body + "\n\nAnswer with the letter of the correct option."
    out.write(json.dumps(dict(problem_id=f"gpqa-{i:04d}", dataset="GPQA-Diamond", prompt=prompt, gold=gold, answer_type="choice",
                              metadata=dict(domain=str(r.get(col.get("high-level_domain", ""), "")) if "high-level_domain" in col else "")),
                         ensure_ascii=False) + "\n")
print("written", len(d))
