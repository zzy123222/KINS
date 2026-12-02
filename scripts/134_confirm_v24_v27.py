#!/usr/bin/env python
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

I = Path("results/interventions"); OUT = Path("results/meta/revision"); OUT.mkdir(parents=True, exist_ok=True)
PY = sys.executable; rng = np.random.default_rng(0)
runs = [("v24A", "98_confirm_v14.py", ["confirm_v24_maskall_gpqa_q4.jsonl"]), ("v24A", "98_confirm_v14.py", ["confirm_v24_maskall_gpqa_q8.jsonl"]),
        ("v24B", "109_confirm_v18.py", ["confirm_v24_self_gpqa_q4.jsonl"]), ("v24B", "109_confirm_v18.py", ["confirm_v24_self_gpqa_q8.jsonl"]),
        ("v24C", "94_confirm_v9.py", ["confirm_v24_insert_gpqa_q4.jsonl"]),
        ("v25A", "94_confirm_v9.py", ["confirm_v25_insert_l8.jsonl"]), ("v25B", "95_confirm_v10.py", ["confirm_v25_tmpl_l8.jsonl"]),
        ("v25D", "98_confirm_v14.py", ["confirm_v25_maskall_l8.jsonl"]),
        ("v26", "100_confirm_v15.py", ["confirm_v26_A_q8.jsonl", "confirm_v26_B_q8.jsonl", "confirm_v26_C_q8.jsonl"])]
for plan, script, files in runs:
    if all((I / f).exists() for f in files):
        r = subprocess.run([PY, f"scripts/{script}"] + [str(I / f) for f in files], capture_output=True, text=True)
        (OUT / f"{plan}_{Path(files[0]).stem}.txt").write_text(r.stdout + r.stderr); print(f"== {plan} {files[0]}\n{r.stdout[-1500:]}")


def flip(x, margin=0.0):
    z = np.asarray(x, float) + margin
    f = np.array([(z * rng.choice([-1, 1], len(z))).mean() for _ in range(20000)]); return (np.sum(f >= z.mean()) + 1) / 20001


rows = []
for data, v18 in (("MATH", "confirm_v18_self_q{}.jsonl"), ("GSM8K", "confirm_v21_self_g_q{}.jsonl")):
    for m in ("4", "8"):
        for meth in ("trace", "dtsr"):
            f = I / f"confirm_v27_{meth}_{'math' if data == 'MATH' else 'gsm8k'}_q{m}.jsonl"
            if not f.exists():
                continue
            B = pd.DataFrame([json.loads(l) for l in open(f)])
            d = B.v18_correct - B.correct
            rows.append(dict(data=data, model=f"Qwen3-{m}B", method=meth, n=len(B), acc_method=B.correct.mean(), tokens_method=B.tokens.mean(),
                             acc_commit=B.v18_correct.mean(), tokens_commit=B.v18_tokens.mean(), acc_natural=B.natural_correct.mean(),
                             diff=d.mean(), p_noninf=flip(d, 0.05), p_sup=flip(d)))
if rows:
    R = pd.DataFrame(rows)
    for key, g in R.groupby(["data", "model"]):
        ps = np.r_[g.p_noninf, g.p_sup]; o = np.argsort(ps); q = ps[o] * len(ps) / (np.arange(len(ps)) + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]; qq = np.empty_like(q); qq[o] = np.minimum(q, 1)
        R.loc[g.index, "q_noninf"] = qq[:len(g)]; R.loc[g.index, "q_sup"] = qq[len(g):]
    R.to_csv(OUT / "v27_baselines.csv", index=False); print(R.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
