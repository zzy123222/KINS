#!/usr/bin/env python
import re
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.utils import read_jsonl
from llm_mech.v3 import stable_seed
from llm_mech.verifier import extract_boxed, verify_answer

import importlib.util
_spec = importlib.util.spec_from_file_location("sc", Path(__file__).with_name("108_self_commit.py"))
SC = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(SC)
SETS = {"R1-1.5B": "confirm_c_1p5b", "R1-7B": "confirm_c_7b", "Qwen3-4B": "confirm_c_q4", "Qwen3-8B": "confirm_c_q8"}
rows = []
for lab, tr in SETS.items():
    T = sorted(read_jsonl(f"results/behavioral/{tr}_trajs.jsonl"), key=lambda t: stable_seed(f"{t['problem_id']}__s{t['seed']}"))
    seen, recs = set(), []
    for t in T:
        if t["problem_id"] in seen:
            continue
        seen.add(t["problem_id"])
        text = t["output_text"]; think = text.split("</think>")[0]
        st = SC.first_statement(think)
        if not st:
            recs.append(dict(truncated=bool(t.get("is_truncated")), has=False)); continue
        pos, X = st
        frac_after = 1 - pos / max(len(think), 1)
        ok = bool(verify_answer(f"\\boxed{{{X}}}", t["gold"], t["answer_type"])[0])
        recs.append(dict(truncated=bool(t.get("is_truncated")), has=True, frac_after=frac_after, chars_after=len(think) - pos,
                         X_correct=ok, natural_correct=bool(t.get("is_correct")) and not t.get("is_truncated")))
    d = pd.DataFrame(recs); h = d[d.has]
    rows.append(dict(model=lab, n=len(d), with_statement=d.has.mean(), truncated=d.truncated.mean(),
                     statement_correct=h.X_correct.mean(), share_of_reasoning_after=h.frac_after.median(),
                     with_statement_truncated=h.truncated.mean(), truncated_with_correct_statement=(h.truncated & h.X_correct).sum() / max(d.truncated.sum(), 1),
                     natural_acc=d.get("natural_correct", pd.Series(dtype=float)).fillna(False).mean()))
D = pd.DataFrame(rows); Path("results/meta").mkdir(exist_ok=True, parents=True); D.to_csv("results/meta/self_statement_stats.csv", index=False)
print(D.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
