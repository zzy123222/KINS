#!/usr/bin/env python
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.behavior import add_sufficiency_onset
from llm_mech.generation import find_subsequence
from llm_mech.utils import read_jsonl

MK = ["\\boxed{", "final answer", "Final Answer", "Therefore,"]
SETS = {"R1-1.5B": ("confirm_c_1p5b", "confirm_c_15", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"),
        "R1-7B": ("confirm_c_7b", "confirm_c_7", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"),
        "Qwen3-4B": ("confirm_c_q4", "confirm_c_q4", "Qwen/Qwen3-4B"), "Qwen3-8B": ("confirm_c_q8", "confirm_c_q8", "Qwen/Qwen3-8B")}
rows = []
for lab, (tr, at, mid) in SETS.items():
    T = list(read_jsonl(f"results/behavioral/{tr}_trajs.jsonl"))
    A = pd.DataFrame(read_jsonl(f"results/prefix_sufficiency/{at}_native.jsonl"))
    if "cue" in A:
        A = A[A.cue == "native"]
    ts = add_sufficiency_onset(A).dropna()
    tmap = {(r.problem_id, int(r.seed)): int(r.t_s) for r in ts.itertuples()}
    from transformers import AutoTokenizer
    cache = "/home/zzy/Public_Analysis/CS_mech_2/hf_cache" if lab.startswith("R1") else "/home/zzy/.cache/huggingface/hub"
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True, cache_dir=cache)
    subs = [tok.encode(m, add_special_tokens=False) for m in MK]
    gaps, leads = [], []
    for t in T:
        k = (t["problem_id"], int(t["seed"]))
        if k not in tmap or not t.get("is_correct") or t.get("is_truncated"):
            continue
        end = int(t["reasoning_end"]); g = end - tmap[k]; gaps.append(g)
        seq = t["output_token_ids"][:end]
        pos = [i for s in subs for i in [find_subsequence(seq, s)] if i is not None]
        if pos:
            leads.append(min(pos) - tmap[k])
    gaps, leads = np.array(gaps), np.array(leads)
    rows.append(dict(model=lab, trajectories=len(T), truncated=np.mean([bool(t.get("is_truncated")) for t in T]),
                     accuracy=np.mean([bool(t.get("is_correct")) and not t.get("is_truncated") for t in T]),
                     with_t_s=len(gaps), gap_gt128=float(np.mean(gaps > 128)), gap_median=float(np.median(gaps)),
                     lead_ts_to_first_answer_median=float(np.median(leads)) if len(leads) else np.nan))
D = pd.DataFrame(rows)
Path("results/meta").mkdir(parents=True, exist_ok=True); D.to_csv("results/meta/phenotype_all_models.csv", index=False)
print(D.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
