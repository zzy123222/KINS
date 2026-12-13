#!/usr/bin/env python
import importlib.util
import json
import re
import sys

import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, "src")
from llm_mech.verifier import extract_boxed

spec = importlib.util.spec_from_file_location("sm", "scripts/143_strict_mask.py"); sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
spec = importlib.util.spec_from_file_location("sc", "scripts/108_self_commit.py")
PAT = re.compile(r"(?:final answer|answer)\s+(?:is|should be|=)\s*:?\s*(.{1,60}?)(?:\.\s|\.$|\n|$)", re.I)


def clean(x):
    x = x.strip().strip("$").replace("\\(", "").replace("\\)", "").strip().rstrip(".,;:")
    return x if x and len(x) <= 60 and any(ch.isalnum() for ch in x) else None


def trigger_start(text):
    c = []
    i = text.find("\\boxed{")
    if i >= 0 and extract_boxed(text[i:i + 200]):
        c.append(i)
    for m in PAT.finditer(text):
        if clean(m.group(1)):
            c.append(m.start()); break
    return min(c) if c else None


FALSE_STRICT, MISSED = {5, 50}, {7, 11, 16, 23, 80, 81, 83, 84, 85, 87, 89, 92, 94, 95, 99}
QUERY = {44, 48, 58, 59, 66, 67, 73}
DISCORDANT = {2: False, 5: True, 8: True}
SETS = {"R1-1.5B": ("confirm_c_1p5b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "/home/zzy/Public_Analysis/CS_mech_2/hf_cache"),
        "R1-7B": ("confirm_c_7b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "/home/zzy/Public_Analysis/CS_mech_2/hf_cache"),
        "Qwen3-4B": ("confirm_c_q4", "Qwen/Qwen3-4B", "/home/zzy/.cache/huggingface/hub"),
        "Qwen3-8B": ("confirm_c_q8", "Qwen/Qwen3-8B", "/home/zzy/.cache/huggingface/hub"),
        "R1-Llama-8B": ("confirm_c_l8", "/home/zzy/Public_Analysis/CS_mech_2/models/DeepSeek-R1-Distill-Llama-8B", None)}
S = {int(o["id"]): o for o in map(json.loads, open("results/meta/revision/strict_sample.jsonl"))}
rows = []
for lab, (tr, mid, cache) in SETS.items():
    want = {o["tid"]: i for i, o in S.items() if o["model"] == lab}
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True, cache_dir=cache)
    for l in open(f"results/behavioral/{tr}_trajs.jsonl"):
        t = json.loads(l); tid = f"{t['problem_id']}__s{t['seed']}"
        if tid not in want:
            continue
        i = want[tid]
        text = "".join(tok.decode([x]) for x in t["output_token_ids"][: int(t["reasoning_end"])]).replace("Ġ", " ").replace("Ċ", "\n")
        ms = list(sm.STRICT.finditer(text)); s0 = ms[0].start() if ms else None; p0 = trigger_start(text)
        same = p0 == s0
        assert same or i in DISCORDANT, (i, s0, p0)
        det = p0 is not None
        tp = det and ((i not in FALSE_STRICT) if same else DISCORDANT[i])
        rows.append(dict(id=i, model=lab, strict_first=s0, trigger_first=p0, same_first_match=same, detected=det, tp=tp,
                         tp_committed=tp and i not in QUERY, missed=i in MISSED))
D = pd.DataFrame(rows).sort_values("id")


def summ(g):
    tp, d, mi = int(g.tp.sum()), int(g.detected.sum()), int(g.missed.sum())
    return pd.Series(dict(n=len(g), same_first_match=int(g.same_first_match.sum()), detected=d, coverage=d / len(g), precision=tp / d,
                          precision_committed=g.tp_committed.sum() / d, recall=tp / (tp + mi)))


T = pd.concat([D.groupby("model").apply(summ).reset_index(), summ(D[D.model.str.startswith("Qwen3")]).to_frame().T.assign(model="Qwen3"),
               summ(D).to_frame().T.assign(model="all")])
T.to_csv("results/meta/revision/policy_detector_validation.csv", index=False)
print(T.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
print(pd.read_csv("results/meta/revision/strict_validation.csv").to_string(index=False, float_format=lambda v: f"{v:.2f}"))
