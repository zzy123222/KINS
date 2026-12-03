#!/usr/bin/env python
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

O = Path("results/meta/revision"); O.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(0)


L = pd.read_csv("results/meta/meta_recipient_contrasts.csv")
L["problem"] = L.unit.str.extract(r"((?:math500|gsm8k|gpqa)-\d+)", expand=False).fillna(L.unit)
tests = {k: g for k, g in L.groupby(["claim", "plan", "data", "model"], sort=False)}
probs = L.problem.unique(); pidx = {p: i for i, p in enumerate(probs)}
mats = {k: (g.problem.map(pidx).to_numpy(), g.value.to_numpy()) for k, g in tests.items()}


def pooled(effects, ses):
    w = 1 / ses ** 2; fe = np.sum(w * effects) / w.sum(); Q = np.sum(w * (effects - fe) ** 2); df = len(effects) - 1
    t2 = max(0.0, (Q - df) / (w.sum() - np.sum(w ** 2) / w.sum())) if df > 0 else 0.0
    wr = 1 / (ses ** 2 + t2); return np.sum(wr * effects) / wr.sum()


claims = list(dict.fromkeys(k[0] for k in tests)); B = 4000; out = {c: [] for c in claims}
base = {}
for c in claims:
    ks = [k for k in tests if k[0] == c]
    e = np.array([mats[k][1].mean() for k in ks]); se = np.array([mats[k][1].std(ddof=1) / np.sqrt(len(mats[k][1])) for k in ks])
    base[c] = pooled(e, se)
for b in range(B):
    wts = np.bincount(rng.integers(0, len(probs), len(probs)), minlength=len(probs)).astype(float)
    for c in claims:
        es, ss = [], []
        for k in (k for k in tests if k[0] == c):
            pi, v = mats[k]; w = wts[pi]
            if w.sum() < 2:
                continue
            m = np.sum(w * v) / w.sum(); var = np.sum(w * (v - m) ** 2) / (w.sum() - 1)
            es.append(m); ss.append(max(np.sqrt(var / w.sum()), 1e-4))
        out[c].append(pooled(np.array(es), np.array(ss)))
CB = pd.DataFrame([dict(claim=c, k=sum(1 for k in tests if k[0] == c), problems=L[L.claim == c].problem.nunique(), pooled=base[c],
                        lo=np.quantile(out[c], .025), hi=np.quantile(out[c], .975), share_positive=float(np.mean(np.array(out[c]) > 0)))
                   for c in claims])
CB.to_csv(O / "cluster_bootstrap.csv", index=False); print(CB.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


import sys
sys.path.insert(0, "src")
from llm_mech.behavior import add_sufficiency_onset
from llm_mech.generation import find_subsequence
from transformers import AutoTokenizer
SETS = {"R1-1.5B": ("confirm_c_1p5b", "confirm_c_15", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "/home/zzy/Public_Analysis/CS_mech_2/hf_cache"),
        "R1-7B": ("confirm_c_7b", "confirm_c_7", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "/home/zzy/Public_Analysis/CS_mech_2/hf_cache"),
        "Qwen3-4B": ("confirm_c_q4", "confirm_c_q4", "Qwen/Qwen3-4B", "/home/zzy/.cache/huggingface/hub"),
        "Qwen3-8B": ("confirm_c_q8", "confirm_c_q8", "Qwen/Qwen3-8B", "/home/zzy/.cache/huggingface/hub"),
        "R1-Llama-8B": ("confirm_c_l8", "confirm_c_l8", "/home/zzy/Public_Analysis/CS_mech_2/models/DeepSeek-R1-Distill-Llama-8B", None)}
G = []
for lab, (tr, at, mid, cache) in SETS.items():
    A = pd.DataFrame([json.loads(l) for l in open(f"results/prefix_sufficiency/{at}_native.jsonl")])
    A = A[A.cue == "native"] if "cue" in A else A
    tmap = {(r.problem_id, int(r.seed)): int(r.t_s) for r in add_sufficiency_onset(A).dropna().itertuples()}
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True, cache_dir=cache)
    subs = [tok.encode(m, add_special_tokens=False) for m in ["\\boxed{", "final answer", "Final Answer", "Therefore,"]]
    d1, d2, before = [], [], 0
    for t in map(json.loads, open(f"results/behavioral/{tr}_trajs.jsonl")):
        k = (t["problem_id"], int(t["seed"]))
        if k not in tmap or not t.get("is_correct") or t.get("is_truncated"):
            continue
        end = int(t["reasoning_end"]); seq = t["output_token_ids"][:end]
        pos = [i for s in subs for i in [find_subsequence(seq, s)] if i is not None]
        if not pos:
            continue
        st = min(pos)
        if st < tmap[k]:
            before += 1; continue
        d1.append(st - tmap[k]); d2.append(end - st)
    d1, d2 = np.array(d1), np.array(d2); rho = d1 / np.maximum(d1 + d2, 1)
    G.append(dict(model=lab, trajectories=len(d1) + before, statement_before_onset=before, n=len(d1), D1_median=np.median(d1), D2_median=np.median(d2),
                  rho_median=np.median(rho), rho_q25=np.quantile(rho, .25), rho_q75=np.quantile(rho, .75), share_rho_gt_half=float(np.mean(rho > 0.5))))
G = pd.DataFrame(G); G.to_csv(O / "two_stage_gap.csv", index=False); print(G.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


I = Path("results/interventions"); C = []
INS = 14
for data, m, v18, bud, deer, trace in (("MATH", "4", "confirm_v18_self_q4", "confirm_v19_budget_q4", "confirm_v21_deer_math_q4", "confirm_v27_trace_math_q4"),
                                       ("MATH", "8", "confirm_v18_self_q8", "confirm_v19_budget_q8", "confirm_v21_deer_math_q8", "confirm_v27_trace_math_q8"),
                                       ("GSM8K", "4", "confirm_v21_self_g_q4", "confirm_v21_budget_g_q4", "confirm_v21_deer_g_q4", "confirm_v27_trace_gsm8k_q4"),
                                       ("GSM8K", "8", "confirm_v21_self_g_q8", "confirm_v21_budget_g_q8", "confirm_v21_deer_g_q8", "confirm_v27_trace_gsm8k_q8")):
    rd = lambda f: pd.DataFrame([json.loads(l) for l in open(I / f"{f}.jsonl")]) if (I / f"{f}.jsonl").exists() else None
    V = rd(v18)
    if V is None:
        continue
    model = f"Qwen3-{m}B"
    C.append(dict(data=data, model=model, method="natural", reasoning=V.natural_tokens.mean(), inserted=0, extra=0))
    ct = V.commit_tokens.apply(np.mean); C.append(dict(data=data, model=model, method="self-statement commit", reasoning=ct.mean(),
                                                       inserted=INS * V.triggered.mean(), extra=0))
    Bd = rd(bud)
    if Bd is not None:
        col = next(c for c in ("tokens", "budget_tokens", "forced_tokens") if c in Bd)
        C.append(dict(data=data, model=model, method="budget forcing", reasoning=Bd[col].apply(np.mean).mean(), inserted=0, extra=0))
    for name, f in (("DEER-style", deer), ("TRACE", trace)):
        D = rd(f)
        if D is not None:
            C.append(dict(data=data, model=model, method=name, reasoning=D.tokens.mean(), inserted=0, extra=D.checks.mean() * (11 + 24)))
CC = pd.DataFrame(C); CC["total"] = CC.reasoning + CC.inserted + CC.extra
CC.to_csv(O / "compute_cost.csv", index=False); print(CC.to_string(index=False, float_format=lambda v: f"{v:.0f}"))


tags = subprocess.run(["git", "for-each-ref", "--format=%(refname:short) %(creatordate:short)", "refs/tags"], capture_output=True, text=True).stdout
tagd = dict(l.split() for l in tags.splitlines() if "plan-frozen" in l)
_v31 = O / "v31_tests.csv"
V31N = ", ".join(f"{int(n)} ({m})" for m, n in pd.read_csv(_v31).groupby("model").n.max().items()) if _v31.exists() else "running"
REG = [("v22", "v22-plan-frozen", "R1-7B, Qwen3-4B", "MATH (Confirm-C)", "no (new hypotheses on plan-v9/v13 recipients)", "yes (v9, v13)", "-", "98, 90"),
       ("v23", "v22-plan-frozen", "Qwen3-4B, Qwen3-8B", "MATH (Confirm-F)", "no (plan-v18 trajectories)", "yes (v18)", "-", "150, 150"),
       ("v24", "v24-plan-frozen", "Qwen3-4B, Qwen3-8B", "GPQA-Diamond", "yes", "no", ">=30", "61, 64 (masking); 198, 198 (decoding); 8 (insertion, not evaluable)"),
       ("v25", "v24-plan-frozen", "R1-Distill-Llama-8B", "MATH (Confirm-C)", "yes (new model)", "within plan (A-C share recipients)", ">=30", "29 (A-C), 103 (D)"),
       ("v26", "v24-plan-frozen", "Qwen3-8B", "MATH (Confirm-F)", "no (6 new seeds on Confirm-F problems; 18 of 27 recipients new)", "yes (9 of 27 from v15)", ">=30", "27 recipients, 27 problems"),
       ("v27", "v24-plan-frozen", "Qwen3-4B, Qwen3-8B", "MATH, GSM8K", "no (plan-v18/v21 trajectories)", "yes", "-", "150, 300"),
       ("v29", "v29-plan-frozen", "R1-Distill-Llama-8B", "MATH (Confirm-F)", "yes", "no", ">=30", "36"),
       ("v30", "v30-plan-frozen", "R1-7B, Qwen3-4B", "MATH (Confirm-C)", "no (plan-v9/v13 recipients)", "yes (v9, v13)", "-", "93 (R1-7B), 88 (Qwen3-4B)"),
       ("v31A", "v31-plan-frozen", "R1-7B, Qwen3-4B", "MATH (Confirm-C, Confirm-F)", "no (existing trajectories; the plan-v14 cohort for Qwen3-4B)",
        "trajectories reused", ">=30", "45 (R1-7B), 82 (Qwen3-4B)"),
       ("v31B", "v31-plan-frozen", "R1-7B, Qwen3-4B", "MATH (Confirm-C)", "no (plan-v30 recipients)", "yes (v30)", ">=30", "93 (R1-7B), 88 (Qwen3-4B)")]
commit = lambda t: subprocess.run(["git", "rev-list", "-n", "1", t], capture_output=True, text=True).stdout.strip()[:7]
RG = pd.DataFrame([dict(plan=p, tag=t, commit=commit(t), plan_file=f"configs/analysis_plan_{p.rstrip('AB')}.yaml", frozen=tagd.get(t, ""), models=m, data=d,
                        new_problems=n, recipients_reused=r, planned_n=pn, actual_n=an) for p, t, m, d, n, r, pn, an in REG])
RG.to_csv(O / "registry.csv", index=False); print(RG.to_string(index=False))
