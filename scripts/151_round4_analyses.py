#!/usr/bin/env python
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, "src")
from llm_mech.behavior import add_sufficiency_onset
from llm_mech.generation import find_subsequence
from transformers import AutoTokenizer

O = Path("results/meta/revision"); I = Path("results/interventions")
spec = importlib.util.spec_from_file_location("sm3", "scripts/143_strict_mask.py"); sm3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm3)
BROAD = ["\\boxed{", "final answer", "Final Answer", "Therefore,"]
HF, HUB = "/home/zzy/Public_Analysis/CS_mech_2/hf_cache", "/home/zzy/.cache/huggingface/hub"
TOK = {"1.5B": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", HF), "7B": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", HF), "q4": ("Qwen/Qwen3-4B", HUB),
       "q8": ("Qwen/Qwen3-8B", HUB), "l8": ("/home/zzy/Public_Analysis/CS_mech_2/models/DeepSeek-R1-Distill-Llama-8B", None)}
_tk = {}
tok = lambda k: _tk.setdefault(k, AutoTokenizer.from_pretrained(TOK[k][0], local_files_only=True, cache_dir=TOK[k][1]))
rd = lambda f: [json.loads(l) for l in open(f)]
rng = np.random.default_rng(4)


def positions(t, tk):
    end = int(t["reasoning_end"]); seq = t["output_token_ids"][:end]
    bp = [i for s in [tk.encode(m, add_special_tokens=False) for m in BROAD] for i in [find_subsequence(seq, s)] if i is not None]
    text, starts = sm3.char_map(tk, seq); text = text.replace("Ġ", " ").replace("Ċ", "\n")
    S = sm3.strict_spans(text, starts)
    return end, (min(bp) if bp else None), (S[0] if S else None), text, starts


def onsets(at):
    A = pd.DataFrame(rd(f"results/prefix_sufficiency/{at}_native.jsonl")); A = A[A.cue == "native"] if "cue" in A else A
    return {(r.problem_id, int(r.seed)): int(r.t_s) for r in add_sufficiency_onset(A).dropna().itertuples()}


SETS = {"R1-1.5B": ("confirm_c_1p5b", "confirm_c_15", "1.5B"), "R1-7B": ("confirm_c_7b", "confirm_c_7", "7B"), "Qwen3-4B": ("confirm_c_q4", "confirm_c_q4", "q4"),
        "Qwen3-8B": ("confirm_c_q8", "confirm_c_q8", "q8"), "R1-Llama-8B": ("confirm_c_l8", "confirm_c_l8", "l8")}
P, llama = [], []
for lab, (tr, at, tk) in SETS.items():
    tmap = onsets(at); rows = []
    for t in rd(f"results/behavioral/{tr}_trajs.jsonl"):
        k = (t["problem_id"], int(t["seed"]))
        if k not in tmap or not t.get("is_correct") or t.get("is_truncated"):
            continue
        end, b, s, text, starts = positions(t, tok(tk)); ts = tmap[k]
        rows.append(dict(end=end, ts=ts, b=b, s=s))
        if lab == "R1-Llama-8B" and b is not None and b < ts and (s is None or s >= ts):
            llama.append(dict(tid=f"{k[0]}__s{k[1]}", gold=str(t.get("gold")), ts=ts, broad=b, strict=s,
                              at_broad=text[max(0, starts[b] - 70): starts[b] + 110].replace("\n", " "),
                              before_onset_tail=text[max(0, starts[min(ts, len(starts) - 1)] - 160): starts[min(ts, len(starts) - 1)]].replace("\n", " ")))
    R = pd.DataFrame(rows); both = R.dropna(subset=["b", "s"]); ok = both[(both.b >= both.ts) & (both.s >= both.ts)]
    P.append(dict(model=lab, trajectories=len(R), broad_detected=int(R.b.notna().sum()), strict_detected=int(R.s.notna().sum()), both_detected=len(both),
                  broad_before_onset=int((R.b < R.ts).sum()), strict_before_onset=int((R.s < R.ts).sum()), both_after_onset=len(ok),
                  strict_minus_broad_median=float((both.s - both.b).median()), strict_equals_broad=float((both.s == both.b).mean()),
                  D1_broad=float((ok.b - ok.ts).median()), D2_broad=float((ok.end - ok.b).median()),
                  D1_strict=float((ok.s - ok.ts).median()), D2_strict=float((ok.end - ok.s).median())))
P = pd.DataFrame(P); P.to_csv(O / "rules_same_trajectories.csv", index=False); print(P.round(1).to_string(index=False))
L = pd.DataFrame(llama); L.sample(min(15, len(L)), random_state=4).to_json(O / "llama_before_onset_sample.jsonl", orient="records", lines=True, force_ascii=False)
print("llama broad-before-onset & strict not before:", len(L))


C = []
for coh, (tr, tk) in {"discA": ("discovery_a", "1.5B"), "confB": ("confirm_b", "1.5B"), "s7b": ("sentinel7b", "7B"), "s7bB": ("sentinel7bB", "7B")}.items():
    D = pd.read_csv(f"results/closing_state/{coh}_H128_traj.csv"); D = D[D.layer == 14] if (D.layer == 14).any() else D
    trs = {(t["problem_id"], int(t["seed"])): t for t in rd(f"results/behavioral/{tr}_trajs.jsonl")}
    x = []
    for r in D.itertuples():
        t = trs.get((r.problem_id, int(r.seed)))
        if t is None or pd.isna(r.t_c):
            continue
        end, b, s, _, _ = positions(t, tok(tk))
        x.append(dict(tc=r.t_c, ts=r.t_s, end=r.end, b=b, s=s))
    X = pd.DataFrame(x)
    for rule in ("b", "s"):
        Y = X.dropna(subset=[rule])
        C.append(dict(cohort=coh, rule={"b": "broad", "s": "strict"}[rule], trajectories=len(X), with_statement=len(Y),
                      close_state_after_statement=float((Y.tc - Y[rule]).median()), statement_after_onset=float((Y[rule] - Y.ts).dropna().median()),
                      close_after_close_state=float((Y.end - Y.tc).median())))
C = pd.DataFrame(C); C.to_csv(O / "closing_state_strict.csv", index=False); print(C.round(1).to_string(index=False))


M, spans = [], []
for m, tr, tk in (("r7", "confirm_c_7b", "7B"), ("q4", "confirm_f_q4", "q4")):
    rows = pd.DataFrame(rd(I / f"confirm_v31_strict_{m}.jsonl") + (rd(I / f"confirm_v31_strict_{m}_rev.jsonl") if (I / f"confirm_v31_strict_{m}_rev.jsonl").exists() else []))
    rows = rows.drop_duplicates(["traj", "condition"]); one = rows[rows.condition == "N0"]
    sz = np.array(one.sizes.tolist())
    M.append(dict(model=m, trajectories=len(one), strict_statements_median=float(one.n_strict.median()), strict_statements_max=int(one.n_strict.max()),
                  tokens_MS=float(sz[:, 0].mean()), tokens_MI=float(sz[:, 1].mean()), tokens_MC=float(sz[:, 2].mean()), tokens_MB=float(sz[:, 3].mean()),
                  anchor_median=float(one.anchor.median())))
    trs = {f"{t['problem_id']}__s{t['seed']}": t for t in rd(f"results/behavioral/{tr}_trajs.jsonl")}
    for tid in one.traj.sample(min(15, len(one)), random_state=4):
        t = trs[tid]; tkk = tok(tk); end = int(t["reasoning_end"]); seq = t["output_token_ids"][:end]
        text, starts = sm3.char_map(tkk, seq); m_ = int(one[one.traj == tid].anchor.iloc[0])
        sp = [p for p in sm3.strict_spans(text, starts) if p <= m_]
        gold = str(t.get("gold", "")).strip()
        th = [sm3.tok_at(starts, x.start()) for x in re.finditer(r"Therefore,", text[: starts[m_]])]
        ms = set().union(*[set(range(p - 8, p + 24)) for p in sp])
        inter = [p for p in th if not (set(range(p - 8, p + 24)) & ms) and gold not in text[starts[max(p - 8, 0)]: starts[min(p + 24, len(starts) - 1)]]]
        inter = sorted(inter, key=lambda p: min(abs(p - q) for q in sp))[: len(sp)]
        for kind, ps in (("MS", sp[:2]), ("MI", inter[:2])):
            for p in ps:
                spans.append(dict(model=m, tid=tid, kind=kind, gold=gold, text=text[starts[max(p - 8, 0)]: starts[min(p + 24, len(starts) - 1)]].replace("\n", " ")))
pd.DataFrame(M).to_csv(O / "v31A_mask_sizes.csv", index=False); print(pd.DataFrame(M).round(1).to_string(index=False))
pd.DataFrame(spans).to_json(O / "v31A_span_sample.jsonl", orient="records", lines=True, force_ascii=False)


Q = []
for f in sorted(I.glob("confirm_v*_insert_*.jsonl")):
    if "gpqa" in f.name:
        continue
    D = pd.DataFrame(rd(f))
    if "correct" not in D:
        continue
    D["cc"] = [np.mean([bool(c) and l is not None and l < 512 for c, l in zip(cs, ls)]) for cs, ls in zip(D.correct, D.latency)]
    W = D.pivot_table(index="rid", columns="condition", values="cc")
    for a_, b_ in (("A", "N"), ("A", "U")):
        d = (W[a_] - W[b_]).dropna().to_numpy(); bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
        Q.append(dict(file=f.stem, contrast=f"{a_}-{b_}", recipients=len(d), mean=d.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975)))
Q = pd.DataFrame(Q); Q.to_csv(O / "correct_closed_contrasts.csv", index=False); print(Q.round(3).to_string(index=False))


T = []
for m in ("r7", "q4"):
    W = pd.DataFrame(rd(I / f"confirm_v30_inskv_{m}.jsonl")).pivot_table(index="rid", columns="condition", values="close_within_512").dropna()
    for a_, b_ in (("A_KVlo", "U"), ("A_KVall", "U"), ("A_KVlo", "N")):
        d = (W[a_] - W[b_]).to_numpy()
        def p_one(x):
            fl = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(20000)])
            return (1 + (fl >= x.mean()).sum()) / 20001
        p_lo, p_hi = p_one(d + 0.08), p_one(0.08 - d)
        bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
        T.append(dict(model=m, contrast=f"{a_}-{b_}", n=len(d), mean=d.mean(), ci90_lo=np.quantile(bs, .05), ci90_hi=np.quantile(bs, .95), p_TOST=max(p_lo, p_hi)))
T = pd.DataFrame(T)
from statsmodels.stats.multitest import multipletests
T["q_TOST"] = np.concatenate([multipletests(g.p_TOST, method="fdr_bh")[1] for _, g in T.groupby("model", sort=False)])
T.to_csv(O / "v30_tost.csv", index=False); print(T.round(4).to_string(index=False))


tags = dict(l.split(" ", 1) for l in subprocess.run(["git", "for-each-ref", "--format=%(refname:short) %(creatordate:short)", "refs/tags"],
                                                     capture_output=True, text=True).stdout.splitlines() if "plan" in l)
IX = []
for f in sorted(Path("configs").glob("analysis_plan_v*.yaml"), key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.stem)]):
    y = yaml.safe_load(open(f)) or {}
    tag = next((t for t in tags if t.startswith(f.stem.replace("analysis_plan_", "").split("_")[0] + "-")), "")
    c = subprocess.run(["git", "log", "--diff-filter=A", "--format=%h %ad", "--date=short", "--", str(f)], capture_output=True, text=True).stdout.split()
    IX.append(dict(plan=f.stem.replace("analysis_plan_", ""), file=str(f), tag=tag, tag_date=tags.get(tag, ""), first_commit=c[0] if c else "",
                   first_commit_date=c[1] if len(c) > 1 else "", question=str(y.get("question", y.get("motivation", y.get("purpose", ""))))[:200]))
IX = pd.DataFrame(IX); IX.to_csv(O / "frozen_plans_index.csv", index=False); print(IX[["plan", "tag", "tag_date", "first_commit", "first_commit_date"]].to_string(index=False))
