#!/usr/bin/env python
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from llm_mech.behavior import add_sufficiency_onset
from llm_mech.generation import find_subsequence
from transformers import AutoTokenizer

O, I = Path("results/meta/revision"), Path("results/interventions")
spec = importlib.util.spec_from_file_location("sm3", "scripts/143_strict_mask.py"); sm3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm3)
rd = lambda f: [json.loads(l) for l in open(f)]
rng = np.random.default_rng(5)
BROAD = ["\\boxed{", "final answer", "Final Answer", "Therefore,"]
HF, HUB = "/home/zzy/Public_Analysis/CS_mech_2/hf_cache", "/home/zzy/.cache/huggingface/hub"


rows = []
for name in ("discA", "confB", "s7b", "s7bB"):
    for sub in ("all", "completed"):
        for bb in ("progress", "abs"):
            a, b = Path(f"results/probes_audit/band_{name}_{sub}_{bb}.csv"), Path(f"results/probes_R8/band_{name}_{sub}_{bb}.csv")
            if not (a.exists() and b.exists()):
                continue
            A, B = pd.read_csv(a), pd.read_csv(b)
            g = lambda D, l: D[D.layer.astype(str) == l].iloc[0]
            pa, pb, la, lb = g(A, "pos_only"), g(B, "pos_only"), g(A, "19"), g(B, "19")
            rows.append(dict(cohort=name, trajectories=sub, bands=bb, layer="19", pos_all=pa.band_auc, probe_all=la.band_auc, inc_all=la.band_auc - pa.band_auc,
                             inc_all_lo=la.minus_pos_lo, inc_all_hi=la.minus_pos_hi, pos_R8=pb.band_auc, probe_R8=lb.band_auc, inc_R8=lb.band_auc - pb.band_auc,
                             inc_R8_lo=lb.minus_pos_lo, inc_R8_hi=lb.minus_pos_hi, n_R8=int(lb.n), positives_R8=int(round(lb.n * lb.pos_rate)), problems_R8=int(lb.n_problems)))
P = pd.DataFrame(rows); P.to_csv(O / "probes_R8_increment.csv", index=False); print(P.round(3).to_string(index=False))


SETS = {"R1-1.5B": ("confirm_c_1p5b", "confirm_c_15", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", HF),
        "R1-7B": ("confirm_c_7b", "confirm_c_7", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", HF),
        "Qwen3-4B": ("confirm_c_q4", "confirm_c_q4", "Qwen/Qwen3-4B", HUB), "Qwen3-8B": ("confirm_c_q8", "confirm_c_q8", "Qwen/Qwen3-8B", HUB),
        "R1-Llama-8B": ("confirm_c_l8", "confirm_c_l8", "/home/zzy/Public_Analysis/CS_mech_2/models/DeepSeek-R1-Distill-Llama-8B", None)}
RS, F1, RE = [], [], []
for lab, (tr, at, mid, cache) in SETS.items():
    A = pd.DataFrame(rd(f"results/prefix_sufficiency/{at}_native.jsonl")); A = A[A.cue == "native"] if "cue" in A else A
    tmap = {(r.problem_id, int(r.seed)): int(r.t_s) for r in add_sufficiency_onset(A).dropna().itertuples()}
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True, cache_dir=cache)
    subs = [tok.encode(m, add_special_tokens=False) for m in BROAD]
    x = []
    for t in rd(f"results/behavioral/{tr}_trajs.jsonl"):
        k = (t["problem_id"], int(t["seed"]))
        if k not in tmap or not t.get("is_correct") or t.get("is_truncated"):
            continue
        end = int(t["reasoning_end"]); seq = t["output_token_ids"][:end]
        ball = sorted({i for s in subs for i in range(len(seq) - len(s) + 1) if seq[i:i + len(s)] == s})
        text, starts = sm3.char_map(tok, seq); S = sm3.strict_spans(text.replace("Ġ", " ").replace("Ċ", "\n"), starts)
        x.append(dict(ts=tmap[k], end=end, b=ball[0] if ball else np.nan, s=S[0] if S else np.nan, nb=len(ball), ns=len(S)))
    X = pd.DataFrame(x); both = X.dropna(subset=["b", "s"]); d = both.s - both.b; ok = both[(both.b >= both.ts) & (both.s >= both.ts)]
    RS.append(dict(model=lab, trajectories=len(X), broad_detected=int(X.b.notna().sum()), strict_detected=int(X.s.notna().sum()), both_detected=len(both),
                   broad_before_onset=int((X.b < X.ts).sum()), strict_before_onset=int((X.s < X.ts).sum()), both_after_onset=len(ok),
                   strict_earlier=int((d < 0).sum()), same_position=int((d == 0).sum()), strict_later=int((d > 0).sum()), strict_minus_broad_median=float(d.median()),
                   D1_broad=float((ok.b - ok.ts).median()), D2_broad=float((ok.end - ok.b).median()),
                   D1_strict=float((ok.s - ok.ts).median()), D2_strict=float((ok.end - ok.s).median())))
    if lab != "R1-Llama-8B":
        Y = X.dropna(subset=["s"])
        F1.append(dict(model=lab, correct_with_onset=len(X), gap_median=float((X.end - X.ts).median()), gap_gt128=float(((X.end - X.ts) > 128).mean()),
                       with_strict_statement=len(Y), statement_before_onset=int((Y.s < Y.ts).sum()), lead_median_all=float((Y.s - Y.ts).median()),
                       lead_median_after_onset=float((Y.s - Y.ts)[Y.s >= Y.ts].median())))
    Z = X.dropna(subset=["s"])
    RE.append(dict(model=lab, trajectories=len(Z), strict_after_first_median=float((Z.ns - 1).median()), broad_after_first_median=float((X.dropna(subset=["b"]).nb - 1).median()),
                   first_strict_to_close_median=float((Z.end - Z.s).median())))
RS = pd.DataFrame(RS); RS.to_csv(O / "rules_same_trajectories.csv", index=False); print(RS.round(1).to_string(index=False))
F1 = pd.DataFrame(F1); F1.to_csv(O / "fig1_phenotype_stats.csv", index=False); print(F1.round(1).to_string(index=False))
RE = pd.DataFrame(RE); RE.to_csv(O / "restatements_strict.csv", index=False); print(RE.round(1).to_string(index=False))


Q = []
for f in sorted(I.glob("confirm_v*_insert_*.jsonl")):
    if "gpqa" in f.name:
        continue
    D = pd.DataFrame(rd(f))
    if "correct" not in D:
        continue
    for c, g in D.groupby("condition"):
        cl = [(bool(cc), l is not None and l < 512) for cs, ls in zip(g.correct, g.latency) for cc, l in zip(cs, ls)]
        closed = [cc for cc, ok_ in cl if ok_]
        rec = [np.mean([bool(cc) for cc, l in zip(cs, ls) if l is not None and l < 512]) for cs, ls in zip(g.correct, g.latency) if any(l is not None and l < 512 for l in ls)]
        Q.append(dict(file=f.stem, condition=c, recipients=g.rid.nunique(), closed512=g.close_within_512.mean(),
                      correct_and_closed512=float(np.mean([cc and ok_ for cc, ok_ in cl])), acc_closed_pooled=float(np.mean(closed)) if closed else np.nan,
                      acc_closed_recipient=float(np.mean(rec)) if rec else np.nan, recipients_with_close=len(rec)))
Q = pd.DataFrame(Q); Q.to_csv(O / "insertion_correct_closed.csv", index=False); print(Q.round(3).to_string(index=False))


V = []
for m in ("r7", "q4"):
    D = pd.concat([pd.DataFrame(rd(I / f"confirm_v30_inskv_{m}.jsonl")), pd.DataFrame(rd(I / f"confirm_v31_loeq_{m}.jsonl"))])
    W = D.pivot_table(index="rid", columns="condition", values="close_within_512")
    for c in ("N", "U", "A", "A_KVlo", "A_KVloeq", "A_KVhi", "A_KVall"):
        x = W[c].dropna().to_numpy(); b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
        V.append(dict(model=m, condition=c, n=len(x), close512=x.mean(), lo=np.quantile(b, .025), hi=np.quantile(b, .975)))
pd.DataFrame(V).to_csv(O / "v30_conditions.csv", index=False); print(pd.DataFrame(V).round(3).to_string(index=False))


H = pd.read_csv(O / "test_hierarchy.csv"); print(H.to_string(index=False))
H = H.astype(str).replace({r"v17[-–]v30": "v17-v31", r"v17--v30": "v17-v31"}, regex=True)
if not H.apply(lambda r: r.str.contains("v31A").any(), axis=1).any():
    H.loc[len(H)] = ["plans v30, v31A, v31B (separate from the synthesis)", "4 + 6 + 4", "BH within plan and model",
                     "joint text-cache, strict-masking and equal-size cache tests; reuse recipients or trajectories of earlier plans"][:len(H.columns)]
H.to_csv(O / "test_hierarchy.csv", index=False); print(H.to_string(index=False))
