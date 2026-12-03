#!/usr/bin/env python
import glob
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, "src")
O = Path("results/meta/revision")
spec = importlib.util.spec_from_file_location("cp", "scripts/67_coupling_compare.py"); cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)
spec = importlib.util.spec_from_file_location("sm3", "scripts/143_strict_mask.py"); sm3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm3)


rows = []
for name in ("discA", "confB", "s7b", "s7bB"):
    for sub in ("all", "completed"):
        for bb in ("progress", "abs"):
            a, b = Path(f"results/probes_audit/band_{name}_{sub}_{bb}.csv"), Path(f"results/probes_R8/band_{name}_{sub}_{bb}.csv")
            if not (a.exists() and b.exists()):
                continue
            A, B = pd.read_csv(a), pd.read_csv(b)
            num = A[~A.layer.isin(["ck_only", "pos_only", "pos_plus_final_len"])]
            L = num.loc[num.band_auc.idxmax(), "layer"]
            g = lambda D, l: D[D.layer.astype(str) == str(l)].iloc[0]
            pa, pb, la, lb = g(A, "pos_only"), g(B, "pos_only"), g(A, L), g(B, L)
            rows.append(dict(cohort=name, trajectories=sub, bands=bb, layer=L, pos_all=pa.band_auc, probe_all=la.band_auc, inc_all=la.band_auc - pa.band_auc,
                             inc_all_lo=la.minus_pos_lo, inc_all_hi=la.minus_pos_hi, pos_R8=pb.band_auc, probe_R8=lb.band_auc, inc_R8=lb.band_auc - pb.band_auc,
                             inc_R8_lo=lb.minus_pos_lo, inc_R8_hi=lb.minus_pos_hi, n_R8=int(lb.n), positives_R8=int(round(lb.n * lb.pos_rate)), problems_R8=int(lb.n_problems)))
P = pd.DataFrame(rows); P.to_csv(O / "probes_R8_increment.csv", index=False); print(P.round(3).to_string(index=False))


C = []
for gate, atl in (("discoveryA", "discovery_a"), ("confirmB", "confirm_b")):
    g = pd.read_csv(f"results/behavioral/{gate}_gate.csv"); g = g[~g.is_truncated].copy()
    best = None
    for f in glob.glob(f"results/prefix_sufficiency/{atl}_*.jsonl"):
        at = pd.DataFrame([json.loads(l) for l in open(f)])[["problem_id", "seed", "checkpoint", "k", "q_mean"]]
        m = g.merge(at, on=["problem_id", "seed", "checkpoint"], suffixes=("", "_at"))
        hit = (abs(m.q_mean - m.q_mean_at) < 1e-6).mean() if len(m) else 0
        if best is None or hit > best[0]:
            best = (hit, m, f)
    hit, m, f = best
    m["to_end"] = m.reasoning_tokens - m.checkpoint; nz = m[(m.checkpoint > 0) & (m.to_end > 128)]
    for lab, d in (("all checkpoints", nz), ("R=8 only", nz[nz.k == 8])):
        for w in (False, True):
            r = cp.fit(d, w)
            if r:
                C.append(dict(cohort=gate, atlas=Path(f).name, match=round(hit, 3), rows=lab, within=w, **r))
C = pd.DataFrame(C); C.to_csv(O / "coupling_R8.csv", index=False); print(C.round(4).to_string(index=False))


from llm_mech.behavior import add_sufficiency_onset
from transformers import AutoTokenizer
SETS = {"R1-1.5B": ("confirm_c_1p5b", "confirm_c_15", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "/home/zzy/Public_Analysis/CS_mech_2/hf_cache"),
        "R1-7B": ("confirm_c_7b", "confirm_c_7", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "/home/zzy/Public_Analysis/CS_mech_2/hf_cache"),
        "Qwen3-4B": ("confirm_c_q4", "confirm_c_q4", "Qwen/Qwen3-4B", "/home/zzy/.cache/huggingface/hub"),
        "Qwen3-8B": ("confirm_c_q8", "confirm_c_q8", "Qwen/Qwen3-8B", "/home/zzy/.cache/huggingface/hub"),
        "R1-Llama-8B": ("confirm_c_l8", "confirm_c_l8", "/home/zzy/Public_Analysis/CS_mech_2/models/DeepSeek-R1-Distill-Llama-8B", None)}
G = []
for lab, (tr, at, mid, cache) in SETS.items():
    A = pd.DataFrame([json.loads(l) for l in open(f"results/prefix_sufficiency/{at}_native.jsonl")]); A = A[A.cue == "native"] if "cue" in A else A
    tmap = {(r.problem_id, int(r.seed)): int(r.t_s) for r in add_sufficiency_onset(A).dropna().itertuples()}
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True, cache_dir=cache)
    d1, d2, before, none, n_all = [], [], 0, 0, 0
    for t in map(json.loads, open(f"results/behavioral/{tr}_trajs.jsonl")):
        k = (t["problem_id"], int(t["seed"]))
        if k not in tmap or not t.get("is_correct") or t.get("is_truncated"):
            continue
        n_all += 1; end = int(t["reasoning_end"]); text, starts = sm3.char_map(tok, t["output_token_ids"][:end])
        text = text.replace("Ġ", " ").replace("Ċ", "\n"); S = sm3.strict_spans(text, starts)
        if not S:
            none += 1; continue
        st = S[0]
        if st < tmap[k]:
            before += 1; continue
        d1.append(st - tmap[k]); d2.append(end - st)
    d1, d2 = np.array(d1), np.array(d2); rho = d1 / np.maximum(d1 + d2, 1)
    G.append(dict(model=lab, trajectories=n_all, no_strict_statement=none, statement_before_onset=before, n=len(d1), D1_median=np.median(d1),
                  D2_median=np.median(d2), rho_median=np.median(rho), rho_q25=np.quantile(rho, .25), rho_q75=np.quantile(rho, .75),
                  share_rho_gt_half=float(np.mean(rho > 0.5))))
G = pd.DataFrame(G); G.to_csv(O / "two_stage_gap_strict.csv", index=False); print(G.round(2).to_string(index=False))


rng = np.random.default_rng(0); V = []; VC = []
for m in ("r7", "q4"):
    D = pd.DataFrame([json.loads(l) for l in open(f"results/interventions/confirm_v30_inskv_{m}.jsonl")])
    W = D.pivot_table(index="rid", columns="condition", values="close_within_512").dropna()
    for c in ("N", "U", "A", "A_KVlo", "A_KVhi", "A_KVall"):
        b = [W[c].sample(len(W), replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(2000)]
        V.append(dict(model=m, condition=c, n=len(W), close512=W[c].mean(), lo=np.quantile(b, .025), hi=np.quantile(b, .975)))
    for a_, b_, kind in (("A", "U", "sup"), ("A", "A_KVall", "sup"), ("A_KVlo", "U", "eq"), ("A_KVall", "U", "eq"), ("A_KVlo", "N", "eq")):
        d = (W[a_] - W[b_]).to_numpy()
        bs = np.array([rng.choice(d, len(d)).mean() for _ in range(4000)]); lo, hi = np.quantile(bs, [.025, .975])
        flips = np.array([(d * rng.choice([-1, 1], len(d))).mean() for _ in range(10000)])
        if kind == "sup":
            VC.append(dict(model=m, contrast=f"{a_}-{b_}", test="superiority", mean=d.mean(), lo=lo, hi=hi, p=(1 + (flips >= d.mean()).sum()) / 10001))
        else:
            lo90, hi90 = np.quantile(bs, [.05, .95])
            VC.append(dict(model=m, contrast=f"{a_}-{b_}", test="equivalence +-0.08 (90% CI within margin)", mean=d.mean(), lo=lo, hi=hi,
                           ci90_lo=lo90, ci90_hi=hi90, equivalent=bool(lo90 > -0.08 and hi90 < 0.08)))
pd.DataFrame(V).to_csv(O / "v30_conditions.csv", index=False); pd.DataFrame(VC).to_csv(O / "v30_contrasts.csv", index=False)
print(pd.DataFrame(V).round(3).to_string(index=False)); print(pd.DataFrame(VC).round(3).to_string(index=False))


Q = []
for f in sorted(glob.glob("results/interventions/confirm_v*_insert*.jsonl")):
    D = pd.DataFrame([json.loads(l) for l in open(f)])
    if "correct" not in D:
        continue
    D["cc512"] = [np.mean([bool(c) and l is not None and l < 512 for c, l in zip(cs, ls)]) for cs, ls in zip(D.correct, D.latency)]
    D["acc_closed"] = [np.mean([bool(c) for c, l in zip(cs, ls) if l is not None and l < 512]) if any(l is not None and l < 512 for l in ls) else np.nan
                       for cs, ls in zip(D.correct, D.latency)]
    for c, g in D.groupby("condition"):
        Q.append(dict(file=Path(f).stem, condition=c, recipients=g.rid.nunique(), closed512=g.close_within_512.mean(), correct_and_closed512=g.cc512.mean(),
                      accuracy_among_closed=g.acc_closed.mean()))
Q = pd.DataFrame(Q); Q.to_csv(O / "insertion_correct_closed.csv", index=False); print(Q.round(3).to_string(index=False))


T = pd.read_csv("results/meta/meta_tests.csv"); pc = [c for c in T.columns if c in ("p", "p_value", "pval")][0]
T["q_BH"] = multipletests(T[pc], method="fdr_bh")[1]; T["q_BY"] = multipletests(T[pc], method="fdr_by")[1]
by = dict(tests=len(T), sig_BH=int((T.q_BH < 0.05).sum()), sig_BY=int((T.q_BY < 0.05).sum()))
pd.DataFrame([by]).to_csv(O / "by_sensitivity.csv", index=False); print(by)


TH = pd.read_csv(O / "ts_threshold.csv"); TH.to_csv(O / "ts_threshold_long.csv", index=False)
AU = pd.read_csv(O / "ts_audit.csv"); print("onsets", int(AU.onsets.sum()), "at R=8", int(AU.onset_at_K8.sum()), "next at R=8", int(AU.next_point_K8.sum()))
