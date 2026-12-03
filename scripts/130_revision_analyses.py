#!/usr/bin/env python
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, "src")
from llm_mech.behavior import first_stable_index

O = Path("results/meta/revision"); O.mkdir(parents=True, exist_ok=True)
I = Path("results/interventions"); rng = np.random.default_rng(0)
ATL = {"R1-1.5B": "confirm_c_15", "R1-7B": "confirm_c_7", "Qwen3-4B": "confirm_c_q4", "Qwen3-8B": "confirm_c_q8", "Qwen3-4B (F)": "confirm_f_q4", "Qwen3-8B (F)": "confirm_f_q8"}
TRJ = {"R1-1.5B": "confirm_c_1p5b", "R1-7B": "confirm_c_7b", "Qwen3-4B": "confirm_c_q4", "Qwen3-8B": "confirm_c_q8", "Qwen3-4B (F)": "confirm_f_q4_all", "Qwen3-8B (F)": "confirm_f_q8_all"}


aud, thr = [], []
for m, f in ATL.items():
    A = pd.DataFrame([json.loads(l) for l in open(f"results/prefix_sufficiency/{f}_native.jsonl")])
    A = A[A.cue == "native"] if "cue" in A else A
    ends = {(t["problem_id"], int(t["seed"])): (int(t["reasoning_end"]), bool(t.get("is_correct")) and not t.get("is_truncated"))
            for t in map(json.loads, open(f"results/behavioral/{TRJ[m]}_trajs.jsonl"))}
    for th in (0.7, 0.8, 0.9):
        gaps, k_at, n_traj = [], [], 0
        for (p, s), g in A[A.k == 8].sort_values("checkpoint").groupby(["problem_id", "seed"]):
            n_traj += 1
            q = g.q_mean.to_numpy(float); i = first_stable_index(q >= th, 2)
            if i is None:
                continue
            k_at.append((int(g.k.iloc[i]), int(g.k.iloc[i + 1]) if i + 1 < len(g) else -1))
            e = ends.get((p, int(s)))
            if e and e[1]:
                gaps.append(e[0] - int(g.checkpoint.iloc[i]))
        gaps = np.array(gaps)
        thr.append(dict(model=m, threshold=th, trajectories_with_refined_points=n_traj, with_onset=len(k_at), coverage=len(k_at) / max(n_traj, 1), correct_completed=len(gaps),
                        gap_median=float(np.median(gaps)) if len(gaps) else np.nan, gap_gt128=float(np.mean(gaps > 128)) if len(gaps) else np.nan))
        if th == 0.8:
            aud.append(dict(model=m, atlas_rows=len(A), coarse_K2_rows=int((A.k == 2).sum()), refined_K8_rows=int((A.k == 8).sum()),
                            max_q_coarse=float(A[A.k == 2].q_mean.max()), onsets=len(k_at),
                            onset_at_K8=sum(a == 8 for a, _ in k_at), next_point_K8=sum(b == 8 for _, b in k_at)))
pd.DataFrame(aud).to_csv(O / "ts_audit.csv", index=False); pd.DataFrame(thr).to_csv(O / "ts_threshold.csv", index=False)
print(pd.DataFrame(aud).to_string(index=False)); print(pd.DataFrame(thr).to_string(index=False, float_format=lambda v: f"{v:.2f}"))


T = pd.read_csv("results/meta/meta_tests.csv")


def pool(g):
    y, v = g.effect.to_numpy(), (g.se ** 2).to_numpy(); k = len(y); w = 1 / v
    fe = np.sum(w * y) / w.sum(); Q = np.sum(w * (y - fe) ** 2)
    t2dl = max(0.0, (Q - (k - 1)) / (w.sum() - np.sum(w ** 2) / w.sum())) if k > 1 else 0.0
    def nll(t2):
        ww = 1 / (v + t2); mu = np.sum(ww * y) / ww.sum()
        return 0.5 * (np.sum(np.log(v + t2)) + np.log(ww.sum()) + np.sum(ww * (y - mu) ** 2))
    t2re = optimize.minimize_scalar(nll, bounds=(0, 1), method="bounded").x if k > 2 else t2dl
    out = {}
    for name, t2 in (("DL", t2dl), ("REML", t2re)):
        ww = 1 / (v + t2); mu = np.sum(ww * y) / ww.sum(); se = np.sqrt(1 / ww.sum())
        hk = np.sqrt(np.sum(ww * (y - mu) ** 2) / ((k - 1) * ww.sum())) if k > 1 else se
        tq = stats.t.ppf(0.975, max(k - 1, 1)); tp = stats.t.ppf(0.975, max(k - 2, 1))
        out.update({f"{name}_mu": mu, f"{name}_lo": mu - 1.96 * se, f"{name}_hi": mu + 1.96 * se, f"{name}_tau2": t2,
                    f"{name}_HK_lo": mu - tq * hk, f"{name}_HK_hi": mu + tq * hk,
                    f"{name}_PI_lo": mu - tp * np.sqrt(t2 + se ** 2), f"{name}_PI_hi": mu + tp * np.sqrt(t2 + se ** 2)})
    out["I2"] = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    return out


T["family"] = np.where(T.model.str.startswith("R1"), "R1-Distill", "Qwen3")
rows = []
for claim, g in T.groupby("claim", sort=False):
    rows.append(dict(claim=claim, subset="all", k=len(g), **pool(g)))
    for col in ("family", "data"):
        for lev, h in g.groupby(col):
            if len(h) >= 2:
                rows.append(dict(claim=claim, subset=f"{col}={lev}", k=len(h), **pool(h)))
M = pd.DataFrame(rows); M.to_csv(O / "meta_sensitivity.csv", index=False)
print(M[M.subset == "all"][["claim", "k", "DL_mu", "REML_mu", "REML_HK_lo", "REML_HK_hi", "REML_PI_lo", "REML_PI_hi", "I2"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def piv(f, key="pair_id", ep="close_within_256"):
    d = pd.DataFrame([json.loads(l) for l in open(I / f)]); return d.pivot_table(index=key, columns="condition", values=ep, aggfunc="mean")


def flip(x):
    m = x.mean(); f = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(5000)]); return (np.sum(f >= m) + 1) / 5001


EQ = []
for lab, m in (("R1-1.5B", "15"), ("R1-7B", "7")):
    p = piv(f"confirm_v4_{m}_L13-14.jsonl"); q = piv(f"confirm_v4_{m}_L20-27.jsonl"); r = piv(f"confirm_v7_route_{m}.jsonl")
    EQ += [("v4 H3 shuffled", lab, p.C4 - p.M1), ("v4 H4a long donor", lab, p.C2 - p.M0), ("v4 H4b onset donor", lab, p.C5 - p.M0),
           ("v4 H5 late layers", lab, q.M1 - q.M0), ("v7 H2 gap route", lab, r.KVgap - r.M0), ("v7 H4 late cache", lab, r.KVwinHi - r.M0)]
for lab, m in (("Qwen3-4B", "q4"), ("Qwen3-8B", "q8")):
    a, b, c = piv(f"confirm_v15_A_{m}.jsonl"), piv(f"confirm_v15_B_{m}.jsonl"), piv(f"confirm_v15_C_{m}.jsonl")
    EQ += [("v15 H3 shuffled", lab, a.C4 - a.M1), ("v15 H4 late layers", lab, b.M1 - b.M0), ("v15 H6 gap route", lab, c.KVgap - c.M0),
           ("v15 H8 late cache", lab, c.KVwinHi - c.M0)]
er = []
for h, lab, x in EQ:
    x = x.dropna().values; b = np.array([rng.choice(x, len(x)).mean() for _ in range(5000)])
    row = dict(hypothesis=h, model=lab, n=len(x), diff=x.mean(), ci90_lo=np.quantile(b, .05), ci90_hi=np.quantile(b, .95))
    for mg in (0.05, 0.08, 0.10):
        row[f"p_TOST_{mg}"] = max(flip(x + mg), flip(mg - x))
    er.append(row)
E = pd.DataFrame(er); E.to_csv(O / "equivalence_margins.csv", index=False)
print(E.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


H = pd.DataFrame([
    dict(layer="Pre-registered superiority tests of the seven central claims", count=len(T), correction=f"one BH over all {len(T)} aggregated tests (plus BH within plan and model)", role="primary confirmation"),
    dict(layer="Pre-registered test rows of plans v4-v16 (Tables C.1-C.8; revision plans v17-v30 in Tables C.13-C.17)", count=108, correction="BH within plan and model", role="complete record (Appendix C)"),
    dict(layer="Pre-registered equivalence hypotheses (TOST, margin 0.08)", count=len(E), correction="TOST within plan; margins 0.05/0.10 as sensitivity", role="absence of effect where predicted"),
    dict(layer="Decoding-policy and baseline tests (v17-v21)", count=3 * 4 + 3 * 2 + 2 * 2 + 3 * 2 + 1 * 4, correction="BH within plan and model", role="application"),
    dict(layer="Post-training comparison (v20)", count=5 * 3, correction="BH over H1-H5 per endpoint", role="post-training"),
    dict(layer="Exploratory donor-window contrasts", count=460, correction="one global BH", role="exploratory")])
H.to_csv(O / "test_hierarchy.csv", index=False); print(H.to_string(index=False))
