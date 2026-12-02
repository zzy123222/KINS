#!/usr/bin/env python
from __future__ import annotations
"""E-O: is there a 'closing-like' state in natural trajectories, when does it appear, and how does it relate to sufficiency?

Probe target (completed trajectories, prompt-end checkpoint excluded): y = (t_stop - checkpoint) <= H.
c(t) = out-of-fold probability (grouped 5-fold by problem, standardised L2 logistic, C=0.1) at a given layer; a model fit
on all completed trajectories is applied to truncated ones. Outputs per layer:
  - probe AUROC overall and within equal-count bands of absolute position, against an absolute-position-only model;
  - timing: t_c = first checkpoint with c >= 0.5; distributions of t_stop - t_c and t_c - t_s;
  - accumulation: mean logit c(t) by thirds of [t_s, t_stop - H) (window that excludes the probe's own positive label)
    and before t_s; per-trajectory slope over that window;
  - coupling: c ~ q + position with trajectory fixed effects (problem-clustered SEs), on checkpoints with t_stop - ck > H;
  - truncated vs completed: max c over checkpoints before the last H tokens (completed) / anywhere (truncated).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from llm_mech.behavior import add_sufficiency_onset
from llm_mech.utils import read_jsonl


def folds(groups, k=5, seed=0):
    rng = np.random.default_rng(seed)
    pids = np.unique(groups)
    f = dict(zip(pids, rng.permutation(len(pids)) % k))
    a = np.array([f[g] for g in groups])
    return [(np.where(a != i)[0], np.where(a == i)[0]) for i in range(k)]


def band_auc(y, s, ck, nb=5):
    b = pd.qcut(ck, nb, labels=False, duplicates="drop")
    out = [roc_auc_score(y[b == i], s[b == i]) for i in np.unique(b) if len(set(y[b == i])) == 2 and (b == i).sum() >= 10]
    return float(np.mean(out)) if out else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act-dir", required=True)
    ap.add_argument("--atlas", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--layers", default="13,14,19")
    ap.add_argument("--H", type=int, default=128)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    at = pd.DataFrame(read_jsonl(a.atlas))
    at = at[at.get("cue", "native") == "native"] if "cue" in at else at
    at = at.drop_duplicates(["problem_id", "seed", "checkpoint"])
    ts = add_sufficiency_onset(at, threshold=0.8, stability_points=2)
    tsm = {(r.problem_id, int(r.seed)): (None if pd.isna(r.t_s) else int(r.t_s)) for r in ts.itertuples()}
    tr = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(a.trajectories)}
    layers = [int(x) for x in a.layers.split(",")]
    rows, X = [], []
    for r in at.itertuples():
        t = tr.get((r.problem_id, int(r.seed)))
        ck = int(r.checkpoint)
        if t is None or ck == 0:
            continue
        p = Path(a.act_dir) / f"{r.problem_id}__s{r.seed}__t{ck}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        li = [list(z["layers"]).index(l) for l in layers]
        X.append(z["hidden"][li].astype(np.float32))
        end = int(t["reasoning_end"])
        rows.append(dict(pid=r.problem_id, seed=int(r.seed), ck=ck, q=float(r.q_mean), end=end, trunc=bool(t.get("is_truncated")),
                         t_s=tsm.get((r.problem_id, int(r.seed)))))
    df = pd.DataFrame(rows)
    X = np.stack(X)
    comp = ~df.trunc.to_numpy()
    df["y"] = ((df.end - df.ck) <= a.H) & comp
    g = df.pid.to_numpy()
    out = []
    print(f"{a.label}: points={len(df)} completed={comp.sum()} truncated={(~comp).sum()} pos_rate(completed)={df.y[comp].mean():.3f}")
    ci = np.where(comp)[0]
    yc = df.y.to_numpy()[ci].astype(int)
    ckc = df.ck.to_numpy()[ci]

    sp = np.zeros(len(ci))
    for tri, tei in folds(g[ci]):
        sp[tei] = LogisticRegression(max_iter=1000).fit(np.c_[np.log1p(ckc[tri])], yc[tri]).decision_function(np.c_[np.log1p(ckc[tei])])
    all_traj, all_points = [], []
    for k, l in enumerate(layers):
        Xl = X[:, k, :]
        s = np.zeros(len(ci))
        for tri, tei in folds(g[ci]):
            sc = StandardScaler().fit(Xl[ci][tri])
            m = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(Xl[ci][tri]), yc[tri])
            s[tei] = m.predict_proba(sc.transform(Xl[ci][tei]))[:, 1]
        sc = StandardScaler().fit(Xl[ci]); mfull = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(Xl[ci]), yc)
        c = np.full(len(df), np.nan); c[ci] = s
        ti = np.where(~comp)[0]
        if len(ti):
            c[ti] = mfull.predict_proba(sc.transform(Xl[ti]))[:, 1]
        d = df.assign(c=c, lc=np.log(np.clip(c, 1e-4, 1 - 1e-4) / (1 - np.clip(c, 1e-4, 1 - 1e-4))))
        all_points.append(d.assign(layer=l)[["pid", "seed", "ck", "q", "end", "trunc", "t_s", "c", "layer"]])
        res = dict(label=a.label, layer=l, H=a.H, auc=roc_auc_score(yc, s), auc_pos_only=roc_auc_score(yc, sp),
                   band_auc=band_auc(yc, s, ckc), band_auc_pos_only=band_auc(yc, sp, ckc))

        lead, lag, n_never = [], [], 0
        per_traj = []
        thirds = {"pre_ts": [], "ogap_1": [], "ogap_2": [], "ogap_3": []}
        slopes = []
        for (pid, sd), s_ in d[comp].groupby(["pid", "seed"]):
            s_ = s_.sort_values("ck")
            end, t_s = int(s_.end.iloc[0]), s_.t_s.iloc[0]
            hit = s_[s_.c >= 0.5]
            if len(hit):
                tc = int(hit.ck.iloc[0]); lead.append(end - tc)
                if t_s is not None and not pd.isna(t_s):
                    lag.append(tc - int(t_s))
            else:
                n_never += 1
            per_traj.append(dict(problem_id=pid, seed=sd, layer=l, t_c=int(hit.ck.iloc[0]) if len(hit) else None, end=end,
                                 t_s=None if t_s is None or pd.isna(t_s) else int(t_s)))
            if t_s is None or pd.isna(t_s):
                continue
            t_s = int(t_s); hi = end - a.H
            if hi - t_s < 192:
                continue
            thirds["pre_ts"].append(s_[s_.ck < t_s].lc.mean())
            w = s_[(s_.ck >= t_s) & (s_.ck < hi)]
            if len(w) >= 3:
                edges = np.linspace(t_s, hi, 4)
                for j in range(3):
                    v = w[(w.ck >= edges[j]) & (w.ck < edges[j + 1])].lc
                    thirds[f"ogap_{j + 1}"].append(v.mean() if len(v) else np.nan)
                slopes.append(np.polyfit((w.ck - t_s) / 1000.0, w.lc, 1)[0])
        res.update(n_traj_completed=int(d[comp].groupby(["pid", "seed"]).ngroups), never_reach=n_never,
                   lead_median=float(np.median(lead)) if lead else np.nan, lead_q25=float(np.quantile(lead, .25)) if lead else np.nan,
                   lead_q75=float(np.quantile(lead, .75)) if lead else np.nan,
                   lag_tc_ts_median=float(np.median(lag)) if lag else np.nan, n_lag=len(lag),
                   **{f"logit_c_{k_}": float(np.nanmean(v)) if v else np.nan for k_, v in thirds.items()},
                   n_accum=len(slopes), slope_median_per1k=float(np.median(slopes)) if slopes else np.nan,
                   slope_frac_pos=float(np.mean(np.array(slopes) > 0)) if slopes else np.nan)

        e = d[comp & ((d.end - d.ck) > a.H).to_numpy()].copy()
        key = e.pid + "_" + e.seed.astype(str)
        Z = e[["q"]].assign(pos=e.ck / 1000.0)
        Zd = Z - Z.groupby(key).transform("mean"); yd = e.lc - e.lc.groupby(key).transform("mean")
        fe = sm.OLS(yd, Zd).fit(cov_type="cluster", cov_kwds={"groups": e.pid})
        res.update(fe_q=fe.params["q"], fe_q_p=fe.pvalues["q"], fe_pos=fe.params["pos"], fe_n=len(e))

        mc = d[comp & ((d.end - d.ck) > a.H).to_numpy()].groupby(["pid", "seed"]).c.max()
        mt = d[~comp].groupby(["pid", "seed"]).c.max()
        res.update(maxc_completed_median=float(mc.median()), frac_completed_maxc_ge_05=float((mc >= .5).mean()),
                   maxc_trunc_median=float(mt.median()) if len(mt) else np.nan,
                   frac_trunc_maxc_ge_05=float((mt >= .5).mean()) if len(mt) else np.nan, n_trunc=int(len(mt)))
        out.append(res)
        all_traj.extend(per_traj)
        print({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in res.items()}, flush=True)
    pd.DataFrame(out).to_csv(a.out, index=False)
    pd.DataFrame(all_traj).to_csv(a.out.replace(".csv", "_traj.csv"), index=False)
    pd.concat(all_points).to_csv(a.out.replace(".csv", "_points.csv"), index=False)


if __name__ == "__main__":
    main()
