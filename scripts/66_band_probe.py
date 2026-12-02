#!/usr/bin/env python
from __future__ import annotations
"""Band-conditioned sufficiency probe (Paper 3 / re-implementation of the Paper 1 protocol).

Label y = q_mean >= tau (default 0.8) from a prefix atlas (any cue). Probes: standardised L2 logistic
regression on the residual state of one layer, 5-fold grouped CV by problem_id (C chosen in an inner
grouped split). Position is held (approximately) constant by evaluating AUROC WITHIN bands of
normalised progress (checkpoint / reasoning length): per-band AUROC on held-out problems, averaged over
bands with both classes present, plus a position-only logistic baseline evaluated the same way.
Trajectories without a natural close (truncated) can be excluded with --completed-only.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from llm_mech.utils import read_jsonl

BANDS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]


def load(act_dir, atlas_path, traj_path, cue, completed_only):
    at = pd.DataFrame(read_jsonl(atlas_path))
    if "cue" in at:
        at = at[at.cue == cue]
    at = at.drop_duplicates(["problem_id", "seed", "checkpoint"])
    tr = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(traj_path)}
    rows, X = [], []
    for r in at.itertuples():
        t = tr.get((r.problem_id, int(r.seed)))
        if t is None or (completed_only and t.get("is_truncated")):
            continue
        p = Path(act_dir) / f"{r.problem_id}__s{r.seed}__t{int(r.checkpoint)}.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        X.append(z["hidden"].astype(np.float32))
        end = max(int(t["reasoning_end"]), 1)
        rows.append({"problem_id": r.problem_id, "seed": int(r.seed), "checkpoint": int(r.checkpoint), "q": float(r.q_mean),
                     "progress": min(int(r.checkpoint) / end, 1.0), "end": end, "correct": bool(t["is_correct"])})
    layers = [int(x) for x in z["layers"]]
    return pd.DataFrame(rows), np.stack(X), layers


def band_auc(y, s, prog):
    out = []
    if prog.dtype.kind in "iu":
        masks = [prog == b for b in np.unique(prog)]
    else:
        masks = [(prog >= lo) & (prog < hi) for lo, hi in BANDS]
    for m in masks:
        if m.sum() >= 10 and len(set(y[m])) == 2:
            out.append(roc_auc_score(y[m], s[m]))
    return (float(np.mean(out)), len(out)) if out else (np.nan, 0)


def cv_scores(Xl, y, groups, folds=5, c_grid=(0.01, 0.1, 1.0)):
    s = np.full(len(y), np.nan)
    for tr_i, te_i in GroupKFold(n_splits=folds).split(Xl, y, groups):
        sc = StandardScaler().fit(Xl[tr_i])
        A, B = sc.transform(Xl[tr_i]), sc.transform(Xl[te_i])

        inner = list(GroupKFold(n_splits=3).split(A, y[tr_i], groups[tr_i]))[0]
        best, bc = -1, c_grid[0]
        for c in c_grid:
            m = LogisticRegression(C=c, max_iter=2000).fit(A[inner[0]], y[tr_i][inner[0]])
            yy = y[tr_i][inner[1]]
            if len(set(yy)) == 2:
                a = roc_auc_score(yy, m.decision_function(A[inner[1]]))
                if a > best:
                    best, bc = a, c
        m = LogisticRegression(C=bc, max_iter=2000).fit(A, y[tr_i])
        s[te_i] = m.decision_function(B)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act-dir", required=True)
    ap.add_argument("--atlas", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--cue", default="nl")
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--layers", default="8,12,13,14,16,19,22,26")
    ap.add_argument("--completed-only", action="store_true")
    ap.add_argument("--band-by", choices=["progress", "abs"], default="progress")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df, X, layers = load(args.act_dir, args.atlas, args.trajectories, args.cue, args.completed_only)
    y = (df.q.to_numpy() >= args.tau).astype(int)
    groups = df.problem_id.astype(str).to_numpy()
    progress = df.progress.to_numpy()
    ck = df.checkpoint.to_numpy()
    if args.band_by == "abs":
        prog = pd.qcut(ck, 5, labels=False, duplicates="drop").astype(np.int64)
    else:
        prog = progress
    print(f"{args.label}: n={len(df)} problems={len(set(groups))} pos_rate={y.mean():.3f} bands={args.band_by}")
    rows = []


    base_scores = {}
    for name, P in (("ck_only", np.c_[ck / 1000.0]),
                    ("pos_only", np.c_[progress, ck / 1000.0]),
                    ("pos_plus_final_len", np.c_[progress, ck / 1000.0, np.log(df.end.to_numpy())])):
        sb = cv_scores(P, y, groups)
        base_scores[name] = sb
        ab, nb = band_auc(y, sb, prog)
        rows.append({"label": args.label, "layer": name, "band_auc": ab, "n_bands": nb, "global_auc": roc_auc_score(y, sb),
                     "n": len(df), "n_problems": len(set(groups)), "pos_rate": float(y.mean())})
    pids = np.unique(groups)
    idx_by = {p: np.where(groups == p)[0] for p in pids}
    for l in [int(x) for x in args.layers.split(",")]:
        if l not in layers:
            continue
        s = cv_scores(X[:, layers.index(l), :], y, groups)
        a, n = band_auc(y, s, prog)

        rng = np.random.default_rng(0)
        boots, dpos, dlen = [], [], []
        for _ in range(200):
            take = np.concatenate([idx_by[p] for p in rng.choice(pids, len(pids))])
            v, k = band_auc(y[take], s[take], prog[take])
            vp, _ = band_auc(y[take], base_scores["pos_only"][take], prog[take])
            vl, _ = band_auc(y[take], base_scores["pos_plus_final_len"][take], prog[take])
            if k and np.isfinite([vp, vl]).all():
                boots.append(v); dpos.append(v - vp); dlen.append(v - vl)
        q = lambda v: (np.quantile(v, [0.025, 0.975]) if v else (np.nan, np.nan))
        lo, hi = q(boots)
        rows.append({"label": args.label, "layer": l, "band_auc": a, "ci_low": lo, "ci_high": hi, "n_bands": n,
                     "global_auc": roc_auc_score(y, s), "n": len(df), "n_problems": len(pids), "pos_rate": float(y.mean()),
                     "minus_pos_lo": q(dpos)[0], "minus_pos_hi": q(dpos)[1],
                     "minus_poslen_lo": q(dlen)[0], "minus_poslen_hi": q(dlen)[1]})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    np.savez_compressed(str(args.out).replace(".csv", "_data.npz"), y=y, prog=prog, groups=groups)


if __name__ == "__main__":
    main()
