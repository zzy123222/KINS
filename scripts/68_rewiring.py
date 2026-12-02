#!/usr/bin/env python
from __future__ import annotations
"""Paper 3: base (Qwen2.5-Math-1.5B) vs distill (R1-Distill-1.5B) on IDENTICAL token sequences and labels.

Inputs: activation dirs of the two models on the same (problem, seed, checkpoint) prefixes (distill trajectories +
a distill prefix atlas of one cue). Per layer:
  - linear CKA between the two models' states;
  - band-conditioned sufficiency AUROC (grouped K-fold CV by problem; fold assignment random per --fold-seed) for a probe
    trained on distill states, on base states, and a distill-trained probe applied to base states after an orthogonal
    Procrustes map fit on the training fold only (transfer);
  - position-only baseline in the same bands;
  - problem-clustered bootstrap CIs for the main differences.
Robustness knobs: --cue, --tau, --completed-only, --n-bands (equal-width progress bands), --fold-seed, --C.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from llm_mech.utils import read_jsonl


def lin_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y, "fro") ** 2
    return float(hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")))


def make_bands(n):
    edges = np.linspace(0, 1, n + 1)
    edges[-1] = 1.01
    return list(zip(edges[:-1], edges[1:]))


def band_auc(y, s, prog, bands):
    out = []
    for lo, hi in bands:
        m = (prog >= lo) & (prog < hi)
        if m.sum() >= 10 and len(set(y[m])) == 2:
            out.append(roc_auc_score(y[m], s[m]))
    return float(np.mean(out)) if out else np.nan


def grouped_folds(groups, k, seed):
    rng = np.random.default_rng(seed)
    pids = np.unique(groups)
    fold_of = dict(zip(pids, rng.permutation(len(pids)) % k))
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distill-dir", default="artifacts/activations/distill_confirmB_nl")
    ap.add_argument("--base-dir", default="artifacts/activations/base_on_distill_nl")
    ap.add_argument("--atlas", default="results/prefix_sufficiency/confirm_b_nl.jsonl")
    ap.add_argument("--cue", default="nl")
    ap.add_argument("--trajectories", default="results/behavioral/confirm_b_trajs.jsonl")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--completed-only", action="store_true")
    ap.add_argument("--layers", default="4,8,12,13,14,16,19,22,26")
    ap.add_argument("--n-bands", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--out", default="results/probes_paper3/rewiring.csv")
    args = ap.parse_args()
    bands = make_bands(args.n_bands)
    at = pd.DataFrame(read_jsonl(args.atlas))
    at = at[at.cue == args.cue].drop_duplicates(["problem_id", "seed", "checkpoint"])
    tr = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(args.trajectories)}
    rows, XD, XB = [], [], []
    for r in at.itertuples():
        t = tr[(r.problem_id, int(r.seed))]
        if args.completed_only and t.get("is_truncated"):
            continue
        name = f"{r.problem_id}__s{r.seed}__t{int(r.checkpoint)}.npz"
        pd_, pb_ = Path(args.distill_dir) / name, Path(args.base_dir) / name
        if not (pd_.exists() and pb_.exists()):
            continue
        XD.append(np.load(pd_)["hidden"].astype(np.float32)); zb = np.load(pb_); XB.append(zb["hidden"].astype(np.float32))
        end = max(int(t["reasoning_end"]), 1)
        rows.append((r.problem_id, int(r.seed), float(r.q_mean), min(int(r.checkpoint) / end, 1.0), int(r.checkpoint)))
    layers_all = [int(x) for x in zb["layers"]]
    XD, XB = np.stack(XD), np.stack(XB)
    df = pd.DataFrame(rows, columns=["pid", "seed", "q", "prog", "ck"])
    y = (df.q.to_numpy() >= args.tau).astype(int)
    groups = df.pid.to_numpy()
    prog = df.prog.to_numpy()
    print(f"n={len(df)} problems={len(set(groups))} pos_rate={y.mean():.3f}")
    folds = grouped_folds(groups, 5, args.fold_seed)
    out = []
    P = np.c_[prog, df.ck.to_numpy() / 1000.0]
    sp = np.full(len(y), np.nan)
    for tri, tei in folds:
        sp[tei] = LogisticRegression(max_iter=1000).fit(P[tri], y[tri]).decision_function(P[tei])
    base_pos = band_auc(y, sp, prog, bands)
    pids = np.unique(groups)
    idx_by = {p: np.where(groups == p)[0] for p in pids}
    for l in [int(x) for x in args.layers.split(",")]:
        if l not in layers_all:
            continue
        li = layers_all.index(l)
        D, B = XD[:, li], XB[:, li]
        s_d, s_b, s_t = (np.full(len(y), np.nan) for _ in range(3))
        for tri, tei in folds:
            scd = StandardScaler().fit(D[tri]); scb = StandardScaler().fit(B[tri])
            Dtr, Dte = scd.transform(D[tri]), scd.transform(D[tei])
            Btr, Bte = scb.transform(B[tri]), scb.transform(B[tei])
            md = LogisticRegression(C=args.C, max_iter=2000).fit(Dtr, y[tri])
            mb = LogisticRegression(C=args.C, max_iter=2000).fit(Btr, y[tri])
            s_d[tei] = md.decision_function(Dte)
            s_b[tei] = mb.decision_function(Bte)
            R, _ = orthogonal_procrustes(Btr, Dtr)
            s_t[tei] = md.decision_function(Bte @ R)
        rng = np.random.default_rng(0)
        bd, bt, bp = [], [], []
        for _ in range(args.boot):
            take = np.concatenate([idx_by[p] for p in rng.choice(pids, len(pids))])
            ad, ab, at_, ap_ = (band_auc(y[take], s[take], prog[take], bands) for s in (s_d, s_b, s_t, sp))
            if np.isfinite([ad, ab, at_, ap_]).all():
                bd.append(ad - ab); bt.append(ab - at_); bp.append(ad - ap_)
        ci = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if v else (np.nan, np.nan)
        a_d, a_b, a_t = (band_auc(y, s, prog, bands) for s in (s_d, s_b, s_t))
        out.append({"layer": l, "cka": lin_cka(D, B), "distill_probe": a_d, "base_probe": a_b, "distill_probe_on_base_procrustes": a_t,
                    "pos_only": base_pos, "n": len(df), "pos_rate": float(y.mean()),
                    "d_minus_b": a_d - a_b, "d_minus_b_lo": ci(bd)[0], "d_minus_b_hi": ci(bd)[1],
                    "b_minus_transfer": a_b - a_t, "b_minus_transfer_lo": ci(bt)[0], "b_minus_transfer_hi": ci(bt)[1],
                    "d_minus_pos": a_d - base_pos, "d_minus_pos_lo": ci(bp)[0], "d_minus_pos_hi": ci(bp)[1]})
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[-1].items()}, flush=True)
    res = pd.DataFrame(out)
    res.insert(0, "cue", args.cue); res.insert(1, "tau", args.tau); res.insert(2, "completed_only", args.completed_only)
    res.insert(3, "n_bands", args.n_bands); res.insert(4, "fold_seed", args.fold_seed); res.insert(5, "C", args.C)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
