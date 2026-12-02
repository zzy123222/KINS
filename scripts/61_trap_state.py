#!/usr/bin/env python
from __future__ import annotations
"""Offline trap-state phenotype (Paper 2 pivot, P2-2). Discovery A activations, 1.5B, no GPU.

Per trajectory, at checkpoints in a fixed absolute window [lo, hi] (so length is matched):
  recurrence = max_{k: t_k <= t - delta} cos(z_t, z_k)       (return to an earlier state)
  velocity   = ||z_t - z_prev|| / ||z_t||  per 100 tokens     (representation speed)
  q_progress = q(t) - q(prev)                                 (answer-sufficiency progress)
Groups: truncated vs completed; completed split by final correctness. Test = Mann-Whitney on
per-trajectory medians with problem-clustered bootstrap CI of the median difference.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from llm_mech.utils import read_jsonl

ACT = "artifacts/activations"


def load_states(pid, seed, cks, layer, dirs):
    out = {}
    for ck in cks:
        for d in dirs:
            p = f"{ACT}/{d}/{pid}__s{seed}__t{ck}.npz"
            try:
                z = np.load(p, allow_pickle=True)
            except FileNotFoundError:
                continue
            idx = int(np.where(z["layers"] == layer)[0][0])
            out[ck] = z["hidden"][idx].astype(np.float32)
            break
    return out


def features(states, atlas_q, lo, hi, delta):
    cks = sorted(c for c in states if lo <= c <= hi)
    allc = sorted(states)
    if len(cks) < 3:
        return None
    rec, vel, qp = [], [], []
    for c in cks:
        z = states[c]
        zn = z / (np.linalg.norm(z) + 1e-8)
        prior = [k for k in allc if k <= c - delta]
        if not prior:
            continue
        rec.append(max(float(zn @ (states[k] / (np.linalg.norm(states[k]) + 1e-8))) for k in prior))
        j = allc.index(c)
        if j > 0:
            pk = allc[j - 1]
            vel.append(float(np.linalg.norm(z - states[pk]) / (np.linalg.norm(z) + 1e-8)) / max(c - pk, 1) * 100)
            if c in atlas_q and pk in atlas_q:
                qp.append(atlas_q[c] - atlas_q[pk])
    if not rec or not vel:
        return None
    return {"recurrence": np.median(rec), "velocity": np.median(vel),
            "q_progress": float(np.median(qp)) if qp else np.nan, "n_ck": len(cks)}


def boot_median_diff(a, b, ga, gb, reps, rng):
    pa = pd.Series(a).groupby(ga).apply(list).to_dict()
    pb = pd.Series(b).groupby(gb).apply(list).to_dict()
    ka, kb = list(pa), list(pb)
    out = []
    for _ in range(reps):
        sa = np.concatenate([pa[k] for k in rng.choice(ka, len(ka))])
        sb = np.concatenate([pb[k] for k in rng.choice(kb, len(kb))])
        out.append(np.median(sa) - np.median(sb))
    return np.quantile(out, [0.025, 0.975])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=19)
    ap.add_argument("--lo", type=int, default=1024)
    ap.add_argument("--hi", type=int, default=3072)
    ap.add_argument("--delta", type=int, default=256)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--out", default="results/behavioral/trap_state_features.csv")
    ap.add_argument("--trajectories", default="results/behavioral/discovery_a_trajs.jsonl")
    ap.add_argument("--atlas", default="results/prefix_sufficiency/discovery_a_native.jsonl")
    ap.add_argument("--act-dirs", default="discovery_a,discovery_a_tail")
    args = ap.parse_args()
    trs = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(args.trajectories)}
    at = pd.DataFrame(read_jsonl(args.atlas))
    if "cue" in at:
        at = at[at.cue == "native"]
    at = at.drop_duplicates(["problem_id", "seed", "checkpoint"])
    rows = []
    for (pid, seed), g in at.groupby(["problem_id", "seed"]):
        t = trs[(pid, int(seed))]
        cks = sorted(int(c) for c in g.checkpoint)
        st = load_states(pid, int(seed), cks, args.layer, args.act_dirs.split(","))
        f = features(st, dict(zip(g.checkpoint.astype(int), g.q_mean)), args.lo, args.hi, args.delta)
        if f is None:
            continue
        rows.append({"problem_id": pid, "seed": int(seed), "truncated": bool(t["is_truncated"]),
                     "correct": bool(t["is_correct"]), "reasoning_tokens": int(t["reasoning_end"]), **f})
    df = pd.DataFrame(rows)
    df["group"] = np.where(df.truncated, "truncated", np.where(df.correct, "completed_correct", "completed_wrong"))
    df.to_csv(args.out, index=False)
    print(df.groupby("group")[["recurrence", "velocity", "q_progress", "reasoning_tokens", "n_ck"]].agg(["count", "median"]).round(3).T.to_string())
    rng = np.random.default_rng(0)
    res = []
    for a_, b_ in (("truncated", "completed_correct"), ("truncated", "completed_wrong"),
                   ("completed_wrong", "completed_correct")):
        A, B = df[df.group == a_], df[df.group == b_]
        for feat in ("recurrence", "velocity", "q_progress"):
            x, y = A[feat].dropna(), B[feat].dropna()
            if len(x) < 5 or len(y) < 5:
                continue
            lo_, hi_ = boot_median_diff(x.to_numpy(), y.to_numpy(), A.loc[x.index, "problem_id"].to_numpy(),
                                        B.loc[y.index, "problem_id"].to_numpy(), args.reps, rng)
            res.append({"A": a_, "B": b_, "feature": feat, "nA": len(x), "nB": len(y), "medA": x.median(),
                        "medB": y.median(), "diff": x.median() - y.median(), "ci_low": lo_, "ci_high": hi_,
                        "mwu_p": mannwhitneyu(x, y).pvalue})
    r = pd.DataFrame(res)
    r.to_csv(args.out.replace(".csv", "_tests.csv"), index=False)
    pd.set_option("display.width", 220)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
