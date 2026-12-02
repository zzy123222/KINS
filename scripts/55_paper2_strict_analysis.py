#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from llm_mech.behavior import add_sufficiency_onset, interpolate_within_support
from llm_mech.statistics import benjamini_hochberg
from llm_mech.utils import read_jsonl, write_sidecar_metadata


def group_difference(df: pd.DataFrame, labels: pd.Series | None = None) -> float:
    y = df["dg"].to_numpy(float)
    c = (df["transition"] if labels is None else labels).to_numpy()
    a = y[c == "C2W"]
    b = y[c == "W2C"]
    return float(a.mean() - b.mean()) if len(a) and len(b) else float("nan")


def cluster_inference(df: pd.DataFrame, reps: int, seed: int) -> dict:
    pids = df["problem_id"].astype(str).unique()
    by_pid = {p: df[df.problem_id.astype(str) == p] for p in pids}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(reps):
        sample = pd.concat([by_pid[p] for p in rng.choice(pids, len(pids), replace=True)], ignore_index=True)
        value = group_difference(sample)
        if np.isfinite(value):
            boots.append(value)
    observed = group_difference(df)


    mixed = []
    for p_ in pids:
        g = by_pid[p_]
        y, c = g["dg"].to_numpy(float), (g["transition"] == "C2W").to_numpy()
        if c.any() and (~c).any():
            mixed.append((y, c, c.sum() * (~c).sum() / len(c)))

    def strat_stat(shuffle: bool) -> float:
        num = den = 0.0
        for y, c, w in mixed:
            cc = rng.permutation(c) if shuffle else c
            num += w * (y[cc].mean() - y[~cc].mean())
            den += w
        return num / den

    if mixed:
        obs_s = strat_stat(False)
        null = np.array([strat_stat(True) for _ in range(reps)])
        p = float((np.sum(np.abs(null) >= abs(obs_s) - 1e-12) + 1) / (reps + 1))
    else:
        obs_s, p = float("nan"), float("nan")
    return {
        "diff": observed,
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
        "n_mixed_problems": len(mixed),
        "within_problem_diff": obs_s,
        "cluster_perm_p": p,
    }


def leave_one_seed_difficulty(trajectories: pd.DataFrame) -> dict:
    out = {}
    global_acc = float(trajectories["is_correct"].astype(float).mean())
    for pid, g in trajectories.groupby("problem_id"):
        vals = g[["seed", "is_correct"]].copy()
        for row in vals.itertuples():
            other = vals[vals.seed.astype(int) != int(row.seed)]["is_correct"].astype(float)
            out[(pid, int(row.seed))] = float(other.mean()) if len(other) else global_acc
    return out


def adjusted_class_effect(df: pd.DataFrame) -> dict:
    x = pd.DataFrame({
        "is_c2w": (df.transition == "C2W").astype(float),
        "difficulty": df.difficulty.astype(float),
        "log_length": np.log1p(df.reasoning_tokens.astype(float)),
        "is_math": (df.dataset.astype(str) == "MATH500").astype(float),
    })
    x = sm.add_constant(x, has_constant="add")
    try:
        fit = sm.OLS(df.dg.astype(float), x).fit(
            cov_type="cluster", cov_kwds={"groups": df.problem_id.astype(str)})
        return {"adjusted_c2w_coef": float(fit.params["is_c2w"]),
                "adjusted_se": float(fit.bse["is_c2w"]),
                "adjusted_p": float(fit.pvalues["is_c2w"])}
    except Exception:
        return {"adjusted_c2w_coef": float("nan"), "adjusted_se": float("nan"),
                "adjusted_p": float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True)
    ap.add_argument("--prefix-atlas", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--deltas", default="-64,64,128,256,512,1024")
    ap.add_argument("--rise-margin", type=float, default=2.0)
    ap.add_argument("--bootstrap-reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--include-truncated", action="store_true")
    ap.add_argument("--out-prefix", default="results/behavioral/paper2_strict")
    args = ap.parse_args()

    gate = pd.read_csv(args.gate)
    atlas = pd.DataFrame(read_jsonl(args.prefix_atlas))
    classes = pd.read_csv(args.classes)
    trajectories = pd.DataFrame(read_jsonl(args.trajectories))
    ts = add_sufficiency_onset(atlas, threshold=0.8, stability_points=2)
    tmap = {(r.problem_id, int(r.seed)): None if pd.isna(r.t_s) else int(r.t_s)
            for r in ts.itertuples()}
    cmap = {(r.problem_id, int(r.seed)): r for r in classes.itertuples()}
    trmap = {(r.problem_id, int(r.seed)): r for r in trajectories.itertuples()}
    difficulty = leave_one_seed_difficulty(trajectories)
    deltas = [int(x) for x in args.deltas.split(",")]

    curve_rows = []
    signature_rows = []
    for (pid, seed), gg in gate.groupby(["problem_id", "seed"]):
        key = (pid, int(seed))
        cls = cmap.get(key)
        tr = trmap.get(key)
        t_s = tmap.get(key)
        if cls is None or tr is None or cls.transition not in {"C2W", "W2C"} or t_s is None:
            continue
        if not args.include_truncated and bool(cls.is_truncated):
            continue
        gg = gg.sort_values("checkpoint")
        ck = gg.checkpoint.to_numpy(float)
        gr = gg.g_rel.to_numpy(float)
        base = interpolate_within_support(ck, gr, t_s)
        if base is None:
            continue
        common = {
            "problem_id": pid, "seed": int(seed), "transition": cls.transition,
            "dataset": getattr(cls, "dataset", getattr(tr, "dataset", "unknown")),
            "reasoning_tokens": int(cls.reasoning_tokens),
            "difficulty": difficulty.get(key, float("nan")),
            "is_truncated": bool(cls.is_truncated), "t_s": int(t_s),
        }
        for delta in deltas:
            value = interpolate_within_support(ck, gr, t_s + delta)
            if value is not None:
                curve_rows.append({**common, "delta": delta, "dg": value - base})
        after = gr[ck >= t_s]
        signature = bool(len(after) >= 3 and after.max() - base >= args.rise_margin
                         and after[-1] < after.max() - args.rise_margin)
        signature_rows.append({**common, "rise_then_drop": signature})

    curves = pd.DataFrame(curve_rows)
    signatures = pd.DataFrame(signature_rows)
    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    curves.to_csv(prefix.with_name(prefix.name + "_trajectory_curves.csv"), index=False)
    signatures.to_csv(prefix.with_name(prefix.name + "_signatures.csv"), index=False)

    summaries = []
    adjusted = []
    for delta, d in curves.groupby("delta"):
        if set(d.transition) != {"C2W", "W2C"}:
            continue
        inf = cluster_inference(d, args.bootstrap_reps, args.seed * 100003 + abs(int(delta)) * 2 + (int(delta) < 0))
        row = {
            "delta": int(delta), "n_C2W": int((d.transition == "C2W").sum()),
            "n_W2C": int((d.transition == "W2C").sum()),
            "problems_C2W": int(d.loc[d.transition == "C2W", "problem_id"].nunique()),
            "problems_W2C": int(d.loc[d.transition == "W2C", "problem_id"].nunique()),
            "mean_dg_C2W": float(d.loc[d.transition == "C2W", "dg"].mean()),
            "mean_dg_W2C": float(d.loc[d.transition == "W2C", "dg"].mean()), **inf,
        }
        summaries.append(row)
        adjusted.append({"delta": int(delta), "n": len(d), **adjusted_class_effect(d)})
    summary = pd.DataFrame(summaries).sort_values("delta")
    if len(summary):
        summary["cluster_perm_q_bh"] = benjamini_hochberg(summary.cluster_perm_p.fillna(1.0).to_numpy())
    adjusted_df = pd.DataFrame(adjusted).sort_values("delta")
    if len(adjusted_df):
        adjusted_df["adjusted_q_bh"] = benjamini_hochberg(adjusted_df.adjusted_p.fillna(1).to_numpy())
    summary.to_csv(prefix.with_name(prefix.name + "_curve_summary.csv"), index=False)
    adjusted_df.to_csv(prefix.with_name(prefix.name + "_adjusted.csv"), index=False)

    sig_summary = signatures.groupby("transition").agg(
        n=("rise_then_drop", "size"), fraction=("rise_then_drop", "mean"),
        problems=("problem_id", "nunique"), truncation=("is_truncated", "mean"),
    ).reset_index()
    sig_summary.to_csv(prefix.with_name(prefix.name + "_signature_summary.csv"), index=False)
    write_sidecar_metadata(
        prefix.with_name(prefix.name + "_curve_summary.csv"),
        strict_completed_only=not args.include_truncated, no_boundary_extrapolation=True,
        cluster_unit="problem_id", bootstrap_reps=args.bootstrap_reps,
        difficulty="leave-one-seed-out problem accuracy", deltas=deltas,
    )
    print("support-limited curve summary")
    print(summary.round(4).to_string(index=False) if len(summary) else "(no comparable rows)")
    print("\nadjusted class effects")
    print(adjusted_df.round(4).to_string(index=False) if len(adjusted_df) else "(no comparable rows)")
    print("\nwithin-trajectory signatures")
    print(sig_summary.round(4).to_string(index=False) if len(sig_summary) else "(no comparable rows)")


if __name__ == "__main__":
    main()
