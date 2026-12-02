#!/usr/bin/env python
from __future__ import annotations
"""Aggregate intervention sweeps: dose response vs alpha, with norm-matched random-direction
controls (doc2 §8.6) and exact McNemar for accuracy changes (doc2 §10.1).

The control condition is alpha=0 of the SAME direction_id (main), so engine baseline is
always within-script. Rows with direction_id != "main" (random controls) are aggregated
separately: their alpha=0 rows serve as their own controls.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from llm_mech.utils import read_jsonl
from llm_mech.statistics import (
    bootstrap_paired_difference, cohens_d_paired, benjamini_hochberg, mcnemar_exact,
)


def analyze_block(df: pd.DataFrame, control_alpha: float) -> pd.DataFrame:
    key = ["problem_id", "seed"]
    ctl = df[np.isclose(df["alpha"].astype(float), control_alpha)][key + ["reasoning_tokens", "is_correct"]] \
        .rename(columns={"reasoning_tokens": "len_ctl", "is_correct": "acc_ctl"})
    ctl = ctl.drop_duplicates(subset=key)
    rows = []
    for alpha, g in df.groupby("alpha"):
        alpha = float(alpha)
        if np.isclose(alpha, control_alpha):
            continue
        g = g.drop_duplicates(subset=key, keep="first")
        m = g.merge(ctl, on=key, how="inner")
        if m.empty:
            continue
        boot = bootstrap_paired_difference(m["reasoning_tokens"].to_numpy(float), m["len_ctl"].to_numpy(float))
        mc = mcnemar_exact(m["acc_ctl"].to_numpy(int), m["is_correct"].to_numpy(int))
        rows.append({
            "alpha": alpha, "n": len(m),
            "median_len": float(m["reasoning_tokens"].median()),
            "median_len_control": float(m["len_ctl"].median()),
            "mean_len_diff": boot["estimate"],
            "ci_low": boot["ci_low"], "ci_high": boot["ci_high"], "p_len": boot["p_two_sided"],
            "cohens_d_paired": cohens_d_paired(m["reasoning_tokens"], m["len_ctl"]),
            "accuracy": float(m["is_correct"].mean()), "accuracy_control": float(m["acc_ctl"].mean()),
            "accuracy_diff": float(m["is_correct"].astype(float).mean() - m["acc_ctl"].astype(float).mean()),
            "mcnemar_b": mc["b"], "mcnemar_c": mc["c"], "mcnemar_p": mc["p_two_sided"],
        })
    out = pd.DataFrame(rows)
    if len(out):
        out["q_len_bh"] = benjamini_hochberg(out["p_len"].fillna(1).to_numpy())
        out["q_acc_bh"] = benjamini_hochberg(out["mcnemar_p"].fillna(1).to_numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--control-alpha", type=float, default=0.0)
    ap.add_argument("--out", default="results/interventions/intervention_summary.csv")
    args = ap.parse_args()
    df = pd.DataFrame(read_jsonl(args.jsonl))
    if "direction_id" not in df.columns:
        df["direction_id"] = "main"

    main_df = df[df["direction_id"] == "main"]
    out = analyze_block(main_df, args.control_alpha)
    if len(out):
        out.insert(0, "direction_id", "main")

    rand_summary = []
    rand_df = df[df["direction_id"] != "main"]
    if len(rand_df):

        per_dir = []
        for d, g in rand_df.groupby("direction_id"):
            b = analyze_block(g, args.control_alpha)
            if len(b):
                b.insert(0, "direction_id", d)
                per_dir.append(b)
        if per_dir:
            allr = pd.concat(per_dir)
            rand_summary = allr.groupby("alpha").agg(
                n_dirs=("direction_id", "nunique"),
                mean_len_diff_mean=("mean_len_diff", "mean"),
                mean_len_diff_std=("mean_len_diff", "std"),
                accuracy_mean=("accuracy", "mean"),
            ).reset_index()
            allr.to_csv(Path(args.out).with_name(Path(args.out).stem + "_per_random_direction.csv"), index=False)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print("== main direction ==")
    print(out.to_string(index=False) if len(out) else "(no rows)")
    if len(rand_summary):
        rp = Path(args.out).with_name(Path(args.out).stem + "_random_aggregate.csv")
        rand_summary.to_csv(rp, index=False)
        print("\n== random-direction aggregate (compare mean_len_diff vs main at same alpha) ==")
        print(rand_summary.to_string(index=False))

if __name__ == "__main__":
    main()
