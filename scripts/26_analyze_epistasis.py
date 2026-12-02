#!/usr/bin/env python
from __future__ import annotations
"""Paired analysis of the S/G double-intervention matrix (doc2 §9.6).

Every trajectory runs all conditions, so comparisons are within-trajectory paired:
  - per-condition length/accuracy vs control (paired bootstrap + Wilcoxon)
  - paired rescue fraction for S_KO_plus_G_OE (rescue direction)
    and S_OE_plus_G_KO (reverse combo — expected NOT to rescue if G is downstream)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from llm_mech.utils import read_jsonl
from llm_mech.statistics import bootstrap_paired_difference, paired_rescue_fraction


def paired_vs_control(df: pd.DataFrame, condition: str) -> dict:
    key = ["problem_id", "seed"]
    ctl = df[df.condition == "control"][key + ["reasoning_tokens", "is_correct"]] \
        .rename(columns={"reasoning_tokens": "len_ctl", "is_correct": "acc_ctl"}).drop_duplicates(subset=key)
    g = df[df.condition == condition].drop_duplicates(subset=key, keep="first")
    m = g.merge(ctl, on=key, how="inner")
    if m.empty:
        return {}
    boot = bootstrap_paired_difference(m["reasoning_tokens"].to_numpy(float), m["len_ctl"].to_numpy(float))
    try:
        w_p = float(wilcoxon(m["reasoning_tokens"], m["len_ctl"]).pvalue)
    except ValueError:
        w_p = float("nan")
    return {
        "condition": condition, "n_paired": len(m),
        "median_length": float(m["reasoning_tokens"].median()),
        "median_control": float(m["len_ctl"].median()),
        "mean_len_diff": boot["estimate"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
        "p_bootstrap": boot["p_two_sided"], "p_wilcoxon": w_p,
        "accuracy": float(m["is_correct"].mean()), "accuracy_control": float(m["acc_ctl"].mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--min-denominator", type=float, default=16.0)
    ap.add_argument("--out", default="results/interventions/epistasis_summary.csv")
    args = ap.parse_args()
    df = pd.DataFrame(read_jsonl(args.jsonl))

    rows = [paired_vs_control(df, c) for c in ["control", "S_KO", "G_KO", "G_OE",
                                               "S_KO_plus_G_OE", "S_OE_plus_G_KO"]]
    s = pd.DataFrame([r for r in rows if r])


    key = ["problem_id", "seed"]
    wide = df.pivot_table(index=key, columns="condition", values="reasoning_tokens", aggfunc="first")
    rescue_rows = []
    if {"control", "S_KO", "S_KO_plus_G_OE"}.issubset(wide.columns):
        w = wide.dropna(subset=["control", "S_KO", "S_KO_plus_G_OE"])
        r = paired_rescue_fraction(w["control"], w["S_KO"], w["S_KO_plus_G_OE"], args.min_denominator)
        rescue_rows.append({"pathway": "S_KO -> +G_OE (rescue direction)", **r})
    if {"control", "G_KO", "S_OE_plus_G_KO"}.issubset(wide.columns):
        w = wide.dropna(subset=["control", "G_KO", "S_OE_plus_G_KO"])
        r = paired_rescue_fraction(w["control"], w["G_KO"], w["S_OE_plus_G_KO"], args.min_denominator)
        rescue_rows.append({"pathway": "G_KO -> +S_OE (reverse combo, expected weak)", **r})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(args.out, index=False)
    print(s.to_string(index=False) if len(s) else "(no rows)")
    if rescue_rows:
        rp = Path(args.out).with_name(Path(args.out).stem + "_rescue_fraction.csv")
        pd.DataFrame(rescue_rows).to_csv(rp, index=False)
        print()
        print(pd.DataFrame(rescue_rows).to_string(index=False))

if __name__ == "__main__":
    main()
