#!/usr/bin/env python
from __future__ import annotations
"""Paired analysis for the rescue control matrix and the rank scan (KNS interp 6.2).

For every condition, pairs each row against the SAME pair's M0 (no-patch) row:
  delta_L = L(condition) - L(M0);  relative_shortening = (L_M0 - L_cond) / L_M0
Reports paired median and mean delta_L with problem/pair-level bootstrap CI, Wilcoxon p,
median relative shortening, accuracy delta, and N. Long-tailed length distributions make
the median and relative shortening the primary endpoints.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from llm_mech.utils import read_jsonl
from llm_mech.statistics import bootstrap_paired_difference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--control", default="M0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.DataFrame(read_jsonl(args.matrix))
    if df.empty:
        print("(empty matrix)"); return
    ctl = df[df.condition == args.control].drop_duplicates(subset=["pair_id"]) \
        [["pair_id", "reasoning_tokens", "is_correct"]] \
        .rename(columns={"reasoning_tokens": "len_ctl", "is_correct": "acc_ctl"})
    rows = []
    for cond, g in df.groupby("condition"):
        g = g.drop_duplicates(subset=["pair_id"])
        m = g.merge(ctl, on="pair_id", how="inner")
        if len(m) < 3 or cond == args.control:
            if cond == args.control:
                rows.append({"condition": cond, "n": len(m),
                             "median_len": float(m["reasoning_tokens"].median()),
                             "accuracy": float(m["is_correct"].mean())})
            continue
        dL = m["reasoning_tokens"].to_numpy(float) - m["len_ctl"].to_numpy(float)
        rel = (m["len_ctl"].to_numpy(float) - m["reasoning_tokens"].to_numpy(float)) / np.maximum(m["len_ctl"].to_numpy(float), 1)
        boot = bootstrap_paired_difference(m["reasoning_tokens"].to_numpy(float), m["len_ctl"].to_numpy(float))
        try:
            w_p = float(wilcoxon(m["reasoning_tokens"], m["len_ctl"]).pvalue)
        except ValueError:
            w_p = float("nan")
        rows.append({
            "condition": cond, "n": len(m),
            "median_len": float(m["reasoning_tokens"].median()),
            "median_len_control": float(m["len_ctl"].median()),
            "median_dL": float(np.median(dL)), "mean_dL": boot["estimate"],
            "ci_low": boot["ci_low"], "ci_high": boot["ci_high"], "p_bootstrap": boot["p_two_sided"],
            "p_wilcoxon": w_p,
            "median_rel_shortening": float(np.median(rel)),
            "frac_shortened_over_128": float((dL < -128).mean()),
            "accuracy": float(m["is_correct"].mean()),
            "accuracy_control": float(m["acc_ctl"].mean()),
            "accuracy_diff": float(m["is_correct"].astype(float).mean() - m["acc_ctl"].astype(float).mean()),
        })
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))

if __name__ == "__main__":
    main()
