#!/usr/bin/env python
from __future__ import annotations
"""Compare forced-stop cue variants (doc2 §5.3 robustness pair: native </think> vs NL cue).

Pair atlases by (problem_id, seed, checkpoint) and compare:
  - paired q_mean differences at common checkpoints
  - t_s agreement (Kendall-style: same / later / earlier / missing)
  - OGap distributions
Conclusion is robust only if t_s and OGap conclusions agree across cues.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from llm_mech.utils import read_jsonl
from llm_mech.behavior import add_sufficiency_onset
from llm_mech.statistics import bootstrap_paired_difference


def load_atlas(path, cue_filter=None):
    df = pd.DataFrame(read_jsonl(path))
    if cue_filter and "cue" in df.columns:
        df = df[df["cue"] == cue_filter].reset_index(drop=True)
    if "cue" not in df.columns:
        df["cue"] = "hybrid(legacy)"
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas-a", required=True, help="e.g. prefix_atlas_native.jsonl")
    ap.add_argument("--atlas-b", required=True, help="e.g. prefix_atlas_nl.jsonl")
    ap.add_argument("--cue-a", default=None, help="if the file mixes cues, filter to this cue")
    ap.add_argument("--cue-b", default=None)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--out", default="results/prefix_sufficiency/cue_comparison.csv")
    args = ap.parse_args()

    A = load_atlas(args.atlas_a, args.cue_a)
    B = load_atlas(args.atlas_b, args.cue_b)
    cue_a = A["cue"].iloc[0] if len(A) else "A"
    cue_b = B["cue"].iloc[0] if len(B) else "B"

    merged = A.merge(B, on=["problem_id", "seed", "checkpoint"], suffixes=("_a", "_b"))
    boot = bootstrap_paired_difference(merged["q_mean_b"].to_numpy(float), merged["q_mean_a"].to_numpy(float))

    ts_a = add_sufficiency_onset(A, args.threshold).rename(columns={"t_s": "t_s_a"})
    ts_b = add_sufficiency_onset(B, args.threshold).rename(columns={"t_s": "t_s_b"})
    ts = ts_a.merge(ts_b, on=["problem_id", "seed"])
    both = ts.dropna(subset=["t_s_a", "t_s_b"])
    agree = float((both["t_s_a"] == both["t_s_b"]).mean()) if len(both) else float("nan")
    corr = float(np.corrcoef(both["t_s_a"], both["t_s_b"])[0, 1]) if len(both) > 2 else float("nan")
    only_a = int(ts["t_s_a"].notna().sum() - len(both))
    only_b = int(ts["t_s_b"].notna().sum() - len(both))

    out = pd.DataFrame([{
        "cue_a": cue_a, "cue_b": cue_b, "n_common_checkpoints": len(merged),
        "q_mean_diff_b_minus_a": boot["estimate"], "q_ci_low": boot["ci_low"], "q_ci_high": boot["ci_high"],
        "q_p_two_sided": boot["p_two_sided"],
        "n_traj": len(ts), "t_s_both_found": len(both), "t_s_only_a": only_a, "t_s_only_b": only_b,
        "t_s_exact_agreement": agree, "t_s_pearson_r": corr,
    }])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))
    print("\nInterpretation: robust if |q_mean_diff| small, t_s agreement high, and the "
          "same Go/No-Go conclusions hold under both cues. A large systematic difference "
          "means q(t) estimates are cue-dependent and the native cue should lead.")

if __name__ == "__main__":
    main()
