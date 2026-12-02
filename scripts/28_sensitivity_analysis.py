#!/usr/bin/env python
from __future__ import annotations
"""No-GPU sensitivity analysis over analysis choices (doc2 §5.5, §10.2).

Recomputes from the raw atlas (correct_count, k are stored per point, so q can be
re-derived under either Beta prior without re-running rollouts):
  - tau in {0.7, 0.8, 0.9}  -> t_s found rate, median OGap, fraction OGap>128
  - prior uniform vs jeffreys
  - stop horizon H in {32, 64, 128} -> positive-rate of the stop label at checkpoints
  - transition-class distribution (W2W/W2C/C2C/C2W) per tau/drop definition
Output: one CSV table; conclusions must be stable across these knobs.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from llm_mech.utils import read_jsonl
from llm_mech.behavior import add_sufficiency_onset, classify_transition

PRIORS = {"uniform": (1.0, 1.0), "jeffreys": (0.5, 0.5)}


def recompute_q(df: pd.DataFrame, prior: str) -> pd.DataFrame:
    a0, b0 = PRIORS[prior]
    a = a0 + df["correct_count"].astype(float)
    b = b0 + (df["k"].astype(float) - df["correct_count"].astype(float))
    out = df.copy()
    out["q_mean"] = a / (a + b)
    out["q_low"] = beta_dist.ppf(0.025, a, b)
    out["q_high"] = beta_dist.ppf(0.975, a, b)
    out["prior"] = prior
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix-atlas", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--taus", default="0.7,0.8,0.9")
    ap.add_argument("--drops", default="0.5")
    ap.add_argument("--horizons", default="32,64,128")
    ap.add_argument("--out", default="results/behavioral/sensitivity.csv")
    args = ap.parse_args()

    atlas = pd.DataFrame(read_jsonl(args.prefix_atlas))
    traj = pd.DataFrame(read_jsonl(args.trajectories))[["problem_id", "seed", "reasoning_tokens", "is_correct"]]
    rows = []

    for prior in ["uniform", "jeffreys"]:
        df = recompute_q(atlas, prior)
        d = df.merge(traj, on=["problem_id", "seed"], how="inner")
        for tau in [float(x) for x in args.taus.split(",")]:
            ts = add_sufficiency_onset(df, tau, 2).merge(traj, on=["problem_id", "seed"], how="left")
            ts["gap"] = ts["reasoning_tokens"] - ts["t_s"]
            v = ts.dropna(subset=["t_s"])
            rows.append({
                "knob": "tau", "prior": prior, "value": tau,
                "t_s_found_rate": float(ts["t_s"].notna().mean()),
                "median_gap": float(v["gap"].median()) if len(v) else float("nan"),
                "frac_gap_gt128": float((v["gap"] > 128).mean()) if len(v) else float("nan"),
                "frac_correct": float(ts["is_correct"].mean()),
            })
        for drop in [float(x) for x in args.drops.split(",")]:
            cls = classify_transition(df, traj.set_index(["problem_id", "seed"]).reset_index(), 0.8, drop)
            dist = cls["transition"].value_counts(normalize=True).to_dict()
            rows.append({
                "knob": "drop_threshold", "prior": prior, "value": drop,
                "t_s_found_rate": float("nan"), "median_gap": float("nan"),
                "frac_gap_gt128": float("nan"),
                "frac_correct": float("nan"),
                "C2W_rate": dist.get("C2W", 0.0), "W2C_rate": dist.get("W2C", 0.0),
                "C2C_rate": dist.get("C2C", 0.0), "W2W_rate": dist.get("W2W", 0.0),
            })
        for H in [int(x) for x in args.horizons.split(",")]:
            rem = d["reasoning_tokens"].astype(int) - d["checkpoint"].astype(int)
            rows.append({
                "knob": "stop_horizon", "prior": prior, "value": H,
                "stop_label_positive_rate": float((rem <= H).mean()),
                "n_checkpoints": int(len(d)),
            })

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))
    print("\nStability rule: headline numbers (t_s_found_rate, frac_gap_gt128, C2W_rate) should "
          "move smoothly with tau and stay qualitatively identical across priors.")

if __name__ == "__main__":
    main()
