#!/usr/bin/env python
from __future__ import annotations
"""Offline value of an oracle-free stopping rule (Paper 2 pivot, P2-3). No GPU.

Rule R(tau): stop at the first checkpoint where q_mean >= tau for two consecutive refined/
coarse points (the t_s definition). Expected accuracy of the rule on that trajectory is the
forced-answer correctness q at the second stable point; trajectories without a stable point
keep their natural outcome. Tokens saved = natural reasoning length - stop checkpoint.
This is an upper-bound audit: forced rollouts needed to detect t_s are not charged.
"""
import argparse

import numpy as np
import pandas as pd

from llm_mech.behavior import first_stable_index
from llm_mech.utils import read_jsonl


def evaluate(traj_path: str, atlas_path: str, taus=(0.7, 0.8, 0.9), budget: int = 0) -> pd.DataFrame:
    trs = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(traj_path)}
    at = pd.DataFrame(read_jsonl(atlas_path))
    if "cue" in at:
        at = at[at.cue == "native"]
    at = at.drop_duplicates(["problem_id", "seed", "checkpoint"]).sort_values(["problem_id", "seed", "checkpoint"])
    rows = []
    for (pid, seed), g in at.groupby(["problem_id", "seed"]):
        t = trs.get((pid, int(seed)))
        if t is None:
            continue
        q = g.q_mean.to_numpy(float)
        ck = g.checkpoint.to_numpy(int)
        end = int(t["reasoning_end"])
        for tau in taus:
            i = first_stable_index(q >= tau, 2, start=int(np.searchsorted(ck, budget)))
            if i is None or i + 1 >= len(ck):
                i = None
            if i is None:
                rows.append(dict(problem_id=pid, seed=int(seed), tau=tau, stopped=False, natural_correct=float(t["is_correct"]),
                                 policy_correct=float(t["is_correct"]), saved=0, natural_len=end,
                                 truncated=bool(t.get("is_truncated", False))))
            else:
                j = i + 1
                stop = int(ck[j])
                rows.append(dict(problem_id=pid, seed=int(seed), tau=tau, stopped=True,
                                 natural_correct=float(t["is_correct"]), policy_correct=float(q[j]),
                                 saved=max(end - stop, 0), natural_len=end,
                                 truncated=bool(t.get("is_truncated", False))))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, label: str, budget: int = 0) -> list[dict]:
    out = []
    for tau, d in df.groupby("tau"):
        comp = d[~d.truncated]
        trunc = d[d.truncated]
        wrong_stopped = d[(d.natural_correct == 0) & d.stopped]
        out.append({
            "cohort": label, "budget": budget, "tau": tau, "n_traj": len(d), "frac_stopped": d.stopped.mean(),
            "acc_natural": d.natural_correct.mean(), "acc_policy": d.policy_correct.mean(),
            "delta_acc": d.policy_correct.mean() - d.natural_correct.mean(),
            "acc_natural_completed": comp.natural_correct.mean(), "acc_policy_completed": comp.policy_correct.mean(),
            "acc_natural_truncated": trunc.natural_correct.mean() if len(trunc) else np.nan,
            "acc_policy_truncated": trunc.policy_correct.mean() if len(trunc) else np.nan,
            "token_saving_frac": d.saved.sum() / d.natural_len.sum(),
            "median_tokens_saved_when_stopped": float(d[d.stopped].saved.median()) if d.stopped.any() else np.nan,
            "n_wrong_but_stopped": len(wrong_stopped),
            "wrong_stopped_truncated_frac": wrong_stopped.truncated.mean() if len(wrong_stopped) else np.nan,
            "wrong_stopped_mean_q": wrong_stopped.policy_correct.mean() if len(wrong_stopped) else np.nan,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/behavioral/stop_value_summary.csv")
    args = ap.parse_args()
    B, P = "results/behavioral", "results/prefix_sufficiency"
    cohorts = {
        "1.5B_8seeds": (f"{B}/paper2_all8_trajs.jsonl", f"{P}/paper2_all8_native.jsonl"),
        "1.5B_confirmB": (f"{B}/confirm_b_trajs.jsonl", f"{P}/confirm_b_native.jsonl"),
        "7B_sentinel": (f"{B}/sentinel7b_trajs.jsonl", f"{P}/sentinel7b_native.jsonl"),
        "7B_B": (f"{B}/sentinel7bB_trajs.jsonl", f"{P}/sentinel7bB_native.jsonl"),
    }
    rows = []
    for name, (t, a) in cohorts.items():
        for budget in (0, 512, 1024, 1536, 2048):
            rows += summarize(evaluate(t, a, budget=budget), name, budget)
    res = pd.DataFrame(rows)
    res.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    cols = ["cohort", "budget", "tau", "frac_stopped", "acc_natural", "acc_policy", "delta_acc",
            "acc_natural_completed", "acc_policy_completed", "acc_natural_truncated", "acc_policy_truncated",
            "token_saving_frac"]
    print(res[res.tau == 0.8][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
