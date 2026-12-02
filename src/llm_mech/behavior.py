from __future__ import annotations

import numpy as np
import pandas as pd


def first_stable_index(mask: np.ndarray, stability_points: int = 2, start: int = 0) -> int | None:
    mask = np.asarray(mask, dtype=bool)
    for i in range(max(0, int(start)), len(mask) - stability_points + 1):
        if bool(mask[i:i + stability_points].all()):
            return i
    return None


def interpolate_within_support(x: np.ndarray, y: np.ndarray, target: float) -> float | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0 or target < x.min() or target > x.max():
        return None
    return float(np.interp(target, x, y))


def add_sufficiency_onset(prefix_df: pd.DataFrame, threshold=0.8, stability_points=2) -> pd.DataFrame:
    rows = []
    for (pid, seed), g in prefix_df.sort_values("checkpoint").groupby(["problem_id", "seed"]):
        q = g["q_mean"].to_numpy(float)
        checkpoints = g["checkpoint"].to_numpy(int)
        idx = first_stable_index(q >= threshold, stability_points)
        rows.append({"problem_id": pid, "seed": int(seed),
                     "t_s": None if idx is None else int(checkpoints[idx])})
    return pd.DataFrame(rows)


def classify_transition(prefix_df: pd.DataFrame, trajectories: pd.DataFrame, high=0.8, drop=0.5,
                        stability_points: int = 2, strict_c2w: bool = True) -> pd.DataFrame:
    traj = trajectories.set_index(["problem_id", "seed"])
    rows = []
    for key, g in prefix_df.sort_values("checkpoint").groupby(["problem_id", "seed"]):
        if key not in traj.index:
            continue
        tr = traj.loc[key]
        final_correct = bool(tr["is_correct"])
        qs = g["q_mean"].to_numpy(float)
        cks = g["checkpoint"].to_numpy(int)
        first_high = first_stable_index(qs >= high, stability_points)
        stable_high = first_high is not None
        t_high = int(cks[first_high]) if stable_high else None
        first_drop = None
        if stable_high:
            first_drop = first_stable_index(qs < drop, stability_points,
                                            start=first_high + stability_points)
        stable_drop = first_drop is not None
        t_drop = int(cks[first_drop]) if stable_drop else None

        if final_correct:
            label = "W2C" if stable_high and first_high > 0 else ("C2C" if stable_high else "FINAL_C_ONLY")
        elif stable_high and (stable_drop or not strict_c2w):
            label = "C2W"
        elif stable_high:
            label = "HIGH_FINAL_W"
        else:
            label = "W2W"
        rows.append({
            "problem_id": key[0], "seed": int(key[1]), "transition": label,
            "ever_high": stable_high, "stable_high": stable_high, "stable_drop": stable_drop,
            "t_high": t_high, "t_drop": t_drop, "final_correct": final_correct,
            "is_truncated": bool(tr.get("is_truncated", False)),
            "reasoning_tokens": int(tr.get("reasoning_tokens", tr.get("reasoning_end", 0))),
            "dataset": tr.get("dataset", "unknown"),
        })
    return pd.DataFrame(rows)
