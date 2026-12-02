from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_voc(points: pd.DataFrame, delta: int = 128, lam: float = 0.05, budget: int = 4096) -> pd.DataFrame:
    rows = []
    keys = ["problem_id", "seed"]
    for (pid, seed), g in points.sort_values("checkpoint").groupby(keys):
        ck = g["checkpoint"].to_numpy()
        q = g["q_mean"].to_numpy(float)
        for i, t in enumerate(ck):
            target = t + delta
            j = np.searchsorted(ck, target, side="left")
            if j >= len(ck):
                continue
            actual_delta = int(ck[j] - t)
            voc = float(q[j] - q[i] - lam * actual_delta / budget)
            rows.append({
                "problem_id": pid, "seed": int(seed), "checkpoint": int(t),
                "future_checkpoint": int(ck[j]), "delta": actual_delta,
                "q_now": float(q[i]), "q_future": float(q[j]), "voc": voc,
                "voc_positive": int(voc > 0),
            })
    return pd.DataFrame(rows)
