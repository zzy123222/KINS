#!/usr/bin/env python
from __future__ import annotations
"""Audit: one BH-FDR family over ALL v3 donor-window contrasts that were run (exploratory programme).

For every results/interventions/rescue_matrix_v3_*.jsonl file and every layer tag in it, the per-recipient mean of an
endpoint is compared between conditions on the same recipients (paired sign-flip permutation, 20000 draws, +1 correction).
Contrasts: each condition vs M0; M1, M2, M4, C4 vs C1; M2 vs M4; C1p vs C1d. Endpoints: close_within_128/256.
Output: per-run q (BH within that run and endpoint, as reported originally) and a global q (BH over everything).
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd


def signflip_p(d, reps=20000, seed=0):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 5 or np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    s = rng.choice([-1.0, 1.0], size=(reps, len(d)))
    null = np.abs((s * d).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (reps + 1))


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


CONTRASTS = [(c, "M0") for c in ("M1", "M1i", "M2", "M4", "NC", "C1", "C1d", "C1p", "C2", "C3", "C4", "C5")] + \
            [(c, "C1") for c in ("M1", "M2", "M4", "C4")] + [("M2", "M4"), ("C1p", "C1d"), ("M4", "C1d"), ("M2", "C1p")]


def main():
    rows = []
    for f in sorted(glob.glob("results/interventions/rescue_matrix_v3_*.jsonl")):
        df = pd.DataFrame([json.loads(l) for l in open(f)])
        for tag, s in df.groupby("layers"):
            for ep in ("close_within_128", "close_within_256"):
                if ep not in s:
                    continue
                piv = s.pivot_table(index="pair_id", columns="condition", values=ep, aggfunc="mean")
                for a, b in CONTRASTS:
                    if a in piv and b in piv:
                        d = (piv[a] - piv[b]).dropna()
                        if len(d) < 5:
                            continue
                        rows.append({"file": Path(f).stem.replace("rescue_matrix_v3_", ""), "layers": tag, "endpoint": ep,
                                     "contrast": f"{a}-{b}", "n": len(d), "mean_a": piv[a].mean(), "mean_b": piv[b].mean(),
                                     "diff": d.mean(), "p": signflip_p(d.to_numpy())})
    r = pd.DataFrame(rows)
    r["q_run"] = r.groupby(["file", "layers", "endpoint"]).p.transform(lambda p: bh(p.to_numpy()))
    r["q_global"] = bh(r.p.to_numpy())
    r.to_csv("results/interventions/global_fdr_v3.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
    print(f"{len(r)} contrasts in {r.file.nunique()} files; significant q_run<.05: {(r.q_run < .05).sum()}, q_global<.05: {(r.q_global < .05).sum()}")
    key = r[r.contrast.isin(["M1-C1", "M2-C1", "C4-C1", "M4-C1", "M2-M4", "C1p-C1d", "M4-C1d", "M2-C1p"]) & (r.endpoint == "close_within_256")]
    print(key[["file", "layers", "contrast", "n", "mean_a", "mean_b", "diff", "p", "q_run", "q_global"]].round(3).to_string(index=False))
    lost = r[(r.q_run < .05) & (r.q_global >= .05)]
    print(f"\ncontrasts significant per run but not globally: {len(lost)}")
    print(lost[["file", "layers", "endpoint", "contrast", "n", "diff", "q_run", "q_global"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
