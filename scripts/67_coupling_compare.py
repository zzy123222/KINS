#!/usr/bin/env python
from __future__ import annotations
"""Paper 3: coupling of sufficiency q (same nl cue) to the model's own stop logit, base (EOS) vs distill (</think>).

Specification follows the revised Paper 1 analysis: prompt-end checkpoint removed, absolute position (per 1000
tokens), optional removal of the last N tokens before the natural end, centred variables, problem-clustered SEs,
and a trajectory fixed-effects (within) variant. Rows are completed (non-truncated) trajectories.
"""
import argparse

import numpy as np
import pandas as pd
import statsmodels.api as sm


def fit(d, within=False):
    d = d.dropna(subset=["q_mean", "g_rel"]).copy()
    if len(d) < 50 or d.problem_id.nunique() < 15:
        return None
    d["pos"] = d.checkpoint / 1000.0
    d["qc"], d["pc"] = d.q_mean - d.q_mean.mean(), d.pos - d.pos.mean()
    d["qxp"] = d.qc * d.pc
    X = d[["qc", "pc", "qxp"]].copy()
    y = d.g_rel.astype(float)
    if within:
        key = d.problem_id.astype(str) + "_" + d.seed.astype(str)
        X = X - X.groupby(key).transform("mean")
        y = y - y.groupby(key).transform("mean")
    else:
        X = sm.add_constant(X)
    res = sm.OLS(y, X.astype(float)).fit(cov_type="cluster", cov_kwds={"groups": d.problem_id.astype(str)})
    return {"n": len(d), "n_traj": int(d.groupby(["problem_id", "seed"]).ngroups), "n_problems": int(d.problem_id.nunique()),
            "q_main": res.params["qc"], "q_main_p": res.pvalues["qc"], "pos_main": res.params["pc"],
            "interaction": res.params["qxp"], "interaction_se": res.bse["qxp"], "interaction_p": res.pvalues["qxp"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-gate", default="results/behavioral/base_confirmB_nl_gate.csv")
    ap.add_argument("--distill-gate", default="results/behavioral/distill_confirmB_nl_gate.csv")
    ap.add_argument("--out", default="results/behavioral/paper3_coupling.csv")
    args = ap.parse_args()
    rows = []
    prof = []
    for name, path in (("base_EOS", args.base_gate), ("distill_think", args.distill_gate)):
        g = pd.read_csv(path)
        g = g[~g.is_truncated].copy()
        g["to_end"] = g.reasoning_tokens - g.checkpoint
        g["prog"] = (g.checkpoint / g.reasoning_tokens.clip(lower=1)).clip(upper=1)
        g["band"] = pd.cut(g.prog, [-0.01, 0.0, 0.2, 0.4, 0.6, 0.8, 1.01], labels=["ck0", "0-.2", ".2-.4", ".4-.6", ".6-.8", ".8-1"])
        for b, s in g.groupby("band", observed=True):
            prof.append({"model": name, "band": b, "n": len(s), "g_rel_mean": s.g_rel.mean(), "q_mean": s.q_mean.mean()})
        nz = g[g.checkpoint > 0]
        for label, d, w in (("no_ck0", nz, False), ("no_ck0_cut128", nz[nz.to_end > 128], False),
                            ("no_ck0_cut128_within", nz[nz.to_end > 128], True)):
            r = fit(d, w)
            if r:
                rows.append({"model": name, "spec": label, **r})
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(res.round(4).to_string(index=False))
    print(pd.DataFrame(prof).round(2).to_string(index=False))
    res.to_csv(args.out, index=False)
    pd.DataFrame(prof).to_csv(args.out.replace(".csv", "_profile.csv"), index=False)


if __name__ == "__main__":
    main()
