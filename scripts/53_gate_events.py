#!/usr/bin/env python
from __future__ import annotations
"""Paper-2 first mechanism look (exploratory): gate dynamics on verification events.

Question (from the frozen framework): in harmful verification (C->W), does the native
gate rise around sufficiency onset and then get SUPPRESSED before the wrong turn,
relative to beneficial verification (W->C)?

Method: align each event trajectory's g_rel(t) checkpoints at its t_s; compare
mean aligned curves C2W vs W2C over a delta grid; report the gate-rise-then-drop
signature: fraction of C2W trajectories where g_rel increased by >= margin above its
t_s value at some checkpoint before t_stop and then fell back below before the end.
Permutation p for the curve difference at each delta (problem-level).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.utils import read_jsonl
from llm_mech.behavior import add_sufficiency_onset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True)
    ap.add_argument("--prefix-atlas", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--deltas", default="-64,0,64,128,256,512,1024")
    ap.add_argument("--rise-margin", type=float, default=2.0)
    ap.add_argument("--out", default="results/behavioral/paper2_gate_events.csv")
    args = ap.parse_args()

    gate = pd.read_csv(args.gate)
    gate = gate[~gate.is_truncated & gate.final_correct | True]
    atlas = pd.DataFrame(read_jsonl(args.prefix_atlas))
    ts = add_sufficiency_onset(atlas)
    ts_map = {(r.problem_id, r.seed): (None if pd.isna(r.t_s) else int(r.t_s)) for r in ts.itertuples()}
    cls = pd.read_csv(args.classes)
    cls_map = {(r.problem_id, r.seed): r.transition for r in cls.itertuples()}

    gate["cls"] = [cls_map.get((r.problem_id, r.seed)) for r in gate.itertuples()]
    gate["t_s"] = [ts_map.get((r.problem_id, r.seed)) for r in gate.itertuples()]
    g = gate.dropna(subset=["t_s", "cls"])
    g = g[g.cls.isin(["C2W", "W2C"])]

    deltas = [int(d) for d in args.deltas.split(",")]
    curves = {"C2W": [], "W2C": []}
    rise_drop = {"C2W": [], "W2C": []}
    for (pid, seed), gg in g.groupby(["problem_id", "seed"]):
        gg = gg.sort_values("checkpoint")
        t_s = int(gg.t_s.iloc[0])
        ck = gg.checkpoint.to_numpy()
        gr = gg.g_rel.to_numpy()
        base = float(np.interp(t_s, ck, gr))
        row = []
        for d in deltas:
            row.append(float(np.interp(t_s + d, ck, gr)) - base)
        curves[gg.cls.iloc[0]].append(row)
        after = gr[ck >= t_s]
        if len(after) >= 3:
            peak = float(np.max(after))
            end = float(after[-1])
            rise_drop[gg.cls.iloc[0]].append(bool(peak - base >= args.rise_margin and end < peak - args.rise_margin))
        else:
            rise_drop[gg.cls.iloc[0]].append(False)

    out_rows = []
    rng = np.random.default_rng(7)
    a = np.asarray(curves["C2W"], dtype=float)
    b = np.asarray(curves["W2C"], dtype=float)
    for j, d in enumerate(deltas):
        diff = float(np.mean(a[:, j]) - np.mean(b[:, j]))
        pool = np.concatenate([a[:, j], b[:, j]])
        na = len(a)
        perms = [float(np.mean(rng.permutation(pool)[:na]) - np.mean(rng.permutation(pool)[na:]))
                 for _ in range(500)]
        p = float(np.mean(np.array(perms) >= diff)) if diff > 0 else float(np.mean(np.array(perms) <= diff))
        out_rows.append({"delta": d, "n_C2W": na, "n_W2C": len(b),
                         "mean_dg_C2W": float(np.mean(a[:, j])), "mean_dg_W2C": float(np.mean(b[:, j])),
                         "diff": diff, "perm_p": p})
    df = pd.DataFrame(out_rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.round(3).to_string(index=False))
    for k, v in rise_drop.items():
        print(f"rise-then-drop fraction {k}: {np.mean(v):.3f} (n={len(v)})")

if __name__ == "__main__":
    main()
