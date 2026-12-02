#!/usr/bin/env python
from __future__ import annotations
"""C2 same-problem LONG-donor pairs (KNS causal-reassessment 5.2 / script plan 45).

For each recipient in an existing pair file, find a THIRD correct completed trajectory
of the same problem whose length is within +/-25% of the recipient (content-matched,
non-committing control donor). Donor anchor follows the same unified rule as M1
(donor t_s if available, else stop-64 fallback). Emits a pair file whose donor_*
fields point at the third trajectory, for use with 46 --conditions C2.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.utils import read_jsonl, write_jsonl
from llm_mech.behavior import add_sufficiency_onset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--prefix-atlas", required=True)
    ap.add_argument("--activation-index", required=True)
    ap.add_argument("--pairs", required=True, help="base pair file (provides recipients)")
    ap.add_argument("--len-tol", type=float, default=0.25)
    ap.add_argument("--out", default="results/interventions/pairs_c2.jsonl")
    args = ap.parse_args()

    from llm_mech.config import load_config
    cfg = load_config(args.config)
    trajs = read_jsonl(args.trajectories)
    atlas = pd.DataFrame(read_jsonl(args.prefix_atlas))
    ts = add_sufficiency_onset(atlas, cfg.prefix.suff_threshold, cfg.prefix.stability_points)
    ts_map = {(r.problem_id, r.seed): (None if pd.isna(r.t_s) else int(r.t_s)) for r in ts.itertuples()}
    idx = pd.read_parquet(args.activation_index)

    def nearest_act(pid, seed, cp):
        g = idx[(idx.problem_id == pid) & (idx.seed.astype(int) == int(seed))]
        if g.empty:
            return None, None
        g = g.assign(dist=(g.checkpoint.astype(int) - int(cp)).abs())
        r = g.sort_values("dist").iloc[0]
        return str(r.activation_path), int(r.checkpoint)

    by_pid = {}
    for t in trajs:
        if t.get("is_truncated") or not t.get("is_correct"):
            continue
        by_pid.setdefault(t["problem_id"], []).append(t)

    rows, skipped = [], 0
    for p in read_jsonl(args.pairs):
        cands = [t for t in by_pid.get(p["recipient_problem_id"], [])
                 if t["seed"] not in (p["recipient_seed"], p["donor_seed"])
                 and abs(t["reasoning_tokens"] - p["recipient_len"]) / max(p["recipient_len"], 1) <= args.len_tol]
        if not cands:
            skipped += 1
            continue
        third = cands[0]
        key = (third["problem_id"], int(third["seed"]))
        anchor = ts_map.get(key)
        if anchor is None:
            anchor = max(int(third["reasoning_end"]) - 64, 0)
        act, ckpt = nearest_act(third["problem_id"], third["seed"], anchor)
        rows.append({**p,
                     "pair_id": p["pair_id"] + "__C2",
                     "donor_problem_id": third["problem_id"], "donor_seed": int(third["seed"]),
                     "donor_activation_path": act or "", "donor_checkpoint": int(ckpt if ckpt is not None else anchor),
                     "donor_len": int(third["reasoning_tokens"]),
                     "c2_of": p["pair_id"], "note": "third same-problem long-correct trajectory"})
    write_jsonl(rows, args.out)
    print(f"C2 pairs: {len(rows)} (skipped {skipped}: no eligible third trajectory) -> {args.out}")

if __name__ == "__main__":
    main()
