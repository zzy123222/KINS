#!/usr/bin/env python
from __future__ import annotations
"""Matched donor-recipient pair builder v2 (KNS interpretation report §6.1, §17).

Upgrades over 20_build_rescue_pairs:
  - relative-shortening criterion (>=30%) OR absolute (>=256 tokens);
  - recipient patch position audited AGAINST the recipient's first explicit
    candidate-answer marker (boxed / final answer / therefore) — patch must occur
    strictly before it to limit answer leakage;
  - emits a pairing audit table (gap, rel_shortening, answer boundary position,
    patch_before_answer flag) for the human audit required by the plan;
  - requires BOTH donor and recipient to have t_s (event-aligned anchors) and both
    trajectories correct; donor activation path kept for static-mode compatibility.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.utils import read_jsonl, write_jsonl
from llm_mech.behavior import add_sufficiency_onset
from llm_mech.generation import find_subsequence

MARKERS = ["\\boxed{", "final answer", "Final Answer", "Therefore,"]


def first_answer_marker(tok, output_ids, reasoning_end):
    best = None
    for text in MARKERS:
        ids = tok.encode(text, add_special_tokens=False)
        idx = find_subsequence(output_ids[: int(reasoning_end)], ids)
        if idx is not None and (best is None or idx < best):
            best = idx
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--prefix-atlas", required=True)
    ap.add_argument("--activation-index", required=True)
    ap.add_argument("--min-abs-gap", type=int, default=256)
    ap.add_argument("--min-rel-shortening", type=float, default=0.30)
    ap.add_argument("--max-pairs", type=int, default=60)
    ap.add_argument("--allow-donor-stop-anchor", action="store_true",
                    help="fallback donor anchor at its natural stop window (t_stop-64) when the "
                         "donor has no t_s; commitment state at natural stopping")
    ap.add_argument("--out", default="results/interventions/pairs_v1.jsonl")
    ap.add_argument("--audit-out", default="results/interventions/pairs_v1_audit.csv")
    args = ap.parse_args()

    from llm_mech.config import load_config
    from llm_mech.modeling import load_model_and_tokenizer
    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    tok = loaded.tokenizer

    trajs = read_jsonl(args.trajectories)
    atlas = pd.DataFrame(read_jsonl(args.prefix_atlas))
    ts = add_sufficiency_onset(atlas, cfg.prefix.suff_threshold, cfg.prefix.stability_points)
    ts_map = {(r.problem_id, r.seed): (None if pd.isna(r.t_s) else int(r.t_s)) for r in ts.itertuples()}
    idx = pd.read_parquet(args.activation_index)

    def nearest_act_path(pid, seed, checkpoint):
        g = idx[(idx.problem_id == pid) & (idx.seed.astype(int) == int(seed))]
        if g.empty:
            return None, None
        g = g.assign(dist=(g.checkpoint.astype(int) - int(checkpoint)).abs())
        r = g.sort_values("dist").iloc[0]
        return str(r.activation_path), int(r.checkpoint)

    by_pid = {}
    for t in trajs:
        if t.get("is_truncated") or not t.get("is_correct"):
            continue
        key = (t["problem_id"], int(t["seed"]))
        if ts_map.get(key) is None and not args.allow_donor_stop_anchor:
            continue
        by_pid.setdefault(t["problem_id"], []).append(t)

    rows = []
    for pid, group in by_pid.items():
        if len(group) < 2:
            continue
        group = sorted(group, key=lambda t: t["reasoning_tokens"])
        donor = group[0]
        d_ts = ts_map[(donor["problem_id"], int(donor["seed"]))]
        if d_ts is None:

            d_ts = max(int(donor["reasoning_end"]) - 64, 0)
            if int(donor["reasoning_end"]) - 64 < 0:
                continue
        for recip in group[1:]:
            gap = int(recip["reasoning_tokens"]) - int(donor["reasoning_tokens"])
            rel = gap / max(int(recip["reasoning_tokens"]), 1)
            if not (gap >= args.min_abs_gap or rel >= args.min_rel_shortening):
                continue
            r_ts = ts_map[(recip["problem_id"], int(recip["seed"]))]
            if r_ts is None:
                continue
            d_act, d_ckpt = nearest_act_path(pid, donor["seed"], d_ts)
            if d_act is None:
                continue
            ans_pos = first_answer_marker(tok, recip["output_token_ids"], recip["reasoning_end"])
            patch_before_answer = (ans_pos is None) or (r_ts < ans_pos)
            rows.append({
                "pair_id": f"{pid}__d{donor['seed']}r{recip['seed']}",
                "recipient_problem_id": pid, "recipient_seed": int(recip["seed"]),
                "donor_problem_id": pid, "donor_seed": int(donor["seed"]),
                "donor_activation_path": d_act, "donor_checkpoint": int(d_ckpt),
                "donor_t_s": int(d_ts), "recipient_t_s": int(r_ts), "patch_step": int(r_ts),
                "donor_len": int(donor["reasoning_tokens"]),
                "recipient_len": int(recip["reasoning_tokens"]),
                "gap_tokens": gap, "rel_shortening": round(rel, 3),
                "recipient_answer_marker_pos": ans_pos,
                "patch_before_answer": bool(patch_before_answer),
            })
    rows.sort(key=lambda r: -r["rel_shortening"])
    rows = rows[: args.max_pairs]
    write_jsonl(rows, args.out)
    pd.DataFrame(rows).to_csv(args.audit_out, index=False)
    n_ok = sum(1 for r in rows if r["patch_before_answer"])
    print(f"pairs: {len(rows)} (cap {args.max_pairs}) | patch strictly before answer: {n_ok}/{len(rows)}")
    if rows:
        print(f"rel_shortening: median {np.median([r['rel_shortening'] for r in rows]):.2f} | "
              f"gap median {int(np.median([r['gap_tokens'] for r in rows]))} tokens")
    print(f"-> {args.out} / {args.audit_out}")

if __name__ == "__main__":
    main()
