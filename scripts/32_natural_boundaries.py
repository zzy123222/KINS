#!/usr/bin/env python
from __future__ import annotations
"""Natural candidate-answer boundaries vs forced-stop t_s (KNS report §5.4).

Auxiliary analysis — NOT a third cue definition. Question it answers: does the
forced-stop measurement of sufficiency onset coincide with the moment the model itself
produces an explicit candidate answer (boxed / final answer / therefore-conclusion markers)
in the natural trace? High agreement strengthens the interpretation of q_t.

Method: locate marker token positions in the natural reasoning (token-level subsequence
search, no string offsets), take the FIRST candidate-answer marker as the natural boundary
t_nat; compare with t_s from the atlas (paired stats + Spearman + agreement within +/-w).
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, binomtest

from llm_mech.utils import read_jsonl
from llm_mech.generation import find_subsequence
from llm_mech.behavior import add_sufficiency_onset

MARKERS = {
    "boxed": "\\boxed{",
    "final_answer_1": "final answer",
    "final_answer_2": "Final Answer",
    "therefore": "Therefore,",
}


def first_marker_position(tok, output_ids, reasoning_end):
    best = None
    for name, text in MARKERS.items():
        ids = tok.encode(text, add_special_tokens=False)
        idx = find_subsequence(output_ids[: int(reasoning_end)], ids)
        if idx is not None and (best is None or idx < best[0]):
            best = (idx, name)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--prefix-atlas", required=True)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--window", type=int, default=64, help="agreement window in tokens")
    ap.add_argument("--out", default="results/behavioral/natural_boundaries.csv")
    args = ap.parse_args()

    from llm_mech.config import load_config
    from llm_mech.modeling import load_model_and_tokenizer
    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    tok = loaded.tokenizer

    trajs = read_jsonl(args.trajectories)
    atlas = pd.DataFrame(read_jsonl(args.prefix_atlas))
    ts = add_sufficiency_onset(atlas, args.threshold, 2).set_index(["problem_id", "seed"])

    rows = []
    for t in trajs:
        key = (t["problem_id"], int(t["seed"]))
        if key not in ts.index or pd.isna(ts.loc[key, "t_s"]):
            continue
        hit = first_marker_position(tok, t["output_token_ids"], t["reasoning_end"])
        if hit is None:
            continue
        t_nat, marker = hit
        rows.append({
            "problem_id": t["problem_id"], "seed": int(t["seed"]),
            "t_s": int(ts.loc[key, "t_s"]), "t_nat": int(t_nat), "marker": marker,
            "t_nat_minus_ts": int(t_nat - int(ts.loc[key, "t_s"])),
            "is_correct": bool(t.get("is_correct", False)),
        })

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    if df.empty:
        print("no comparable trajectories"); return
    d = df["t_nat_minus_ts"].to_numpy(float)
    agree = float((np.abs(d) <= args.window).mean())
    rho = float(spearmanr(df["t_s"], df["t_nat"]).statistic) if len(df) > 2 else float("nan")
    n_pos, n_neg = int((d > 0).sum()), int((d < 0).sum())
    bias_p = float(binomtest(min(n_pos, n_neg), n_pos + n_neg, 0.5).pvalue) if (n_pos + n_neg) else float("nan")
    print(f"n={len(df)} | agreement within +-{args.window} tokens: {agree:.2f}")
    print(f"median(t_nat - t_s) = {float(np.median(d)):.0f} tokens | Spearman rho = {rho:.3f}")
    print(f"direction (nat later than ts: {n_pos}, earlier: {n_neg}, sign p={bias_p:.3f})")
    print("interpretation: high agreement => forced-stop sufficiency aligns with the model "
          "producing its own candidate answer; systematic t_nat >> t_s => forced-stop reads "
          "out latent sufficiency BEFORE the model commits it to text (stronger claim).")

if __name__ == "__main__":
    main()
