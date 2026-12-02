#!/usr/bin/env python
from __future__ import annotations
"""Direct endogenous termination gate extraction (KNS causal-reassessment §4.1).

At every prefix checkpoint, ONE teacher-forced forward (no generation) reads the native
`</think>` special-token logit — the model's instantaneous propensity to close thinking:

  g_t     = z_t(</think>)
  g_rel   = z_t(</think>) - logsumexp(z_t[all tokens except </think>])
  rank    = vocab rank of </think> at t ; prob = softmax probability

Joins with the prefix atlas on (problem_id, seed, checkpoint) -> q_t/g_t panel.
Cost: one forward per checkpoint (same as activation extraction; ~minutes for 6-7k points).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import read_jsonl, write_sidecar_metadata


def close_think_id(tok, text="</think>"):
    ids = tok.encode(text, add_special_tokens=False)
    assert len(ids) == 1, f"{text!r} is not a single token: {ids}"
    return int(ids[0])


@torch.inference_mode()
def gate_stats(model, input_ids, ct_id, device):
    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    out = model(input_ids=x, use_cache=False, return_dict=True)
    z = out.logits[0, -1, :].float()
    order = torch.argsort(z, descending=True)
    rank = int((order == ct_id).nonzero()[0, 0].item())
    z_ct = float(z[ct_id].item())
    z_other = torch.cat([z[:ct_id], z[ct_id + 1:]])
    g_rel = z_ct - float(torch.logsumexp(z_other, dim=0).item())
    prob = float(torch.softmax(z, dim=-1)[ct_id].item())
    return z_ct, g_rel, rank, prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--prefix-atlas", required=True)
    ap.add_argument("--out", default="results/behavioral/termination_gate.csv")
    ap.add_argument("--gate-token", default="</think>",
                    help="string whose single token logit is the gate (use '<|endoftext|>' for base models)")
    ap.add_argument("--atlas-cue", default="native", help="which prefix-atlas cue rows to use")
    args = ap.parse_args()

    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    ct_id = close_think_id(tok, args.gate_token)
    print(f"gate token {args.gate_token!r} id = {ct_id}")

    trs = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(args.trajectories)}
    atlas = pd.DataFrame(read_jsonl(args.prefix_atlas))
    if "cue" in atlas.columns:
        atlas = atlas[atlas["cue"] == args.atlas_cue]
    atlas = atlas.sort_values(["problem_id", "seed", "checkpoint"])

    rows = []
    for r in atlas.itertuples():
        key = (r.problem_id, int(r.seed))
        t = trs.get(key)
        if t is None:
            continue
        cp = int(r.checkpoint)
        input_ids = t["prompt_token_ids"] + t["output_token_ids"][:cp]
        z, g_rel, rank, prob = gate_stats(model, input_ids, ct_id, loaded.device)
        rows.append({
            "problem_id": r.problem_id, "seed": int(r.seed), "checkpoint": cp,
            "q_mean": float(r.q_mean), "reasoning_tokens": int(t["reasoning_end"]),
            "final_correct": bool(t["is_correct"]), "is_truncated": bool(t.get("is_truncated", False)),
            "g_logit": z, "g_rel": g_rel, "g_rank": rank, "g_prob": prob,
        })
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    write_sidecar_metadata(out, experiment=cfg.experiment, model_id=cfg.model.model_id,
                           close_think_id=ct_id, gate_token=args.gate_token, atlas_cue=args.atlas_cue, n_points=len(df))
    print(f"gate stats for {len(df)} checkpoints -> {out}")
    print(df[["g_logit", "g_rel", "g_prob"]].describe().round(3).to_string())

if __name__ == "__main__":
    main()
