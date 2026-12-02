#!/usr/bin/env python
from __future__ import annotations
"""Dense gate sampling around harmful-verification drop events (Paper 2 refinement).

For each C2W event (and matched W2C controls), sample g_rel at step-16 resolution in
[t_drop-256, t_drop+256] to time the gate peak relative to the answer-quality drop:
is the gate actively PUSHED DOWN at t_drop (peak before, fall after), or merely stalled?
Also records matched W2C at the same relative grid for the control curve.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import read_jsonl
from llm_mech.behavior import classify_transition


@torch.inference_mode()
def g_rel_at(model, tok, input_ids, ct_id, device):
    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    z = model(input_ids=x, use_cache=False, return_dict=True).logits[0, -1, :].float()
    z_other = torch.cat([z[:ct_id], z[ct_id + 1:]])
    return float(z[ct_id].item() - torch.logsumexp(z_other, dim=0).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--prefix-atlas", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--step", type=int, default=16)
    ap.add_argument("--max-events", type=int, default=60)
    ap.add_argument("--out", default="results/behavioral/paper2_dense_gate.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    ct_ids = tok.encode("</think>", add_special_tokens=False)
    ct_id = ct_ids[0]

    trajs = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(args.trajectories)}
    atlas = pd.DataFrame(read_jsonl(args.prefix_atlas))
    cls = pd.read_csv(args.classes)

    c2w = cls[cls.transition == "C2W"].dropna(subset=["t_drop"]).head(args.max_events)

    w2c_pool = cls[cls.transition == "W2C"].dropna(subset=["t_high"])
    picks = []
    used = set()
    for r in c2w.itertuples():
        same = w2c_pool[(w2c_pool.problem_id == r.problem_id) & (~w2c_pool.seed.isin(used))]
        if len(same):
            m = same.iloc[0]
        else:
            m = w2c_pool[~w2c_pool.seed.isin(used)].iloc[0] if len(w2c_pool[~w2c_pool.seed.isin(used)]) else None
        if m is None:
            continue
        used.add(m.seed)
        picks.append((m.problem_id, m.seed, int(m.t_high)))
    rows = []
    events = [("C2W", r.problem_id, r.seed, int(r.t_drop)) for r in c2w.itertuples()]
    events += [("W2C", p, s, th) for p, s, th in picks]
    for tag, pid, seed, anchor in events:
        t = trajs.get((pid, seed))
        if t is None or t.get("is_truncated"):
            continue
        L = int(t["reasoning_end"])
        for rel in range(-args.window, args.window + 1, args.step):
            pos = anchor + rel
            if pos < 8 or pos > L:
                continue
            ids = t["prompt_token_ids"] + t["output_token_ids"][:pos]
            g = g_rel_at(model, tok, ids, ct_id, loaded.device)
            rows.append({"tag": tag, "problem_id": pid, "seed": seed, "rel": rel, "g_rel": g})
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    for tag, gg in df.groupby("tag"):
        cur = gg.groupby("rel").g_rel.mean()
        peak_rel = int(cur.idxmax())
        print(f"{tag}: n_traj={gg.groupby(['problem_id','seed']).ngroup()} | mean-curve peak at rel={peak_rel:+d} "
              f"(g={cur.max():.1f}) | mean at rel=0: {cur.get(0, float('nan')):.1f} | at +window: {cur.iloc[-1]:.1f}")

    for tag, gg in df.groupby("tag"):
        frac = []
        for (pid, seed), g2 in gg.groupby(["problem_id", "seed"]):
            c = g2.set_index("rel").g_rel
            if 0 in c.index and len(c) >= 5:
                pre = c[c.index < 0]
                post = c[c.index > 0]
                if len(pre) and len(post):
                    frac.append(bool(pre.max() > post.mean() + 2.0 and pre.max() > c[0] + 2.0))
        print(f"{tag}: pre-peak-then-fall fraction = {np.mean(frac):.3f} (n={len(frac)})")

if __name__ == "__main__":
    main()
