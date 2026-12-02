#!/usr/bin/env python
from __future__ import annotations
"""Low-rank Commitment Subspace from paired state differences (KNS interpretation §7).

For each matched pair, take donor and recipient window activations at layer l
(event-aligned: donor at its commitment anchor, recipient at its t_s), form the paired
difference dH, stack train-split pairs into D, and factor D = U S V^T. The candidate
commitment subspace C_k = span(V_1..V_k). Rank for causal use is chosen LATER by
held-out patch effect (script 36), not by explained variance — both are saved here.

Representations of the window (§7.1):
  mean   : mean over window positions (primary, cheapest)
  concat : concatenation over time positions (tests temporal structure)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.activations import cache_donor_window
from llm_mech.utils import read_jsonl, write_sidecar_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--representation", choices=["mean", "concat"], default="mean")
    ap.add_argument("--val-fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", default="artifacts/commitment_subspace_L13.npz")
    args = ap.parse_args()

    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model = loaded.model
    trs = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(args.trajectories)}
    pairs = read_jsonl(args.pairs)


    problems = sorted({p["recipient_problem_id"] for p in pairs})
    rng = np.random.default_rng(args.seed)
    val_pids = set(rng.choice(problems, size=max(1, int(len(problems) * args.val_fraction)), replace=False).tolist())

    def window_vec(traj, anchor):
        cache = cache_donor_window(model, traj["prompt_token_ids"], traj["output_token_ids"],
                                   anchor, args.layer, args.width)
        vecs = [cache[k] for k in sorted(cache)]
        if not vecs:
            return None
        if args.representation == "mean":
            return np.mean(vecs, axis=0)
        return np.concatenate(vecs, axis=0)

    rows, D_train, D_val = [], [], []
    for p in pairs:
        donor_tr = trs[(p["donor_problem_id"], int(p["donor_seed"]))]
        recip_tr = trs[(p["recipient_problem_id"], int(p["recipient_seed"]))]
        h_d = window_vec(donor_tr, int(p["donor_checkpoint"]))
        h_r = window_vec(recip_tr, int(p["patch_step"]))
        if h_d is None or h_r is None:
            continue
        dh = h_d - h_r
        split = "val" if p["recipient_problem_id"] in val_pids else "train"
        (D_train if split == "train" else D_val).append(dh)
        rows.append({"pair_id": p["pair_id"], "split": split})

    D_train = np.asarray(D_train, dtype=np.float64)
    D_val = np.asarray(D_val, dtype=np.float64) if D_val else np.zeros((0, D_train.shape[1]))
    Dc = D_train - D_train.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Dc, full_matrices=False)
    explained = (S ** 2) / np.sum(S ** 2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        basis=Vt.astype(np.float32),
        singular_values=S.astype(np.float32),
        explained_variance_ratio=explained.astype(np.float32),
        D_mean=D_train.mean(axis=0).astype(np.float32),
        n_train=len(D_train), n_val=len(D_val),
        representation=args.representation, layer=args.layer, width=args.width,
    )
    pd.DataFrame(rows).to_csv(out.with_suffix(".pairs.csv"), index=False)
    write_sidecar_metadata(out, experiment=cfg.experiment, model_id=cfg.model.model_id,
                           layer=args.layer, width=args.width,
                           representation=args.representation,
                           n_train=len(D_train), n_val=len(D_val))
    print(f"pairs used: train={len(D_train)} val={len(D_val)} | dim={D_train.shape[1]} "
          f"| top-8 explained var: {np.round(np.cumsum(explained)[:8], 3).tolist()}")
    print(f"-> {out}")

if __name__ == "__main__":
    main()
