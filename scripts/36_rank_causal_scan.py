#!/usr/bin/env python
from __future__ import annotations
"""Rank-causal-effect scan (KNS interpretation §7.2-7.3): the mechanism-dimension curve.

For each held-out (val-split) matched pair, patch the recipient at its t_s with the
donor-recipient difference PROJECTED onto the top-k left singular vectors of the
commitment subspace (C_k), for k in the grid; random k-dim subspaces are the null.

  delta_k(s) = P_Ck ( h_D(s-step) - h_R(s-step) );   h'(s) = h(s) + alpha * delta_k(s)

The headline figure is causal effect vs rank: if k=1 is inert, mid-k recovers much of
the full-state effect and random k-dim subspaces are inert, stopping control is a
LOW-RANK BUT MULTI-DIMENSIONAL distributed commitment subspace.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.activations import cache_donor_window
from llm_mech.interventions import Intervention, RuntimeState, intervention_hooks
from llm_mech.generation import generate_manual, infer_reasoning_end
from llm_mech.verifier import verify_answer
from llm_mech.utils import read_jsonl, append_jsonl, write_sidecar_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--subspace", required=True, help="npz from 35_build_commitment_subspace.py")
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--ranks", default="1,2,4,8,16,32")
    ap.add_argument("--random-controls", type=int, default=2, help="random k-dim subspaces (k=4 and k=16)")
    ap.add_argument("--split", choices=["val", "train", "all"], default="val")
    ap.add_argument("--out", default="results/interventions/rank_scan.jsonl")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    trs = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(args.trajectories)}
    pairs = read_jsonl(args.pairs)
    sub = np.load(args.subspace)
    Vt = sub["basis"].astype(np.float64)
    splits = pd.read_csv(Path(args.subspace).with_suffix(".pairs.csv"))
    split_of = dict(zip(splits["pair_id"], splits["split"]))
    if args.split != "all":
        pairs = [p for p in pairs if split_of.get(p["pair_id"]) == args.split]
    ranks = [int(x) for x in args.ranks.split(",")]
    ranks = [k for k in ranks if k <= Vt.shape[0]]
    rng = np.random.default_rng(23)

    random_bases = {}
    for k in ({4, 16} & set(ranks)):
        Q, _ = np.linalg.qr(rng.normal(size=(Vt.shape[1], k)))
        random_bases[f"rand{k}"] = Q

    done = set()
    if args.resume and Path(args.out).exists():
        for r in read_jsonl(args.out):
            done.add((r["pair_id"], r["condition"]))

    def run_one(recip, mk_iv, tag):
        state = RuntimeState(0)
        iv = mk_iv()
        def cb(s): state.step = s
        with intervention_hooks(model, [iv], state):
            res = generate_manual(model, tok, recip["prompt_token_ids"], seed=int(recip["seed"]),
                                  temperature=cfg.generation.temperature, top_p=cfg.generation.top_p,
                                  top_k=cfg.generation.top_k, min_p=cfg.generation.min_p,
                                  max_new_tokens=cfg.generation.max_new_tokens,
                                  do_sample=cfg.generation.do_sample, step_callback=cb)
        ok, _ = verify_answer(res.text, recip["gold"], recip["answer_type"])
        append_jsonl({"pair_id": pair["pair_id"], "condition": tag, "rank": tag.split("k")[-1] if tag.startswith("rank") else None,
                      "recipient_len": pair["recipient_len"], "layer": args.layer, "alpha": args.alpha,
                      "reasoning_tokens": infer_reasoning_end(tok, res.output_ids),
                      "is_correct": bool(ok)}, args.out)

    for pair in pairs:
        recip = trs[(pair["recipient_problem_id"], int(pair["recipient_seed"]))]
        donor_tr = trs[(pair["donor_problem_id"], int(pair["donor_seed"]))]
        step = int(pair["patch_step"])
        d_cache = cache_donor_window(model, donor_tr["prompt_token_ids"], donor_tr["output_token_ids"],
                                     int(pair["donor_checkpoint"]), args.layer, args.width)
        r_cache = cache_donor_window(model, recip["prompt_token_ids"], recip["output_token_ids"],
                                     step, args.layer, args.width)
        if not d_cache or not r_cache:
            continue

        def make_delta(P, _d=d_cache, _r=r_cache):
            def delta(s):
                rel = s - step
                dv, rv = _d.get(rel), _r.get(rel)
                if dv is None or rv is None:
                    return None
                return (P @ (P.T @ (dv - rv))).astype(np.float32)
            return delta

        def mk(P):
            return lambda: Intervention(layer=args.layer, kind="add", alpha=args.alpha,
                                        patch_fn=make_delta(P),
                                        start_step=max(0, step - args.width), end_step=step + args.width)

        for k in ranks:
            tag = f"rankk{k}"
            if (pair["pair_id"], tag) not in done:
                run_one(recip, mk(Vt[:k].T), tag)
        for tag, Q in random_bases.items():
            if (pair["pair_id"], tag) not in done:
                run_one(recip, mk(Q), tag)

    write_sidecar_metadata(args.out, experiment=cfg.experiment, model_id=cfg.model.model_id,
                           layer=args.layer, alpha=args.alpha, ranks=ranks,
                           n_pairs=len(pairs), split=args.split)
    print(f"Done -> {args.out}")

if __name__ == "__main__":
    main()
