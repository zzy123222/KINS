#!/usr/bin/env python
from __future__ import annotations
"""Rescue control matrix (KNS interpretation §6, §17): one script, one set of recipients,
every condition paired on the SAME recipient.

  M0  no patch (same engine, same seed)          — baseline
  M1  matched short-correct donor, window patch  — main intervention
  C1  random donor (different problem, length-matched within 20%), window patch
  C2  same-problem LONG donor (non-commit) window patch — skipped if no candidate
  C3  off-window patch: same donor, temporal alignment shifted -384 steps
  C4  static vector: window-mean donor vector repeated over the window
  C5  M1 with answer-residualized donor cache (requires --answer-basis)

Output rows carry (pair_id, condition) and resume is keyed on it.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.activations import cache_donor_window
from llm_mech.interventions import Intervention, RuntimeState, intervention_hooks
from llm_mech.generation import generate_manual, infer_reasoning_end
from llm_mech.verifier import verify_answer
from llm_mech.utils import read_jsonl, append_jsonl, write_sidecar_metadata

CONDITIONS = ["M0", "M1", "C1", "C2", "C3", "C4", "C5"]


def run_generation(model, tok, tr, cfg, ivs, state):
    def cb(s): state.step = s
    if ivs:
        with intervention_hooks(model, ivs, state):
            res = generate_manual(model, tok, tr["prompt_token_ids"], seed=int(tr["seed"]),
                                  temperature=cfg.generation.temperature, top_p=cfg.generation.top_p,
                                  top_k=cfg.generation.top_k, min_p=cfg.generation.min_p,
                                  max_new_tokens=cfg.generation.max_new_tokens,
                                  do_sample=cfg.generation.do_sample, step_callback=cb)
    else:
        res = generate_manual(model, tok, tr["prompt_token_ids"], seed=int(tr["seed"]),
                              temperature=cfg.generation.temperature, top_p=cfg.generation.top_p,
                              top_k=cfg.generation.top_k, min_p=cfg.generation.min_p,
                              max_new_tokens=cfg.generation.max_new_tokens,
                              do_sample=cfg.generation.do_sample, step_callback=cb)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--off-window-shift", type=int, default=384)
    ap.add_argument("--answer-basis", default="artifacts/answer_basis.npz")
    ap.add_argument("--conditions", default="M0,M1,C1,C2,C3,C4,C5")
    ap.add_argument("--max-pairs", type=int, default=60)
    ap.add_argument("--out", default="results/interventions/rescue_matrix.jsonl")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    trs = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(args.trajectories)}
    pairs = read_jsonl(args.pairs)[: args.max_pairs]
    want = set(args.conditions.split(","))
    Q_ans = None
    if "C5" in want:
        try:
            Q_ans = np.load(args.answer_basis)["basis"].astype(np.float64)
        except FileNotFoundError:
            print(f"!! answer basis not found ({args.answer_basis}); C5 skipped")
            want.discard("C5")

    def ans_res(vec):
        return (vec - Q_ans @ (Q_ans.T @ vec)).astype(np.float32) if Q_ans is not None else vec


    donor_pool = sorted({(p["donor_problem_id"], p["donor_seed"], p["donor_len"]) for p in pairs})

    def pick_random_donor(pair, k):
        rng = np.random.default_rng(abs(hash(pair["pair_id"])) % (2**31) + k)
        cands = [d for d in donor_pool if d[0] != pair["recipient_problem_id"]
                 and 0.8 <= d[2] / max(pair["donor_len"], 1) <= 1.25]
        return cands[rng.integers(len(cands))] if cands else None

    def pick_same_problem_long_donor(pair):
        cands = []
        for (pid, seed), t in trs.items():
            if pid != pair["recipient_problem_id"]:
                continue
            if seed in (pair["recipient_seed"], pair["donor_seed"]):
                continue
            if t.get("is_truncated") or not t.get("is_correct"):
                continue
            if 0.75 <= t["reasoning_tokens"] / max(pair["recipient_len"], 1) <= 1.25:
                cands.append((pid, seed, t))
        return cands[0] if cands else None

    done = set()
    if args.resume and Path(args.out).exists():
        for r in read_jsonl(args.out):
            done.add((r["pair_id"], r["condition"]))

    for pair in pairs:
        recip = trs[(pair["recipient_problem_id"], int(pair["recipient_seed"]))]
        donor_tr = trs[(pair["donor_problem_id"], int(pair["donor_seed"]))]
        step = int(pair["patch_step"])
        d_anchor = int(pair["donor_checkpoint"])


        donor_cache = cache_donor_window(model, donor_tr["prompt_token_ids"],
                                         donor_tr["output_token_ids"], d_anchor, args.layer, args.width)

        def window_iv(cache, shift=0, residualize=False, tag=""):
            c = {k: ans_res(v) for k, v in cache.items()} if residualize else cache
            def patch_fn(s, _c=c, _sh=shift):
                return _c.get(s - step - _sh)
            return Intervention(layer=args.layer, kind="patch", patch_fn=patch_fn, alpha=args.alpha,
                                start_step=max(0, step + shift - args.width),
                                end_step=step + shift + args.width)

        def static_iv(cache):
            vec = np.mean(list(cache.values()), axis=0)
            return Intervention(layer=args.layer, kind="patch", patch_vector=vec.astype(np.float32),
                                alpha=args.alpha,
                                start_step=max(0, step - args.width), end_step=step + args.width)

        plan = {}
        if "M0" in want: plan["M0"] = None
        if "M1" in want: plan["M1"] = lambda: window_iv(donor_cache)
        if "C1" in want:
            rd = pick_random_donor(pair, 0)
            if rd is not None:
                rd_tr = trs[(rd[0], int(rd[1]))]
                rd_cache = cache_donor_window(model, rd_tr["prompt_token_ids"],
                                              rd_tr["output_token_ids"],
                                              max(int(rd_tr["reasoning_end"]) - 64, 0),
                                              args.layer, args.width)
                plan["C1"] = lambda _c=rd_cache: window_iv(_c)
        if "C2" in want:
            ld = pick_same_problem_long_donor(pair)
            if ld is not None:
                ld_tr = ld[2]
                ld_cache = cache_donor_window(model, ld_tr["prompt_token_ids"],
                                              ld_tr["output_token_ids"],
                                              max(int(ld_tr["reasoning_end"]) - 64, 0),
                                              args.layer, args.width)
                plan["C2"] = lambda _c=ld_cache: window_iv(_c)
        if "C3" in want:
            shift = -args.off_window_shift if step - args.off_window_shift - args.width >= 0 \
                else args.off_window_shift
            plan["C3"] = lambda _sh=shift: window_iv(donor_cache, shift=_sh)
        if "C4" in want: plan["C4"] = lambda: static_iv(donor_cache)
        if "C5" in want: plan["C5"] = lambda: window_iv(donor_cache, residualize=True)

        for cond, mk in plan.items():
            if (pair["pair_id"], cond) in done:
                continue
            state = RuntimeState(0)
            ivs = [mk()] if mk is not None else []
            res = run_generation(model, tok, recip, cfg, ivs, state)
            ok, pred = verify_answer(res.text, recip["gold"], recip["answer_type"])
            append_jsonl({
                "pair_id": pair["pair_id"], "condition": cond,
                "problem_id": recip["problem_id"], "seed": int(recip["seed"]),
                "layer": args.layer, "alpha": args.alpha, "width": args.width,
                "recipient_len": pair["recipient_len"], "donor_len": pair["donor_len"],
                "reasoning_tokens": infer_reasoning_end(tok, res.output_ids),
                "is_correct": bool(ok), "pred": pred,
                "output_text": res.text,
            }, args.out)

    write_sidecar_metadata(args.out, experiment=cfg.experiment, model_id=cfg.model.model_id,
                           layer=args.layer, alpha=args.alpha, width=args.width,
                           n_pairs=len(pairs), conditions=sorted(want),
                           answer_basis=bool(Q_ans is not None))
    print(f"Done -> {args.out}")

if __name__ == "__main__":
    main()
