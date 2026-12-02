#!/usr/bin/env python
from __future__ import annotations
"""Rescue matrix v2.1 with online gate-logit primary endpoints.

All gate values are recorded from the same hooked autoregressive/KV-cache chain that
receives the intervention. Targets are the primary patch-window end plus 32/64 decode
steps. If thinking closes before a target, that endpoint is marked censored instead of
being replaced by an end-of-generation value.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.activations import cache_donor_window
from llm_mech.interventions import Intervention, RuntimeState, intervention_hooks
from llm_mech.generation import GateLogitRecorder, generate_manual, infer_reasoning_end
from llm_mech.verifier import verify_answer
from llm_mech.utils import read_jsonl, append_jsonl, write_sidecar_metadata

CT_ID_FALLBACK = 151649


def stable_seed(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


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
    ap.add_argument("--conditions", default="M0,M1,M2,M3,C1,C3,C4")
    ap.add_argument("--write-kind", choices=["add", "patch"], default="add",
                    help="add preserves the historical v2 intervention; patch performs interpolation/replacement")
    ap.add_argument("--gate-only", action="store_true",
                    help="stop after the +64 gate target; final length/accuracy are then not analyzed")
    ap.add_argument("--max-pairs", type=int, default=60)
    ap.add_argument("--out", default="results/interventions/rescue_matrix_v2_1.jsonl")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    ct_ids = tok.encode("</think>", add_special_tokens=False)
    ct_id = ct_ids[0] if len(ct_ids) == 1 else CT_ID_FALLBACK
    trs = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(args.trajectories)}
    pairs = [p for p in read_jsonl(args.pairs) if p.get("anchor_type", "t_s") == "t_s"][:args.max_pairs]
    want = set(args.conditions.split(","))
    Q_ans = None
    if {"M2", "M3"} & want:
        try:
            Q_ans = np.load(args.answer_basis)["basis"].astype(np.float64)
        except FileNotFoundError:
            print("!! answer basis missing; M2/M3 skipped")
            want -= {"M2", "M3"}

    def split_ans(vec):
        v = np.asarray(vec, dtype=np.float64)
        comp = Q_ans @ (Q_ans.T @ v)
        return v - comp, comp

    donor_pool = sorted({(p["donor_problem_id"], p["donor_seed"], p["donor_len"]) for p in pairs})
    done = set()
    if args.resume and Path(args.out).exists():
        for r in read_jsonl(args.out):
            done.add((r["pair_id"], r["condition"]))

    for pair in pairs:
        recip = trs[(pair["recipient_problem_id"], int(pair["recipient_seed"]))]
        donor_tr = trs[(pair["donor_problem_id"], int(pair["donor_seed"]))]
        step = int(pair["patch_step"])
        patch_start = max(0, step - args.width)
        patch_end = step + args.width
        targets = {"32": patch_end + 32, "64": patch_end + 64}
        d_anchor = int(pair["donor_checkpoint"])
        d_cache = cache_donor_window(model, donor_tr["prompt_token_ids"], donor_tr["output_token_ids"],
                                     d_anchor, args.layer, args.width)
        rng = np.random.default_rng(stable_seed(pair["pair_id"]))

        def run(cond, mk_iv):
            if (pair["pair_id"], cond) in done:
                return
            state = RuntimeState(0)
            iv = mk_iv() if mk_iv is not None else None
            recorder = GateLogitRecorder(ct_id, targets)

            def cb(s):
                state.step = s

            generation_limit = cfg.generation.max_new_tokens
            if args.gate_only:
                generation_limit = min(generation_limit, targets["64"] + 1)
            kwargs = dict(
                seed=int(recip["seed"]), temperature=cfg.generation.temperature,
                top_p=cfg.generation.top_p, top_k=cfg.generation.top_k,
                min_p=cfg.generation.min_p, max_new_tokens=generation_limit,
                do_sample=cfg.generation.do_sample, step_callback=cb,
                logits_callback=recorder.observe,
            )
            if iv is not None:
                with intervention_hooks(model, [iv], state):
                    res = generate_manual(model, tok, recip["prompt_token_ids"], **kwargs)
            else:
                res = generate_manual(model, tok, recip["prompt_token_ids"], **kwargs)

            reasoning_end = infer_reasoning_end(tok, res.output_ids)
            gate = recorder.to_fields(reasoning_end)
            fired = sum(state.fired_steps.values())
            closed_in_64 = int(reasoning_end <= targets["64"])
            if args.gate_only:
                ok = None
            else:
                ok, _ = verify_answer(res.text, recip["gold"], recip["answer_type"])
            append_jsonl({
                "schema_version": "v2.1", "pair_id": pair["pair_id"], "condition": cond,
                "problem_id": recip["problem_id"], "seed": int(recip["seed"]),
                "layer": args.layer, "alpha": args.alpha, "width": args.width,
                "write_kind": args.write_kind, "patch_start": patch_start, "patch_end": patch_end,
                "fired_steps": fired, **gate,
                "closed_within_64_of_window": closed_in_64,
                "recipient_len": pair["recipient_len"], "reasoning_tokens": reasoning_end,
                "is_correct": ok, "finish_reason": res.finish_reason,
                "gate_only": bool(args.gate_only),
            }, args.out)

        def window_iv(cache, shift=0, transform=None):
            c = {k: transform(v) for k, v in cache.items()} if transform else cache

            def patch_fn(s):
                return c.get(s - step - shift)

            return lambda: Intervention(
                layer=args.layer, kind=args.write_kind, alpha=args.alpha, patch_fn=patch_fn,
                start_step=max(0, step + shift - args.width), end_step=step + shift + args.width,
            )

        if "M0" in want:
            run("M0", None)
        if "M1" in want:
            run("M1", window_iv(d_cache))
        if "C2" in want:
            run("C2", window_iv(d_cache))
        if "M2" in want:
            run("M2", window_iv(d_cache, transform=lambda v: split_ans(v)[0].astype(np.float32)))
        if "M3" in want:
            run("M3", window_iv(d_cache, transform=lambda v: split_ans(v)[1].astype(np.float32)))
        if "C1" in want:
            cands = [d for d in donor_pool if d[0] != pair["recipient_problem_id"]
                     and 0.8 <= d[2] / max(pair["donor_len"], 1) <= 1.25]
            if cands:
                rd = cands[int(rng.integers(len(cands)))]
                rd_tr = trs[(rd[0], int(rd[1]))]
                rd_cache = cache_donor_window(
                    model, rd_tr["prompt_token_ids"], rd_tr["output_token_ids"],
                    max(int(rd_tr["reasoning_end"]) - 64, 0), args.layer, args.width,
                )
                run("C1", window_iv(rd_cache))
        if "C3" in want:
            shift = -args.off_window_shift if step - args.off_window_shift - args.width >= 0 else args.off_window_shift
            run("C3", window_iv(d_cache, shift=shift))
        if "C4" in want:
            keys = sorted(d_cache)
            perm = list(rng.permutation(len(keys)))
            shuffled = {keys[perm[i]]: d_cache[keys[i]] for i in range(len(keys))}
            run("C4", window_iv(shuffled))

    write_sidecar_metadata(
        args.out, schema_version="v2.1", experiment=cfg.experiment, model_id=cfg.model.model_id,
        layer=args.layer, alpha=args.alpha, width=args.width, write_kind=args.write_kind,
        conditions=sorted(want), n_pairs=len(pairs), gate_only=bool(args.gate_only),
        primary_endpoints=["g_rel_at_32", "g_rel_at_64", "closed_within_64_of_window"],
        gate_recording="same hooked autoregressive KV-cache trajectory",
    )
    print(f"Done -> {args.out}")


if __name__ == "__main__":
    main()
