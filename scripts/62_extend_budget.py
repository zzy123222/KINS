#!/usr/bin/env python
from __future__ import annotations
"""Paper 2 pivot P2-1: do budget-truncated trajectories converge if given more tokens, and
are they correct when they do? 1.5B Discovery-A pool (8 seeds).

Each selected truncated trajectory (4096 reasoning tokens, no </think>) is teacher-forced in
full, then K continuations are sampled for ``--extra`` more tokens (answer included; sampling
does not stop at </think> so the final answer is generated). Groups: stable-high (q reached
tau twice at some checkpoint) vs never-high. Outcome per continuation: closed within budget,
verified correctness of the produced answer.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.config import load_config
from llm_mech.continuation import forced_continuation
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata
from llm_mech.v3 import assert_on_gpu, stable_seed
from llm_mech.verifier import verify_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/discovery_a_r1_qwen_1_5b.yaml")
    ap.add_argument("--trajectories", default="results/behavioral/paper2_all8_trajs.jsonl")
    ap.add_argument("--classes", default="results/behavioral/paper2_classes_legacy.csv")
    ap.add_argument("--extra", type=int, default=4096)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--n-high", type=int, default=60)
    ap.add_argument("--n-low", type=int, default=60)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default="results/behavioral/extend_budget_1p5b.jsonl")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    assert_on_gpu(model)
    close_id = int(tok.encode("</think>", add_special_tokens=False)[0])
    trs = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(args.trajectories)}
    cls = pd.read_csv(args.classes)
    cls = cls[[bool(trs[(r.problem_id, int(r.seed))].get("is_truncated")) for r in cls.itertuples()]]
    high = cls[cls.ever_high.astype(bool)].copy()
    low = cls[~cls.ever_high.astype(bool)].copy()
    rank = lambda df: df.assign(_o=[stable_seed(f"{r.problem_id}_{r.seed}") for r in df.itertuples()]).sort_values("_o")
    pick = [("high", r) for r in rank(high).head(args.n_high).itertuples()] + \
           [("low", r) for r in rank(low).head(args.n_low).itertuples()]
    pick = [p for i, p in enumerate(pick) if i % args.nshards == args.shard]
    print(f"{len(pick)} trajectories in shard {args.shard}/{args.nshards} "
          f"(truncated stable-high pool {len(high)}, never-high pool {len(low)})", flush=True)
    done = set()
    if args.resume and Path(args.out).exists():
        done = {(r["problem_id"], r["seed"]) for r in read_jsonl(args.out)}

    for group, r in pick:
        key = (r.problem_id, int(r.seed))
        if key in done:
            continue
        t = trs[key]
        forced = t["output_token_ids"]
        n0 = len(forced)
        res = forced_continuation(
            model, t["prompt_token_ids"], forced, prefill_upto=n0, k=args.k, seed=stable_seed(f"{key}"),
            close_id=close_id, eos_id=tok.eos_token_id, max_total=n0 + args.extra,
            temperature=cfg.generation.temperature, top_p=cfg.generation.top_p, top_k=cfg.generation.top_k,
            min_p=cfg.generation.min_p, do_sample=True, stop_on_close=False, log_gate_steps=1, keep_ids=True)
        rows = []
        for i in range(args.k):
            new = res.output_ids[i][n0:]
            text = tok.decode(new, skip_special_tokens=False)
            ok = None
            if res.close_step[i] is not None:
                ok, _ = verify_answer(text, t["gold"], t["answer_type"])
            rows.append({"closed": res.close_step[i] is not None,
                         "close_latency": None if res.close_step[i] is None else res.close_step[i] - n0,
                         "eos": res.eos_step[i] is not None, "correct": None if ok is None else bool(ok)})
        append_jsonl({"problem_id": key[0], "seed": key[1], "group": group, "transition": r.transition,
                      "dataset": t.get("dataset"), "n0": n0, "extra": args.extra, "k": args.k,
                      "orig_correct": bool(t["is_correct"]), "rows": rows}, args.out)
        print(key, group, [(x["closed"], x["correct"]) for x in rows], flush=True)
    write_sidecar_metadata(args.out, experiment="extend_budget", extra=args.extra, k=args.k,
                           model_id=cfg.model.model_id, shard=args.shard, nshards=args.nshards)


if __name__ == "__main__":
    main()
