#!/usr/bin/env python
from __future__ import annotations
"""Budget-forcing baseline at a matched budget (plan v19). Same trajectories as plan v18 (one per problem, frozen order).
Budget B = the mean reasoning tokens of self-statement commit in plan v18 for that model. Trajectories that close naturally
before B keep their natural outcome; longer ones are closed at B with the native cue and answer from k_force rollouts
(accuracy = mean correctness over the rollouts)."""
import argparse
import json
from pathlib import Path

import numpy as np

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.prefix import resolve_cue
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata
from llm_mech.v3 import assert_on_gpu, stable_seed
from llm_mech.verifier import verify_answer
import importlib.util

_s = importlib.util.spec_from_file_location("cd", Path(__file__).with_name("104_commit_decoding.py"))
CD = importlib.util.module_from_spec(_s); _s.loader.exec_module(CD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--v18", required=True, help="plan v18 output (defines the trajectories and the budget)")
    ap.add_argument("--k-force", type=int, default=2)
    ap.add_argument("--rollout-max-new", type=int, default=384)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    v18 = [json.loads(l) for l in open(a.v18)]
    B = int(round(np.mean([np.mean(r["commit_tokens"]) for r in v18])))
    cfg = load_config(a.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    assert_on_gpu(model)
    cue = tok.encode(resolve_cue("native")[1], add_special_tokens=False)
    gen = dict(temperature=cfg.generation.temperature, top_p=cfg.generation.top_p, top_k=cfg.generation.top_k,
               max_new_tokens=a.rollout_max_new, do_sample=True)
    trs = {f"{t['problem_id']}__s{t['seed']}": t for t in read_jsonl(a.trajectories)}
    done = {r["tid"] for r in read_jsonl(a.out)} if a.resume and Path(a.out).exists() else set()
    for r in v18:
        if r["tid"] in done:
            continue
        t = trs[r["tid"]]; end = int(t["reasoning_end"])
        nat_ok = bool(t.get("is_correct")) and not t.get("is_truncated")
        if end <= B and not t.get("is_truncated"):
            row = dict(tid=r["tid"], budget=B, forced=False, tokens=end, correct=float(nat_ok))
        else:
            ans, _ = CD.rollouts(model, tok, t["prompt_token_ids"], t["output_token_ids"][:B], cue, a.k_force, gen, stable_seed(r["tid"]) + B)
            ok = [bool(x) and bool(verify_answer(f"\\boxed{{{x}}}", t["gold"], t["answer_type"])[0]) for x in ans]
            row = dict(tid=r["tid"], budget=B, forced=True, tokens=B, correct=float(np.mean(ok)), answers=ans)
        row.update(natural_correct=nat_ok, v18_correct=float(np.mean(r["commit_correct"])), v18_tokens=float(np.mean(r["commit_tokens"])))
        append_jsonl(row, a.out)
        print(r["tid"], "done", flush=True)
    write_sidecar_metadata(a.out, experiment="budget_forcing", model_id=cfg.model.model_id, budget=B, k_force=a.k_force)


if __name__ == "__main__":
    main()
