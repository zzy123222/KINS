#!/usr/bin/env python
from __future__ import annotations
"""Practical test of the account: inserting an explicit answer statement at sufficiency onset shortens reasoning?

Recipients: correct completed trajectories with a stable t_s (plan-v3 recipient rule, one per problem). The trajectory is
teacher-forced to t_s, a short text is inserted, and K continuations are sampled to the close and on to the final answer:
  N   nothing inserted
  A   "So the final answer is \\boxed{X}." with X the majority forced answer at t_s (the model's own sufficient answer)
  W   the same with X + 7 (integer answers only)
  U   a neutral sentence of similar length ("Okay, let me continue with the next step.")
Endpoints: close within 128/256/512 free steps; reasoning tokens to the close (censored at the cap); accuracy of the final
answer among closed continuations; natural reference t_stop - t_s.
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from llm_mech.config import load_config
from llm_mech.continuation import forced_continuation
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata
from llm_mech.v3 import assert_on_gpu, select_recipients, stable_seed
from llm_mech.verifier import extract_final_answer, verify_answer


def as_int(s):
    try:
        v = float(str(s).replace(",", "").strip())
        return int(v) if v == int(v) else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--prefix-atlas", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--free-steps", type=int, default=512)
    ap.add_argument("--answer-steps", type=int, default=256)
    ap.add_argument("--max-n", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--templates", action="store_true", help="run N, A and two other phrasings (A2, A3) instead of N/A/W/U")
    ap.add_argument("--commit-set", action="store_true", help="plan v22: N plus seven phrasings graded by commitment")
    a = ap.parse_args()
    cfg = load_config(a.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    assert_on_gpu(model)
    close_id = int(tok.encode("</think>", add_special_tokens=False)[0])
    trajs = list(read_jsonl(a.trajectories))
    trs = {(t["problem_id"], int(t["seed"])): t for t in trajs}
    atlas = pd.DataFrame(read_jsonl(a.prefix_atlas))
    if "cue" in atlas:
        atlas = atlas[atlas.cue == "native"]
    recips = select_recipients(trajs, atlas, width=32, max_n=a.max_n, one_per_problem=True)
    done = set()
    if a.resume and Path(a.out).exists():
        done = {(r["rid"], r["condition"]) for r in read_jsonl(a.out)}
    for r in recips:
        t = trs[(r["problem_id"], int(r["seed"]))]
        ts = int(r["t_s"])
        row = atlas[(atlas.problem_id == r["problem_id"]) & (atlas.seed.astype(int) == int(r["seed"])) & (atlas.checkpoint.astype(int) == ts)]
        if row.empty:
            continue
        ans = [x for x in row.iloc[0]["answers"] if x]
        if not ans:
            continue
        X = Counter(ans).most_common(1)[0][0]
        texts = {"N": None, "A": f"\n\nSo the final answer is \\boxed{{{X}}}.\n\n", "U": "\n\nOkay, let me continue with the next step.\n\n"}
        xi = as_int(X)
        if xi is not None:
            texts["W"] = f"\n\nSo the final answer is \\boxed{{{xi + 7}}}.\n\n"
        if a.templates:
            texts = {"N": None, "A": texts["A"], "A2": f"\n\nTherefore, the answer is {X}.\n\n", "A3": f"\n\nHmm, so it should be {X}.\n\n"}
        if a.commit_set:
            texts = {"N": None,
                     "C1": f"\n\nThe final answer is {X}.\n\n", "C2": f"\n\nTherefore, I conclude that {X} is the answer.\n\n",
                     "C3": f"\n\nI will stand by {X} as my final answer.\n\n", "W1": f"\n\nMy current guess is {X}.\n\n",
                     "W2": f"\n\nThe answer might be {X}.\n\n", "W3": f"\n\nIf my reasoning is correct, the answer is {X}.\n\n",
                     "K1": f"\n\nThe answer is {X}, but I should continue checking.\n\n"}
        for c, txt in texts.items():
            if (r["rid"], c) in done:
                continue
            ins = [] if txt is None else tok.encode(txt, add_special_tokens=False)
            forced = t["output_token_ids"][:ts] + ins
            res = forced_continuation(model, t["prompt_token_ids"], forced, prefill_upto=len(forced) - 1, k=a.k, seed=stable_seed(r["rid"]),
                                      close_id=close_id, eos_id=tok.eos_token_id, max_total=len(forced) + a.free_steps + a.answer_steps,
                                      temperature=cfg.generation.temperature, top_p=cfg.generation.top_p, top_k=cfg.generation.top_k,
                                      min_p=cfg.generation.min_p, do_sample=True, log_gate_steps=8, stop_on_close=False, keep_ids=True)
            lat, correct, wrong_copy = [], [], []
            for i, seq in enumerate(res.output_ids):
                cs = res.close_step[i]
                if cs is None or cs - len(forced) >= a.free_steps:
                    lat.append(None); correct.append(None); wrong_copy.append(None); continue
                lat.append(cs - len(forced))
                after = tok.decode(seq[cs + 1:], skip_special_tokens=True)
                correct.append(bool(verify_answer(after, t["gold"], t["answer_type"])[0]))
                wrong_copy.append(as_int(extract_final_answer(after)) == xi + 7 if (c == "W" and xi is not None) else None)
            if c not in ("N", "A", "W", "U") and not lat:
                pass
            append_jsonl({"rid": r["rid"], "problem_id": r["problem_id"], "seed": r["seed"], "condition": c, "t_s": ts, "t_stop": r["t_stop"],
                          "natural_remaining": r["t_stop"] - ts, "inserted_answer": X, "gold": t["gold"], "k": a.k, "latency": lat,
                          "correct": correct, "copy_wrong": wrong_copy,
                          **{f"close_within_{h}": sum(l is not None and l < h for l in lat) / a.k for h in (128, 256, 512)}}, a.out)
        print(r["rid"], "done", flush=True)
    write_sidecar_metadata(a.out, experiment="answer_insertion", model_id=cfg.model.model_id, k=a.k, free_steps=a.free_steps)


if __name__ == "__main__":
    main()
