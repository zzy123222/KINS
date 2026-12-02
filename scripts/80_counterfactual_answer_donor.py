#!/usr/bin/env python
from __future__ import annotations
"""E-D2/E-D4: does the persistent closing effect need the donor's stated answer to be the right one, and does the
recipient copy the donor's stated answer?

Donor text is the same-problem short correct donor of 57 (integer answers only). Its reasoning is decoded and the
answer value is replaced by a counterfactual integer (answer + 7) in the last `--tail-chars` characters (all
occurrences); both the unedited and the edited text are re-tokenised, so the true-answer donor (M1) and the
counterfactual donor (MW) differ only in the stated answer. Conditions (layers 13-14, gap 32, replace):
  M0  no write;  M1  re-tokenised true donor window;  MW  counterfactual-answer donor window;  C1  other-problem donor.
Continuations do not stop at the close: generation continues until EOS or --answer-steps after it, and the final answer
is extracted to measure copying (answer == donor's counterfactual value) and accuracy (answer == gold).
"""
import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.config import load_config
from llm_mech.continuation import forced_continuation, summarize_rows, window_patch_fn, window_steps
from llm_mech.interventions import Intervention, RuntimeState, intervention_hooks
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata
from llm_mech.v3 import assert_on_gpu, gather_positions, stable_seed, window_cache
from llm_mech.verifier import extract_final_answer, verify_answer

spec = importlib.util.spec_from_file_location("m57", Path(__file__).parent / "57_rescue_matrix_v3.py")
m57 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m57)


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
    ap.add_argument("--layers", default="13-14")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--gap", type=int, default=32)
    ap.add_argument("--free-steps", type=int, default=256)
    ap.add_argument("--answer-steps", type=int, default=96)
    ap.add_argument("--tail-chars", type=int, default=600)
    ap.add_argument("--delta", type=int, default=7)
    ap.add_argument("--max-pairs", type=int, default=150)
    ap.add_argument("--conditions", default="M0,M1,MW,C1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    assert_on_gpu(model)
    close_id = int(tok.encode("</think>", add_special_tokens=False)[0])
    layers = m57.parse_layers(a.layers, len(model.model.layers))
    w, G = a.width, a.gap
    trajs = list(read_jsonl(a.trajectories))
    trs = {(t["problem_id"], int(t["seed"])): t for t in trajs}
    pairs = m57.build_pairs(trajs, pd.DataFrame(read_jsonl(a.prefix_atlas)), w, a.max_pairs, 384)
    pairs = [p for p in pairs if p["anchor"] + w + 1 + G < p["t_stop"] - 8]
    done = set()
    if a.resume and Path(a.out).exists():
        done = {(r["pair_id"], r["condition"]) for r in read_jsonl(a.out)}
    n_used = 0
    for p in pairs:
        rec = trs[(p["problem_id"], p["seed"])]
        dtr = trs[(p["problem_id"], p["donor_seed"])]
        ans = as_int(dtr.get("final_answer_pred"))
        if ans is None:
            continue
        text = tok.decode(dtr["output_token_ids"][: int(dtr["reasoning_end"])], skip_special_tokens=False)
        head, tail = text[: -a.tail_chars], text[-a.tail_chars:]
        cf = ans + a.delta
        pat = re.compile(rf"(?<![\d.]){re.escape(str(ans))}(?![\d.])")
        tail2, nrep = pat.subn(str(cf), tail)
        if nrep == 0:
            continue
        ids_true = tok.encode(text, add_special_tokens=False)
        ids_cf = tok.encode(head + tail2, add_special_tokens=False)
        if min(len(ids_true), len(ids_cf)) < 4 * w:
            continue
        n_used += 1
        an = p["anchor"]
        lo, hi = window_steps(an, w)

        def donor_cache(ids):
            d_anchor = len(ids) - 1 - w
            g = gather_positions(model, dtr["prompt_token_ids"], ids, layers, list(range(d_anchor - w, d_anchor + w + 1)))
            return {l: window_cache(g[l], d_anchor, w) for l in layers}

        c1tr = trs[(p["c1_problem"], p["c1_seed"])]
        c1_anchor = p["c1_end"] - 1 - w
        c1g = gather_positions(model, c1tr["prompt_token_ids"], c1tr["output_token_ids"], layers, list(range(c1_anchor - w, c1_anchor + w + 1)))
        caches = {"M1": donor_cache(ids_true), "MW": donor_cache(ids_cf), "C1": {l: window_cache(c1g[l], c1_anchor, w) for l in layers}}
        forced = rec["output_token_ids"][: an + w + 1 + G]
        seed = stable_seed(p["pair_id"])
        for c in a.conditions.split(","):
            if (p["pair_id"], c) in done:
                continue
            state = RuntimeState(0)

            def cb(s):
                state.step = s
            kw = dict(prefill_upto=an - w, k=a.k, seed=seed, close_id=close_id, eos_id=tok.eos_token_id,
                      max_total=len(forced) + a.free_steps + a.answer_steps, temperature=cfg.generation.temperature,
                      top_p=cfg.generation.top_p, top_k=cfg.generation.top_k, min_p=cfg.generation.min_p, do_sample=True,
                      step_callback=cb, log_gate_steps=a.free_steps, stop_on_close=False, keep_ids=True)
            if c == "M0":
                res = forced_continuation(model, rec["prompt_token_ids"], forced, **kw)
            else:
                ivs = [Intervention(layer=l, kind="patch", alpha=1.0, patch_fn=window_patch_fn(caches[c][l], an), start_step=lo, end_step=hi)
                       for l in layers]
                with intervention_hooks(model, ivs, state):
                    res = forced_continuation(model, rec["prompt_token_ids"], forced, **kw)
            answers, copy, correct = [], [], []
            for r_i, seq in enumerate(res.output_ids):
                cs = res.close_step[r_i]
                if cs is None or cs - len(forced) >= a.free_steps:
                    answers.append(None); copy.append(None); correct.append(None); continue
                after = tok.decode(seq[cs + 1:], skip_special_tokens=True)
                pred = extract_final_answer(after)
                answers.append(pred)
                copy.append(as_int(pred) == cf if pred else False)
                correct.append(bool(verify_answer(after, rec["gold"], rec["answer_type"])[0]))
            row = {"schema_version": "v3cf", "pair_id": p["pair_id"], "problem_id": p["problem_id"], "seed": p["seed"],
                   "condition": c, "layers": a.layers, "gap": G, "k": a.k, "donor_answer": ans, "cf_answer": cf, "n_replaced": nrep,
                   "gold": rec["gold"], **summarize_rows(res), "answers": answers, "copy_cf": copy, "correct": correct}
            append_jsonl(row, a.out)
        print(p["pair_id"], "done", flush=True)
    write_sidecar_metadata(a.out, experiment="counterfactual_answer_donor", model_id=cfg.model.model_id, layers=a.layers, k=a.k,
                           gap=G, delta=a.delta, n_pairs_used=n_used)


if __name__ == "__main__":
    main()
