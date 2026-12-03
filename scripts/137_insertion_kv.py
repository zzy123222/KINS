#!/usr/bin/env python
from __future__ import annotations
"""Plan v30: does the closing effect of an inserted committed answer travel through the statement positions' keys and values in
early-middle layers? At sufficiency onset the model's own committed answer (A) or a length-matched neutral sentence (U) is inserted;
in A_KVlo / A_KVhi / A_KVall the inserted positions' keys and values at layers < mid / >= mid / all are replaced by those of the U run
at the first free step (same positions, same RoPE phases), so later tokens read a neutral statement through that route only."""
import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from llm_mech.config import load_config
from llm_mech.continuation import cache_positions, forced_continuation, write_cache_positions
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata
from llm_mech.v3 import assert_on_gpu, select_recipients, stable_seed

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--trajectories", required=True); ap.add_argument("--prefix-atlas", required=True)
ap.add_argument("--mid", type=int, required=True); ap.add_argument("--k", type=int, default=8); ap.add_argument("--free-steps", type=int, default=512)
ap.add_argument("--max-n", type=int, default=100); ap.add_argument("--out", required=True); ap.add_argument("--resume", action="store_true")
ap.add_argument("--conds", default="N,A,U,A_KVlo,A_KVhi,A_KVall")
a = ap.parse_args()
cfg = load_config(a.config); L = load_model_and_tokenizer(cfg.model, cfg.cache_dir); model, tok = L.model, L.tokenizer; assert_on_gpu(model)
close_id = int(tok.encode("</think>", add_special_tokens=False)[0]); n_layers = len(model.model.layers)
trajs = list(read_jsonl(a.trajectories)); trs = {(t["problem_id"], int(t["seed"])): t for t in trajs}
atlas = pd.DataFrame(read_jsonl(a.prefix_atlas)); atlas = atlas[atlas.cue == "native"] if "cue" in atlas else atlas
recips = select_recipients(trajs, atlas, width=32, max_n=a.max_n, one_per_problem=True)
done = {(r["rid"], r["condition"]) for r in read_jsonl(a.out)} if a.resume and Path(a.out).exists() else set()
neutral = tok.encode("\n\nOkay, let me continue with the next step and look at the remaining details of the problem once more, "
                     "carefully and slowly.\n\n", add_special_tokens=False)
groups = {"A_KVlo": set(range(0, a.mid)), "A_KVhi": set(range(a.mid, n_layers)), "A_KVall": None,
          "A_KVloeq": set(range(max(0, 2 * a.mid - n_layers), a.mid))}
for r in recips:
    t = trs[(r["problem_id"], int(r["seed"]))]; ts = int(r["t_s"])
    row = atlas[(atlas.problem_id == r["problem_id"]) & (atlas.seed.astype(int) == int(r["seed"])) & (atlas.checkpoint.astype(int) == ts)]
    ans = [x for x in row.iloc[0]["answers"] if x] if not row.empty else []
    if not ans:
        continue
    X = Counter(ans).most_common(1)[0][0]
    ins_a = tok.encode(f"\n\nSo the final answer is \\boxed{{{X}}}.\n\n", add_special_tokens=False)
    if len(ins_a) > len(neutral):
        continue
    ins_u = neutral[:len(ins_a)]
    npr = len(t["prompt_token_ids"]); span = [npr + ts + i for i in range(len(ins_a) - 1)]
    seqs = {"N": t["output_token_ids"][:ts], "A": t["output_token_ids"][:ts] + ins_a, "U": t["output_token_ids"][:ts] + ins_u}
    saved = {}

    def run(cond, forced, k, max_total, hook=None):
        return forced_continuation(model, t["prompt_token_ids"], forced, prefill_upto=len(forced) - 1, k=k, seed=stable_seed(r["rid"]),
                                   close_id=close_id, eos_id=tok.eos_token_id, max_total=max_total, temperature=cfg.generation.temperature,
                                   top_p=cfg.generation.top_p, top_k=cfg.generation.top_k, min_p=cfg.generation.min_p, do_sample=True,
                                   log_gate_steps=8, cache_hook=hook)
    ff = len(seqs["A"])

    def capture(step, past):
        if step == ff:
            saved["U"] = cache_positions(past, span)
        return past

    def swap(layers):
        def hook(step, past):
            if step == ff:
                write_cache_positions(past, span, saved["U"], layers=layers, parts="kv")
            return past
        return hook
    for c in a.conds.split(","):
        if (r["rid"], c) in done:
            continue
        if c.startswith("A_KV"):
            if "U" not in saved:
                run("U", seqs["U"], 1, ff + 1, hook=capture)
            res = run(c, seqs["A"], a.k, ff + a.free_steps, hook=swap(groups[c]))
            forced = seqs["A"]
        else:
            forced = seqs[c]; res = run(c, forced, a.k, len(forced) + a.free_steps)
        lat = [None if s is None else s - len(forced) for s in res.close_step]
        append_jsonl({"rid": r["rid"], "problem_id": r["problem_id"], "seed": r["seed"], "condition": c, "t_s": ts, "n_inserted": len(ins_a),
                      "k": a.k, "latency": lat, **{f"close_within_{h}": sum(x is not None and x < h for x in lat) / a.k for h in (128, 256, 512)}}, a.out)
    print(r["rid"], "done", flush=True)
write_sidecar_metadata(a.out, experiment="insertion_kv_v30", model_id=cfg.model.model_id, mid=a.mid, k=a.k, free_steps=a.free_steps)
