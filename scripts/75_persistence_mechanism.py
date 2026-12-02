#!/usr/bin/env python
from __future__ import annotations
"""E-M1/E-M2: how does a multi-layer pre-close write persist across the gap?

Same recipients, donor windows, gap and continuation protocol as 57 (M1 = replace layers L with the same-problem donor's
pre-close window). With gap G, influence can reach the free tokens either (i) directly, by free tokens attending to the
written window positions' keys/values, or (ii) indirectly, through the gap tokens, whose own states were computed while
attending to the written window. Conditions:
  M0, M1                as in 57
  KVwin   no write; at the first free step the window positions' KV (all layers) are replaced by those of an M1 run
          -> only route (i) available
  KVgap   M1 write; at the first free step the window positions' KV are restored to the natural (M0) ones
          -> only route (ii) available
  M0mA, M1mA            window keys hidden from every later query (gap and free tokens), all layers
  M0mF, M1mF            window keys hidden from free tokens only (gap tokens still read the window)
  KVwinLo / KVwinHi     KVwin restricted to layers < 20 / >= 20
  KVwinK / KVwinV       KVwin swapping only the keys / only the values (all layers)
  KVwinL<l>             KVwin at a single layer l (all key-value heads)
  KVwinH<h>             KVwin for key-value head h only, at layers 14-19
Endpoints as in 57 (close_within_64/128/256, g_rel along the free steps).
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.config import load_config
from llm_mech.continuation import (cache_positions, forced_continuation, summarize_rows, window_patch_fn, window_steps,
                                   write_cache_positions)
from llm_mech.interventions import Intervention, RuntimeState, intervention_hooks
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata
from llm_mech.v3 import assert_on_gpu, gather_positions, stable_seed, window_cache

spec = importlib.util.spec_from_file_location("m57", Path(__file__).parent / "57_rescue_matrix_v3.py")
m57 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m57)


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
    ap.add_argument("--max-pairs", type=int, default=48)
    ap.add_argument("--conditions", default="M0,M1,KVwin,KVgap,M0mA,M1mA,M0mF,M1mF")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mid", type=int, default=20, help="KVwinLo = layers < mid, KVwinHi = layers >= mid")
    ap.add_argument("--head-layers", default="14-19", help="layers for KVwinH<h>")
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
    atlas = pd.DataFrame(read_jsonl(a.prefix_atlas))
    pairs = m57.build_pairs(trajs, atlas, w, a.max_pairs, 384)
    pairs = [p for p in pairs if p["anchor"] + w + 1 + G < p["t_stop"] - 8 and p["donor_end"] - 1 - 2 * w >= 0]
    print(f"{len(pairs)} pairs")
    tag = f"{a.layers}|gap{G}|mech"
    done = set()
    if a.resume and Path(a.out).exists():
        done = {(r["pair_id"], r["condition"]) for r in read_jsonl(a.out)}
    want = a.conditions.split(",")
    for p in pairs:
        rec = trs[(p["problem_id"], p["seed"])]
        an, end = p["anchor"], p["t_stop"]
        lo, hi = window_steps(an, w)
        dtr = trs[(p["problem_id"], p["donor_seed"])]
        d_anchor = p["donor_end"] - 1 - w
        dg = gather_positions(model, dtr["prompt_token_ids"], dtr["output_token_ids"], layers, list(range(d_anchor - w, d_anchor + w + 1)))
        don = {l: window_cache(dg[l], d_anchor, w) for l in layers}
        ivs = [Intervention(layer=l, kind="patch", alpha=1.0, patch_fn=window_patch_fn(don[l], an), start_step=lo, end_step=hi)
               for l in layers]
        forced = rec["output_token_ids"][: an + w + 1 + G]
        ff = len(forced)
        n_prompt = len(rec["prompt_token_ids"])
        win_abs = [n_prompt + q for q in range(an - w, an + w + 1)]
        seed = stable_seed(p["pair_id"])

        def run(write, k, max_total, cache_hook=None, mask_from=None):
            state = RuntimeState(0)

            def cb(s):
                state.step = s
            kw = dict(prefill_upto=an - w, k=k, seed=seed, close_id=close_id, eos_id=tok.eos_token_id, max_total=max_total,
                      temperature=cfg.generation.temperature, top_p=cfg.generation.top_p, top_k=cfg.generation.top_k,
                      min_p=cfg.generation.min_p, do_sample=True, step_callback=cb, log_gate_steps=a.free_steps,
                      cache_hook=cache_hook, mask_positions=win_abs if mask_from is not None else None, mask_from_step=mask_from)
            if write:
                with intervention_hooks(model, ivs, state):
                    return forced_continuation(model, rec["prompt_token_ids"], forced, **kw)
            return forced_continuation(model, rec["prompt_token_ids"], forced, **kw)

        saved = {}

        def capture(name):
            def hook(step, past):
                if step == ff:
                    saved[name] = cache_positions(past, win_abs)
                return past
            return hook

        n_layers = len(model.model.layers)
        mid = a.mid

        def swap(name, layers=None, parts="kv", heads=None):
            def hook(step, past):
                if step == ff:
                    write_cache_positions(past, win_abs, saved[name], layers=layers, parts=parts, heads=heads)
                return past
            return hook

        need_kv = any(c.startswith("KV") for c in want)
        if need_kv and not all((p["pair_id"], c) in done for c in want if c.startswith("KV")):
            run(True, 1, ff + 1, cache_hook=capture("M1"))
            run(False, 1, ff + 1, cache_hook=capture("M0"))
        max_total = ff + a.free_steps
        specs = {"M0": (False, None, None), "M1": (True, None, None),
                 "KVwin": (False, "M1", None), "KVgap": (True, "M0", None),
                 "M0mA": (False, None, an + w + 2), "M1mA": (True, None, an + w + 2),
                 "M0mF": (False, None, ff + 1), "M1mF": (True, None, ff + 1)}
        lo_layers, hi_layers = set(range(0, mid)), set(range(mid, n_layers))
        sub = {"KVwinLo": (lo_layers, "kv"), "KVwinHi": (hi_layers, "kv"), "KVwinK": (None, "k"), "KVwinV": (None, "v")}
        for c in want:
            if (p["pair_id"], c) in done:
                continue
            if c in sub:
                lay, parts = sub[c]
                res = run(False, a.k, max_total, cache_hook=swap("M1", lay, parts))
            elif c.startswith("KVwinL") and "H" in c:
                l_, h_ = c[6:].split("H")
                res = run(False, a.k, max_total, cache_hook=swap("M1", {int(l_)}, heads=[int(h_)]))
            elif c.startswith("KVwinL"):
                res = run(False, a.k, max_total, cache_hook=swap("M1", {int(c[6:])}))
            elif c.startswith("KVwinH"):
                res = run(False, a.k, max_total, cache_hook=swap("M1", set(m57.parse_layers(a.head_layers, n_layers)), heads=[int(c[6:])]))
            else:
                write, src, mfrom = specs[c]
                res = run(write, a.k, max_total, cache_hook=swap(src) if src else None, mask_from=mfrom)
            append_jsonl({"schema_version": "v3mech", "pair_id": p["pair_id"], "problem_id": p["problem_id"], "seed": p["seed"],
                          "condition": c, "layers": tag, "k": a.k, "anchor": an, "t_stop": end, "gap": G,
                          **summarize_rows(res)}, a.out)
        print(p["pair_id"], "done", flush=True)
    write_sidecar_metadata(a.out, experiment="persistence_mechanism", model_id=cfg.model.model_id, layers=tag, k=a.k,
                           width=w, gap=G, n_pairs=len(pairs), conditions=want)


if __name__ == "__main__":
    main()
