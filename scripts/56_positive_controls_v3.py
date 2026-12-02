#!/usr/bin/env python
from __future__ import annotations
"""Protocol v3 positive controls (memo 6, N7): can ANY write move the native gate?

Recipients: correct, completed 7B trajectories with stable t_s and OGap >= 384; anchor =
mid-OGap. Every condition teacher-forces the recipient's natural tokens through the window
[anchor-w, anchor+w] and then samples K continuations (shared seed per recipient).

  M0            no intervention
  PC1_L{l}_a{a} steer along the </think> unembedding direction (final-norm gain applied)
                during the first 64 free steps; alpha in units of the mean residual norm
  PC2_L{l}_a{a} steer along the held-out "pre-close" direction (mean of the 32 states before
                natural </think> minus mid-trajectory states, 7B Confirm-B trajectories)
  NCdir_L{l}    norm-matched random direction, same window/alpha as PC2
  PC3_L{l}_{k}  same-trajectory time transplant: the recipient's OWN pre-close window is
                written into its mid-OGap window (replace alpha=1 / interp alpha=0.5)
  PC3_Lblk      replace at every layer >= 13 (block)
  NCraw_L{l}    historical v2 form h + 0.5*h_preclose (additive raw residual)

Primary endpoint: closure within 64/128/256 free steps; g_rel curve from the first free step.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.config import load_config
from llm_mech.continuation import forced_continuation, summarize_rows, window_patch_fn, window_steps
from llm_mech.interventions import Intervention, RuntimeState, intervention_hooks
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata
from llm_mech.v3 import (assert_on_gpu, gather_positions, preclose_direction, select_recipients, stable_seed,
                         unembedding_direction, window_cache)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sentinel_7b_exp.yaml")
    ap.add_argument("--trajectories", default="results/behavioral/sentinel7b_trajs.jsonl")
    ap.add_argument("--prefix-atlas", default="results/prefix_sufficiency/sentinel7b_native.jsonl")
    ap.add_argument("--direction-trajectories", default="results/behavioral/sentinel7bB_trajs.jsonl")
    ap.add_argument("--n-recipients", type=int, default=24)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--free-steps", type=int, default=256)
    ap.add_argument("--steer-steps", type=int, default=64)
    ap.add_argument("--conditions", default="all")
    ap.add_argument("--directions-out", default="artifacts/v3_directions_7b.npz")
    ap.add_argument("--out", default="results/interventions/positive_controls_v3_7b.jsonl")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    assert_on_gpu(model)
    close_id = tok.encode("</think>", add_special_tokens=False)
    assert len(close_id) == 1
    close_id = int(close_id[0])
    n_layers = len(model.model.layers)
    last = n_layers - 1
    w = args.width

    trajs = list(read_jsonl(args.trajectories))
    trs = {(t["problem_id"], int(t["seed"])): t for t in trajs}
    atlas = pd.DataFrame(read_jsonl(args.prefix_atlas))
    recips = select_recipients(trajs, atlas, width=w, max_n=args.n_recipients)
    print(f"{len(recips)} recipients; natural latency median "
          f"{np.median([r['natural_latency'] for r in recips]):.0f}")

    dir_layers = [13, 19, 24]
    if Path(args.directions_out).exists():
        z = np.load(args.directions_out)
        pre = {l: {"direction": z[f"pre_L{l}"], "resid_norm": float(z[f"norm_L{l}"])} for l in dir_layers}
        unemb = z["unemb"]
        norms = {int(k[6:]): float(z[k]) for k in z.files if k.startswith("normL_")}
    else:
        held = [t for t in read_jsonl(args.direction_trajectories)
                if t["problem_id"] not in {r["problem_id"] for r in recips}]
        pre = preclose_direction(model, held, dir_layers)
        unemb = unembedding_direction(model, close_id)
        norms = {}
        g = gather_positions(model, trs[(recips[0]["problem_id"], recips[0]["seed"])]["prompt_token_ids"],
                             trs[(recips[0]["problem_id"], recips[0]["seed"])]["output_token_ids"],
                             [19, last], list(range(200, 260)))
        for l in (19, last):
            norms[l] = float(np.mean([np.linalg.norm(v) for v in g[l].values()]))
        Path(args.directions_out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.directions_out, unemb=unemb,
                 **{f"pre_L{l}": pre[l]["direction"] for l in dir_layers},
                 **{f"norm_L{l}": pre[l]["resid_norm"] for l in dir_layers},
                 **{f"normL_{l}": v for l, v in norms.items()})
        print({l: (pre[l]["raw_norm"], pre[l]["resid_norm"], pre[l]["n_traj"]) for l in dir_layers}, norms)
    rng = np.random.default_rng(0)
    rand19 = rng.normal(size=unemb.shape).astype(np.float32)
    rand19 /= np.linalg.norm(rand19)

    done = set()
    if args.resume and Path(args.out).exists():
        done = {(r["rid"], r["condition"]) for r in read_jsonl(args.out)}

    def free_window(r):
        return r["first_free"], r["first_free"] + args.steer_steps - 1

    for rec in recips:
        t = trs[(rec["problem_id"], rec["seed"])]
        a = rec["anchor"]
        end = rec["t_stop"]
        forced = t["output_token_ids"][: a + w + 1]
        lo, hi = window_steps(a, w)
        g = gather_positions(model, t["prompt_token_ids"], t["output_token_ids"], list(range(13, n_layers)),
                             list(range(end - 1 - 2 * w, end)))
        own_pre = {l: window_cache(g[l], end - 1 - w, w) for l in g}
        seed = stable_seed(rec["rid"])

        conds: dict[str, list[Intervention]] = {"M0": []}
        flo, fhi = free_window(rec)
        for l, alphas in ((last, (0.05, 0.1, 0.2, 0.4, 0.8)), (19, (0.1, 0.2, 0.4, 0.8))):
            for al in alphas:
                conds[f"PC1_L{l}_a{al}"] = [Intervention(layer=l, kind="steer", direction=unemb, alpha=al,
                                                         scale=norms[l], start_step=flo, end_step=fhi)]
        for l, alphas in ((19, (0.1, 0.2)), (13, (0.2,)), (24, (0.2,))):
            for al in alphas:
                conds[f"PC2_L{l}_a{al}"] = [Intervention(layer=l, kind="steer", direction=pre[l]["direction"],
                                                         alpha=al, scale=pre[l]["resid_norm"],
                                                         start_step=flo, end_step=fhi)]
        conds["NCdir_L19_a0.2"] = [Intervention(layer=19, kind="steer", direction=rand19, alpha=0.2,
                                                scale=pre[19]["resid_norm"], start_step=flo, end_step=fhi)]
        for l in (13, 19):
            for name, al in (("replace", 1.0), ("interp", 0.5)):
                conds[f"PC3_L{l}_{name}"] = [Intervention(layer=l, kind="patch", alpha=al,
                                                          patch_fn=window_patch_fn(own_pre[l], a),
                                                          start_step=lo, end_step=hi)]
        conds["PC3_Lblk_replace"] = [Intervention(layer=l, kind="patch", alpha=1.0,
                                                  patch_fn=window_patch_fn(own_pre[l], a),
                                                  start_step=lo, end_step=hi) for l in range(13, n_layers)]
        conds["NCraw_L19"] = [Intervention(layer=19, kind="add", alpha=0.5, patch_fn=window_patch_fn(own_pre[19], a),
                                           start_step=lo, end_step=hi)]
        if args.conditions != "all":
            keep = set(args.conditions.split(","))
            conds = {k: v for k, v in conds.items() if k in keep}

        for cname, ivs in conds.items():
            if (rec["rid"], cname) in done:
                continue
            state = RuntimeState(0)

            def cb(s):
                state.step = s

            kw = dict(prefill_upto=a - w, k=args.k, seed=seed, close_id=close_id, eos_id=tok.eos_token_id,
                      max_total=a + w + 1 + args.free_steps, temperature=cfg.generation.temperature,
                      top_p=cfg.generation.top_p, top_k=cfg.generation.top_k, min_p=cfg.generation.min_p,
                      do_sample=True, step_callback=cb, log_gate_steps=args.free_steps)
            if ivs:
                with intervention_hooks(model, ivs, state):
                    res = forced_continuation(model, t["prompt_token_ids"], forced, **kw)
            else:
                res = forced_continuation(model, t["prompt_token_ids"], forced, **kw)
            s = summarize_rows(res)
            curve = np.nanmean(res.gate_rel, axis=0)
            append_jsonl({
                "schema_version": "v3", "rid": rec["rid"], "problem_id": rec["problem_id"], "seed": rec["seed"],
                "condition": cname, "k": args.k, "anchor": a, "t_s": rec["t_s"], "t_stop": end,
                "first_free": res.first_free_step, "natural_latency": rec["natural_latency"],
                "fired_steps": int(sum(state.fired_steps.values())), **s,
                "eos_latency": [None if e is None else e - res.first_free_step for e in res.eos_step],
                "g_rel_curve16": [None if np.isnan(x) else round(float(x), 3) for x in curve[::16]],
            }, args.out)
        print(rec["rid"], "done", flush=True)

    write_sidecar_metadata(args.out, schema_version="v3", experiment="positive_controls_v3",
                           model_id=cfg.model.model_id, n_recipients=len(recips), k=args.k, width=w,
                           free_steps=args.free_steps, steer_steps=args.steer_steps,
                           anchor="t_s + (t_stop - t_s)//2", forced_prefix="natural tokens through window end",
                           directions=args.directions_out)
    print(f"Done -> {args.out}")


if __name__ == "__main__":
    main()
