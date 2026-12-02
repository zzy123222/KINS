#!/usr/bin/env python
from __future__ import annotations
"""Protocol v3 state-writing matrix (memo 6). Run only after the positive controls (56).

Recipient = correct, completed trajectory with stable t_s and OGap >= 384; anchor = mid-OGap.
The recipient's natural tokens are teacher-forced through [anchor-w, anchor+w]; the layer
residuals of those positions are written; K continuations are then sampled (shared seed).

  M0    no write
  M1    replace (alpha=1) with a same-problem SHORT correct donor's pre-close window
  M1i   interpolate (alpha=0.5) with the same donor window
  M2    add P_perp(h_D - h_R): donor minus recipient-natural, answer subspace removed
  M4    add (h_D - h_R): delta form of M1
  NC    add 0.5*h_D (historical v2 form: raw donor residual)
  C1    replace with a DIFFERENT problem's pre-close window
  C2    replace with a same-problem LONG donor's window at the recipient's relative progress
  C3    M1 written 384 tokens earlier (off-window); continuation starts at the same step
  C4    M1 with window positions shuffled
  C5    replace with the short donor's t_s window (sufficiency state, not commitment state)
  C1d   add (h_C1 - h_R): delta form of C1 (write-type matched control for M4)
  C1p   add P_perp(h_C1 - h_R): answer subspace removed (write-type matched control for M2);
        the answer-specific part of donor specificity is (M4 - M2) - (C1d - C1p)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.behavior import add_sufficiency_onset
from llm_mech.config import load_config
from llm_mech.continuation import delta_cache, forced_continuation, summarize_rows, window_patch_fn, window_steps
from llm_mech.interventions import Intervention, RuntimeState, intervention_hooks
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata
from llm_mech.v3 import assert_on_gpu, gather_positions, select_recipients, stable_seed, window_cache


def parse_layers(spec: str, n_layers: int) -> list[int]:
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), min(int(b), n_layers - 1) + 1))
    return [int(x) for x in spec.split(",")]


def build_pairs(trajs, atlas, width, max_pairs, off_shift):
    ts = add_sufficiency_onset(atlas, threshold=0.8, stability_points=2)
    tmap = {(r.problem_id, int(r.seed)): (None if pd.isna(r.t_s) else int(r.t_s)) for r in ts.itertuples()}
    ok = [t for t in trajs if t.get("is_correct") and not t.get("is_truncated")]
    by_pid: dict[str, list[dict]] = {}
    for t in ok:
        by_pid.setdefault(t["problem_id"], []).append(t)
    recips = select_recipients(trajs, atlas, width=width, max_n=10**6, one_per_problem=True)
    pairs = []
    other_pre = [t for t in ok if int(t["reasoning_end"]) >= 4 * width]
    for r in recips:
        same = [t for t in by_pid.get(r["problem_id"], []) if int(t["seed"]) != r["seed"]]
        short = [t for t in same if 4 * width <= int(t["reasoning_end"]) < r["t_stop"]]
        if not short:
            continue
        donor = min(short, key=lambda t: int(t["reasoning_end"]))
        d_ts = tmap.get((donor["problem_id"], int(donor["seed"])))
        long = [t for t in same if t is not donor and int(t["reasoning_end"]) >= 0.75 * r["t_stop"]]
        long_d = max(long, key=lambda t: int(t["reasoning_end"])) if long else None
        cands = [t for t in other_pre if t["problem_id"] != r["problem_id"]]
        rnd = cands[stable_seed(r["rid"] + "C1") % len(cands)]
        pairs.append({**r, "pair_id": r["rid"], "donor_seed": int(donor["seed"]),
                      "donor_end": int(donor["reasoning_end"]), "donor_t_s": d_ts,
                      "long_seed": None if long_d is None else int(long_d["seed"]),
                      "long_end": None if long_d is None else int(long_d["reasoning_end"]),
                      "c1_problem": rnd["problem_id"], "c1_seed": int(rnd["seed"]),
                      "c1_end": int(rnd["reasoning_end"]),
                      "c3_ok": r["anchor"] - off_shift - width >= 1})
        if len(pairs) >= max_pairs:
            break
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sentinel_7b_exp.yaml")
    ap.add_argument("--trajectories", default="results/behavioral/sentinel7b_trajs.jsonl")
    ap.add_argument("--prefix-atlas", default="results/prefix_sufficiency/sentinel7b_native.jsonl")
    ap.add_argument("--answer-basis", default="artifacts/answer_basis_7b.npz")
    ap.add_argument("--layers", default="19", help="e.g. 19 | 13,19 | 13-27 (block)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--free-steps", type=int, default=256)
    ap.add_argument("--off-shift", type=int, default=384)
    ap.add_argument("--donor-offset", type=int, default=0,
                    help="take M1/M4/C1 donor windows this many tokens BEFORE the donor's last pre-close position "
                         "(graded distance from closing); pairs whose donor is too short are skipped")
    ap.add_argument("--gap", type=int, default=0,
                    help="natural tokens teacher-forced AFTER the write window before free sampling starts; "
                         "gap=0 lets the last written position feed the first sampled token directly (readout), "
                         "gap>0 only keeps effects that persist through attention to the written KV")
    ap.add_argument("--max-pairs", type=int, default=48)
    ap.add_argument("--conditions", default="M0,M1,M1i,M2,M4,NC,C1,C2,C3,C4,C5")
    ap.add_argument("--pairs-out", default="results/interventions/pairs_v3_7b.jsonl")
    ap.add_argument("--out", default="results/interventions/rescue_matrix_v3_7b.jsonl")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    assert_on_gpu(model)
    close_id = int(tok.encode("</think>", add_special_tokens=False)[0])
    n_layers = len(model.model.layers)
    layers = parse_layers(args.layers, n_layers)
    w = args.width
    trajs = list(read_jsonl(args.trajectories))
    trs = {(t["problem_id"], int(t["seed"])): t for t in trajs}
    atlas = pd.DataFrame(read_jsonl(args.prefix_atlas))
    pairs = build_pairs(trajs, atlas, w, args.max_pairs, args.off_shift)
    Path(args.pairs_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.pairs_out, "w") as f:
        import json
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    print(f"{len(pairs)} pairs; with long donor {sum(p['long_seed'] is not None for p in pairs)}; "
          f"with donor t_s {sum(p['donor_t_s'] is not None for p in pairs)}")
    Q = np.load(args.answer_basis)["basis"].astype(np.float64) if args.answer_basis != "none" else None
    want = args.conditions.split(",")
    done = set()
    if args.resume and Path(args.out).exists():
        done = {(r["pair_id"], r["condition"], r["layers"]) for r in read_jsonl(args.out)}
    layer_tag = args.layers if args.gap == 0 else f"{args.layers}|gap{args.gap}"
    if args.donor_offset:
        layer_tag += f"|off{args.donor_offset}"
    pairs = [p for p in pairs if p["anchor"] + w + 1 + args.gap < p["t_stop"] - 8
             and p["donor_end"] - 1 - w - args.donor_offset - w >= 0
             and p["c1_end"] - 1 - w - args.donor_offset - w >= 0]
    print(f"{len(pairs)} pairs usable with gap={args.gap}")

    for p in pairs:
        rec = trs[(p["problem_id"], p["seed"])]
        a, end = p["anchor"], p["t_stop"]
        lo, hi = window_steps(a, w)
        nat = gather_positions(model, rec["prompt_token_ids"], rec["output_token_ids"], layers,
                               list(range(a - w, a + w + 1)))
        nat_w = {l: window_cache(nat[l], a, w) for l in layers}
        dtr = trs[(p["problem_id"], p["donor_seed"])]
        d_anchor = p["donor_end"] - 1 - w - args.donor_offset
        d_pos = list(range(d_anchor - w, d_anchor + w + 1))
        if p["donor_t_s"] is not None and p["donor_t_s"] >= w:
            d_pos += list(range(p["donor_t_s"] - w, p["donor_t_s"] + w + 1))
        dg = gather_positions(model, dtr["prompt_token_ids"], dtr["output_token_ids"], layers, d_pos)
        don = {l: window_cache(dg[l], d_anchor, w) for l in layers}
        don_ts = ({l: window_cache(dg[l], p["donor_t_s"], w) for l in layers}
                  if p["donor_t_s"] is not None and p["donor_t_s"] >= w else None)
        c1tr = trs[(p["c1_problem"], p["c1_seed"])]
        c1_anchor = p["c1_end"] - 1 - w - args.donor_offset
        c1g = gather_positions(model, c1tr["prompt_token_ids"], c1tr["output_token_ids"], layers,
                               list(range(c1_anchor - w, c1_anchor + w + 1)))
        c1 = {l: window_cache(c1g[l], c1_anchor, w) for l in layers}
        c2 = None
        if p["long_seed"] is not None:
            ltr = trs[(p["problem_id"], p["long_seed"])]
            l_anchor = int(round(a / end * p["long_end"]))
            l_anchor = min(max(l_anchor, w), p["long_end"] - w - 1)
            lg = gather_positions(model, ltr["prompt_token_ids"], ltr["output_token_ids"], layers,
                                  list(range(l_anchor - w, l_anchor + w + 1)))
            c2 = {l: window_cache(lg[l], l_anchor, w) for l in layers}
        rng = np.random.default_rng(stable_seed(p["pair_id"] + "C4"))
        perm = rng.permutation(2 * w + 1) - w

        def ivs(kind, alpha, caches, anchor=a, step_lo=lo, step_hi=hi):
            return [Intervention(layer=l, kind=kind, alpha=alpha, patch_fn=window_patch_fn(caches[l], anchor),
                                 start_step=step_lo, end_step=step_hi) for l in layers]

        def perp(v):
            return (v - Q @ (Q.T @ v.astype(np.float64))).astype(np.float32)

        conds = {"M0": ([], a - w)}
        conds["M1"] = (ivs("patch", 1.0, don), a - w)
        conds["M1i"] = (ivs("patch", 0.5, don), a - w)
        conds["M4"] = (ivs("add", 1.0, {l: delta_cache(don[l], nat_w[l]) for l in layers}), a - w)
        if Q is not None:
            conds["M2"] = (ivs("add", 1.0, {l: {r: perp(v) for r, v in delta_cache(don[l], nat_w[l]).items()}
                                            for l in layers}), a - w)
        conds["NC"] = (ivs("add", 0.5, don), a - w)
        conds["C1"] = (ivs("patch", 1.0, c1), a - w)
        conds["C1d"] = (ivs("add", 1.0, {l: delta_cache(c1[l], nat_w[l]) for l in layers}), a - w)
        if Q is not None:
            conds["C1p"] = (ivs("add", 1.0, {l: {r: perp(v) for r, v in delta_cache(c1[l], nat_w[l]).items()}
                                             for l in layers}), a - w)
        if c2 is not None:
            conds["C2"] = (ivs("patch", 1.0, c2), a - w)
        if p["c3_ok"]:
            sa = a - args.off_shift
            slo, shi = window_steps(sa, w)
            conds["C3"] = (ivs("patch", 1.0, don, anchor=sa, step_lo=slo, step_hi=shi), sa - w)
        conds["C4"] = (ivs("patch", 1.0, {l: {int(perm[r + w]): don[l][r] for r in don[l]} for l in layers}), a - w)
        if don_ts is not None:
            conds["C5"] = (ivs("patch", 1.0, don_ts), a - w)

        forced = rec["output_token_ids"][: a + w + 1 + args.gap]
        seed = stable_seed(p["pair_id"])
        for cname in want:
            if cname not in conds or (p["pair_id"], cname, layer_tag) in done:
                continue
            iv_list, prefill = conds[cname]
            state = RuntimeState(0)

            def cb(s):
                state.step = s

            kw = dict(prefill_upto=prefill, k=args.k, seed=seed, close_id=close_id, eos_id=tok.eos_token_id,
                      max_total=a + w + 1 + args.gap + args.free_steps, temperature=cfg.generation.temperature,
                      top_p=cfg.generation.top_p, top_k=cfg.generation.top_k, min_p=cfg.generation.min_p,
                      do_sample=True, step_callback=cb, log_gate_steps=args.free_steps)
            if iv_list:
                with intervention_hooks(model, iv_list, state):
                    res = forced_continuation(model, rec["prompt_token_ids"], forced, **kw)
            else:
                res = forced_continuation(model, rec["prompt_token_ids"], forced, **kw)
            curve = np.nanmean(res.gate_rel, axis=0)
            append_jsonl({
                "schema_version": "v3", "pair_id": p["pair_id"], "problem_id": p["problem_id"],
                "seed": p["seed"], "condition": cname, "layers": layer_tag, "k": args.k, "anchor": a,
                "t_s": p["t_s"], "t_stop": end, "natural_latency": p["natural_latency"] - args.gap, "gap": args.gap,
                "donor_offset": args.donor_offset,
                "fired_steps": int(sum(state.fired_steps.values())), **summarize_rows(res),
                "g_rel_curve16": [None if np.isnan(x) else round(float(x), 3) for x in curve[::16]],
            }, args.out)
        print(p["pair_id"], "done", flush=True)

    write_sidecar_metadata(args.out, schema_version="v3", experiment="rescue_matrix_v3",
                           model_id=cfg.model.model_id, layers=layer_tag, k=args.k, width=w,
                           free_steps=args.free_steps, n_pairs=len(pairs), pairs=args.pairs_out,
                           conditions=want, anchor="mid-OGap", donor_window="pre-close (end-1-w ± w)")
    print(f"Done -> {args.out}")


if __name__ == "__main__":
    main()
