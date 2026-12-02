#!/usr/bin/env python
from __future__ import annotations
import argparse
import json
from pathlib import Path

from tqdm import tqdm

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.prefix import (
    PrefixPoint, evaluate_checkpoint, evaluate_checkpoint_cached, coarse_checkpoints,
    find_event_intervals, refine_grid, resolve_cue,
)
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata


def key(pid, seed, checkpoint, cue):
    return (str(pid), int(seed), int(checkpoint), str(cue))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--out", default="results/prefix_sufficiency/prefix_atlas.jsonl")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--forced-max-new-tokens", type=int, default=512)
    ap.add_argument("--cue", default=None, choices=["native", "nl", "hybrid"],
                    help="forced-stop cue variant (default: config prefix.cue). "
                         "Run the atlas twice with native and nl to obtain the doc2 §5.3 robustness pair.")
    ap.add_argument("--prior", default=None, choices=["uniform", "jeffreys"],
                    help="Beta prior for q posterior (default: config prefix.beta_prior)")
    ap.add_argument("--densify-gray", action="store_true",
                    help="KNS interpretation 3.2: add refine points (step 32, K=refine_k) around "
                         "gray-zone q in [0.55,0.90] to lift t_s coverage (max 12 new points/traj)")
    ap.add_argument("--rollout-mode", default=None,
                    choices=["cached", "cached-sequential", "uncached"],
                    help="forced-rollout engine (default: config prefix.rollout_mode). "
                         "cached = one prefill + K batched decodes (KNS 3.1); "
                         "cached-sequential = cache reuse with exact per-rollout seed parity; "
                         "uncached = legacy per-rollout full forward")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cue_name, cue_text = resolve_cue(args.cue or cfg.prefix.cue)
    prior = args.prior or cfg.prefix.beta_prior
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    trajectories = read_jsonl(args.trajectories)
    close_ids = tok.encode(cue_text, add_special_tokens=False)


    existing: dict[tuple, dict] = {}
    if Path(args.out).exists():
        for r in read_jsonl(args.out):
            existing[key(r["problem_id"], r["seed"], r["checkpoint"], r.get("cue", "hybrid"))] = r
    done = set(existing) if args.resume else set()

    gen = dict(
        temperature=cfg.generation.temperature, top_p=cfg.generation.top_p,
        top_k=cfg.generation.top_k, max_new_tokens=args.forced_max_new_tokens,
        do_sample=cfg.generation.do_sample,
    )

    rollout_mode = args.rollout_mode or cfg.prefix.rollout_mode

    def eval_point(tr, checkpoint, k):
        common = dict(
            problem_id=tr["problem_id"], seed=int(tr["seed"]), gold=tr["gold"],
            answer_type=tr["answer_type"], checkpoint=checkpoint, k=k,
            generation_kwargs=gen, cue_name=cue_name, prior=prior,
        )
        prefix_ids = tr["output_token_ids"][: int(tr["reasoning_end"])]
        if rollout_mode == "uncached":
            return evaluate_checkpoint(model, tok, tr["prompt_token_ids"], prefix_ids, close_ids, **common)
        mode = "sequential" if rollout_mode == "cached-sequential" else "batch"
        return evaluate_checkpoint_cached(model, tok, tr["prompt_token_ids"], prefix_ids, close_ids,
                                          mode=mode, **common)

    n_rollouts = 0
    for tr in tqdm(trajectories, desc=f"prefix atlas [{cue_name}/{prior}]"):
        reasoning = tr["output_token_ids"][: int(tr["reasoning_end"])]
        coarse_pts = coarse_checkpoints(len(reasoning), cfg.prefix.coarse_step)

        pts_obj: list[PrefixPoint] = []
        for x in existing.values():
            if x["problem_id"] == tr["problem_id"] and int(x["seed"]) == int(tr["seed"]) \
               and x.get("cue", "hybrid") == cue_name:
                fields = {k: x[k] for k in PrefixPoint.__dataclass_fields__.keys() if k in x}
                pts_obj.append(PrefixPoint(**fields))

        for cp in coarse_pts:
            if key(tr["problem_id"], tr["seed"], cp, cue_name) in done:
                continue
            pt = eval_point(tr, cp, cfg.prefix.coarse_k)
            n_rollouts += cfg.prefix.coarse_k
            append_jsonl(pt.to_dict(), args.out)
            pts_obj.append(pt)
            done.add(key(tr["problem_id"], tr["seed"], cp, cue_name))


        events = find_event_intervals(
            pts_obj, rise=cfg.prefix.suff_threshold, drop=cfg.prefix.drop_threshold,
            max_events=cfg.prefix.max_refine_events,
        )
        refine_targets: set[int] = set()
        for lo, hi, _kind in events:
            refine_targets.update(refine_grid(lo, hi, cfg.prefix.refine_step))
        for cp in sorted(refine_targets):
            if key(tr["problem_id"], tr["seed"], cp, cue_name) in done:
                continue
            pt = eval_point(tr, cp, cfg.prefix.refine_k)
            n_rollouts += cfg.prefix.refine_k
            append_jsonl(pt.to_dict(), args.out)
            pts_obj.append(pt)
            done.add(key(tr["problem_id"], tr["seed"], cp, cue_name))

        if args.densify_gray:
            gray = sorted({p2.checkpoint for p2 in pts_obj if 0.55 <= p2.q_mean <= 0.90})
            gray_targets: set[int] = set()
            for cp in gray:
                for d in (-64, -32, 32, 64):
                    t2 = cp + d
                    if 0 < t2 < len(reasoning):
                        gray_targets.add(t2)
            for cp in sorted(gray_targets)[:12]:
                if key(tr["problem_id"], tr["seed"], cp, cue_name) in done:
                    continue
                pt = eval_point(tr, cp, cfg.prefix.refine_k)
                n_rollouts += cfg.prefix.refine_k
                append_jsonl(pt.to_dict(), args.out)
                pts_obj.append(pt)
                done.add(key(tr["problem_id"], tr["seed"], cp, cue_name))

    write_sidecar_metadata(
        args.out, experiment=cfg.experiment, model_id=cfg.model.model_id,
        cue=cue_name, cue_text=cue_text, prior=prior, rollout_mode=rollout_mode,
        n_forced_rollouts=n_rollouts, out=str(args.out),
    )
    print(f"Done -> {args.out} (cue={cue_name}, prior={prior}, forced rollouts={n_rollouts})")

if __name__ == "__main__":
    main()
