#!/usr/bin/env python
from __future__ import annotations
import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.activations import (
    extract_residual_last_token, extract_residual_at_positions,
    save_activation_npz, ActivationRecord,
)
from llm_mech.utils import read_jsonl, ensure_dir, write_sidecar_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--prefix-atlas", required=True)
    ap.add_argument("--outdir", default="artifacts/activations/resid_post")
    ap.add_argument("--layers", default="all", help="all or comma-separated layer indices")
    ap.add_argument("--extract-mode", default="single-forward",
                    choices=["single-forward", "per-checkpoint"],
                    help="single-forward: ONE forward per trajectory, gather all checkpoint "
                         "positions (KNS 3.2, O(T) instead of O(T^2)); per-checkpoint: legacy")
    args = ap.parse_args()
    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model = loaded.model
    tr = {(x["problem_id"], int(x["seed"])): x for x in read_jsonl(args.trajectories)}
    pts = read_jsonl(args.prefix_atlas)
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    outdir = ensure_dir(args.outdir)
    meta_by_key = {}

    def emit(p, path):
        meta_by_key[(p["problem_id"], int(p["seed"]), int(p["checkpoint"]))] = p
        meta_list.append({**p, "activation_path": str(path)})


    by_traj: dict[tuple, list[dict]] = {}
    for p in pts:
        by_traj.setdefault((p["problem_id"], int(p["seed"])), []).append(p)

    meta_list = []
    n_forward = 0
    for key in tqdm(sorted(by_traj), desc="activations"):
        t = tr[key]
        group = sorted(by_traj[key], key=lambda x: int(x["checkpoint"]))
        n_prompt = len(t["prompt_token_ids"])
        todo = []
        for p in group:
            cp = int(p["checkpoint"])
            path = outdir / f"{p['problem_id']}__s{p['seed']}__t{cp}.npz"
            if path.exists():
                meta_list.append({**p, "activation_path": str(path),
                                  "reasoning_tokens": int(t["reasoning_tokens"]),
                                  "final_correct": bool(t["is_correct"])})
            else:
                todo.append((p, cp, path))
        if not todo:
            continue

        if args.extract_mode == "single-forward":
            max_cp = max(cp for _, cp, _ in todo)
            input_ids = t["prompt_token_ids"] + t["output_token_ids"][:max_cp]

            positions = [n_prompt + cp - 1 for _, cp, _ in todo]
            ls, arr = extract_residual_at_positions(model, input_ids, positions, layers)
            n_forward += 1
            for i, (p, cp, path) in enumerate(todo):
                save_activation_npz(
                    ActivationRecord(p["problem_id"], int(p["seed"]), cp, ls, arr[:, i, :]), path)
                meta_list.append({**p, "activation_path": str(path),
                                  "reasoning_tokens": int(t["reasoning_tokens"]),
                                  "final_correct": bool(t["is_correct"])})
        else:
            for p, cp, path in todo:
                input_ids = t["prompt_token_ids"] + t["output_token_ids"][:cp]
                ls, hidden = extract_residual_last_token(model, input_ids, layers)
                n_forward += 1
                save_activation_npz(ActivationRecord(p["problem_id"], int(p["seed"]), cp, ls, hidden), path)
                meta_list.append({**p, "activation_path": str(path),
                                  "reasoning_tokens": int(t["reasoning_tokens"]),
                                  "final_correct": bool(t["is_correct"])})

    meta_list.sort(key=lambda m: (m["problem_id"], int(m["seed"]), int(m["checkpoint"])))
    pd.DataFrame(meta_list).to_parquet(outdir / "index.parquet", index=False)
    write_sidecar_metadata(outdir / "index.parquet", experiment=cfg.experiment,
                           model_id=cfg.model.model_id, n_events=len(meta_list),
                           extract_mode=args.extract_mode, n_forwards=n_forward)
    print(f"Saved {len(meta_list)} activation events ({n_forward} forwards, mode={args.extract_mode}) -> {outdir}")

if __name__ == "__main__":
    main()
