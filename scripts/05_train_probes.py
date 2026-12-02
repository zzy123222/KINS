#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.activations import load_activation_npz
from llm_mech.config import load_config
from llm_mech.probes import (
    fit_logistic_layer, fit_position_baseline, save_probe, cosine,
    bootstrap_auroc_by_group,
)
from llm_mech.utils import write_sidecar_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--activation-index", required=True)
    ap.add_argument("--task", choices=["sufficiency", "stop"], default="sufficiency")
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--layers", default="all", help="all or comma-separated subset (e.g. 18,20,22,24) to bound memory")
    ap.add_argument("--cue", default=None, help="restrict to prefix points obtained with this forced-stop cue variant")
    ap.add_argument("--bootstrap-reps", type=int, default=1000)
    ap.add_argument("--outdir", default="results/probes")
    ap.add_argument("--allow-degenerate-split", action="store_true",
                    help="SMOKE TESTS ONLY: allow non-grouped split when <3 problems present")
    args = ap.parse_args()

    cfg = load_config(args.config)
    df = pd.read_parquet(args.activation_index)
    if args.cue is not None and "cue" in df.columns:
        df = df[df["cue"] == args.cue].reset_index(drop=True)
    groups = df["problem_id"].astype(str).to_numpy()

    if args.task == "sufficiency":
        y = (df["q_mean"].to_numpy(float) >= cfg.prefix.suff_threshold).astype(int)
    else:
        remaining = df["reasoning_tokens"].to_numpy(int) - df["checkpoint"].to_numpy(int)
        y = (remaining <= args.horizon).astype(int)


    first = load_activation_npz(df["activation_path"].iloc[0])
    all_layers = list(first.layers)
    if args.layers == "all":
        keep_layers = all_layers
    else:
        keep_layers = [int(x) for x in args.layers.split(",")]
        missing = [l for l in keep_layers if l not in all_layers]
        if missing:
            raise SystemExit(f"Layers {missing} not present in activation files. Available: {all_layers}")
    keep_idx = [all_layers.index(l) for l in keep_layers]

    est_gb = len(df) * len(keep_layers) * first.hidden.shape[1] * 4 / 1e9
    print(f"Loading {len(df)} events x {len(keep_layers)} layers x d={first.hidden.shape[1]} (~{est_gb:.1f} GB fp32)")
    mats = []
    for p in df["activation_path"]:
        r = load_activation_npz(p)
        mats.append(r.hidden[keep_idx])
    X = np.stack(mats, axis=0)
    del mats

    outdir = Path(args.outdir) / f"{args.task}{'_h'+str(args.horizon) if args.task=='stop' else ''}"
    outdir.mkdir(parents=True, exist_ok=True)

    baseline = fit_position_baseline(
        df["checkpoint"].to_numpy(int), df["reasoning_tokens"].to_numpy(int), y, groups,
        val_fraction=cfg.probe.val_fraction, test_fraction=cfg.probe.test_fraction,
        random_state=cfg.probe.random_state, allow_degenerate=args.allow_degenerate_split,
    )
    bl_groups = np.asarray(groups)[baseline["test_indices"]]
    bl_low, bl_high = bootstrap_auroc_by_group(
        y[baseline["test_indices"]], baseline["test_prob"], bl_groups,
        reps=args.bootstrap_reps, seed=cfg.probe.random_state,
    )
    pd.DataFrame([{
        "task": args.task, "horizon": args.horizon,
        "val_auc": baseline["val_auc"], "test_auc": baseline["test_auc"],
        "test_auc_ci_low": bl_low, "test_auc_ci_high": bl_high,
        "test_accuracy": baseline["test_accuracy"], "ece": baseline["ece"]
    }]).to_csv(outdir / "position_baseline.csv", index=False)

    summary = []
    for li_pos, li in enumerate(keep_layers):
        p = fit_logistic_layer(
            X[:, li_pos, :], y, groups,
            c_grid=cfg.probe.c_grid,
            val_fraction=cfg.probe.val_fraction, test_fraction=cfg.probe.test_fraction,
            random_state=cfg.probe.random_state, allow_degenerate=args.allow_degenerate_split,
        )
        test_groups = np.asarray(groups)[p["test_indices"]]
        ci_low, ci_high = bootstrap_auroc_by_group(
            y[p["test_indices"]], p["test_prob"], test_groups,
            reps=args.bootstrap_reps, seed=cfg.probe.random_state,
        )
        p["test_auc_ci_low"] = ci_low
        p["test_auc_ci_high"] = ci_high
        save_probe(p, outdir / f"layer_{li:03d}.npz",
                   metadata={"layer": li, "task": args.task, "horizon": args.horizon,
                             "test_auc_ci": [ci_low, ci_high]})
        summary.append({
            "layer": li, "task": args.task, "horizon": args.horizon,
            "val_auc": p["val_auc"], "test_auc": p["test_auc"],
            "test_auc_ci_low": ci_low, "test_auc_ci_high": ci_high,
            "test_accuracy": p["test_accuracy"], "ece": p["ece"],
            "projection_std": p["projection_std"], "c": p["c"],
        })
    pd.DataFrame(summary).to_csv(outdir / "summary.csv", index=False)
    write_sidecar_metadata(outdir / "summary.csv", experiment=cfg.experiment,
                           model_id=cfg.model.model_id, task=args.task, horizon=args.horizon,
                           layers=keep_layers, cue=args.cue, n_events=len(df))
    print("Position-only baseline test AUROC:", baseline["test_auc"])
    print(pd.DataFrame(summary).sort_values("test_auc", ascending=False).head(10).to_string(index=False))

if __name__ == "__main__":
    main()
