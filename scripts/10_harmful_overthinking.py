#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from llm_mech.utils import read_jsonl, write_sidecar_metadata
from llm_mech.behavior import classify_transition


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix-atlas", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--high", type=float, default=0.8)
    ap.add_argument("--drop", type=float, default=0.5)
    ap.add_argument("--stability-points", type=int, default=2)
    ap.add_argument("--legacy-c2w", action="store_true",
                    help="historical definition: any high point plus final wrong; never use for primary analysis")
    ap.add_argument("--out", default="results/behavioral/harmful_classes_strict.csv")
    args = ap.parse_args()
    p = pd.DataFrame(read_jsonl(args.prefix_atlas))
    t = pd.DataFrame(read_jsonl(args.trajectories))
    out = classify_transition(
        p, t, args.high, args.drop, args.stability_points,
        strict_c2w=not args.legacy_c2w,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    write_sidecar_metadata(
        args.out, high=args.high, drop=args.drop, stability_points=args.stability_points,
        strict_c2w=not args.legacy_c2w,
        c2w_definition="stable high followed by stable drop and final wrong",
    )
    print(out["transition"].value_counts(dropna=False).to_string())
    print("\ntruncation by class:")
    print(out.groupby("transition")["is_truncated"].agg(["count", "mean"]).to_string())


if __name__ == "__main__":
    main()
