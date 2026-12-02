#!/usr/bin/env python
from __future__ import annotations
"""Plan v4 candidate rule (frozen): per problem, the longest correct completed trajectory is a candidate recipient if a
different-seed correct completed trajectory of the same problem is shorter and the candidate is >= 512 tokens. The atlas is
built for candidates and for their shortest same-problem correct completed donor (the donor 57 will pick, which needs
>= 4*width tokens). Prints counts only (no accuracy / OGap statistics before the candidate list is fixed)."""
import argparse
import json

from llm_mech.utils import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--max-cand", type=int, default=10**6, help="cap on candidate problems (in sorted problem order)")
    a = ap.parse_args()
    by = {}
    for t in read_jsonl(a.trajectories):
        if t.get("is_correct") and not t.get("is_truncated"):
            by.setdefault(t["problem_id"], []).append(t)
    sel, n_cand = [], 0
    for pid, ts in sorted(by.items()):
        ts = sorted(ts, key=lambda t: int(t["reasoning_end"]))
        cand = ts[-1]
        donors = [t for t in ts[:-1] if int(t["seed"]) != int(cand["seed"]) and 4 * a.width <= int(t["reasoning_end"]) < int(cand["reasoning_end"])]
        if int(cand["reasoning_end"]) >= 512 and donors and n_cand < a.max_cand:
            sel += [cand, donors[0]]
            n_cand += 1
    for k in range(a.shards):
        with open(f"{a.out_prefix}_shard{k}.jsonl", "w") as f:
            for t in sel[2 * k::2 * a.shards] + sel[2 * k + 1::2 * a.shards]:
                f.write(json.dumps(t) + "\n")
    print(f"problems with >=1 correct completed trajectory: {len(by)}; candidates: {n_cand}; atlas trajectories: {len(sel)}; shards: {a.shards}")


if __name__ == "__main__":
    main()
