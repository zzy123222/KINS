#!/usr/bin/env python
from __future__ import annotations
"""Is the closing-like state (74) the state after the model has written its answer in the text?

For each completed trajectory: t_c (first checkpoint with c >= 0.5, from 74's *_traj.csv), the first and the last
explicit answer marker inside the reasoning ('\\boxed{', 'final answer', 'Final Answer', 'Therefore,'), t_s and t_stop.
Reports the share of trajectories whose t_c falls after the last marker, after the first marker, and the median of
t_c - last_marker; plus the share of trajectories with any marker before t_stop - 128.
"""
import argparse

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from llm_mech.generation import find_subsequence
from llm_mech.utils import read_jsonl

MARKERS = ["\\boxed{", "final answer", "Final Answer", "Therefore,"]


def all_positions(seq, sub):
    out, start = [], 0
    while True:
        i = find_subsequence(seq[start:], sub)
        if i is None:
            return out
        out.append(start + i)
        start += i + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj-csv", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--tokenizer", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer, cache_dir="/home/zzy/Public_Analysis/CS_mech_2/hf_cache", local_files_only=True)
    subs = [tok.encode(m, add_special_tokens=False) for m in MARKERS]
    tr = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(a.trajectories)}
    d = pd.read_csv(a.traj_csv)
    d = d[d.layer == a.layer]
    rows = []
    for r in d.itertuples():
        t = tr[(r.problem_id, int(r.seed))]
        seq = t["output_token_ids"][: int(t["reasoning_end"])]
        pos = sorted(p for s in subs for p in all_positions(seq, s))
        first = pos[0] if pos else None
        last = pos[-1] if pos else None
        tc = None if pd.isna(r.t_c) else int(r.t_c)
        rows.append(dict(tc=tc, first=first, last=last, end=int(r.end), t_s=None if pd.isna(r.t_s) else int(r.t_s), n_markers=len(pos)))
    x = pd.DataFrame(rows)
    has = x.dropna(subset=["tc"]).copy()
    m = has.dropna(subset=["last"])
    print(f"{a.label} L{a.layer}: completed trajectories {len(x)}, with t_c {len(has)}, with any marker {x['last'].notna().sum()}")
    print(f"  markers per trajectory median {x.n_markers.median():.0f}; share with a marker earlier than t_stop-128: {(x['first'] < x.end - 128).mean():.3f}")
    print(f"  t_c after the first marker: {(m.tc >= m['first']).mean():.3f};  t_c after the last marker: {(m.tc >= m['last']).mean():.3f}")
    print(f"  median t_c - last marker: {np.median(m.tc - m['last']):.0f} tokens (IQR {np.quantile(m.tc - m['last'], .25):.0f} .. {np.quantile(m.tc - m['last'], .75):.0f})")
    print(f"  median t_stop - last marker: {np.median(m.end - m['last']):.0f};  median t_c - first marker: {np.median(m.tc - m['first']):.0f}")
    w = m.dropna(subset=["t_s"])
    print(f"  median first marker - t_s: {np.median(w['first'] - w.t_s):.0f}; median t_c - t_s: {np.median(w.tc - w.t_s):.0f}  (n={len(w)})")


if __name__ == "__main__":
    main()
