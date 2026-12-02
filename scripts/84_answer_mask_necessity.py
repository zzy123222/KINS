#!/usr/bin/env python
from __future__ import annotations
"""Necessity test in natural trajectories: does natural closing depend on later tokens reading the model's own answer
statement?

Trajectories: correct, completed, with a first explicit answer marker m ('\\boxed{', 'final answer', 'Final Answer',
'Therefore,') at m >= 300 and t_stop - m >= 64. The trajectory is teacher-forced to m + after, then K continuations are
sampled (shared seed) under:
  N0     no mask
  MA     the answer-statement span [m - before, m + after) hidden from every later query (all layers)
  MC     a control span of the same length, shift tokens earlier, hidden the same way
Endpoints: close within 64/128/256 free steps (natural reference: t_stop - (m + after)).
Options (exploratory, after plan v13): --anchor last continues from the last marker with t_stop - m >= 64 instead of the
first; --mask-all adds MAall (every marker span up to m hidden) and MCall (the same spans shifted earlier, minus any
overlap with answer spans).
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from llm_mech.config import load_config
from llm_mech.continuation import forced_continuation, summarize_rows
from llm_mech.generation import find_subsequence
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata
from llm_mech.v3 import assert_on_gpu, stable_seed

MARKERS = ["\\boxed{", "final answer", "Final Answer", "Therefore,"]


def merge_chunks(parts: list[dict]) -> dict:
    if len(parts) == 1:
        return parts[0]
    out = {}
    for key in parts[0]:
        vals = [q.get(key) for q in parts]
        if any(isinstance(v, list) for v in vals):
            out[key] = sum((v for v in vals if isinstance(v, list)), [])
        else:
            num = [float(v) for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
            out[key] = float(np.mean(num)) if num else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--before", type=int, default=8)
    ap.add_argument("--after", type=int, default=24)
    ap.add_argument("--shift", type=int, default=200)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--free-steps", type=int, default=256)
    ap.add_argument("--max-n", type=int, default=120)
    ap.add_argument("--anchor", choices=["first", "last"], default="first")
    ap.add_argument("--mask-all", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--k-chunk", type=int, default=0, help="run the K continuations in chunks of this size (GPU memory); chunk c uses seed+c, identical across conditions; 0 = one batch (default, unchanged behaviour)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    assert_on_gpu(model)
    close_id = int(tok.encode("</think>", add_special_tokens=False)[0])
    subs = [tok.encode(m, add_special_tokens=False) for m in MARKERS]
    done = set()
    if a.resume and Path(a.out).exists():
        done = {(r["traj"], r["condition"]) for r in read_jsonl(a.out)}
    seen_pid, n = set(), 0
    for t in read_jsonl(a.trajectories):
        if not t.get("is_correct") or t.get("is_truncated") or t["problem_id"] in seen_pid:
            continue
        end = int(t["reasoning_end"]); seq = t["output_token_ids"][:end]
        if a.anchor == "first":
            pos = [i for s in subs for i in [find_subsequence(seq, s)] if i is not None]
        else:
            pos = sorted({i for s in subs for i in range(len(seq) - len(s) + 1) if seq[i:i + len(s)] == s})
            pos = [p for p in pos if end - p >= 64]
        if not pos:
            continue
        m = min(pos) if a.anchor == "first" else max(pos)
        if m < 300 or end - m < 64 or m - a.before - a.shift < 50:
            continue
        seen_pid.add(t["problem_id"]); n += 1
        if n > a.max_n:
            break
        tid = f"{t['problem_id']}__s{t['seed']}"
        npr = len(t["prompt_token_ids"])


        forced = t["output_token_ids"][: m + a.after + 1]
        span = list(range(m - a.before, m + a.after))
        masks = {"N0": None, "MA": [npr + q for q in span], "MC": [npr + q - a.shift for q in span]}
        n_all = None
        if a.mask_all:
            occ = sorted({i for s in subs for i in range(m + 1) if seq[i:i + len(s)] == s})
            ans = sorted({q for p in occ for q in range(max(p - a.before, 0), min(p + a.after, len(forced) - 1))})
            ctl = sorted({q - a.shift for q in ans if q - a.shift >= 0} - set(ans))
            masks.update({"MAall": [npr + q for q in ans], "MCall": [npr + q for q in ctl]})
            n_all = [len(occ), len(ans), len(ctl)]
        for c, mp in masks.items():
            if (tid, c) in done:
                continue
            kc = a.k_chunk or a.k; parts = []
            for ci in range((a.k + kc - 1) // kc):
                res = forced_continuation(model, t["prompt_token_ids"], forced, prefill_upto=len(forced) - 1, k=min(kc, a.k - ci * kc),
                                          seed=stable_seed(tid) + ci, close_id=close_id, eos_id=tok.eos_token_id,
                                          max_total=len(forced) + a.free_steps, temperature=cfg.generation.temperature,
                                          top_p=cfg.generation.top_p, top_k=cfg.generation.top_k, min_p=cfg.generation.min_p,
                                          do_sample=True, log_gate_steps=a.free_steps, mask_positions=mp,
                                          mask_from_step=len(forced) if mp else None)
                parts.append(summarize_rows(res)); del res; torch.cuda.empty_cache()
            summ = merge_chunks(parts)
            append_jsonl({"traj": tid, "problem_id": t["problem_id"], "seed": t["seed"], "condition": c, "marker_pos": m,
                          "t_stop": end, "natural_latency": end - len(forced), "k": a.k, "n_all": n_all, **summ}, a.out)
        print(tid, "done", flush=True)
    write_sidecar_metadata(a.out, experiment="answer_mask_necessity", model_id=cfg.model.model_id, before=a.before, after=a.after,
                           shift=a.shift, k=a.k, n=min(n, a.max_n))


if __name__ == "__main__":
    main()
