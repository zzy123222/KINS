#!/usr/bin/env python
from __future__ import annotations
"""Plan v31A: masking of strictly detected answer statements against matched intermediate conclusions.

Strict answer statements are a boxed answer or '(final) answer is / should be / would be / = X' with X not a judgement word
(the rule of llm_mech-free function strict_spans below, fixed before validation). Intermediate conclusions are 'Therefore,'
spans that contain no strict statement and not the gold answer string. The trajectory is continued from the last strict
statement m (m >= 300, t_stop - m >= 64), and every span before the continuation is hidden from later queries under:
  N0 no mask; MS all strict statement spans; MI as many intermediate-conclusion spans as there are strict spans (the nearest
  ones in position); MC the strict spans shifted 200 tokens earlier minus overlaps with any marker span; MB every broad-marker
  span (the definition of plans v14/v24/v25).
"""
import argparse
import re
from pathlib import Path

from llm_mech.config import load_config
from llm_mech.continuation import forced_continuation, summarize_rows
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata
from llm_mech.v3 import assert_on_gpu, stable_seed

STRICT = re.compile(r"\\boxed\{|\b(?:final answer|answer)\s+(?:is|should be|would be|=)\s*:?\s*(?!(?:correct|right|wrong|incorrect|not|"
                    r"probably|likely|still|that|this|what|a|an|the|to|in|also|indeed\b)\b)\S", re.I)
BROAD = ["\\boxed{", "final answer", "Final Answer", "Therefore,"]


def char_map(tok, ids):
    pieces = [tok.decode([i]) for i in ids]
    starts, n = [], 0
    for p in pieces:
        starts.append(n); n += len(p)
    return "".join(pieces), starts


def tok_at(starts, c):
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if starts[mid] <= c:
            lo = mid
        else:
            hi = mid - 1
    return lo


def strict_spans(text, starts):
    return sorted({tok_at(starts, m.start()) for m in STRICT.finditer(text)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--trajectories", required=True)
    ap.add_argument("--before", type=int, default=8); ap.add_argument("--after", type=int, default=24); ap.add_argument("--shift", type=int, default=200)
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--free-steps", type=int, default=256); ap.add_argument("--max-n", type=int, default=120)
    ap.add_argument("--chunk", type=int, default=8); ap.add_argument("--out", required=True); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reverse", action="store_true"); ap.add_argument("--other", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config); L = load_model_and_tokenizer(cfg.model, cfg.cache_dir); model, tok = L.model, L.tokenizer; assert_on_gpu(model)
    close_id = int(tok.encode("</think>", add_special_tokens=False)[0])
    done = {(r["traj"], r["condition"]) for r in read_jsonl(a.out)} if a.resume and Path(a.out).exists() else set()
    seen, n, todo = set(), 0, []
    for t in read_jsonl(a.trajectories):
        if not t.get("is_correct") or t.get("is_truncated") or t["problem_id"] in seen:
            continue
        end = int(t["reasoning_end"]); seq = t["output_token_ids"][:end]
        text, starts = char_map(tok, seq)
        S = [p for p in strict_spans(text, starts) if end - p >= 64]
        if not S or S[-1] < 300:
            continue
        m = S[-1]; forced = t["output_token_ids"][: m + a.after + 1]; lim = len(forced) - 1
        span = lambda p: set(range(max(p - a.before, 0), min(p + a.after, lim)))
        sp = [p for p in strict_spans(text, starts) if p <= m]
        ms = set().union(*[span(p) for p in sp])
        gold = str(t.get("gold", "")).strip()
        th = [tok_at(starts, x.start()) for x in re.finditer(r"Therefore,", text[: starts[m]])]
        inter = [p for p in th if not (span(p) & ms) and gold not in text[starts[max(p - a.before, 0)]: starts[min(p + a.after, len(starts) - 1)]]]
        if len(inter) < len(sp) or m - a.before - a.shift < 50:
            continue
        inter = sorted(inter, key=lambda p: min(abs(p - q) for q in sp))[: len(sp)]
        mi = set().union(*[span(p) for p in inter])
        broad_pos = sorted({i for b in BROAD for i in [x.start() for x in re.finditer(re.escape(b), text[: starts[m] + 1])]})
        mb = set().union(*[span(tok_at(starts, c)) for c in broad_pos]) if broad_pos else set()
        mc = {q - a.shift for q in ms if q - a.shift >= 0} - ms - mb
        seen.add(t["problem_id"]); n += 1
        if n > a.max_n:
            break
        todo.append((t, m, forced, lim, sp, {"N0": None, "MS": ms, "MI": mi, "MC": mc, "MB": mb}))
    for t, m, forced, lim, sp, masks in (reversed(todo) if a.reverse else todo):
        ms, mi, mc, mb = masks["MS"], masks["MI"], masks["MC"], masks["MB"]
        tid = f"{t['problem_id']}__s{t['seed']}"; npr = len(t["prompt_token_ids"])
        if a.other and Path(a.other).exists() and tid in {r["traj"] for r in read_jsonl(a.other)}:
            continue
        for c, mp in masks.items():
            if (tid, c) in done:
                continue
            rows = []
            for j in range(0, a.k, a.chunk):
                res = forced_continuation(model, t["prompt_token_ids"], forced, prefill_upto=lim, k=min(a.chunk, a.k - j), seed=stable_seed(tid) + j,
                                          close_id=close_id, eos_id=tok.eos_token_id, max_total=len(forced) + a.free_steps,
                                          temperature=cfg.generation.temperature, top_p=cfg.generation.top_p, top_k=cfg.generation.top_k,
                                          min_p=cfg.generation.min_p, do_sample=True, log_gate_steps=a.free_steps,
                                          mask_positions=sorted(npr + q for q in mp) if mp else None, mask_from_step=len(forced) if mp else None)
                rows.append(res)
            lat = [None if s is None else s - len(forced) for r in rows for s in r.close_step]
            append_jsonl({"traj": tid, "problem_id": t["problem_id"], "seed": t["seed"], "condition": c, "anchor": m, "n_strict": len(sp),
                          "n_masked": len(mp) if mp else 0, "sizes": [len(ms), len(mi), len(mc), len(mb)], "t_stop": end, "k": a.k, "latency": lat,
                          **{f"close_within_{h}": sum(x is not None and x < h for x in lat) / a.k for h in (64, 128, 256)}}, a.out)
        print(tid, "done", flush=True)
    write_sidecar_metadata(a.out, experiment="strict_mask_v31", model_id=cfg.model.model_id, k=a.k, free_steps=a.free_steps, n=min(n, a.max_n))


if __name__ == "__main__":
    main()
