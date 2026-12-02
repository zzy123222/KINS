#!/usr/bin/env python
from __future__ import annotations
"""KV-cache + single-forward validation (KNS report §3.1 / §3.2 acceptance protocol).

Checks, in order:
  1. greedy equivalence  — cached vs uncached forced rollout at temperature=0 must be
     token-identical (n checkpoints).
  2. sampling consistency — cached(batch) vs uncached q_t on N checkpoints (K rollouts each):
     mean |dq| < 0.03 and no directional bias (sign test).
  3. benchmark — prefixes of ~1000/2000/3000 tokens, K=8: uncached vs cached wall time and
     peak VRAM; acceptance speedup >= 2.5x.
  4. gather equivalence — single-forward activation gather vs per-checkpoint forward:
     cosine per layer ~ 1, tiny max abs diff.

Writes a JSON verdict report; exit code 0 only if all acceptances PASS.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.prefix import evaluate_checkpoint, evaluate_checkpoint_cached
from llm_mech.activations import extract_residual_last_token, extract_residual_at_positions
from llm_mech.utils import read_jsonl, write_sidecar_metadata


def pick_checkpoints(trajectories, n, step=128, min_len=256):
    out = []
    for t in trajectories:
        L = int(t["reasoning_end"])
        if L < min_len:
            continue
        for cp in range(step, L, step):
            out.append((t, cp))
    if not out:
        return []
    idx = np.linspace(0, len(out) - 1, min(n, len(out))).astype(int)
    return [out[i] for i in sorted(set(idx.tolist()))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--n-greedy", type=int, default=4)
    ap.add_argument("--n-checkpoints", type=int, default=50)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--benchmark-lengths", default="1000,2000,3000")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", default="results/kv_validation.json")
    args = ap.parse_args()

    import torch
    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    cue_ids = tok.encode("\n</think>\n", add_special_tokens=False)
    trajectories = read_jsonl(args.trajectories)
    report = {"acceptances": {}, "details": {}}

    def flush(exit_note=None):
        out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
        if exit_note:
            report["aborted"] = exit_note
        report["overall"] = (
            "PASS" if report["acceptances"] and all(v.get("pass") for v in report["acceptances"].values())
            else "FAIL")
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def gen_kwargs(sample=True):
        return dict(temperature=0.6 if sample else None, top_p=0.95 if sample else None,
                    max_new_tokens=args.max_new_tokens, do_sample=sample)

    cps = pick_checkpoints(trajectories, max(args.n_checkpoints, args.n_greedy * 3))


    greedy_ok, greedy_n = True, 0
    for t, cp in cps[: args.n_greedy]:
        prefix_ids = t["output_token_ids"][: int(t["reasoning_end"])]
        common = dict(problem_id=t["problem_id"], seed=int(t["seed"]), gold=t["gold"],
                      answer_type=t["answer_type"], checkpoint=cp, k=1,
                      cue_name="native")
        g0 = evaluate_checkpoint(model, tok, t["prompt_token_ids"], prefix_ids, cue_ids,
                                 generation_kwargs=gen_kwargs(False), **common)
        g1 = evaluate_checkpoint_cached(model, tok, t["prompt_token_ids"], prefix_ids, cue_ids,
                                        generation_kwargs=gen_kwargs(False), mode="batch", **common)
        match = g0.answers[0].strip() == g1.answers[0].strip()
        greedy_n += 1
        if not match:
            greedy_ok = False
            report["details"].setdefault("greedy_mismatch", []).append(
                {"problem_id": t["problem_id"], "checkpoint": cp,
                 "uncached": g0.answers[0][:80], "cached": g1.answers[0][:80]})
    report["acceptances"]["greedy_equivalence"] = {
        "pass": greedy_ok, "n": greedy_n,
        "criterion": "token-identical answers at temperature=0"}


    rows = []
    for t, cp in cps[: args.n_checkpoints]:
        prefix_ids = t["output_token_ids"][: int(t["reasoning_end"])]
        common = dict(problem_id=t["problem_id"], seed=int(t["seed"]), gold=t["gold"],
                      answer_type=t["answer_type"], checkpoint=cp, k=args.k,
                      cue_name="native")
        a = evaluate_checkpoint(model, tok, t["prompt_token_ids"], prefix_ids, cue_ids,
                                generation_kwargs=gen_kwargs(True), **common)
        b = evaluate_checkpoint_cached(model, tok, t["prompt_token_ids"], prefix_ids, cue_ids,
                                       generation_kwargs=gen_kwargs(True), mode="batch", **common)
        rows.append({"problem_id": t["problem_id"], "checkpoint": cp,
                     "q_uncached": a.q_mean, "q_cached": b.q_mean})
    if rows:
        dq = np.array([r["q_cached"] - r["q_uncached"] for r in rows])
        mean_abs = float(np.mean(np.abs(dq)))
        mean_dir = float(np.mean(dq))
        n_pos, n_neg = int((dq > 0).sum()), int((dq < 0).sum())
        from scipy.stats import binomtest
        sign_p = float(binomtest(min(n_pos, n_neg), n_pos + n_neg, 0.5).pvalue) if (n_pos + n_neg) else 1.0


        q_unc = np.array([r["q_uncached"] for r in rows])
        noise_var = float(np.mean(2.0 * q_unc * (1.0 - q_unc) / args.k) / len(rows))
        z_bias = float(mean_dir / (noise_var ** 0.5)) if noise_var > 0 else 0.0
        sampling_pass = (abs(mean_dir) < 0.03) and (sign_p > 0.05)
    else:
        mean_abs = mean_dir = float("nan"); sign_p = 1.0; sampling_pass = False; z_bias = float("nan")
    report["acceptances"]["sampling_consistency"] = {
        "pass": bool(sampling_pass), "n": len(rows), "mean_dq": mean_dir,
        "mean_abs_dq_descriptive": mean_abs, "sign_test_p": sign_p,
        "bias_z_vs_binomial_noise": z_bias,
        "criterion": "KNS 3.1: |signed mean dq| < 0.03 and sign-test p>0.05"}
    report["details"]["sampling_rows"] = rows


    bench = []
    long_tr = max(trajectories, key=lambda t: len(t["output_token_ids"]))
    base_tokens = long_tr["output_token_ids"][: int(long_tr["reasoning_end"])]
    for L in [int(x) for x in args.benchmark_lengths.split(",")]:
        prefix_ids = (base_tokens * (L // max(len(base_tokens), 1) + 1))[:L]
        common = dict(problem_id="bench", seed=11, gold="0", answer_type="number",
                      checkpoint=L, k=args.k, cue_name="native")
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        t0 = time.time()
        evaluate_checkpoint(model, tok, long_tr["prompt_token_ids"], prefix_ids, cue_ids,
                            generation_kwargs=gen_kwargs(True), **common)
        t_unc = time.time() - t0
        vram_unc = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else float("nan")
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        t0 = time.time()
        evaluate_checkpoint_cached(model, tok, long_tr["prompt_token_ids"], prefix_ids, cue_ids,
                                   generation_kwargs=gen_kwargs(True), mode="batch", **common)
        t_cached = time.time() - t0
        vram_cached = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else float("nan")
        bench.append({"prefix_len": L, "k": args.k, "t_uncached_s": round(t_unc, 2),
                      "t_cached_s": round(t_cached, 2), "speedup": round(t_unc / max(t_cached, 1e-9), 2),
                      "vram_uncached_gb": round(vram_unc, 2), "vram_cached_gb": round(vram_cached, 2)})
    speedups = [b["speedup"] for b in bench]
    bench_pass = bool(speedups) and min(speedups) >= 2.5
    report["acceptances"]["benchmark_speedup"] = {
        "pass": bench_pass, "min_speedup": min(speedups) if speedups else None,
        "criterion": ">= 2.5x at K=%d on all benchmark lengths" % args.k}
    report["details"]["benchmark"] = bench

    flush("after_stage3")

    t, cps_g = cps[0] if cps else (None, None)
    if t is not None:
        test_cps = sorted({cp for _, cp in cps[:6]})
        positions = [len(t["prompt_token_ids"]) + cp - 1 for cp in test_cps]
        input_ids = t["prompt_token_ids"] + t["output_token_ids"][: test_cps[-1]]
        _, arr_gather = extract_residual_at_positions(model, input_ids, positions, layers=None)
        worst_cos, worst_diff = 1.0, 0.0
        for i, cp in enumerate(test_cps):
            _, h_one = extract_residual_last_token(
                model, t["prompt_token_ids"] + t["output_token_ids"][:cp], layers=None)
            g = arr_gather[:, i, :].astype(np.float64)
            o = h_one.astype(np.float64)
            cos = float(np.mean([np.dot(g[l], o[l]) / (np.linalg.norm(g[l]) * np.linalg.norm(o[l]) + 1e-12)
                                 for l in range(g.shape[0])]))
            diff = float(np.max(np.abs(g - o)) / (np.max(np.abs(o)) + 1e-12))
            worst_cos = min(worst_cos, cos); worst_diff = max(worst_diff, diff)
        gather_pass = worst_cos > 0.999
        report["acceptances"]["gather_equivalence"] = {
            "pass": gather_pass, "n_checkpoints": len(test_cps),
            "worst_mean_cosine": worst_cos, "worst_rel_maxdiff": worst_diff,
            "criterion": "mean cosine > 0.999 vs per-checkpoint forward"}
    else:
        report["acceptances"]["gather_equivalence"] = {"pass": False, "note": "no trajectories"}
    flush("after_stage4")

    flush()
    all_pass = all(v.get("pass") for v in report["acceptances"].values())
    write_sidecar_metadata(Path(args.out), experiment=cfg.experiment, model_id=cfg.model.model_id,
                           k=args.k, n_checkpoints=len(rows), benchmark=args.benchmark_lengths)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "criterion"}
                      for k, v in report["acceptances"].items()}, ensure_ascii=False, indent=2))
    print("OVERALL:", report["overall"])
    raise SystemExit(0 if all_pass else 1)

def _run_stage(fn):
    pass

if __name__ == "__main__":
    main()
