#!/usr/bin/env python
from __future__ import annotations
"""DEER-style early-exit baseline (Dynamic Early Exit in reasoning models), on the same trajectories as a plan-v18 run.
Along the model's own trace, at every reasoning-transition token ('Wait'), a trial answer is induced by appending
"\\n</think>\\n\\n**Final Answer**\\n\\boxed{" and decoding greedily until the box closes; confidence = mean probability of the
answer tokens. At the first check with confidence >= lambda the model exits with that answer (tokens = check position);
otherwise the natural outcome stands (truncated = wrong). The natural prefix is extended incrementally in one KV cache and
cropped back after each trial, so each check costs only the trial-answer tokens."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata
from llm_mech.v3 import assert_on_gpu
from llm_mech.verifier import verify_answer


@torch.no_grad()
def run(model, ids, past):
    out = model(input_ids=torch.tensor([ids], device=model.device), past_key_values=past, use_cache=True)
    return out.logits[0, -1].float(), out.past_key_values


@torch.no_grad()
def trial(model, tok, past, inducer, max_new=24):
    logits, past = run(model, inducer, past)
    toks, probs, hnorm, depth = [], [], [], 1
    for _ in range(max_new):
        p = torch.softmax(logits, -1); t = int(torch.argmax(p)); s = tok.decode([t])
        depth += s.count("{") - s.count("}")
        if depth <= 0:
            break
        top = torch.topk(p, 20).values.double(); top = top[top >= 1e-5]
        hnorm.append(float(-(top * top.log()).sum() / np.log(max(2, len(top)))))
        toks.append(t); probs.append(float(p[t]))
        logits, past = run(model, [t], past)
    trial.certainty = 1.0 - float(np.mean(hnorm)) if hnorm else 0.0
    return tok.decode(toks).strip(), (float(np.mean(probs)) if probs else 0.0)


@torch.no_grad()
def sufficiency_score(model, tok, past, prompt_ids):
    logits, _ = run(model, prompt_ids, past)
    ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)] + [tok.encode("10", add_special_tokens=False)[0]]
    p = torch.softmax(logits[ids], -1).double().cpu().numpy()
    vals = np.arange(11, dtype=float); vals[10] = 10.0
    return float((p * vals).sum() / 10.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--v18", required=True, help="plan-v18 output defining the trajectories")
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--max-checks", type=int, default=80)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--method", choices=["deer", "trace", "dtsr"], default="deer",
                    help="deer: confidence>=lam at 'Wait'; trace: Li et al. (ACL 2026) answer-consistency+certainty rule over the last k "
                         "checks at Wait/But/Alternatively; dtsr: Xiang et al. (ACL 2026)-style self-rated sufficiency at reflection signals")
    ap.add_argument("--trace-k", type=int, default=5); ap.add_argument("--trace-alpha", type=float, default=0.7)
    ap.add_argument("--trace-threshold", type=float, default=0.8); ap.add_argument("--dtsr-tau", type=float, default=0.8)
    a = ap.parse_args()
    cfg = load_config(a.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    assert_on_gpu(model)
    words = ["Wait"] if a.method == "deer" else ["Wait", "But", "Alternatively"]
    marks = {tok.encode(w, add_special_tokens=False)[0] for w in words} | {tok.encode(" " + w, add_special_tokens=False)[0] for w in words}
    suff_prompt = tok.encode("\n</think>\n\nOn a scale from 0 to 10, how sufficient is the reasoning above for giving a correct final "
                             "answer now? Answer with a single number.\nScore: ", add_special_tokens=False)
    hist = []
    inducer = tok.encode("\n</think>\n\n**Final Answer**\n\\boxed{", add_special_tokens=False)
    trs = {f"{t['problem_id']}__s{t['seed']}": t for t in read_jsonl(a.trajectories)}
    done = {r["tid"] for r in read_jsonl(a.out)} if a.resume and Path(a.out).exists() else set()
    for line in open(a.v18):
        r = json.loads(line)
        if r["tid"] in done:
            continue
        t = trs[r["tid"]]; end = int(t["reasoning_end"]); seq = t["output_token_ids"][:end]
        nat_ok = bool(t.get("is_correct")) and not t.get("is_truncated")
        pos = [i for i, x in enumerate(seq) if x in marks and i > 0][: a.max_checks]
        row = dict(tid=r["tid"], checks=0, exited=False, tokens=end, correct=float(nat_ok), natural_correct=nat_ok,
                   natural_tokens=end, v18_correct=float(np.mean(r["commit_correct"])), v18_tokens=float(np.mean(r["commit_tokens"])))
        past, cur, hist = None, 0, []
        prompt = t["prompt_token_ids"]
        _, past = run(model, prompt, past)
        for p in pos:
            _, past = run(model, seq[cur:p], past) if p > cur else (None, past)
            cur = p; base_len = len(prompt) + cur
            if a.method == "dtsr":
                score = sufficiency_score(model, tok, past, suff_prompt); past.crop(base_len)
                if score < a.dtsr_tau:
                    row["checks"] += 1; continue
            ans, conf = trial(model, tok, past, inducer)
            past.crop(base_len)
            row["checks"] += 1
            if a.method == "trace":
                hist.append((ans, trial.certainty)); recent = hist[-a.trace_k:]
                stop = len(hist) >= a.trace_k and any(
                    a.trace_alpha * sum(x == y for x, _ in recent) / a.trace_k
                    + (1 - a.trace_alpha) * np.mean([c for x, c in recent if x == y]) >= a.trace_threshold for y in {x for x, _ in recent})
                conf = trial.certainty
            else:
                stop = a.method == "dtsr" or conf >= a.lam
            if stop and ans:
                ok = bool(verify_answer(f"\\boxed{{{ans}}}", t["gold"], t["answer_type"])[0])
                row.update(exited=True, tokens=p, correct=float(ok), answer=ans, conf=conf)
                break
        del past
        torch.cuda.empty_cache()
        append_jsonl(row, a.out)
        print(r["tid"], "done", flush=True)
    write_sidecar_metadata(a.out, experiment=f"{a.method}_baseline", model_id=cfg.model.model_id, lam=a.lam, max_checks=a.max_checks,
                           trace=(a.trace_k, a.trace_alpha, a.trace_threshold), dtsr_tau=a.dtsr_tau)


if __name__ == "__main__":
    main()
