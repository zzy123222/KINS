#!/usr/bin/env python
from __future__ import annotations
"""Answer-commit decoding: an online, oracle-free policy derived from the account (plan v17).

For each trajectory (one per problem, all outcomes: correct, wrong, truncated) the natural trace is the model's own sampled
generation, so following it to a checkpoint is equivalent to generating online with that seed. Every `step` tokens the policy
runs k forced-answer rollouts (native close cue, as in the sufficiency assay) and reads the \\boxed answers. At the first
checkpoint where at least `tau` of k agree on X, it inserts "So the final answer is \\boxed{X}." and lets the model continue
(K_cont continuations) to its own close and final answer. Outcomes per trajectory:
  natural    tokens = natural reasoning length (4096 cap if truncated), correct = natural final answer (truncated = wrong)
  commit     tokens = checkpoint + inserted + tokens to the close (cap free_steps), correct = final answer after the close
             (if no close within free_steps: the committed answer X, tokens at the cap)
  exit       early-exit reference at the same checkpoint: stop and answer X (no further reasoning)
Rollout overhead (k x generated answer tokens per evaluated checkpoint) is recorded separately.
"""
import argparse
from collections import Counter
from pathlib import Path

from llm_mech.config import load_config
from llm_mech.continuation import forced_continuation
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.prefix import _decode_with_cache, _prefill, resolve_cue
from llm_mech.utils import append_jsonl, read_jsonl, seed_everything, write_sidecar_metadata
from llm_mech.v3 import assert_on_gpu, stable_seed
from llm_mech.verifier import extract_boxed, verify_answer


def rollouts(model, tok, prompt, prefix, cue_ids, k, gen, seed):
    full = prompt + prefix + cue_ids
    past, first = _prefill(model, full)
    if k > 1:
        past.batch_repeat_interleave(k)
    seed_everything(seed)
    texts = _decode_with_cache(model, tok, past, first, full, gen, batch_size=k)
    return [extract_boxed(t) for t in texts], sum(len(tok.encode(t, add_special_tokens=False)) for t in texts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--step", type=int, default=256)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--tau", type=int, default=3)
    ap.add_argument("--k-cont", type=int, default=2)
    ap.add_argument("--free-steps", type=int, default=1024)
    ap.add_argument("--answer-steps", type=int, default=256)
    ap.add_argument("--rollout-max-new", type=int, default=384)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    assert_on_gpu(model)
    close_id = int(tok.encode("</think>", add_special_tokens=False)[0])
    cue_ids = tok.encode(resolve_cue("native")[1], add_special_tokens=False)
    gen = dict(temperature=cfg.generation.temperature, top_p=cfg.generation.top_p, top_k=cfg.generation.top_k,
               max_new_tokens=a.rollout_max_new, do_sample=True)
    trajs = sorted(read_jsonl(a.trajectories), key=lambda t: stable_seed(f"{t['problem_id']}__s{t['seed']}"))
    chosen, seen = [], set()
    for t in trajs:
        if t["problem_id"] not in seen:
            seen.add(t["problem_id"]); chosen.append(t)
    chosen = chosen[: a.n]
    done = {r["tid"] for r in read_jsonl(a.out)} if a.resume and Path(a.out).exists() else set()
    for t in chosen:
        tid = f"{t['problem_id']}__s{t['seed']}"
        if tid in done:
            continue
        end = int(t["reasoning_end"]); reasoning = t["output_token_ids"][:end]
        trunc = bool(t.get("is_truncated"))
        nat_tokens = end
        nat_correct = bool(t.get("is_correct")) and not trunc
        row = {"tid": tid, "problem_id": t["problem_id"], "seed": t["seed"], "gold": t["gold"], "truncated": trunc,
               "natural_tokens": nat_tokens, "natural_correct": nat_correct, "checkpoints": [], "overhead_tokens": 0}
        trig = None
        for c in range(a.step, end, a.step):
            ans, ov = rollouts(model, tok, t["prompt_token_ids"], reasoning[:c], cue_ids, a.k, gen, stable_seed(tid) + c)
            row["overhead_tokens"] += ov
            vals = [x for x in ans if x]
            top = Counter(vals).most_common(1)
            X, votes = (top[0] if top else (None, 0))
            row["checkpoints"].append({"c": c, "majority": X, "votes": votes, "n_boxed": len(vals)})
            if X is not None and votes >= a.tau:
                trig = (c, X); break
        if trig is None:
            row.update(triggered=False, commit_tokens=[nat_tokens] * a.k_cont, commit_correct=[nat_correct] * a.k_cont,
                       commit_closed=[not trunc] * a.k_cont, exit_tokens=nat_tokens, exit_correct=nat_correct)
        else:
            c, X = trig
            x_ok = bool(verify_answer(f"\\boxed{{{X}}}", t["gold"], t["answer_type"])[0])
            ins = tok.encode(f"\n\nSo the final answer is \\boxed{{{X}}}.\n\n", add_special_tokens=False)
            forced = reasoning[:c] + ins
            res = forced_continuation(model, t["prompt_token_ids"], forced, prefill_upto=len(forced) - 1, k=a.k_cont,
                                      seed=stable_seed(tid), close_id=close_id, eos_id=tok.eos_token_id,
                                      max_total=len(forced) + a.free_steps + a.answer_steps,
                                      temperature=cfg.generation.temperature, top_p=cfg.generation.top_p,
                                      top_k=cfg.generation.top_k, min_p=cfg.generation.min_p, do_sample=True,
                                      log_gate_steps=8, stop_on_close=False, keep_ids=True)
            toks, corr, closed = [], [], []
            for i, seq in enumerate(res.output_ids):
                cs = res.close_step[i]
                if cs is None or cs - len(forced) >= a.free_steps:
                    toks.append(len(forced) + a.free_steps); corr.append(x_ok); closed.append(False)
                else:
                    toks.append(cs)
                    after = tok.decode(seq[cs + 1:], skip_special_tokens=True)
                    corr.append(bool(verify_answer(after, t["gold"], t["answer_type"])[0])); closed.append(True)
            row.update(triggered=True, trigger_c=c, committed=X, committed_correct=x_ok, commit_tokens=toks,
                       commit_correct=corr, commit_closed=closed, exit_tokens=c, exit_correct=x_ok)
        append_jsonl(row, a.out)
        print(tid, "done", flush=True)
    write_sidecar_metadata(a.out, experiment="commit_decoding", model_id=cfg.model.model_id, step=a.step, k=a.k, tau=a.tau,
                           k_cont=a.k_cont, free_steps=a.free_steps, n=a.n)


if __name__ == "__main__":
    main()
