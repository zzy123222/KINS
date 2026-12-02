#!/usr/bin/env python
from __future__ import annotations
"""Self-statement commit (plan v18): a zero-overhead trigger. When the model's own reasoning first contains an extractable
answer statement ('\\boxed{X}' or 'the answer is X'), insert "So the final answer is \\boxed{X}." right after that sentence and
let the model continue (K_cont continuations) to its own close and final answer. One trajectory per problem, all outcomes.
Outcomes: natural tokens/correctness (truncated = wrong); commit tokens (insertion point + inserted + tokens to the close,
capped at free_steps) and final-answer correctness (X if no close within free_steps); exit reference = stop at the
statement and answer X. Trajectories without a statement are unchanged (policy does not fire)."""
import argparse
import re
from pathlib import Path

from llm_mech.config import load_config
from llm_mech.continuation import forced_continuation
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata
from llm_mech.v3 import assert_on_gpu, stable_seed
from llm_mech.verifier import extract_boxed, verify_answer

PAT = re.compile(r"(?:final answer|answer)\s+(?:is|should be|=)\s*:?\s*(.{1,60}?)(?:\.\s|\.$|\n|$)", re.I)


def clean(x):
    x = x.strip().strip("$").replace("\\(", "").replace("\\)", "").strip().rstrip(".,;:")
    return x if x and len(x) <= 60 and any(ch.isalnum() for ch in x) else None


def first_statement(text):
    c = []
    i = text.find("\\boxed{")
    if i >= 0:
        x = extract_boxed(text[i:i + 200])
        if x:
            c.append((i, i + 7 + len(x) + 1, x))
    for m in PAT.finditer(text):
        x = clean(m.group(1))
        if x:
            c.append((m.start(), m.end(), x)); break
    if not c:
        return None
    s, e, x = min(c)
    nxt = [j for j in (text.find(".", e), text.find("\n", e)) if 0 <= j < e + 80]
    return (min(nxt) + 1 if nxt else e), x


def token_index(tok, seq, char_pos):
    lo, hi = 0, len(seq)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(seq[:mid], skip_special_tokens=False)) >= char_pos:
            hi = mid
        else:
            lo = mid + 1
    return lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--k-cont", type=int, default=2)
    ap.add_argument("--free-steps", type=int, default=1024)
    ap.add_argument("--answer-steps", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    assert_on_gpu(model)
    close_id = int(tok.encode("</think>", add_special_tokens=False)[0])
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
        end = int(t["reasoning_end"]); seq = t["output_token_ids"][:end]
        trunc = bool(t.get("is_truncated")); nat_ok = bool(t.get("is_correct")) and not trunc
        row = {"tid": tid, "problem_id": t["problem_id"], "seed": t["seed"], "gold": t["gold"], "truncated": trunc,
               "natural_tokens": end, "natural_correct": nat_ok}
        st = first_statement(tok.decode(seq, skip_special_tokens=False))
        j = token_index(tok, seq, st[0]) if st else None
        if st is None or j >= end - 8:
            row.update(triggered=False, commit_tokens=[end] * a.k_cont, commit_correct=[nat_ok] * a.k_cont,
                       commit_closed=[not trunc] * a.k_cont, exit_tokens=end, exit_correct=nat_ok)
        else:
            X = st[1]
            x_ok = bool(verify_answer(f"\\boxed{{{X}}}", t["gold"], t["answer_type"])[0])
            forced = seq[:j] + tok.encode(f"\n\nSo the final answer is \\boxed{{{X}}}.\n\n", add_special_tokens=False)
            res = forced_continuation(model, t["prompt_token_ids"], forced, prefill_upto=len(forced) - 1, k=a.k_cont,
                                      seed=stable_seed(tid), close_id=close_id, eos_id=tok.eos_token_id,
                                      max_total=len(forced) + a.free_steps + a.answer_steps,
                                      temperature=cfg.generation.temperature, top_p=cfg.generation.top_p,
                                      top_k=cfg.generation.top_k, min_p=cfg.generation.min_p, do_sample=True,
                                      log_gate_steps=8, stop_on_close=False, keep_ids=True)
            toks, corr, closed = [], [], []
            for i, s in enumerate(res.output_ids):
                cs = res.close_step[i]
                if cs is None or cs - len(forced) >= a.free_steps:
                    toks.append(len(forced) + a.free_steps); corr.append(x_ok); closed.append(False)
                else:
                    toks.append(cs); closed.append(True)
                    corr.append(bool(verify_answer(tok.decode(s[cs + 1:], skip_special_tokens=True), t["gold"], t["answer_type"])[0]))
            row.update(triggered=True, trigger_c=j, committed=X, committed_correct=x_ok, commit_tokens=toks,
                       commit_correct=corr, commit_closed=closed, exit_tokens=j, exit_correct=x_ok)
        row["overhead_tokens"] = 0
        append_jsonl(row, a.out)
        print(tid, "done", flush=True)
    write_sidecar_metadata(a.out, experiment="self_commit", model_id=cfg.model.model_id, k_cont=a.k_cont,
                           free_steps=a.free_steps, n=a.n)


if __name__ == "__main__":
    main()
