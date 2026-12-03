#!/usr/bin/env python
import argparse
import json

import torch

from llm_mech.config import load_config
from llm_mech.continuation import cache_positions, forced_continuation, write_cache_positions
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import read_jsonl

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--trajectories", required=True)
ap.add_argument("--n", type=int, default=5); ap.add_argument("--out", required=True); ap.add_argument("--dtype", default=None); a = ap.parse_args()
cfg = load_config(a.config)
if a.dtype:
    cfg.model.dtype = a.dtype
L = load_model_and_tokenizer(cfg.model, cfg.cache_dir); model, tok = L.model, L.tokenizer
close_id = int(tok.encode("</think>", add_special_tokens=False)[0])
neutral = tok.encode("\n\nOkay, let me continue with the next step and look at the remaining details of the problem once more, carefully and slowly.\n\n",
                     add_special_tokens=False)
out = []
for t in list(read_jsonl(a.trajectories))[: a.n]:
    ts = min(600, int(t["reasoning_end"]) - 50); ins = tok.encode("\n\nSo the final answer is \\boxed{7}.\n\n", add_special_tokens=False)
    npr = len(t["prompt_token_ids"]); seqA = t["output_token_ids"][:ts] + ins; seqU = t["output_token_ids"][:ts] + neutral[: len(ins)]
    ff = len(seqA); span = [npr + ts + i for i in range(len(ins) - 1)]; info = {}

    def run(seq, hook=None):
        r = forced_continuation(model, t["prompt_token_ids"], seq, prefill_upto=len(seq) - 1, k=1, seed=1, close_id=close_id, eos_id=None,
                                max_total=len(seq) + 1, do_sample=False, log_gate_steps=1, cache_hook=hook)
        return float(r.gate_logit[0, 0])
    saved = {}

    def cap(step, past):
        if step == ff:
            saved["A"] = cache_positions(past, span); info["cache_len"] = int(past.get_seq_length())
        return past

    def capu(step, past):
        if step == ff:
            saved["U"] = cache_positions(past, span)
        return past
    def put(key):
        def h(s, p):
            if s == ff:
                write_cache_positions(p, span, saved[key], layers=None, parts="kv")
            return p
        return h
    base = run(seqA, cap); run(seqU, capu)
    ident = run(seqA, put("A")); swap = run(seqA, put("U"))
    dev = next(model.parameters()).device; ids = t["prompt_token_ids"] + seqA
    with torch.inference_mode():
        lg = model(input_ids=torch.tensor([ids], device=dev)).logits[0, -1].float()
        o1 = model(input_ids=torch.tensor([ids[:-1]], device=dev), use_cache=True)
        lc = model(input_ids=torch.tensor([ids[-1:]], device=dev), past_key_values=o1.past_key_values, use_cache=True).logits[0, -1].float()
    full = float(lg[close_id]); dl = (lc - lg).abs(); pf, pc = torch.softmax(lg, -1)[close_id].item(), torch.softmax(lc, -1)[close_id].item()
    out.append(dict(traj=f"{t['problem_id']}__s{t['seed']}", dtype=str(next(model.parameters()).dtype), cache_len=info["cache_len"], expected_cache_len=npr + ff - 1,
                    close_logit_cached=base, close_logit_full_forward=full, close_logit_identity_write=ident, close_logit_neutral_write=swap,
                    vocab_logit_mae=float(dl.mean()), vocab_logit_max=float(dl.max()), close_prob_full=pf, close_prob_cached=pc,
                    close_prob_absdiff=abs(pf - pc), same_argmax=bool(int(lg.argmax()) == int(lc.argmax()))))
    print(json.dumps(out[-1]), flush=True)
json.dump(out, open(a.out, "w"), indent=1)
