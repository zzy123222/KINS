#!/usr/bin/env python
from __future__ import annotations
"""Plan v23: long-budget sensitivity. For every trajectory of a plan-v18 run that was truncated at 4096 tokens, natural decoding is
continued from its own 4096 tokens up to --total tokens (same sampling), and the close position and final-answer correctness are
recorded, so natural accuracy can be evaluated at 8192 and 16384 tokens and compared with self-statement commit."""
import argparse
import json
from pathlib import Path

import torch

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import append_jsonl, read_jsonl, seed_everything
from llm_mech.v3 import assert_on_gpu, stable_seed
from llm_mech.verifier import verify_answer

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--trajectories", required=True); ap.add_argument("--v18", required=True)
ap.add_argument("--total", type=int, default=16384); ap.add_argument("--out", required=True); ap.add_argument("--resume", action="store_true")
a = ap.parse_args()
cfg = load_config(a.config); L = load_model_and_tokenizer(cfg.model, cfg.cache_dir); model, tok = L.model, L.tokenizer; assert_on_gpu(model)
close_id = int(tok.encode("</think>", add_special_tokens=False)[0])
trs = {f"{t['problem_id']}__s{t['seed']}": t for t in read_jsonl(a.trajectories)}
done = {r["tid"] for r in read_jsonl(a.out)} if a.resume and Path(a.out).exists() else set()
for line in open(a.v18):
    r = json.loads(line)
    if not r["truncated"] or r["tid"] in done:
        continue
    t = trs[r["tid"]]; ids = t["prompt_token_ids"] + t["output_token_ids"]
    seed_everything(stable_seed(r["tid"]))
    with torch.no_grad():
        out = model.generate(torch.tensor([ids], device=model.device), max_new_tokens=a.total - len(t["output_token_ids"]), do_sample=True,
                             temperature=cfg.generation.temperature, top_p=cfg.generation.top_p, pad_token_id=tok.eos_token_id)
    full = t["output_token_ids"] + out[0, len(ids):].tolist()
    cpos = full.index(close_id) if close_id in full else None
    ans = tok.decode(full[cpos + 1:], skip_special_tokens=True) if cpos is not None else ""
    ok = bool(verify_answer(ans, t["gold"], t["answer_type"])[0]) if cpos is not None else False
    append_jsonl(dict(tid=r["tid"], close_pos=cpos, total_len=len(full), correct_after_close=ok,
                      v18_correct=sum(r["commit_correct"]) / len(r["commit_correct"]), v18_tokens=sum(r["commit_tokens"]) / len(r["commit_tokens"])), a.out)
    print(r["tid"], cpos, ok, flush=True)
    del out; torch.cuda.empty_cache()
