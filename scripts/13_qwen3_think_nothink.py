#!/usr/bin/env python
from __future__ import annotations
import argparse, copy
from pathlib import Path
from tqdm import tqdm

from llm_mech.config import load_config
from llm_mech.data import load_problems, build_standard_prompt
from llm_mech.modeling import load_model_and_tokenizer, build_chat_prompt_ids
from llm_mech.generation import generate_hf, infer_reasoning_end
from llm_mech.verifier import verify_answer
from llm_mech.utils import append_jsonl

CONDITIONS = {
    "think_official": dict(enable_thinking=True, temperature=0.6, top_p=0.95, top_k=20),
    "nothink_official": dict(enable_thinking=False, temperature=0.7, top_p=0.8, top_k=20),
    "think_matched": dict(enable_thinking=True, temperature=0.6, top_p=0.95, top_k=20),
    "nothink_matched": dict(enable_thinking=False, temperature=0.6, top_p=0.95, top_k=20),
}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--problems",required=True)
    ap.add_argument("--limit",type=int,default=100); ap.add_argument("--out",default="results/behavioral/qwen3_modes.jsonl")
    args=ap.parse_args(); cfg=load_config(args.config)
    loaded=load_model_and_tokenizer(cfg.model,cfg.cache_dir); model,tok=loaded.model,loaded.tokenizer
    for p in tqdm(load_problems(args.problems)[:args.limit],desc="Qwen3 modes"):
        text=build_standard_prompt(p)
        for cname,c in CONDITIONS.items():
            ids=build_chat_prompt_ids(tok,text,enable_thinking=c["enable_thinking"],force_think_prefix=False)
            for seed in cfg.generation.seeds:
                res=generate_hf(model,tok,ids,seed=seed,temperature=c["temperature"],top_p=c["top_p"],top_k=c["top_k"],
                                max_new_tokens=cfg.generation.max_new_tokens,do_sample=True)
                ok,pred=verify_answer(res.text,p.gold,p.answer_type)
                append_jsonl({"problem_id":p.problem_id,"dataset":p.dataset,"condition":cname,"seed":seed,
                              "enable_thinking":c["enable_thinking"],"temperature":c["temperature"],"top_p":c["top_p"],
                              "reasoning_tokens":infer_reasoning_end(tok,res.output_ids),"is_correct":bool(ok),"pred":pred,
                              "prompt_token_ids":ids,"output_token_ids":res.output_ids,"output_text":res.text},args.out)
    print(f"Done -> {args.out}")
if __name__=="__main__": main()
