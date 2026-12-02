#!/usr/bin/env python
from __future__ import annotations
import argparse
from tqdm import tqdm

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.interventions import Intervention, RuntimeState, intervention_hooks, head_ablation_hook
from llm_mech.generation import generate_manual, infer_reasoning_end
from llm_mech.verifier import verify_answer
from llm_mech.utils import read_jsonl, append_jsonl


def run_once(model,tok,tr,cfg,state,context):
    def cb(s): state.step=s
    with context:
        res=generate_manual(model,tok,tr["prompt_token_ids"],seed=int(tr["seed"]),
                            temperature=cfg.generation.temperature,top_p=cfg.generation.top_p,
                            top_k=cfg.generation.top_k,min_p=cfg.generation.min_p,
                            max_new_tokens=cfg.generation.max_new_tokens,do_sample=cfg.generation.do_sample,
                            step_callback=cb)
    ok,pred=verify_answer(res.text,tr["gold"],tr["answer_type"])
    return res,ok,pred


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True); ap.add_argument("--trajectories",required=True)
    ap.add_argument("--layers",required=True,help="comma-separated top layers")
    ap.add_argument("--component",choices=["attn","mlp","head"],required=True)
    ap.add_argument("--heads",default="0,1,2,3",help="used only for head scan")
    ap.add_argument("--start",type=int,default=0); ap.add_argument("--end",type=int,default=256)
    ap.add_argument("--limit",type=int,default=50); ap.add_argument("--out",default="results/circuits/component_scan.jsonl")
    args=ap.parse_args(); cfg=load_config(args.config)
    loaded=load_model_and_tokenizer(cfg.model,cfg.cache_dir); model,tok=loaded.model,loaded.tokenizer
    layers=[int(x) for x in args.layers.split(",")]; heads=[int(x) for x in args.heads.split(",")]
    for tr in tqdm(read_jsonl(args.trajectories)[:args.limit],desc="component scan"):
        for layer in layers:
            if args.component in {"attn","mlp"}:
                state=RuntimeState(0)
                iv=Intervention(layer=layer,kind="zero_module",start_step=args.start,end_step=args.end,component=args.component)
                res,ok,pred=run_once(model,tok,tr,cfg,state,intervention_hooks(model,[iv],state))
                append_jsonl({"problem_id":tr["problem_id"],"seed":tr["seed"],"layer":layer,"component":args.component,
                              "reasoning_tokens":infer_reasoning_end(tok,res.output_ids),"is_correct":bool(ok),"pred":pred},args.out)
            else:
                for head in heads:
                    state=RuntimeState(0)
                    ctx=head_ablation_hook(model,layer,head,state,args.start,args.end)
                    res,ok,pred=run_once(model,tok,tr,cfg,state,ctx)
                    append_jsonl({"problem_id":tr["problem_id"],"seed":tr["seed"],"layer":layer,"component":"head","head":head,
                                  "reasoning_tokens":infer_reasoning_end(tok,res.output_ids),"is_correct":bool(ok),"pred":pred},args.out)
    print(f"Done -> {args.out}")
if __name__=="__main__": main()
