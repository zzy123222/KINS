#!/usr/bin/env python
from __future__ import annotations
"""Full S/G double-intervention matrix (doc2 §9.6).

Conditions (6 = doc2's 5-condition table + standalone G_OE):
  control            S+  G+    baseline (fresh generation, no hooks active)
  S_KO               S-  G+    ablate v_S        -> S causally contributes to stopping?
  G_KO               S+  G-    ablate v_G        -> is G closer to the execution end?
  G_OE               S+  G++   steer v_G         -> gain-of-function on the gate
  S_KO_plus_G_OE     S-  G++   rescue direction: if this restores stopping, S acts upstream of G
  S_OE_plus_G_KO     S++ G-    reverse combo: if this CANNOT restore stopping, G is downstream

Windows: prefer event alignment at each trajectory's own t_s (--event-align, default);
absolute [start,end] remains available for quick checks. Alphas are per-lever CLI knobs.
"""
import argparse, random
from pathlib import Path
from tqdm import tqdm

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.probes import load_direction
from llm_mech.interventions import Intervention, RuntimeState, intervention_hooks
from llm_mech.generation import generate_manual, infer_reasoning_end
from llm_mech.verifier import verify_answer
from llm_mech.utils import read_jsonl, append_jsonl, write_sidecar_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",required=True); ap.add_argument("--trajectories",required=True)
    ap.add_argument("--suff-direction",required=True); ap.add_argument("--gate-direction",required=True)
    ap.add_argument("--suff-layer",type=int,required=True); ap.add_argument("--gate-layer",type=int,required=True)
    ap.add_argument("--suff-ablate-alpha",type=float,default=1.0)
    ap.add_argument("--gate-ablate-alpha",type=float,default=1.0)
    ap.add_argument("--suff-steer-alpha",type=float,default=1.0)
    ap.add_argument("--gate-steer-alpha",type=float,default=1.0)
    ap.add_argument("--event-align",action="store_true",default=True,
                    help="align both intervention windows to each trajectory's t_s (doc2 §8.4)")
    ap.add_argument("--no-event-align",dest="event_align",action="store_false")
    ap.add_argument("--prefix-atlas",help="required for --event-align")
    ap.add_argument("--start",type=int,default=0); ap.add_argument("--end",type=int,default=256)
    ap.add_argument("--limit",type=int,default=100)
    ap.add_argument("--sample-seed",type=int,default=17)
    ap.add_argument("--out",default="results/interventions/epistasis.jsonl")
    ap.add_argument("--resume",action="store_true")
    args = ap.parse_args(); cfg=load_config(args.config)

    ts_map={}
    if args.event_align:
        import pandas as pd
        from llm_mech.behavior import add_sufficiency_onset
        assert args.prefix_atlas, "--prefix-atlas required with event alignment"
        pts=pd.DataFrame(read_jsonl(args.prefix_atlas))
        ts=add_sufficiency_onset(pts,cfg.prefix.suff_threshold,cfg.prefix.stability_points)
        ts_map={(r.problem_id,int(r.seed)):None if pd.isna(r.t_s) else int(r.t_s) for r in ts.itertuples()}

    loaded=load_model_and_tokenizer(cfg.model,cfg.cache_dir); model,tok=loaded.model,loaded.tokenizer
    vs,ss=load_direction(args.suff_direction); vg,sg=load_direction(args.gate_direction)

    def ivs_for(condition, start, end):
        S_KO   = Intervention(args.suff_layer,"ablate",vs,args.suff_ablate_alpha,ss,start,end)
        S_OE   = Intervention(args.suff_layer,"steer", vs,args.suff_steer_alpha, ss,start,end)
        G_KO   = Intervention(args.gate_layer,"ablate",vg,args.gate_ablate_alpha,sg,start,end)
        G_OE   = Intervention(args.gate_layer,"steer", vg,args.gate_steer_alpha, sg,start,end)
        return {
            "control":        [],
            "S_KO":           [S_KO],
            "G_KO":           [G_KO],
            "G_OE":           [G_OE],
            "S_KO_plus_G_OE": [S_KO, G_OE],
            "S_OE_plus_G_KO": [S_OE, G_KO],
        }[condition]

    trs_all=read_jsonl(args.trajectories)
    if args.limit is not None and args.limit<len(trs_all):
        rng=random.Random(args.sample_seed)
        trs=rng.sample(trs_all,args.limit); trs.sort(key=lambda r:(r["problem_id"],int(r["seed"])))
    else:
        trs=trs_all

    conditions=["control","S_KO","G_KO","G_OE","S_KO_plus_G_OE","S_OE_plus_G_KO"]
    done=set()
    if args.resume and Path(args.out).exists():
        for r in read_jsonl(args.out):
            done.add((r["problem_id"],int(r["seed"]),r["condition"]))

    for tr in tqdm(trs,desc="epistasis"):
        if args.event_align:
            t=ts_map.get((tr["problem_id"],int(tr["seed"])))
            if t is None: continue
            start=max(0,t+cfg.intervention.window_start); end=max(start,t+cfg.intervention.window_end)
        else:
            start,end=args.start,args.end
        for name in conditions:
            if (tr["problem_id"],int(tr["seed"]),name) in done:
                continue
            ivs=ivs_for(name,start,end)
            state=RuntimeState(0)
            def cb(s): state.step=s
            with intervention_hooks(model,ivs,state):
                res=generate_manual(model,tok,tr["prompt_token_ids"],seed=int(tr["seed"]),temperature=cfg.generation.temperature,
                                    top_p=cfg.generation.top_p,top_k=cfg.generation.top_k,min_p=cfg.generation.min_p,
                                    max_new_tokens=cfg.generation.max_new_tokens,do_sample=cfg.generation.do_sample,step_callback=cb)
            ok,pred=verify_answer(res.text,tr["gold"],tr["answer_type"])
            append_jsonl({"problem_id":tr["problem_id"],"seed":int(tr["seed"]),"condition":name,
                          "window":[start,end],"event_aligned":bool(args.event_align),
                          "reasoning_tokens":infer_reasoning_end(tok,res.output_ids),"is_correct":bool(ok),"pred":pred,
                          "output_text":res.text},args.out)
    write_sidecar_metadata(args.out,experiment=cfg.experiment,model_id=cfg.model.model_id,
                           suff_layer=args.suff_layer,gate_layer=args.gate_layer,
                           alphas=dict(suff_ablate=args.suff_ablate_alpha,gate_ablate=args.gate_ablate_alpha,
                                       suff_steer=args.suff_steer_alpha,gate_steer=args.gate_steer_alpha),
                           event_aligned=args.event_align,conditions=conditions,
                           limit=args.limit,sample_seed=args.sample_seed)
    print(f"Done -> {args.out}")

if __name__=="__main__": main()
