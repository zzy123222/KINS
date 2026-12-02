#!/usr/bin/env python
from __future__ import annotations
import argparse, random
from pathlib import Path
from tqdm import tqdm

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.probes import load_direction
from llm_mech.interventions import Intervention, RuntimeState, intervention_hooks, random_orthogonal_direction
from llm_mech.generation import generate_manual, infer_reasoning_end
from llm_mech.verifier import verify_answer
from llm_mech.utils import read_jsonl, append_jsonl, write_sidecar_metadata


def random_unit_direction(dim: int, seed: int):
    import numpy as np
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim)
    return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)


def sample_trajectories(rows, limit, sample_seed):
    if limit is None or limit >= len(rows):
        return rows
    rng = random.Random(sample_seed)
    out = rng.sample(rows, limit)
    out.sort(key=lambda r: (r["problem_id"], int(r["seed"])))
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    ap.add_argument("--trajectories",required=True)
    ap.add_argument("--direction",required=True)
    ap.add_argument("--layer",type=int,required=True)
    ap.add_argument("--kind",choices=["steer","ablate"],required=True)
    ap.add_argument("--event",choices=["start","sufficiency","absolute"],default="sufficiency")
    ap.add_argument("--prefix-atlas")
    ap.add_argument("--absolute-start",type=int,default=0)
    ap.add_argument("--absolute-end",type=int,default=128)
    ap.add_argument("--alphas",default=None)
    ap.add_argument("--limit",type=int,default=100)
    ap.add_argument("--sample-seed",type=int,default=17,help="seed for random trajectory subsampling")


    ap.add_argument("--random-controls",type=int,default=None,
                    help="N random directions; default cfg.intervention.random_controls; use 20+ for paper claims")
    ap.add_argument("--random-kind",choices=["orthogonal","unit"],default="orthogonal",
                    help="orthogonal = orthogonal to the real direction (stricter); unit = plain random")
    ap.add_argument("--random-alphas",default=None,
                    help="comma list; default: same as --alphas. Restrict to control cost.")
    ap.add_argument("--random-seed-base",type=int,default=99000)
    ap.add_argument("--out",default="results/interventions/sweep.jsonl")
    ap.add_argument("--resume",action="store_true")
    args=ap.parse_args()

    cfg=load_config(args.config)
    loaded=load_model_and_tokenizer(cfg.model,cfg.cache_dir)
    model,tok=loaded.model,loaded.tokenizer
    direction,scale=load_direction(args.direction)

    alphas=[float(x) for x in args.alphas.split(",")] if args.alphas else list(cfg.intervention.alpha_grid)
    n_random=args.random_controls if args.random_controls is not None else int(cfg.intervention.random_controls)
    random_alphas=[float(x) for x in args.random_alphas.split(",")] if args.random_alphas else alphas

    ts_map={}
    if args.event=="sufficiency":
        import pandas as pd
        from llm_mech.behavior import add_sufficiency_onset
        assert args.prefix_atlas, "--prefix-atlas required for --event sufficiency"
        pts=pd.DataFrame(read_jsonl(args.prefix_atlas))
        ts=add_sufficiency_onset(pts,cfg.prefix.suff_threshold,cfg.prefix.stability_points)
        ts_map={(r.problem_id,int(r.seed)):None if pd.isna(r.t_s) else int(r.t_s) for r in ts.itertuples()}

    trs=sample_trajectories(read_jsonl(args.trajectories),args.limit,args.sample_seed)


    roster=[("main",direction)]
    for i in range(n_random):
        if args.random_kind=="orthogonal":
            roster.append((f"rand{i:02d}",random_orthogonal_direction(direction,seed=args.random_seed_base+i)))
        else:
            roster.append((f"rand{i:02d}",random_unit_direction(len(direction),args.random_seed_base+i)))

    done=set()
    if args.resume and Path(args.out).exists():
        for r in read_jsonl(args.out):
            done.add((r["problem_id"],int(r["seed"]),r["direction_id"],float(r["alpha"])))

    n_total=sum(len(trs)*(len(alphas) if name=="main" else len(random_alphas)) for name,_ in roster)
    print(f"Planned generations: {n_total} ({len(trs)} traj x [main:{len(alphas)} alphas + {n_random} random x {len(random_alphas)} alphas])")

    for tr in tqdm(trs,desc="intervention"):
        if args.event=="start":
            start,end=0,max(0,cfg.intervention.window_end)
        elif args.event=="absolute":
            start,end=args.absolute_start,args.absolute_end
        else:
            t=ts_map.get((tr["problem_id"],int(tr["seed"])))
            if t is None: continue
            start=max(0,t+cfg.intervention.window_start); end=max(start,t+cfg.intervention.window_end)
        for name,dvec in roster:
            use_alphas=alphas if name=="main" else random_alphas
            for alpha in use_alphas:
                if (tr["problem_id"],int(tr["seed"]),name,float(alpha)) in done:
                    continue
                state=RuntimeState(0)
                iv=Intervention(layer=args.layer,kind=args.kind,direction=dvec,alpha=alpha,scale=scale,start_step=start,end_step=end)
                def cb(step): state.step=step
                with intervention_hooks(model,[iv],state):
                    res=generate_manual(model,tok,tr["prompt_token_ids"],seed=int(tr["seed"]),
                                        temperature=cfg.generation.temperature,top_p=cfg.generation.top_p,
                                        top_k=cfg.generation.top_k,min_p=cfg.generation.min_p,
                                        max_new_tokens=cfg.generation.max_new_tokens,do_sample=cfg.generation.do_sample,
                                        step_callback=cb)
                ok,pred=verify_answer(res.text,tr["gold"],tr["answer_type"])
                rend=infer_reasoning_end(tok,res.output_ids)
                append_jsonl({
                    "problem_id":tr["problem_id"],"seed":int(tr["seed"]),"layer":args.layer,
                    "kind":args.kind,"alpha":alpha,"scale":scale,"start_step":start,"end_step":end,
                    "direction_id":name,"random_control":name!="main",
                    "random_kind":None if name=="main" else args.random_kind,
                    "reasoning_tokens":rend,"is_correct":bool(ok),
                    "pred":pred,"output_text":res.text,"output_token_ids":res.output_ids,
                },args.out)
    write_sidecar_metadata(args.out,experiment=cfg.experiment,model_id=cfg.model.model_id,
                           layer=args.layer,kind=args.kind,event=args.event,
                           n_random_controls=n_random,random_kind=args.random_kind,
                           alphas=alphas,limit=args.limit,sample_seed=args.sample_seed)
    print(f"Done -> {args.out}")

if __name__=="__main__": main()
