#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from llm_mech.utils import read_jsonl, write_jsonl
from llm_mech.behavior import add_sufficiency_onset


def nearest_activation(index_df, pid, seed, checkpoint):
    g=index_df[(index_df.problem_id==pid)&(index_df.seed.astype(int)==int(seed))].copy()
    if g.empty: return None
    g['dist']=(g['checkpoint'].astype(int)-int(checkpoint)).abs()
    return g.sort_values('dist').iloc[0]


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--trajectories',required=True); ap.add_argument('--prefix-atlas',required=True)
    ap.add_argument('--activation-index',required=True); ap.add_argument('--min-gap',type=int,default=128)
    ap.add_argument('--out',default='results/interventions/rescue_pairs.jsonl'); args=ap.parse_args()
    tr=pd.DataFrame(read_jsonl(args.trajectories)); p=pd.DataFrame(read_jsonl(args.prefix_atlas)); idx=pd.read_parquet(args.activation_index)
    ts=add_sufficiency_onset(p); tr=tr.merge(ts,on=['problem_id','seed'],how='left')
    rows=[]
    for pid,g in tr.groupby('problem_id'):
        gg=g[(g.is_correct==True)&g.t_s.notna()].copy()
        if len(gg)<2: continue
        gg=gg.sort_values('reasoning_tokens')
        donor=gg.iloc[0]; recip=gg.iloc[-1]
        if int(recip.reasoning_tokens)-int(donor.reasoning_tokens)<args.min_gap: continue
        dact=nearest_activation(idx,pid,int(donor.seed),int(donor.t_s))
        if dact is None: continue
        rows.append({
            'recipient_problem_id':pid,'recipient_seed':int(recip.seed),
            'donor_problem_id':pid,'donor_seed':int(donor.seed),
            'donor_activation_path':str(dact.activation_path),
            'donor_checkpoint':int(dact.checkpoint),'patch_step':int(recip.t_s),
            'recipient_reasoning_tokens':int(recip.reasoning_tokens),'donor_reasoning_tokens':int(donor.reasoning_tokens),
            'note':'same-problem/same-answer pair; patch before final answer to reduce answer-identity confounding'
        })
    write_jsonl(rows,args.out); print(f'Saved {len(rows)} pairs -> {args.out}')
if __name__=='__main__': main()
