#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from llm_mech.utils import read_jsonl
from llm_mech.behavior import add_sufficiency_onset


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--prefix-atlas',required=True); ap.add_argument('--trajectories',required=True)
    ap.add_argument('--threshold',type=float,default=0.8); ap.add_argument('--stability-points',type=int,default=2)
    ap.add_argument('--out',default='results/behavioral/sufficiency_gap.csv'); args=ap.parse_args()
    p=pd.DataFrame(read_jsonl(args.prefix_atlas)); t=pd.DataFrame(read_jsonl(args.trajectories))
    ts=add_sufficiency_onset(p,args.threshold,args.stability_points)
    m=t.merge(ts,on=['problem_id','seed'],how='left')
    m['gap_tokens']=m['reasoning_tokens']-m['t_s']
    m['normalized_gap']=m['gap_tokens']/m['reasoning_tokens'].clip(lower=1)
    m['post_sufficiency_fraction']=(m['reasoning_tokens']-m['t_s'])/m['reasoning_tokens'].clip(lower=1)
    Path(args.out).parent.mkdir(parents=True,exist_ok=True); m.to_csv(args.out,index=False)
    valid=m[m['t_s'].notna()]
    if 'is_correct' in m.columns: valid=valid[valid['is_correct']==True]
    if 'is_truncated' in m.columns:
        trunc=float(m['is_truncated'].mean()) if m['is_truncated'].dtype!=object else float('nan')
        print('truncation rate (all):',trunc,'| KNS gate: <5% overall, <10% for MATH')
    print('N trajectories:',len(m),'correct with t_s:',len(valid))
    if len(valid):
        print('median gap:',float(valid['gap_tokens'].median()))
        print('fraction gap>128:',float((valid['gap_tokens']>128).mean()))
        print('fraction normalized_gap>0.15:',float((valid['normalized_gap']>0.15).mean()))
if __name__=='__main__': main()
