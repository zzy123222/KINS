#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from llm_mech.utils import read_jsonl
from llm_mech.hazard import fit_discrete_hazard


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--prefix-atlas',required=True); ap.add_argument('--trajectories',required=True)
    ap.add_argument('--horizon',type=int,default=64); ap.add_argument('--out',default='results/probes/stop_hazard.csv'); args=ap.parse_args()
    p=pd.DataFrame(read_jsonl(args.prefix_atlas)); t=pd.DataFrame(read_jsonl(args.trajectories))
    t=t[['problem_id','seed','reasoning_tokens']]
    df=p.merge(t,on=['problem_id','seed'],how='inner')
    _,tab=fit_discrete_hazard(df,args.horizon)
    Path(args.out).parent.mkdir(parents=True,exist_ok=True); tab.to_csv(args.out,index=False)
    print(tab.to_string(index=False))
if __name__=='__main__': main()
