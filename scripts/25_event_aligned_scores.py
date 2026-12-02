#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from llm_mech.activations import load_activation_npz
from llm_mech.probes import load_direction
from llm_mech.utils import read_jsonl
from llm_mech.behavior import add_sufficiency_onset


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--activation-index',required=True); ap.add_argument('--prefix-atlas',required=True)
    ap.add_argument('--direction',required=True); ap.add_argument('--layer',type=int,required=True); ap.add_argument('--bin-width',type=int,default=64)
    ap.add_argument('--out',default='results/probes/event_aligned_scores.csv'); args=ap.parse_args()
    idx=pd.read_parquet(args.activation_index); p=pd.DataFrame(read_jsonl(args.prefix_atlas)); ts=add_sufficiency_onset(p)
    df=idx.merge(ts,on=['problem_id','seed'],how='inner').dropna(subset=['t_s']).copy(); v,_=load_direction(args.direction)
    scores=[]
    for r in df.itertuples():
        a=load_activation_npz(r.activation_path); li=a.layers.index(args.layer); scores.append(float(a.hidden[li]@v))
    df['score']=scores; df['relative_t']=df['checkpoint'].astype(int)-df['t_s'].astype(int)
    df['bin']=(np.round(df['relative_t']/args.bin_width)*args.bin_width).astype(int)
    out=df.groupby('bin').agg(n=('score','size'),score_mean=('score','mean'),score_sem=('score','sem'),q_mean=('q_mean','mean')).reset_index().sort_values('bin')
    Path(args.out).parent.mkdir(parents=True,exist_ok=True); out.to_csv(args.out,index=False); print(out.to_string(index=False))
if __name__=='__main__': main()
