#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from llm_mech.activations import load_activation_npz


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--activation-index',required=True); ap.add_argument('--classes',required=True)
    ap.add_argument('--layer',type=int,required=True); ap.add_argument('--window',type=int,default=64)
    ap.add_argument('--out',default='results/probes/harmful_direction.npz'); args=ap.parse_args()
    idx=pd.read_parquet(args.activation_index); cls=pd.read_csv(args.classes)
    df=idx.merge(cls[['problem_id','seed','transition','t_drop','t_high']],on=['problem_id','seed'],how='inner')
    pos=[]; neg=[]
    for r in df.itertuples():
        anchor=r.t_drop if r.transition=='C2W' and pd.notna(r.t_drop) else r.t_high
        if pd.isna(anchor) or abs(int(r.checkpoint)-int(anchor))>args.window: continue
        act=load_activation_npz(r.activation_path)
        if args.layer not in act.layers: continue
        v=act.hidden[act.layers.index(args.layer)]
        if r.transition=='C2W': pos.append(v)
        elif r.transition=='W2C': neg.append(v)
    if not pos or not neg: raise RuntimeError('Need both C2W and W2C events in selected window.')
    vp=np.mean(pos,axis=0); vn=np.mean(neg,axis=0); d=vp-vn; d=d/(np.linalg.norm(d)+1e-12)
    allv=np.vstack([pos,neg]); scale=float(np.std(allv@d))
    Path(args.out).parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(args.out,direction=d.astype(np.float32),projection_std=scale,
                                                                                 n_c2w=len(pos),n_w2c=len(neg),layer=args.layer)
    print(f'C2W={len(pos)} W2C={len(neg)} scale={scale:.4g} -> {args.out}')
if __name__=='__main__': main()
