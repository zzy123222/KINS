#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from llm_mech.activations import load_activation_npz
from llm_mech.probes import load_direction


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--source-direction',required=True); ap.add_argument('--target-index',required=True)
    ap.add_argument('--target-layer',type=int,required=True); ap.add_argument('--procrustes-R'); ap.add_argument('--label-col',default='q_mean')
    ap.add_argument('--threshold',type=float,default=0.8); ap.add_argument('--out',default='results/rewiring/probe_transfer.csv'); args=ap.parse_args()
    v,_=load_direction(args.source_direction)
    if args.procrustes_R:
        R=np.load(args.procrustes_R); v=R.T@v if R.shape[0]==len(v) else v@R
        v=v/(np.linalg.norm(v)+1e-12)
    df=pd.read_parquet(args.target_index); scores=[]; labels=[]
    for r in df.itertuples():
        a=load_activation_npz(r.activation_path); li=a.layers.index(args.target_layer); scores.append(float(a.hidden[li]@v)); labels.append(int(getattr(r,args.label_col)>=args.threshold))
    auc=roc_auc_score(labels,scores)
    out=pd.DataFrame([{'target_layer':args.target_layer,'n':len(labels),'auc':auc}]); Path(args.out).parent.mkdir(parents=True,exist_ok=True); out.to_csv(args.out,index=False)
    print(out.to_string(index=False))
if __name__=='__main__': main()
