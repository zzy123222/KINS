#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from llm_mech.activations import load_activation_npz
from llm_mech.alignment import linear_cka, orthogonal_procrustes_map


def load_index(path, layer):
    df=pd.read_parquet(path)
    rows={}
    for r in df.itertuples():
        act=load_activation_npz(r.activation_path)
        if layer not in act.layers: continue
        li=act.layers.index(layer)
        rows[(str(r.problem_id),int(r.seed),int(r.checkpoint))]=act.hidden[li]
    return rows


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--base-index",required=True); ap.add_argument("--distill-index",required=True)
    ap.add_argument("--base-layer",type=int,required=True); ap.add_argument("--distill-layer",type=int,required=True)
    ap.add_argument("--outdir",default="results/rewiring")
    args=ap.parse_args(); A=load_index(args.base_index,args.base_layer); B=load_index(args.distill_index,args.distill_layer)
    keys=sorted(set(A)&set(B)); X=np.stack([A[k] for k in keys]); Y=np.stack([B[k] for k in keys])
    if X.shape[1]!=Y.shape[1]:
        raise ValueError("Procrustes direction transfer requires equal hidden sizes. Use CKA-only or a learned rectangular map otherwise.")
    cka=linear_cka(X,Y); R=orthogonal_procrustes_map(X,Y)
    outdir=Path(args.outdir); outdir.mkdir(parents=True,exist_ok=True)
    np.save(outdir/"procrustes_R.npy",R.astype(np.float32))
    pd.DataFrame([{"base_layer":args.base_layer,"distill_layer":args.distill_layer,"n_matched":len(keys),"linear_cka":cka}]).to_csv(outdir/"alignment_summary.csv",index=False)
    print(f"Matched={len(keys)} CKA={cka:.4f}; saved -> {outdir}")
if __name__=="__main__": main()
