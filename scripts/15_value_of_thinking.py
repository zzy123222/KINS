#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from llm_mech.utils import read_jsonl
from llm_mech.voc import estimate_voc
from llm_mech.activations import load_activation_npz
from llm_mech.probes import fit_ridge_probe


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--prefix-atlas",required=True); ap.add_argument("--activation-index",required=True)
    ap.add_argument("--delta",type=int,default=128); ap.add_argument("--lambda-cost",type=float,default=0.05); ap.add_argument("--budget",type=int,default=4096)
    ap.add_argument("--outdir",default="results/voc")
    args=ap.parse_args(); outdir=Path(args.outdir); outdir.mkdir(parents=True,exist_ok=True)
    points=pd.DataFrame(read_jsonl(args.prefix_atlas)); voc=estimate_voc(points,args.delta,args.lambda_cost,args.budget)
    voc.to_parquet(outdir/"voc_labels.parquet",index=False)
    idx=pd.read_parquet(args.activation_index)
    df=idx.merge(voc,on=["problem_id","seed","checkpoint"],how="inner")
    acts=[load_activation_npz(p) for p in df["activation_path"]]
    X=np.stack([a.hidden for a in acts]); groups=df["problem_id"].astype(str).to_numpy(); y=df["voc"].to_numpy(float)
    rows=[]
    for li in range(X.shape[1]):
        p=fit_ridge_probe(X[:,li,:],y,groups)
        np.savez_compressed(outdir/f"layer_{li:03d}.npz",direction=p["direction"],projection_std=p["projection_std"])
        rows.append({"layer":li,"val_spearman":p["val_spearman"],"test_spearman":p["test_spearman"],"test_r2":p["test_r2"]})
    pd.DataFrame(rows).to_csv(outdir/"summary.csv",index=False)
    print(pd.DataFrame(rows).sort_values("test_spearman",ascending=False).head(10).to_string(index=False))
if __name__=="__main__": main()
