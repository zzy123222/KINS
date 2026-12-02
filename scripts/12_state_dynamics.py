#!/usr/bin/env python
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

from llm_mech.activations import load_activation_npz
from llm_mech.states import reduce_pca, fit_gaussian_hmm, state_dwell_times, transition_matrix, transition_entropy, recurrence_scores, velocity_scores


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--activation-index",required=True)
    ap.add_argument("--layer",type=int,required=True)
    ap.add_argument("--states",type=int,default=6)
    ap.add_argument("--pca",type=int,default=64)
    ap.add_argument("--outdir",default="results/states")
    args=ap.parse_args()
    df=pd.read_parquet(args.activation_index).sort_values(["problem_id","seed","checkpoint"])
    vectors=[]; lengths=[]; meta=[]
    for key,g in df.groupby(["problem_id","seed"],sort=False):
        seq=[]
        for r in g.itertuples():
            act=load_activation_npz(r.activation_path)
            li=act.layers.index(args.layer)
            seq.append(act.hidden[li])
            meta.append({"problem_id":key[0],"seed":int(key[1]),"checkpoint":int(r.checkpoint)})
        if seq:
            vectors.extend(seq); lengths.append(len(seq))
    X=np.asarray(vectors,np.float32); Z,pca=reduce_pca(X,args.pca)
    hmm,states=fit_gaussian_hmm(Z,lengths,args.states)
    outdir=Path(args.outdir); outdir.mkdir(parents=True,exist_ok=True)
    cursor=0; rows=[]; summaries=[]
    for L in lengths:
        s=states[cursor:cursor+L]; z=Z[cursor:cursor+L]
        m=meta[cursor:cursor+L]; rec=recurrence_scores(z); vel=velocity_scores(z)
        for i,(mm,ss) in enumerate(zip(m,s)):
            rows.append({**mm,"state":int(ss),"recurrence":None if not np.isfinite(rec[i]) else float(rec[i]),
                         "velocity":None if not np.isfinite(vel[i]) else float(vel[i])})
        M=transition_matrix(s,args.states); H=transition_entropy(M); dwell=state_dwell_times(s)
        summaries.append({"problem_id":m[0]["problem_id"],"seed":m[0]["seed"],
                          "mean_transition_entropy":float(np.mean(H)),
                          "dwell":json.dumps({str(k):v for k,v in dwell.items()})})
        cursor+=L
    pd.DataFrame(rows).to_parquet(outdir/"decoded_states.parquet",index=False)
    pd.DataFrame(summaries).to_csv(outdir/"trajectory_state_summary.csv",index=False)
    np.savez_compressed(outdir/"state_model.npz",pca_components=pca.components_,pca_mean=pca.mean_,
                        hmm_means=hmm.means_,hmm_covars=hmm.covars_,transmat=hmm.transmat_)
    print(f"Saved state dynamics -> {outdir}")
if __name__=="__main__": main()
