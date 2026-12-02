#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from llm_mech.utils import read_jsonl
from llm_mech.plots import save_q_curve


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--prefix-atlas",required=True); ap.add_argument("--probe-summary")
    ap.add_argument("--outdir",default="results/figures"); args=ap.parse_args()
    outdir=Path(args.outdir); outdir.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(read_jsonl(args.prefix_atlas))

    for i,((pid,seed),g) in enumerate(df.groupby(["problem_id","seed"])):
        if i>=12: break
        save_q_curve(g.sort_values("checkpoint"),outdir/f"qcurve_{pid}_s{seed}.png",title=f"{pid}, seed={seed}")

    if args.probe_summary:
        s=pd.read_csv(args.probe_summary)
        fig,ax=plt.subplots(figsize=(7,4.5)); ax.plot(s["layer"],s["test_auc"],marker="o")
        ax.axhline(0.5,linestyle="--"); ax.set_xlabel("Layer"); ax.set_ylabel("Test AUROC")
        fig.tight_layout(); fig.savefig(outdir/"probe_auc_by_layer.png",dpi=180); plt.close(fig)
    print(f"Figures -> {outdir}")
if __name__=="__main__": main()
