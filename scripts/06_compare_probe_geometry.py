#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from llm_mech.probes import cosine, load_direction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suff-dir", required=True)
    ap.add_argument("--stop-dir", required=True)
    ap.add_argument("--out", default="results/probes/suff_stop_geometry.csv")
    args = ap.parse_args()
    sdir = Path(args.suff_dir); gdir = Path(args.stop_dir)
    rows=[]
    for sp in sorted(sdir.glob("layer_*.npz")):
        gp = gdir / sp.name
        if not gp.exists():
            continue
        vs, _ = load_direction(sp); vg, _ = load_direction(gp)
        rows.append({"layer": int(sp.stem.split("_")[-1]), "cosine": cosine(vs,vg),
                     "angle_deg": float(np.degrees(np.arccos(np.clip(cosine(vs,vg),-1,1))))})
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out,index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == "__main__": main()
