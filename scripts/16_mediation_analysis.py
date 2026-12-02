#!/usr/bin/env python
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from llm_mech.statistics import mediation_linear


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--csv",required=True,help="CSV with treatment, mediator, outcome columns")
    ap.add_argument("--treatment",default="treatment"); ap.add_argument("--mediator",default="gate_score"); ap.add_argument("--outcome",default="reasoning_tokens")
    ap.add_argument("--out",default="results/interventions/mediation.json")
    args=ap.parse_args(); df=pd.read_csv(args.csv)
    res=mediation_linear(df[args.treatment],df[args.mediator],df[args.outcome])
    Path(args.out).parent.mkdir(parents=True,exist_ok=True); Path(args.out).write_text(json.dumps(res,indent=2),encoding="utf-8")
    print(json.dumps(res,indent=2))
if __name__=="__main__": main()
