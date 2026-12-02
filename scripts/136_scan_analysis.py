#!/usr/bin/env python
import glob
import json
import re
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(0); pre = sys.argv[1]
load = lambda f: pd.DataFrame([json.loads(l) for l in open(f)]).set_index("pair_id").close_within_256
m0 = load(pre + "_M0.jsonl"); rows = []
for f in sorted(glob.glob(pre + "_L*.jsonl"), key=lambda x: int(re.search(r"_L(\d+)", x).group(1))):
    d = load(f); x = (d - m0.reindex(d.index)).dropna().values
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(5000)]); fl = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(10000)])
    rows.append(dict(block=re.search(r"_L([\d-]+)\.jsonl", f).group(1), n=len(x), m0=m0.reindex(d.index).mean(), write=d.mean(), diff=x.mean(),
                     lo=np.quantile(b, .025), hi=np.quantile(b, .975), p=(np.sum(fl >= x.mean()) + 1) / 10001))
R = pd.DataFrame(rows); p = R.p.to_numpy(); o = np.argsort(p); q = p[o] * len(p) / (np.arange(len(p)) + 1)
q = np.minimum.accumulate(q[::-1])[::-1]; R.loc[R.index[o], "q"] = np.minimum(q, 1)
print(R.to_string(index=False, float_format=lambda v: f"{v:.3f}")); R.to_csv(pre.replace("results/interventions/", "results/meta/revision/") + "_scan.csv", index=False)
