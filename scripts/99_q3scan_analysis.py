import glob, json, re, sys
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
for m in sys.argv[1:]:
    f0 = f"results/interventions/q3scan_{m}_M0.jsonl"
    m0 = pd.DataFrame([json.loads(l) for l in open(f0)]).set_index("pair_id")
    print(f"== {m}: recipients {len(m0)}; M0 close256 {m0.close_within_256.mean():.3f}, close128 {m0.close_within_128.mean():.3f}")
    files = sorted(glob.glob(f"results/interventions/q3scan_{m}_L*.jsonl"), key=lambda s: int(re.search(r"_L(\d+)", s).group(1)))
    for f in files:
        d = pd.DataFrame([json.loads(l) for l in open(f)]).set_index("pair_id")
        if d.empty: continue
        out = []
        for ep in ("close_within_256", "close_within_128"):
            x = (d[ep] - m0[ep].reindex(d.index)).dropna().values
            b = np.array([rng.choice(x, len(x)).mean() for _ in range(4000)])
            fl = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(4000)])
            out.append(f"{ep[-3:]}: M1={d[ep].mean():.3f} diff {x.mean():+.3f} [{np.quantile(b,.025):+.3f},{np.quantile(b,.975):+.3f}] p={(np.sum(fl >= x.mean())+1)/4001:.4f}")
        print(f"  {re.search(r'_L([0-9-]+)', f).group(1):6s} n={len(d):3d}  " + "  |  ".join(out))
