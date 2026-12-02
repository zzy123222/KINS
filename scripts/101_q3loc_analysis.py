import json
import numpy as np, pandas as pd

I = "results/interventions/"
rng = np.random.default_rng(0)
rd = lambda f: pd.DataFrame([json.loads(l) for l in open(I + f)])
m0 = rd("q3scan_q4_M0.jsonl").set_index("pair_id")
h = rd("q3loc_q4_heads.jsonl").pivot_table(index="pair_id", columns="condition", values="close_within_256")
rows = []
def add(name, v, ref):
    x = (v - ref.reindex(v.index)).dropna().values
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(4000)])
    f = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(4000)])
    rows.append(dict(condition=name, n=len(x), close256=float(v.mean()), diff=float(x.mean()), lo=float(np.quantile(b, .025)),
                     hi=float(np.quantile(b, .975)), p=float((np.sum(f >= x.mean()) + 1) / 4001)))
for L in ("L6", "L7"):
    d = rd(f"q3loc_q4_{L}.jsonl").set_index("pair_id")
    add(f"write {L} only", d.close_within_256, m0.close_within_256)
s = rd("q3scan_q4_L6-7.jsonl").set_index("pair_id"); add("write L6-7 (scan)", s.close_within_256, m0.close_within_256)
for c in ["KVwin", "KVwinLo"] + [f"KVwinH{i}" for i in range(8)]:
    if c in h:
        add(c, h[c], h["M0"])
out = pd.DataFrame(rows)
kv = out.set_index("condition").loc["KVwin", "diff"]
out["share_of_KVwin"] = out["diff"] / kv
out.to_csv(I + "q3loc_summary.csv", index=False)
print(f"M0 (heads run) {h['M0'].mean():.3f}; M0 (scan) {m0.close_within_256.mean():.3f}")
print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
