import json, numpy as np, pandas as pd
I = "results/interventions/"
MK = ["\\boxed{", "final answer", "Final Answer", "Therefore,"]
sets = {"R1-1.5B": ("confirm_v6_mask_15.jsonl", "results/behavioral/confirm_c_1p5b_trajs.jsonl"),
        "R1-7B": ("confirm_v6_mask_7.jsonl", "results/behavioral/confirm_c_7b_trajs.jsonl"),
        "Qwen3-4B": ("confirm_v13_mask_q4.jsonl", "results/behavioral/confirm_c_q4_trajs.jsonl"),
        "Qwen3-8B": ("confirm_v13_mask_q8.jsonl", "results/behavioral/confirm_c_q8_trajs.jsonl")}
rng = np.random.default_rng(0)
def ci(x):
    b = [rng.choice(x, len(x)).mean() for _ in range(2000)]; return np.mean(x), np.quantile(b, .025), np.quantile(b, .975)
for name, (mf, tf) in sets.items():
    d = pd.DataFrame([json.loads(l) for l in open(I + mf)])
    p = d.pivot_table(index="traj", columns="condition", values="close_within_256")
    lat = d.groupby("traj").natural_latency.first()
    T = {}
    for l in open(tf):
        r = json.loads(l); T[f'{r["problem_id"]}__s{r["seed"]}'] = r["output_text"].split("</think>")[0]
    rest = []
    for t in p.index:
        s = T.get(t, ""); first = min([s.find(m) for m in MK if s.find(m) >= 0] or [len(s)])
        rest.append(sum(s[first + 20:].count(m) for m in MK))
    rest = pd.Series(rest, index=p.index)
    print(f"== {name}: n={len(p)} latency median {lat.median():.0f}, frac latency<=256 {(lat <= 256).mean():.2f}; "
          f"marker restatements after first: median {rest.median():.0f}, mean {rest.mean():.1f}")
    for lab, sel in (("all", p.index), ("latency<=256", lat[lat <= 256].index), ("latency>256", lat[lat > 256].index),
                     ("restate<=median", rest[rest <= rest.median()].index), ("restate>median", rest[rest > rest.median()].index)):
        q = p.loc[[i for i in sel if i in p.index]]
        if len(q) < 5: print(f"   {lab}: n={len(q)}"); continue
        m, lo, hi = ci((q.N0 - q.MA).values)
        print(f"   {lab:16s} n={len(q):3d} N0={q.N0.mean():.3f} MA={q.MA.mean():.3f} MC={q.MC.mean():.3f} N0-MA={m:+.3f} [{lo:+.3f},{hi:+.3f}]")
