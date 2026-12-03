#!/usr/bin/env python
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

I = Path("results/interventions"); O = Path("results/meta"); O.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
R1 = (("15", "R1-1.5B"), ("7", "R1-7B")); Q3 = (("q4", "Qwen3-4B"), ("q8", "Qwen3-8B"))
Q8 = (("q8", "Qwen3-8B"),); L8 = (("l8", "R1-Llama-8B"),); V22 = (("r7", "R1-7B"), ("q4", "Qwen3-4B"))


SPEC = [
    ("Persistent write pushes closing", "v4", "MATH", R1, "confirm_v4_{m}_L13-14.jsonl", "pair_id", 256, "M1", "M0"),
    ("Persistent write pushes closing", "v8", "GSM8K", R1, "confirm_v8pool_cf_{m}.jsonl", "pair_id", 256, "M1", "M0"),
    ("Persistent write pushes closing", "v15", "MATH", Q3, "confirm_v15_A_{m}.jsonl", "pair_id", 256, "M1", "M0"),
    ("Persistent write pushes closing", "v26", "MATH", Q8, "confirm_v26_A_{m}.jsonl", "pair_id", 256, "M1", "M0"),
    ("Persistent write pushes closing", "v29", "MATH", L8, "confirm_v29_A_{m}.jsonl", "pair_id", 256, "M1", "M0"),
    ("Same-problem specificity", "v4", "MATH", R1, "confirm_v4_{m}_L13-14.jsonl", "pair_id", 256, "M1", "C1"),
    ("Same-problem specificity", "v8", "GSM8K", R1, "confirm_v8pool_cf_{m}.jsonl", "pair_id", 256, "M1", "C1"),
    ("Same-problem specificity", "v15", "MATH", Q3, "confirm_v15_A_{m}.jsonl", "pair_id", 256, "M1", "C1"),
    ("Same-problem specificity", "v26", "MATH", Q8, "confirm_v26_A_{m}.jsonl", "pair_id", 256, "M1", "C1"),
    ("Same-problem specificity", "v29", "MATH", L8, "confirm_v29_A_{m}.jsonl", "pair_id", 256, "M1", "C1"),
    ("Read-out through window keys/values", "v7", "MATH", R1, "confirm_v7_route_{m}.jsonl", "pair_id", 256, "KVwin", "M0"),
    ("Read-out through window keys/values", "v15", "MATH", Q3, "confirm_v15_C_{m}.jsonl", "pair_id", 256, "KVwin", "M0"),
    ("Read-out through window keys/values", "v26", "MATH", Q8, "confirm_v26_C_{m}.jsonl", "pair_id", 256, "KVwin", "M0"),
    ("Read-out through window keys/values", "v29", "MATH", L8, "confirm_v29_C_{m}.jsonl", "pair_id", 256, "KVwin", "M0"),
    ("Stated answer must agree (true vs answer+7)", "v5", "MATH", R1, "confirm_v5_cf_{m}.jsonl", "pair_id", 256, "M1", "MW"),
    ("Stated answer must agree (true vs answer+7)", "v8", "GSM8K", R1, "confirm_v8pool_cf_{m}.jsonl", "pair_id", 256, "M1", "MW"),
    ("Stated answer must agree (true vs answer+7)", "v16", "MATH", Q3, "confirm_v16_cf_{m}.jsonl", "pair_id", 256, "M1", "MW"),
    ("Necessity: hiding own answer statements", "v6", "MATH", R1, "confirm_v6_mask_{m}.jsonl", "traj", 256, "N0", "MA"),
    ("Necessity: hiding own answer statements", "v8", "GSM8K", R1, "confirm_v8pool_mask_{m}.jsonl", "traj", 256, "N0", "MA"),
    ("Necessity: hiding own answer statements", "v13", "MATH", Q3, "confirm_v13_mask_{m}.jsonl", "traj", 256, "N0", "MA"),
    ("Necessity: hiding own answer statements", "v14", "MATH", Q3, "confirm_v14_maskall_{m}.jsonl", "traj", 256, "N0", "MAall"),
    ("Necessity: hiding own answer statements", "v24", "GPQA", Q3, "confirm_v24_maskall_gpqa_{m}.jsonl", "traj", 256, "N0", "MAall"),
    ("Necessity: hiding own answer statements", "v25", "MATH", L8, "confirm_v25_maskall_{m}.jsonl", "traj", 256, "N0", "MAall"),
    ("Sufficiency: inserting a committed answer", "v9", "MATH", R1, "confirm_v9_insert_{m}.jsonl", "rid", 512, "A", "N"),
    ("Sufficiency: inserting a committed answer", "v11", "GSM8K", R1, "confirm_v11_insert_{m}.jsonl", "rid", 512, "A", "N"),
    ("Sufficiency: inserting a committed answer", "v13", "MATH", Q3, "confirm_v13_insert_{m}.jsonl", "rid", 512, "A", "N"),
    ("Sufficiency: inserting a committed answer", "v25", "MATH", L8, "confirm_v25_insert_{m}.jsonl", "rid", 512, "A", "N"),
    ("Commitment: committed vs hedged statement", "v10", "MATH", R1, "confirm_v10_tmpl_{m}.jsonl", "rid", 512, "A2", "A3"),
    ("Commitment: committed vs hedged statement", "v12", "GSM8K", R1, "confirm_v12_tmpl_{m}.jsonl", "rid", 512, "A2", "A3"),
    ("Commitment: committed vs hedged statement", "v25", "MATH", L8, "confirm_v25_tmpl_{m}.jsonl", "rid", 512, "A2", "A3"),
    ("Commitment: committed vs hedged statement", "v22", "MATH", V22, "confirm_v22_commit_{m}.jsonl", "rid", 512, "C1+C2+C3", "W1+W2+W3"),
    ("Commitment: committed vs hedged statement", "v25", "MATH", L8, "confirm_v25_commit_{m}.jsonl", "rid", 512, "C1+C2+C3", "W1+W2+W3"),
]


def stats(x):
    x = np.asarray(x, float)
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(4000)])
    f = np.array([(x * rng.choice([-1, 1], len(x))).mean() for _ in range(4000)])
    return x.mean(), b.std(ddof=1), (np.sum(f >= x.mean()) + 1) / 4001


def bh(p):
    p = np.asarray(p); o = np.argsort(p); r = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.empty_like(p); q[o] = np.minimum(r, 1); return q


rows, raw = [], []
for claim, plan, data, models, pat, key, ep, a, b in SPEC:
    for m, lab in models:
        f = I / pat.format(m=m)
        if not f.exists():
            continue
        d = pd.DataFrame([json.loads(l) for l in open(f)])
        p = d.pivot_table(index=key, columns="condition", values=f"close_within_{ep}", aggfunc="mean")
        col = lambda c: p[c.split("+")].mean(axis=1)
        raw.append(dict(claim=claim, plan=plan, data=data, model=lab, endpoint=ep, contrast=f"{a}-{b}", x=(col(a) - col(b)).dropna()))


def merge_overlapping(entries):
    out, used = [], set()
    for i, e in enumerate(entries):
        if i in used:
            continue
        grp = [e]; used.add(i)
        for j in range(i + 1, len(entries)):
            f = entries[j]
            if j not in used and f["claim"] == e["claim"] and f["model"] == e["model"] and \
                    any(len(set(g["x"].index) & set(f["x"].index)) for g in grp):
                grp.append(f); used.add(j)
        if len(grp) == 1:
            out.append(e); continue
        x = pd.concat([g["x"] for g in grp], axis=1).mean(axis=1)
        out.append(dict(claim=e["claim"], plan="+".join(g["plan"] for g in grp), data="/".join(sorted({g["data"] for g in grp})),
                        model=e["model"], endpoint=e["endpoint"], contrast="; ".join(g["contrast"] for g in grp), x=x))
    return out


long = []
for e in merge_overlapping(raw):
    long += [dict(claim=e['claim'], plan=e['plan'], data=e['data'], model=e['model'], unit=str(u), value=float(v))
             for u, v in e['x'].items()]
    x = e.pop("x").values; mu, se, pv = stats(x)
    rows.append(dict(**e, n=len(x), effect=mu, se=se, lo=mu - 1.96 * se, hi=mu + 1.96 * se, p=pv))
pd.DataFrame(long).to_csv(O / "meta_recipient_contrasts.csv", index=False)
T = pd.DataFrame(rows)
T["q_global"] = bh(T.p.values)
T.to_csv(O / "meta_tests.csv", index=False)

C = []
for claim, g in T.groupby("claim", sort=False):
    w = 1 / g.se ** 2; fe = np.sum(w * g.effect) / w.sum()
    Qh = np.sum(w * (g.effect - fe) ** 2); dfree = len(g) - 1
    tau2 = max(0.0, (Qh - dfree) / (w.sum() - np.sum(w ** 2) / w.sum())) if dfree > 0 else 0.0
    wr = 1 / (g.se ** 2 + tau2); re = np.sum(wr * g.effect) / wr.sum(); se = np.sqrt(1 / wr.sum())
    C.append(dict(claim=claim, k=len(g), models=g.model.nunique(), datasets=g.data.nunique(), pooled=re, lo=re - 1.96 * se,
                  hi=re + 1.96 * se, z=re / se, I2=max(0.0, (Qh - dfree) / Qh) if Qh > 0 else 0.0,
                  all_positive=bool((g.effect > 0).all()), n_sig_global=int((g.q_global < 0.05).sum())))
C = pd.DataFrame(C); C.to_csv(O / "meta_claims.csv", index=False)
print(f"{len(T)} tests; {(T.q_global < 0.05).sum()} significant after global BH; all effects positive: {(T.effect > 0).all()}")
print(C.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


fig, ax = plt.subplots(figsize=(8.5, 0.24 * (len(T) + 3 * len(C)) + 1))
y, ticks, labels = 0, [], []
col = {"R1-1.5B": "#1f77b4", "R1-7B": "#d62728", "Qwen3-4B": "#2ca02c", "Qwen3-8B": "#9467bd", "R1-Llama-8B": "#ff7f0e"}
for claim, g in T.groupby("claim", sort=False):
    c = C[C.claim == claim].iloc[0]
    ax.errorbar(c.pooled, y, xerr=[[c.pooled - c.lo], [c.hi - c.pooled]], fmt="D", color="black", ms=6, capsize=2)
    ticks.append(y); labels.append(f"{claim.split(':')[0]} (pooled, k={c.k})"); y -= 1
    for r in g.itertuples():
        ax.errorbar(r.effect, y, xerr=[[r.effect - r.lo], [r.hi - r.effect]], fmt="o", color=col[r.model], ms=3.5, capsize=1.5)
        ticks.append(y); labels.append(f"   {r.plan} {r.data} {r.model} (n={r.n})"); y -= 1
    y -= 0.6
ax.axvline(0, color="grey", lw=0.8, ls="--")
ax.set_yticks(ticks, labels, fontsize=6.5)
for t in ax.get_yticklabels():
    if "pooled" in t.get_text():
        t.set_fontweight("bold")
ax.set_xlabel("paired difference in closure probability (95% CI)", fontsize=8)
ax.set_title("Pre-registered tests by claim, with random-effects pooled estimates", fontsize=9)
fig.tight_layout()
for o in (Path("paper/figs"), O):
    o.mkdir(parents=True, exist_ok=True); fig.savefig(o / "fig_meta_forest.png", dpi=200)
