#!/usr/bin/env python
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, "src")
from llm_mech.behavior import add_sufficiency_onset

O, I, M = Path("results/meta/revision"), Path("results/interventions"), Path("results/meta")
rd = lambda f: [json.loads(l) for l in open(f)]


U = []
for lab, tr, at in (("R1-Distill-1.5B", "confirm_c_1p5b", "confirm_c_15"), ("R1-Distill-7B", "confirm_c_7b", "confirm_c_7"),
                    ("Qwen3-4B", "confirm_c_q4", "confirm_c_q4"), ("Qwen3-8B", "confirm_c_q8", "confirm_c_q8")):
    A = pd.DataFrame(rd(f"results/prefix_sufficiency/{at}_native.jsonl")); A = A[A.cue == "native"] if "cue" in A else A
    on = {(r.problem_id, int(r.seed)) for r in add_sufficiency_onset(A).dropna().itertuples()}
    trajs = rd(f"results/behavioral/{tr}_trajs.jsonl")
    T = [(t["problem_id"], int(t["seed"])) for t in trajs if (t["problem_id"], int(t["seed"])) in on and t.get("is_correct") and not t.get("is_truncated")]
    seeds = sorted({int(t["seed"]) for t in trajs})
    assert len(T) == len(set(T))
    U.append(dict(model=lab, eligible_trajectories=len(T), distinct_problems=len({p for p, _ in T}), seeds_per_problem=len(seeds),
                  seeds=f"{min(seeds)}-{max(seeds)}"))
U = pd.DataFrame(U); U.to_csv(O / "fig1b_units.csv", index=False); print(U.to_string(index=False))


K = []
for lab, f in (("R1-Distill-1.5B", "mech_1p5b_L13-14_gap32.jsonl"), ("R1-Distill-7B", "mech_7bbig_L13-14_gap32.jsonl")):
    D = pd.DataFrame(rd(I / f)); key = "pair_id" if "pair_id" in D else "rid"
    W = D.pivot_table(index=key, columns="condition", values="close_within_256")
    ref = W.KVwin.mean() - W.M0.mean()
    for c in sorted(x for x in W.columns if x.startswith("KVwin")):
        K.append(dict(model=lab, condition=c, recipients=int(W[c].notna().sum()), closure=W[c].mean(), no_write=W.M0.mean(),
                      full_window_kv=W.KVwin.mean(), share_of_full_window_kv=(W[c].mean() - W.M0.mean()) / ref))
K = pd.DataFrame(K); K.to_csv(O / "kv_localisation_shares.csv", index=False)
print(K[K.condition.isin(["KVwinL15H1", "KVwinL18H1", "KVwinL15", "KVwinL18"])].round(3).to_string(index=False))


T = pd.read_csv(M / "meta_tests.csv")


def dl(e, se):
    w = 1 / se ** 2; fe = np.sum(w * e) / np.sum(w); Q = np.sum(w * (e - fe) ** 2); k = len(e)
    tau2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if k > 1 else 0.0
    ws = 1 / (se ** 2 + tau2); mu = np.sum(ws * e) / np.sum(ws); sd = np.sqrt(1 / np.sum(ws))
    return mu, mu - 1.96 * sd, mu + 1.96 * sd, k


S = []
for c, g in T.groupby("claim", sort=False):
    a = dl(g.effect.values, g.se.values); kp = g[g.n >= 30]; b = dl(kp.effect.values, kp.se.values)
    S.append(dict(claim=c, k_all=a[3], pooled_all=a[0], lo_all=a[1], hi_all=a[2], k_n30=b[3], pooled_n30=b[0], lo_n30=b[1], hi_n30=b[2]))
S = pd.DataFrame(S); S.to_csv(O / "synthesis_sample_size_sensitivity.csv", index=False)
Kp = T[T.n >= 30]
print("synthesis: BH", int((multipletests(T.p, method="fdr_bh")[1] < 0.05).sum()), "BY", int((multipletests(T.p, method="fdr_by")[1] < 0.05).sum()),
      "of", len(T), "| n>=30: BH", int((multipletests(Kp.p, method="fdr_bh")[1] < 0.05).sum()), "BY",
      int((multipletests(Kp.p, method="fdr_by")[1] < 0.05).sum()), "of", len(Kp))


ba = pd.DataFrame(rd(I / "confirm_v20_base_q4.jsonl")); rng = np.random.default_rng(1); V = []
for ep in ("g_rel_first16", "g_rel_mean_at_0", "close_within_512"):
    P = ba.pivot_table(index="rid", columns="condition", values=ep); x = (P.A - P.W).dropna().values
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(4000)])
    V.append(dict(endpoint=ep, model="base", contrast="A-W", n=len(x), mean=x.mean(), lo=np.quantile(b, .025), hi=np.quantile(b, .975)))
V = pd.DataFrame(V); V.to_csv(O / "v20_base_counterfactual.csv", index=False); print(V.round(3).to_string(index=False))


def num(s):
    try:
        return float(re.sub(r"\^\\circ|\\\$|,", "", str(s)).strip())
    except ValueError:
        return None


C = []
for f in sorted(I.glob("confirm_v*_insert_*.jsonl")):
    if "gpqa" in f.name:
        continue
    W = [r for r in rd(f) if r["condition"] == "W"]
    if not W:
        continue
    xs = [(num(r["inserted_answer"]), num(r["gold"])) for r in W]
    C.append(dict(file=f.stem, recipients_with_W=len(W), parsed=sum(x is not None and g is not None for x, g in xs),
                  X_equals_gold=sum(x is not None and g is not None and abs(x - g) < 1e-9 for x, g in xs),
                  X_plus_7_equals_gold=sum(x is not None and g is not None and abs(x + 7 - g) < 1e-9 for x, g in xs)))
C = pd.DataFrame(C); C.to_csv(O / "counterfactual_answer_check.csv", index=False); print(C.to_string(index=False))


RX = re.compile(r"^\s*(H\d)\s+(.+?)\s+(?:n=\s*(\d+)\s+)?([+-][\d.]+) \[([+-][\d.]+),\s*([+-][\d.]+)\](?:\s+n=(\d+))?\s+p=([\d.]+) q=([\d.]+)")
LAB = {"q4": "Qwen3-4B", "q8": "Qwen3-8B", "l8": "R1-Distill-Llama-8B"}


def parse(text, plan, model, n_default=None):
    out, ep, n0 = [], "tokens/accuracy", n_default
    for ln in text.splitlines():
        mh = re.search(r"(close_within_\d+|tokens_to_close)( \(PRIMARY\))?:", ln)
        if mh:
            ep = mh.group(1) + (" (primary)" if mh.group(2) else "")
            mn = re.search(r"n=(\d+)", ln) or re.search(r"n A/B/C = (\d+)", ln); n0 = int(mn.group(1)) if mn else n0
            continue
        r = RX.match(ln)
        if r:
            h, lab, n1, mu, lo, hi, n2, p, q = r.groups()
            out.append(dict(plan=plan, model=LAB[model], endpoint=ep, hypothesis=h, contrast=re.sub(r"\s+", " ", lab.strip()),
                            n=int(n1 or n2 or n0), estimate=float(mu), lo=float(lo), hi=float(hi), p=float(p), q=float(q)))
    return out


F = (O / "v24_v27_analysis_final.txt").read_text()
heads = list(re.finditer(r"== (v2\d[A-D]) confirm_v2\d_\w+?_(?:gpqa_)?(q4|q8|l8)\.jsonl\n", F))
L = []
for k, mm in enumerate(heads):
    blk = F[mm.end(): heads[k + 1].start() if k + 1 < len(heads) else len(F)]
    L += parse(blk, mm.group(1), mm.group(2), 198 if mm.group(1) == "v24B" else 29 if mm.group(1) in ("v25A", "v25B") else None)
L += parse((O / "v26_analysis.txt").read_text(), "v26", "q8") + parse((O / "v29_analysis.txt").read_text(), "v29", "l8")
L = pd.DataFrame(L); L.to_csv(O / "tables_C42_C45_long.csv", index=False)
print(L.groupby("plan").size().to_string())
