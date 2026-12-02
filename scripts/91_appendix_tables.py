#!/usr/bin/env python
from __future__ import annotations
"""Appendix tables for the paper, generated from result files -> paper/appendix_tables.tex.
A1 pre-registered tests (recomputed paired differences with bootstrap CIs; pass/fail as in the frozen analysis outputs);
A2 within-band probe audit (results/probes_audit); A3 exploratory donor-window contrasts with run-wise and global BH q."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

I = Path("results/interventions")


def piv(f, key="pair_id", ep="close_within_256"):
    df = pd.DataFrame([json.loads(l) for l in open(I / f)])
    return df.pivot_table(index=key, columns="condition", values=ep, aggfunc="mean")


def dci(d):
    d = np.asarray(d.dropna(), float)
    b = np.random.default_rng(0).choice(d, size=(5000, len(d))).mean(1)
    lo, hi = np.quantile(b, [.025, .975])
    return f"${d.mean():+.3f}$ [${lo:+.3f}$, ${hi:+.3f}$]", len(d)


rows = []
for m, lab in (("15", "1.5B"), ("7", "7B")):
    p = piv(f"confirm_v4_{m}_L13-14.jsonl"); q = piv(f"confirm_v4_{m}_L20-27.jsonl")
    for h, d, kind in (("v4 H1", p.M1 - p.M0, "$>0$"), ("v4 H2", p.M1 - p.C1, "$>0$"), ("v4 H3", p.C4 - p.M1, "$\\approx0$"),
                       ("v4 H4a", p.C2 - p.M0, "$\\approx0$"), ("v4 H4b", p.C5 - p.M0, "$\\approx0$"), ("v4 H5", q.M1 - q.M0, "$\\approx0$")):
        s, n = dci(d); rows.append((h, lab, n, kind, s))
    p = piv(f"confirm_v5_cf_{m}.jsonl")
    for h, d in (("v5 H1", p.M1 - p.MW), ("v5 H2", p.M0 - p.MW), ("v5 H3", p.M1 - p.M0)):
        s, n = dci(d); rows.append((h, lab, n, "$>0$", s))
    p = piv(f"confirm_v6_mask_{m}.jsonl", key="traj")
    for h, d in (("v6 H1", p.N0 - p.MA), ("v6 H2", p.MC - p.MA)):
        s, n = dci(d); rows.append((h, lab, n, "$>0$", s))
    p = piv(f"confirm_v7_route_{m}.jsonl")
    for h, d, kind in (("v7 H1", p.KVwin - p.M0, "$>0$"), ("v7 H2", p.KVgap - p.M0, "$\\approx0$"), ("v7 H3", p.KVwinLo - p.M0, "$>0$"),
                       ("v7 H4", p.KVwinHi - p.M0, "$\\approx0$"), ("v7 H5", p.KVwin - p[["KVwinK", "KVwinV"]].max(axis=1), "$>0$")):
        s, n = dci(d); rows.append((h, lab, n, kind, s))
desc = {"v4 H1": "M1 $-$ M0 (L13--14)", "v4 H2": "M1 $-$ C1", "v4 H3": "C4 $-$ M1", "v4 H4a": "C2 $-$ M0", "v4 H4b": "C5 $-$ M0",
        "v4 H5": "M1 $-$ M0 (L20--27)", "v5 H1": "M1 $-$ MW", "v5 H2": "M0 $-$ MW", "v5 H3": "M1 $-$ M0", "v6 H1": "N0 $-$ MA",
        "v6 H2": "MC $-$ MA", "v7 H1": "KVwin $-$ M0", "v7 H2": "KVgap $-$ M0", "v7 H3": "KV L14--19 $-$ M0", "v7 H4": "KV L20--27 $-$ M0",
        "v7 H5": "KVwin $-$ max(K, V only)"}
fail = {("v4 H4a", "1.5B"), ("v4 H4b", "1.5B"), ("v4 H4a", "7B"), ("v4 H4b", "7B")}
out = ["\\begin{table}[t]\\centering\\small", "\\caption{\\textbf{Pre-registered tests on new problems} (closure within 256 steps; paired differences with 95\\% bootstrap CIs; $>0$ one-sided superiority, $\\approx0$ equivalence within $\\pm0.08$; BH within each plan). H4 of plan v4 requires both C2 and C5 to be equivalent.}",
       "\\begin{tabular}{llrlll}\\toprule Test & Model & $n$ & Hyp. & Contrast & Difference [95\\% CI] \\\\ \\midrule"]
DAG = "$^\\dagger$"
for h, lab, n, kind, s in rows:
    mark = DAG if (h, lab) in fail else ""
    out.append(f"{h}{mark} & {lab} & {n} & {kind} & {desc[h]} & {s} \\\\")
out += ["\\bottomrule\\end{tabular}", "\\\\[2pt]{\\footnotesize $^\\dagger$ Hypothesis not established (H4 of plan v4); all other tests passed (BH $q<0.05$).}", "\\end{table}", ""]


rows2 = []
def add(plan, lab, f, key, ep, hyps):
    p = piv(f, key=key, ep=ep)
    for h, a, b, d in hyps:
        s, n = dci(p[a] - p[b]); rows2.append((f"{plan} {h}", lab, n, ep.replace("close_within_", ""), d, s))
for m, lab in (("15", "1.5B"), ("7", "7B")):
    add("v8", lab, f"confirm_v8pool_mask_{m}.jsonl", "traj", "close_within_256", [("H1", "N0", "MA", "N0 $-$ MA"), ("H2", "MC", "MA", "MC $-$ MA")])
    add("v8", lab, f"confirm_v8pool_cf_{m}.jsonl", "pair_id", "close_within_256",
        [("H3", "M1", "M0", "M1 $-$ M0"), ("H4", "M1", "C1", "M1 $-$ C1"), ("H5", "M1", "MW", "M1 $-$ MW"), ("H6", "M0", "MW", "M0 $-$ MW")])
for plan, tag, ms in (("v9", "v9_insert", (("15", "1.5B"), ("7", "7B"))), ("v11", "v11_insert", (("15", "1.5B"), ("7", "7B"))),
                      ("v13B", "v13_insert", (("q4", "Qwen3-4B"), ("q8", "Qwen3-8B")))):
    for m, lab in ms:
        add(plan, lab, f"confirm_{tag}_{m}.jsonl", "rid", "close_within_512", [("H1", "A", "N", "A $-$ N"), ("H2", "A", "U", "A $-$ U"), ("H3", "A", "W", "A $-$ W")])
for plan, tag in (("v10", "v10_tmpl"), ("v12", "v12_tmpl")):
    for m, lab in (("15", "1.5B"), ("7", "7B")):
        add(plan, lab, f"confirm_{tag}_{m}.jsonl", "rid", "close_within_512", [("H1", "A2", "N", "A2 $-$ N"), ("H2", "A2", "A3", "A2 $-$ A3"), ("H3", "A", "A3", "A $-$ A3")])
for m, lab in (("q4", "Qwen3-4B"), ("q8", "Qwen3-8B")):
    add("v13A", lab, f"confirm_v13_mask_{m}.jsonl", "traj", "close_within_256", [("H1", "N0", "MA", "N0 $-$ MA"), ("H2", "MC", "MA", "MC $-$ MA")])
    add("v14", lab, f"confirm_v14_maskall_{m}.jsonl", "traj", "close_within_256",
        [("H1", "N0", "MAall", "N0 $-$ MAall"), ("H2", "MCall", "MAall", "MCall $-$ MAall"), ("H3", "MA", "MAall", "MA $-$ MAall")])
for m, lab in (("q4", "Qwen3-4B"), ("q8", "Qwen3-8B")):
    A, Bl, C = (piv(f"confirm_v15_{r}_{m}.jsonl") for r in "ABC")
    C["KVmax"] = C[["KVwinK", "KVwinV"]].max(axis=1)
    for h, P, a, b, d in (("H1", A, "M1", "M0", "M1 $-$ M0 (L6--7)"), ("H2", A, "M1", "C1", "M1 $-$ C1"), ("H3", A, "C4", "M1", "C4 $-$ M1 ($\\approx0$)"),
                          ("H4", Bl, "M1", "M0", "M1 $-$ M0 (L26--35, $\\approx0$)"), ("H5", C, "KVwin", "M0", "KVwin $-$ M0"),
                          ("H6", C, "KVgap", "M0", "KVgap $-$ M0 ($\\approx0$)"), ("H7", C, "KVwinLo", "M0", "KV L$<$22 $-$ M0"),
                          ("H8", C, "KVwinHi", "M0", "KV L$\\ge$22 $-$ M0 ($\\approx0$)"), ("H9", C, "KVwin", "KVmax", "KVwin $-$ max(K, V)")):
        s, n = dci(P[a] - P[b]); rows2.append((f"v15 {h}", lab, n, "256", d, s))
for m, lab in (("q4", "Qwen3-4B"), ("q8", "Qwen3-8B")):
    add("v16", lab, f"confirm_v16_cf_{m}.jsonl", "pair_id", "close_within_256",
        [("H1", "M1", "MW", "M1 $-$ MW"), ("H2", "M0", "MW", "M0 $-$ MW"), ("H3", "M1", "M0", "M1 $-$ M0")])
fail2 = {("v16 H2", "Qwen3-4B"), ("v16 H1", "Qwen3-8B"), ("v16 H2", "Qwen3-8B"), ("v16 H3", "Qwen3-8B"),
         ("v8 H6", "1.5B"), ("v8 H6", "7B"), ("v13A H1", "Qwen3-8B"), ("v13A H2", "Qwen3-8B"),
         ("v15 H3", "Qwen3-4B"), ("v15 H6", "Qwen3-4B"), ("v15 H8", "Qwen3-4B")}
fail2 |= {(f"v15 H{i}", "Qwen3-8B") for i in range(1, 10)}
split = next(i for i, r in enumerate(rows2) if r[0].startswith("v13"))
for part, chunk in enumerate((rows2[:split], rows2[split:]), 1):
    out += ["\\begin{table}[p]\\centering\\scriptsize",
            f"\\caption{{\\textbf{{Pre-registered tests, plans v8--v16, part {part}}} (v8: GSM8K, v8 and v8b pooled; v9, v10: MATH; v11, v12: GSM8K; v13--v16: Qwen3 on MATH; one-sided $>0$ unless marked $\\approx0$ (equivalence within $\\pm0.08$); BH within each plan and model; primary endpoint closure within the stated number of steps). Plans v15 and v16 in Qwen3-8B had 11 and 13 recipients and are underpowered by the plans' rule.}}",
            "\\begin{tabular}{llrrll}\\toprule Test & Model & $n$ & Steps & Contrast & Difference [95\\% CI] \\\\ \\midrule"]
    for h, lab, n, ep, d, s in chunk:
        out.append(f"{h}{DAG if (h, lab) in fail2 else ''} & {lab} & {n} & {ep} & {d} & {s} \\\\")
    out += ["\\bottomrule\\end{tabular}", "\\\\[2pt]{\\footnotesize $^\\dagger$ Hypothesis not established (for Qwen3-8B in plans v15 and v16: underpowered); all other tests passed (BH $q<0.05$).}", "\\end{table}", ""]
rows += rows2


A = Path("results/probes_audit")
names = {"discA": "Discovery A (1.5B)", "confB": "Confirm B (1.5B)", "s7b": "7B sentinel", "s7bB": "7B-B"}
out += ["\\begin{table}[t]\\centering\\small", "\\caption{\\textbf{Within-band sufficiency probes against position models in the same bands} (layer 19, $\\tau=0.8$; increments with problem-clustered 95\\% CIs).}",
        "\\begin{tabular}{lllccc}\\toprule Cohort & Subset & Bands & Probe & Position only & Increment [95\\% CI] \\\\ \\midrule"]
for n_, lab in names.items():
    for sub in ("all", "completed"):
        for bb, bl in (("progress", "progress"), ("abs", "absolute")):
            d = pd.read_csv(A / f"band_{n_}_{sub}_{bb}.csv"); d["layer"] = d.layer.astype(str)
            base = d.set_index("layer").band_auc["pos_only"]; r = d[d.layer == "19"].iloc[0]
            out.append(f"{lab} & {sub} & {bl} & {r.band_auc:.3f} & {base:.3f} & ${r.band_auc - base:+.3f}$ [${r.minus_pos_lo:+.3f}$, ${r.minus_pos_hi:+.3f}$] \\\\")
out += ["\\bottomrule\\end{tabular}\\end{table}", ""]


g = pd.read_csv(I / "global_fdr_v3.csv")
g = g[(g.endpoint == "close_within_256") & g.contrast.isin(["M1-M0", "M1-C1", "C4-C1"]) & g.layers.str.contains("gap32")]
US = "\\_"
lines = []
for r in g.sort_values(["file", "contrast"]).itertuples():
    fname = r.file.replace("_", US)
    lines.append(f"\\texttt{{{fname}}} & {r.contrast} & {r.n} & {r.mean_a:.3f} & {r.mean_b:.3f} & ${r.diff:+.3f}$ & {r.q_run:.3f} / {r.q_global:.3f} \\\\")
for part, chunk in enumerate([lines[i:i + 34] for i in range(0, len(lines), 34)], 1):
    out += ["\\begin{table}[p]\\centering\\scriptsize",
            f"\\caption{{\\textbf{{Exploratory donor-window contrasts, part {part}}} (closure within 256 steps, 32-token gap; $q$ within run and over all 460 contrasts).}}",
            "\\begin{tabular}{llrrrrr}\\toprule Run & Contrast & $n$ & Mean a & Mean b & Diff. & $q$ run / global \\\\ \\midrule"]
    out += chunk + ["\\bottomrule\\end{tabular}\\end{table}", ""]
Path("paper/appendix_tables.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
print("paper/appendix_tables.tex:", len(rows), "pre-registered rows;", len(g), "exploratory rows")
