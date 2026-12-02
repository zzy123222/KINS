#!/usr/bin/env python
from __future__ import annotations
"""Offline robustness of the q x progress association with the native gate (memo 6, N6/N8).

The historical regression (44) used ``pos = checkpoint / reasoning_tokens``: progress is
normalised by the trajectory's FINAL natural length, which carries future information and
coincides with the terminal ramp of the gate right before ``</think>`` is sampled. This
script refits the association with progress measures that are available online, removes
the terminal window, separates within- from between-trajectory variation, tests a
verification-count account, checks native-vs-NL cue coupling and adds a Value-of-Thinking
regressor. Rows: completed, correct trajectories (as in 44) unless --all-completed.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from llm_mech.behavior import interpolate_within_support
from llm_mech.utils import read_jsonl, write_sidecar_metadata

COHORTS = {
    "A_1.5B": ("results/behavioral/discoveryA_gate.csv", "results/behavioral/discovery_a_trajs.jsonl",
               "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"),
    "B_1.5B": ("results/behavioral/confirmB_gate.csv", "results/behavioral/confirm_b_trajs.jsonl",
               "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"),
    "7B_sent": ("results/behavioral/sentinel7b_gate_exp.csv", "results/behavioral/sentinel7b_trajs.jsonl",
                "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"),
    "7B_B": ("results/behavioral/sentinel7bB_gate.csv", "results/behavioral/sentinel7bB_trajs.jsonl",
             "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"),
}
NL_ATLAS = "results/prefix_sufficiency/discovery_a_nl_subset100.jsonl"
VERIFY_RE = re.compile(r"\b(wait|let me (?:double[- ]?)?check|let me verify|double[- ]check|verify|"
                       r"re-?examine|hold on|but let me|let me make sure|confirm)\b", re.I)


def verification_counts(tok, traj: dict, checkpoints: np.ndarray) -> np.ndarray:
    ids = traj["output_token_ids"][: int(max(checkpoints, default=0)) + 1]
    pieces = [tok.decode([i], skip_special_tokens=False) for i in ids]
    ends = np.cumsum([len(p) for p in pieces])
    text = "".join(pieces)
    marker_tok = np.searchsorted(ends, [m.start() for m in VERIFY_RE.finditer(text)], side="right")
    return np.array([(marker_tok < c).sum() for c in checkpoints], dtype=float)


def fit(df: pd.DataFrame, q: str, pos: str, extra: list[str] | None = None,
        within: bool = False, quad: bool = False) -> dict:
    d = df.dropna(subset=[q, pos, "g_rel"]).copy()
    if len(d) < 30 or d.problem_id.nunique() < 8:
        return {"n": len(d)}
    cols = [q, pos] + (extra or [])
    d["qc"], d["pc"] = d[q] - d[q].mean(), d[pos] - d[pos].mean()
    d["qxp"] = d["qc"] * d["pc"]
    x = d[["qc", "pc", "qxp"] + (extra or [])].copy()
    if quad:
        x["q2"], x["p2"] = d["qc"] ** 2, d["pc"] ** 2
    y = d["g_rel"].astype(float)
    if within:
        grp = d.groupby(["problem_id", "seed"])
        x = x - x.groupby([d.problem_id, d.seed]).transform("mean")
        y = y - grp["g_rel"].transform("mean")
    else:
        x = sm.add_constant(x, has_constant="add")
    res = sm.OLS(y, x.astype(float)).fit(cov_type="cluster", cov_kwds={"groups": d["problem_id"].astype(str)})
    out = {"n": len(d), "n_traj": int(d.groupby(["problem_id", "seed"]).ngroups),
           "n_problems": int(d.problem_id.nunique()), "q_main": res.params["qc"], "pos_main": res.params["pc"],
           "interaction": res.params["qxp"], "interaction_se": res.bse["qxp"], "interaction_p": res.pvalues["qxp"],
           "r2": res.rsquared}
    for qq in (0.25, 0.5, 0.75, 0.9):
        pv = d["pc"].quantile(qq)
        out[f"slope_q_at_p{int(qq*100)}"] = res.params["qc"] + res.params["qxp"] * pv
    for e in extra or []:
        out[f"coef_{e}"], out[f"p_{e}"] = res.params[e], res.pvalues[e]
    return out


def load_cohort(name, gate_path, traj_path, tok, all_completed: bool):
    g = pd.read_csv(gate_path)
    g = g[~g.is_truncated] if all_completed else g[~g.is_truncated & g.final_correct]
    trs = {(t["problem_id"], int(t["seed"])): t for t in read_jsonl(traj_path)}
    rows = []
    for (pid, seed), gg in g.groupby(["problem_id", "seed"]):
        gg = gg.sort_values("checkpoint").copy()
        ck = gg.checkpoint.to_numpy(float)
        gg["pos_final"] = ck / gg.reasoning_tokens.clip(lower=1)
        gg["pos_abs"] = ck / 1000.0
        gg["pos_log"] = np.log1p(ck)
        gg["pos_cap"] = ck / 4096.0
        gg["to_end"] = gg.reasoning_tokens - ck
        gg["n_verify"] = verification_counts(tok, trs[(pid, int(seed))], ck) if tok is not None else np.nan
        q = gg.q_mean.to_numpy(float)
        for delta in (128, 256, 512):
            fut = [interpolate_within_support(ck, q, c + delta) for c in ck]
            gg[f"voc_{delta}"] = [np.nan if f is None else f - qi for f, qi in zip(fut, q)]
        rows.append(gg)
    df = pd.concat(rows, ignore_index=True)
    df["cohort"] = name
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", default=",".join(COHORTS))
    ap.add_argument("--cache-dir", default="/home/zzy/Public_Analysis/CS_mech_2/hf_cache")
    ap.add_argument("--all-completed", action="store_true")
    ap.add_argument("--out-prefix", default="results/behavioral/gate_interaction_online")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    results, voc_rows, panels = [], [], []
    toks = {}
    for name in args.cohorts.split(","):
        gate_path, traj_path, model_id = COHORTS[name]
        if model_id not in toks:
            toks[model_id] = AutoTokenizer.from_pretrained(model_id, cache_dir=args.cache_dir, local_files_only=True)
        df = load_cohort(name, gate_path, traj_path, toks[model_id], args.all_completed)
        panels.append(df)
        nz = df[df.checkpoint > 0]
        specs = [
            ("Ma_pos_final", df, "pos_final", {}),
            ("Ma_pos_final_no_ck0", nz, "pos_final", {}),
            ("Ma_pos_final_quad", df, "pos_final", {"quad": True}),
            ("Mb_pos_abs", nz, "pos_abs", {}),
            ("Mb_pos_log", nz, "pos_log", {}),
            ("Mc_pos_cap", nz, "pos_cap", {}),
            ("Md_n_verify", nz, "n_verify", {}),
            ("Md_pos_abs+n_verify", nz, "pos_abs", {"extra": ["n_verify"]}),
            ("Mf_pos_abs_within", nz, "pos_abs", {"within": True}),
            ("Mf_pos_final_within", nz, "pos_final", {"within": True}),
        ]
        for w in (64, 128, 256):
            tail_cut = nz[nz.to_end > w]
            specs += [(f"Me_pos_final_cut{w}", tail_cut, "pos_final", {}),
                      (f"Me_pos_abs_cut{w}", tail_cut, "pos_abs", {}),
                      (f"Me_pos_abs_within_cut{w}", tail_cut, "pos_abs", {"within": True})]
        for model_name, d, pos, kw in specs:
            results.append({"cohort": name, "model": model_name, **fit(d, "q_mean", pos, **kw)})
        for delta in (128, 256, 512):
            d = nz.dropna(subset=[f"voc_{delta}"])
            for label, extra in (("q_only", []), ("q+voc", [f"voc_{delta}"])):
                r = fit(d, "q_mean", "pos_abs", extra=extra)
                voc_rows.append({"cohort": name, "delta": delta, "model": label, **r})


    nl = pd.DataFrame(read_jsonl(NL_ATLAS))[["problem_id", "seed", "checkpoint", "q_mean"]]
    nl = nl.rename(columns={"q_mean": "q_nl"})
    a = panels[0] if panels and panels[0].cohort.iloc[0] == "A_1.5B" else None
    nl_rows = []
    if a is not None:
        m = a.merge(nl, on=["problem_id", "seed", "checkpoint"], how="inner")
        m = m[m.checkpoint > 0]
        for qcol in ("q_mean", "q_nl"):
            for model_name, d, pos, kw in (("Ma_pos_final", m, "pos_final", {}),
                                           ("Mb_pos_abs", m, "pos_abs", {}),
                                           ("Me_pos_abs_cut128", m[m.to_end > 128], "pos_abs", {}),
                                           ("Mf_pos_abs_within", m, "pos_abs", {"within": True})):
                nl_rows.append({"cue": qcol, "model": model_name, **fit(d, qcol, pos, **kw)})
        nl_rows.append({"cue": "corr(q_native,q_nl)", "model": "pearson", "n": len(m),
                        "interaction": float(m[["q_mean", "q_nl"]].corr().iloc[0, 1])})

    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    res_df, voc_df, nl_df = pd.DataFrame(results), pd.DataFrame(voc_rows), pd.DataFrame(nl_rows)
    res_df.to_csv(f"{prefix}_robustness.csv", index=False)
    voc_df.to_csv(f"{prefix}_voc.csv", index=False)
    nl_df.to_csv(f"{prefix}_nlcue.csv", index=False)
    pd.concat(panels).to_csv(f"{prefix}_panel.csv", index=False)
    write_sidecar_metadata(Path(f"{prefix}_robustness.csv"), rows="completed correct" if not args.all_completed
                           else "completed", progress_measures=["pos_final", "pos_abs", "pos_log", "pos_cap", "n_verify"],
                           cluster_unit="problem_id", centered=True, verify_regex=VERIFY_RE.pattern)
    cols = ["cohort", "model", "n", "n_traj", "interaction", "interaction_se", "interaction_p", "q_main",
            "slope_q_at_p25", "slope_q_at_p90", "r2"]
    pd.set_option("display.width", 220)
    print(res_df[[c for c in cols if c in res_df]].round(4).to_string(index=False))
    print("\nNL cue (Discovery A subset)")
    print(nl_df.round(4).to_string(index=False))
    print("\nVoC")
    vcols = ["cohort", "delta", "model", "n", "q_main", "interaction", "interaction_p", "r2"] + \
            [c for c in voc_df.columns if c.startswith(("coef_voc", "p_voc"))]
    print(voc_df[[c for c in vcols if c in voc_df]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
