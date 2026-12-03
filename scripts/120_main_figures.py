#!/usr/bin/env python
import importlib.util
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

_s = importlib.util.spec_from_file_location("f88", Path(__file__).with_name("88_fig_confirmatory.py"))
F = importlib.util.module_from_spec(_s); _s.loader.exec_module(F)
piv, mci, panel = F.piv, F.mci, F.panel
I = Path("results/interventions"); OUT = Path("paper/figs"); OUT.mkdir(parents=True, exist_ok=True)
C15, C7, Q4, Q8 = F.C15, F.C7, F.Q4, F.Q8
MODELS = [("R1-1.5B", C15), ("R1-7B", C7), ("Qwen3-4B", Q4), ("Qwen3-8B", Q8)]
rng = np.random.default_rng(0)


def dci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    b = rng.choice(x, size=(3000, len(x))).mean(1); return x.mean(), x.mean() - np.quantile(b, .025), np.quantile(b, .975) - x.mean()


def tag(ax, s):
    ax.text(-0.12, 1.06, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight"); fig.savefig(OUT / name.replace(".png", ".pdf"), bbox_inches="tight"); plt.close(fig); print(name)


def phenotype():
    from llm_mech.behavior import add_sufficiency_onset
    from llm_mech.generation import find_subsequence
    from llm_mech.utils import read_jsonl
    from transformers import AutoTokenizer
    sets = {"R1-1.5B": ("confirm_c_1p5b", "confirm_c_15", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "/home/zzy/Public_Analysis/CS_mech_2/hf_cache"),
            "R1-7B": ("confirm_c_7b", "confirm_c_7", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "/home/zzy/Public_Analysis/CS_mech_2/hf_cache"),
            "Qwen3-4B": ("confirm_c_q4", "confirm_c_q4", "Qwen/Qwen3-4B", "/home/zzy/.cache/huggingface/hub"),
            "Qwen3-8B": ("confirm_c_q8", "confirm_c_q8", "Qwen/Qwen3-8B", "/home/zzy/.cache/huggingface/hub")}
    out = {}
    for lab, (tr, at, mid, cache) in sets.items():
        T = list(read_jsonl(f"results/behavioral/{tr}_trajs.jsonl"))
        A = pd.DataFrame(read_jsonl(f"results/prefix_sufficiency/{at}_native.jsonl"))
        A = A[A.cue == "native"] if "cue" in A else A
        tmap = {(r.problem_id, int(r.seed)): int(r.t_s) for r in add_sufficiency_onset(A).dropna().itertuples()}
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True, cache_dir=cache)
        import importlib.util
        sp_ = importlib.util.spec_from_file_location("sm3", "scripts/143_strict_mask.py"); sm3 = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(sm3)
        gaps, leads = [], []
        for t in T:
            k = (t["problem_id"], int(t["seed"]))
            if k not in tmap or not t.get("is_correct") or t.get("is_truncated"):
                continue
            end = int(t["reasoning_end"]); gaps.append(end - tmap[k]); seq = t["output_token_ids"][:end]
            text, starts = sm3.char_map(tok, seq)
            pos = sm3.strict_spans(text.replace("Ġ", " ").replace("Ċ", "\n"), starts)
            if pos:
                leads.append(pos[0] - tmap[k])
        out[lab] = (np.array(gaps), np.array(leads))
    return out


def fig_overview():
    fig = plt.figure(figsize=(15, 6.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], width_ratios=[1, 1, 1], hspace=0.45, wspace=0.28)
    ax = fig.add_subplot(gs[0, :]); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 40); tag(ax, "a")
    ax.annotate("", xy=(97, 26), xytext=(3, 26), arrowprops=dict(arrowstyle="->", lw=1.6))
    ax.text(50, 37.5, "A reasoning trajectory (tokens inside <think> ... </think>)", ha="center", fontsize=10)
    P = phenotype()
    lead_med = [np.median(P[m][1]) for m, _ in MODELS]
    ev = [(5, "prompt"), (24, "sufficiency onset $t_s$\n(forced answer correct, $q\\geq0.8$)"), (68, "first explicit\nanswer statement"),
          (92, "</think>\n(natural close)")]
    for x, s in ev:
        ax.plot([x, x], [24, 28], color="black", lw=1.4); ax.text(x, 30, s, ha="center", va="bottom", fontsize=8.2)
    ax.add_patch(mpatches.FancyBboxPatch((24, 21.5), 44, 2.4, boxstyle="round,pad=0.2", color="#fdd49e", lw=0))
    ax.text(46, 19.2, f"the model can answer but has not yet stated an answer (median {min(lead_med):.0f}-{max(lead_med):.0f} tokens, strict rule)",
            ha="center", fontsize=8)
    ax.add_patch(mpatches.FancyBboxPatch((68, 21.5), 24, 2.4, boxstyle="round,pad=0.2", color="#c7e9c0", lw=0))
    ax.text(80, 19.2, "reading its own statement promotes closing", ha="center", fontsize=8)
    boxes = [(3, "Forced-answer sufficiency is\ndecodable beyond position only\nto a limited degree and is weakly\ncoupled to the closing logit", "#eeeeee"),
             (22, "States written after an answer\nstatement persist in early-middle\nlayers and raise later closure", "#deebf7"),
             (41, "Later tokens read them through\nthe keys and values of the written\npositions; replacing these keys and\nvalues removes an inserted answer's effect", "#deebf7"),
             (60, "Counterfactual answers attenuate it;\nhiding explicit statements, not matched\nconclusions, delays the close; inserting\na committed answer ends reasoning early", "#e5f5e0"),
             (79, "Post-training strengthens the\nresponse (one matched pair); a\nrollout-free commitment rule\nshortens reasoning at a fixed budget", "#fee6ce")]
    for x, s, c in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, 0.5), 17.5, 13.5, boxstyle="round,pad=0.4", color=c, lw=0))
        ax.text(x + 8.75, 7.2, s, ha="center", va="center", fontsize=7.2)
    ax = fig.add_subplot(gs[1, 0]); tag(ax, "b")
    data = [P[m][0] for m, _ in MODELS]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False)
    for patch, (_, c) in zip(bp["boxes"], MODELS):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    ax.axhline(128, color="grey", ls="--", lw=0.8); ax.set_xticks(range(1, 5), [m for m, _ in MODELS], fontsize=8)
    ax.set_ylabel("tokens from sufficiency to natural close", fontsize=8.5)
    ax.set_title("Overthinking gap (correct trajectories)", fontsize=9)
    for i, d in enumerate(data, 1):
        ax.text(i, ax.get_ylim()[1] * 0.97, f"{100 * np.mean(d > 128):.0f}% >128\nn={len(d)}", ha="center", va="top", fontsize=7)
    ax = fig.add_subplot(gs[1, 1]); tag(ax, "c")
    data = [P[m][1] for m, _ in MODELS]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False)
    for patch, (_, c) in zip(bp["boxes"], MODELS):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    ax.axhline(0, color="grey", ls="--", lw=0.8); ax.set_xticks(range(1, 5), [m for m, _ in MODELS], fontsize=8)
    ax.set_ylabel("tokens from sufficiency to first explicit\nanswer statement (strict rule)", fontsize=8.5)
    ax.set_title("Sufficiency precedes the first explicit answer statement", fontsize=9)
    ph = pd.read_csv("results/meta/phenotype_all_models.csv")
    ax = fig.add_subplot(gs[1, 2]); tag(ax, "d")
    x = np.arange(4); w = 0.38
    ax.bar(x - w / 2, ph.accuracy, w, color="#4c72b0", label="correct, completed")
    ax.bar(x + w / 2, ph.truncated, w, color="#dd8452", label="truncated at 4096 tokens")
    ax.set_xticks(x, ph.model, fontsize=8); ax.set_ylim(0, 1); ax.set_ylabel("share of trajectories", fontsize=8.5)
    ax.legend(fontsize=7, frameon=False); ax.set_title("Outcomes of natural decoding (266 MATH problems)", fontsize=9)
    save(fig, "fig_m1_overview.png")


def m1m0(f):
    p = piv(f)
    return p["M1"], p["M0"]


def fig_persistence():
    fig, axs = plt.subplots(2, 3, figsize=(16, 7.4), gridspec_kw={"width_ratios": [1.7, 1, 1.3]})
    R = "rescue_matrix_v3_1p5b_"
    blocks = [("13-27", R + "blk_gap32.jsonl"), ("13-19", R + "L13-19_gap32.jsonl"), ("13-17", R + "L13-17_gap32.jsonl"),
              ("13-15", R + "L13-15_gap32.jsonl"), ("13-14", R + "s13-14_gap32.jsonl"), ("13", R + "s13_gap32.jsonl"), ("14", R + "s14_gap32.jsonl"),
              ("15", R + "s15_gap32.jsonl"), ("15-19", R + "L15-19_gap32.jsonl"), ("16-19", R + "L16-19_gap32.jsonl"), ("19", R + "L19_gap32.jsonl"),
              ("20-27", R + "L20-27_gap32.jsonl"), ("24-27", R + "L24-27_gap32.jsonl")]
    ax = axs[0, 0]; tag(ax, "a")
    vals = []
    for lab, f in blocks:
        m1, m0 = m1m0(f); vals.append((lab, *mci(m1), m0.mean()))
    x = np.arange(len(vals))
    ax.bar(x, [v[1] for v in vals], 0.62, yerr=[[v[2] for v in vals], [v[3] for v in vals]], color=[C15 if not v[0].startswith(("20", "24")) else "#aaaaaa" for v in vals], capsize=2)
    ax.scatter(x, [v[4] for v in vals], marker="_", s=200, color="black", zorder=3, label="no write (same recipients)")
    ax.set_xticks(x, [v[0] for v in vals], fontsize=7.5); ax.set_xlabel("written layers (R1-1.5B, 28 layers)", fontsize=8)
    ax.set_ylabel("closure within 256 steps", fontsize=8); ax.set_ylim(0, 0.75); ax.legend(fontsize=7, frameon=False)
    ax.set_title("Persistent write by layer (exploratory, 48 recipients, 32-token gap)", fontsize=9)
    ax = axs[0, 1]; tag(ax, "b")
    wid = [("8", R + "L13-15_w8_gap32.jsonl"), ("16", R + "L13-15_w16_gap32.jsonl"), ("32", R + "L13-15_gap32.jsonl"), ("64", R + "L13-15_w64_gap32.jsonl")]
    v = [(l, *mci(m1m0(f)[0]), m1m0(f)[1].mean()) for l, f in wid]
    ax.errorbar([int(a[0]) for a in v], [a[1] for a in v], yerr=[[a[2] for a in v], [a[3] for a in v]], fmt="o-", color=C15, capsize=3, label="write")
    ax.plot([int(a[0]) for a in v], [a[4] for a in v], "k--", lw=0.8, label="no write")
    ax.set_xscale("log", base=2); ax.set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"]); ax.set_xlabel("window half-width (positions)", fontsize=8)
    ax.set_ylabel("closure within 256 steps", fontsize=8); ax.set_ylim(0, 0.75); ax.legend(fontsize=7, frameon=False)
    ax.set_title("Dose: number of positions written", fontsize=9)
    ax = axs[0, 2]; tag(ax, "c")
    off = [("0", R + "L13-19_gap32.jsonl"), ("64", R + "L13-19_gap32_off64.jsonl"), ("256", R + "L13-19_gap32_off256.jsonl"), ("512", R + "L13-19_gap32_off512.jsonl")]
    v = [(l, *mci(m1m0(f)[0]), m1m0(f)[1].mean()) for l, f in off]
    xx = np.arange(4)
    ax.bar(xx, [a[1] for a in v], 0.6, yerr=[[a[2] for a in v], [a[3] for a in v]], color=C15, capsize=3)
    ax.scatter(xx, [a[4] for a in v], marker="_", s=250, color="black", zorder=3)
    ax.set_xticks(xx, [a[0] for a in v]); ax.set_xlabel("donor window ends this many tokens before the donor's close", fontsize=8)
    ax.set_ylabel("closure within 256 steps", fontsize=8); ax.set_ylim(0, 0.75)
    ax.set_title("Only states from just before a close work", fontsize=9)
    ax = axs[1, 0]; tag(ax, "d")
    blocksq = ["6-7", "10-11", "14-15", "16-17", "18-19", "22-23", "26-35"]; xx = np.arange(len(blocksq)); w = 0.38
    for i, (m, lab, c) in enumerate((("q4", "Qwen3-4B (52)", Q4), ("q8", "Qwen3-8B (13)", Q8))):
        m0 = pd.DataFrame([json.loads(l) for l in open(I / f"q3scan_{m}_M0.jsonl")]).set_index("pair_id").close_within_256
        ds = []
        for b in blocksq:
            d = pd.DataFrame([json.loads(l) for l in open(I / f"q3scan_{m}_L{b}.jsonl")]).set_index("pair_id").close_within_256
            ds.append(dci((d - m0.reindex(d.index)).values))
        ax.bar(xx + (i - 0.5) * w, [a[0] for a in ds], w, yerr=[[a[1] for a in ds], [a[2] for a in ds]], color=c, capsize=2, label=lab)
    ax.axhline(0, color="grey", lw=0.8); ax.set_xticks(xx, blocksq, fontsize=8); ax.set_xlabel("written layers (Qwen3, 36 layers)", fontsize=8)
    ax.set_ylabel("write minus no write (closure, 256 steps)", fontsize=8); ax.legend(fontsize=7, frameon=False)
    ax.set_title("Layer scan in a second family (exploratory)", fontsize=9)
    ax = axs[1, 1]; tag(ax, "e")
    d = []
    for lab, m, c in (("R1-1.5B", "15", C15), ("R1-7B", "7", C7)):
        p = piv(f"confirm_v4_{m}_L13-14.jsonl"); q = piv(f"confirm_v4_{m}_L20-27.jsonl"); p["late"] = q["M1"].reindex(p.index)
        d.append((f"{lab} ({len(p)})", p, c))
    panel(ax, d, ["M0", "M1", "C1", "C4", "late"], ["no write", "write L13-14", "other problem", "shuffled", "write L20-27"],
          "Pre-registered (v4), new problems")
    ax = axs[1, 2]; tag(ax, "f")
    d = []
    for lab, m, c in (("Qwen3-4B", "q4", Q4), ("Qwen3-8B", "q8", Q8)):
        p = piv(f"confirm_v15_A_{m}.jsonl"); q = piv(f"confirm_v15_B_{m}.jsonl"); p["late"] = q["M1"].reindex(p.index)
        d.append((f"{lab} ({len(p)})", p, c))
    panel(ax, d, ["M0", "M1", "C1", "C4", "late"], ["no write", "write L6-7", "other problem", "shuffled", "write L26-35"],
          "Pre-registered (v15), new problems", ymax=1.0)
    fig.tight_layout(); save(fig, "fig_m3_persistence.png")


def fig_route():
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.2), gridspec_kw={"width_ratios": [1.4, 1.4, 1, 1.5]})
    conds = ["M0", "M1", "KVwin", "KVgap", "KVwinLo", "KVwinHi", "KVwinK", "KVwinV"]
    ax = axs[0]; tag(ax, "a")
    d = [(f"{lab} ({n})", piv(f"confirm_v7_route_{m}.jsonl"), c) for lab, m, n, c in (("R1-1.5B", "15", 80, C15), ("R1-7B", "7", 52, C7))]
    panel(ax, d, conds, ["no write", "write", "window K/V", "gap only", "K/V L14-19", "K/V L20-27", "keys only", "values only"],
          "Pre-registered (v7): R1-Distill")
    ax = axs[1]; tag(ax, "b")
    d = [(f"{lab} ({n})", piv(f"confirm_v15_C_{m}.jsonl"), c) for lab, m, n, c in (("Qwen3-4B", "q4", 34, Q4), ("Qwen3-8B", "q8", 11, Q8))]
    panel(ax, d, conds, ["no write", "write", "window K/V", "gap only", "K/V L<22", "K/V L>=22", "keys only", "values only"],
          "Pre-registered (v15): Qwen3", ymax=1.0)
    ax = axs[2]; tag(ax, "c")
    for lab, f, c in (("R1-1.5B", "mech_1p5b_L13-14_gap32.jsonl", C15), ("R1-7B", "mech_7bbig_L13-14_gap32.jsonl", C7)):
        p = piv(f); full = (p.KVwin - p.M0).mean()
        sh = [(p[f"KVwinL{l}"] - p.M0).mean() / full for l in range(14, 20)]
        ax.plot(range(14, 20), sh, "o-", color=c, label=lab)
    ax.axhline(0, color="grey", lw=0.8); ax.set_xlabel("single layer whose window K/V is swapped", fontsize=8)
    ax.set_ylabel("share of the full window-K/V effect", fontsize=8); ax.legend(fontsize=7, frameon=False)
    ax.set_title("One layer at a time (exploratory)", fontsize=9)
    ax = axs[3]; tag(ax, "d")
    items = []
    p = piv("mech_1p5b_L13-14_gap32.jsonl"); full = (p.KVwin - p.M0).mean()
    items += [("R1-1.5B " + n, (p[c] - p.M0).mean() / full, C15) for n, c in (("head 0", "KVwinH0"), ("head 1", "KVwinH1"), ("L15 h1", "KVwinL15H1"), ("L15 h0", "KVwinL15H0"))]
    p = piv("mech_7bbig_L13-14_gap32.jsonl"); full = (p.KVwin - p.M0).mean()
    items += [("R1-7B " + n, (p[c] - p.M0).mean() / full, C7) for n, c in (("head 0", "KVwinH0"), ("head 1", "KVwinH1"), ("head 2", "KVwinH2"), ("head 3", "KVwinH3"), ("L18 h1", "KVwinL18H1"))]
    loc = pd.read_csv(I / "q3loc_summary.csv").set_index("condition")
    items += [(f"Qwen3-4B head {h}", loc.loc[f"KVwinH{h}", "share_of_KVwin"], Q4) for h in range(8)]
    y = np.arange(len(items))[::-1]
    ax.barh(y, [i[1] for i in items], color=[i[2] for i in items]); ax.set_yticks(y, [i[0] for i in items], fontsize=7)
    ax.axvline(0, color="grey", lw=0.8); ax.set_xlabel("share of the full window-K/V effect", fontsize=8)
    ax.set_title("Single key-value heads (exploratory)", fontsize=9)
    fig.tight_layout(); save(fig, "fig_m4_route.png")


def fig_answer():
    fig, axs = plt.subplots(2, 3, figsize=(17, 8))
    ax = axs[0, 0]; tag(ax, "a")
    d = [("R1-1.5B (46)", piv("confirm_v5_cf_15.jsonl"), C15), ("R1-7B (40)", piv("confirm_v5_cf_7.jsonl"), C7),
         ("Qwen3-4B (63)", piv("confirm_v16_cf_q4.jsonl"), Q4)]
    panel(ax, d, ["M0", "M1", "MW", "C1"], ["no write", "true answer", "answer + 7", "other problem"],
          "Change only the stated answer (v5, v16)", ymax=1.0)
    ax = axs[0, 1]; tag(ax, "b")
    d = [("R1-1.5B (150)", piv("confirm_v6_mask_15.jsonl", "traj"), C15), ("R1-7B (150)", piv("confirm_v6_mask_7.jsonl", "traj"), C7),
         ("Qwen3-4B (144)", piv("confirm_v13_mask_q4.jsonl", "traj"), Q4), ("Qwen3-8B (141)", piv("confirm_v13_mask_q8.jsonl", "traj"), Q8)]
    panel(ax, d, ["N0", "MA", "MC"], ["no mask", "first answer\nhidden", "control\nhidden"], "Hide the first answer statement (v6, v13)", ymax=0.35)
    ax = axs[0, 2]; tag(ax, "c")
    d = [(f"{lab} (120)", piv(f"v13x_maskall_{m}.jsonl", "traj"), c) for lab, m, c in
         (("R1-1.5B", "r15", C15), ("R1-7B", "r7", C7), ("Qwen3-4B", "q4", Q4), ("Qwen3-8B", "q8", Q8))]
    d += [("Qwen3-4B new (125), v14", piv("confirm_v14_maskall_q4.jsonl", "traj"), "#98df8a"), ("Qwen3-8B new (117), v14", piv("confirm_v14_maskall_q8.jsonl", "traj"), "#c5b0d5")]
    panel(ax, d, ["N0", "MA", "MAall", "MCall"], ["no mask", "last answer\nhidden", "all answers\nhidden", "control\nhidden"],
          "Hide all answer statements (exploratory; v14)", ymax=0.85)
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", ncol=3)
    ax = axs[1, 0]; tag(ax, "d")
    d = [("R1-1.5B MATH (100)", piv("confirm_v9_insert_15.jsonl", "rid", "close_within_512"), C15),
         ("R1-7B MATH (98)", piv("confirm_v9_insert_7.jsonl", "rid", "close_within_512"), C7),
         ("R1-1.5B GSM8K (96)", piv("confirm_v11_insert_15.jsonl", "rid", "close_within_512"), "#9ecae1"),
         ("R1-7B GSM8K (65)", piv("confirm_v11_insert_7.jsonl", "rid", "close_within_512"), "#fc9272")]
    panel(ax, d, ["N", "A", "U", "W"], ["none", "own answer", "neutral", "answer + 7"], "Insert a committed answer at sufficiency (v9, v11)",
          "closure within 512 steps", 0.9)
    ax = axs[1, 1]; tag(ax, "e")
    d = [("Qwen3-4B (90)", piv("confirm_v13_insert_q4.jsonl", "rid", "close_within_512"), Q4),
         ("Qwen3-8B (37)", piv("confirm_v13_insert_q8.jsonl", "rid", "close_within_512"), Q8)]
    panel(ax, d, ["N", "A", "U", "W"], ["none", "own answer", "neutral", "answer + 7"], "... in Qwen3 (v13)", "closure within 512 steps", 0.3)
    ax = axs[1, 2]; tag(ax, "f")
    d = [("R1-1.5B MATH", piv("confirm_v10_tmpl_15.jsonl", "rid", "close_within_512"), C15),
         ("R1-7B MATH", piv("confirm_v10_tmpl_7.jsonl", "rid", "close_within_512"), C7),
         ("R1-1.5B GSM8K", piv("confirm_v12_tmpl_15.jsonl", "rid", "close_within_512"), "#9ecae1"),
         ("R1-7B GSM8K", piv("confirm_v12_tmpl_7.jsonl", "rid", "close_within_512"), "#fc9272")]
    panel(ax, d, ["N", "A", "A2", "A3"], ["none", "boxed", "committed,\nunboxed", "hedged"], "Committed versus hedged wording (v10, v12)",
          "closure within 512 steps", 0.9)
    fig.tight_layout(); save(fig, "fig_m5_answer.png")


def fig_post():
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    th = pd.DataFrame([json.loads(l) for l in open(I / "confirm_v20_thinking_q4.jsonl")])
    ba = pd.DataFrame([json.loads(l) for l in open(I / "confirm_v20_base_q4.jsonl")])
    for ax, ep, t, yl in zip(axs, ("g_rel_mean_at_0", "g_rel_first16", "close_within_512"), ("a", "b", "c"),
                             ("closing-token logit, statement minus neutral sentence\n(first step after insertion)",
                              "closing-token logit, statement minus neutral sentence\n(mean of first 16 steps)", "closure within 512 steps")):
        tag(ax, t)
        rel = ep != "close_within_512"
        conds = ["A", "W"] if rel else ["N", "A", "W", "U"]
        names = {"N": "none", "A": "own answer", "W": "answer + 7", "U": "neutral"}
        x = np.arange(len(conds)); w = 0.38
        for i, (lab, d, c) in enumerate((("Qwen3-4B (post-trained)", th, Q4), ("Qwen3-4B-Base", ba, "#7f7f7f"))):
            p = d.pivot_table(index="rid", columns="condition", values=ep, aggfunc="mean")
            ms = [dci((p[k] - p["U"]).values) if rel else mci(p[k]) for k in conds]
            ax.bar(x + (i - 0.5) * w, [m[0] for m in ms], w, yerr=[[m[1] for m in ms], [m[2] for m in ms]], color=c, capsize=2, label=lab)
        ax.set_xticks(x, [names[k] for k in conds], fontsize=8); ax.set_ylabel(yl, fontsize=8)
        ax.axhline(0, color="grey", lw=0.8); ax.legend(fontsize=7, frameon=False)
    axs[0].set_title("A small answer-specific response in both, at once", fontsize=9)
    axs[1].set_title("Sustained only after post-training", fontsize=9)
    axs[2].set_title("... and only it stops", fontsize=9)
    fig.tight_layout(); save(fig, "fig_m6_posttraining.png")


def fig_revision():
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.3), gridspec_kw={"width_ratios": [1.5, 1.2, 0.9, 0.9]})
    ax = axs[0]; tag(ax, "a")
    grp = [("none", ["N"]), ("committed", ["C1", "C2", "C3"]), ("weak / hedged /\nconditional", ["W1", "W2", "W3"]), ("answer, but\ncontinue checking", ["K1"])]
    sets = [("R1-Distill-7B (98)", "confirm_v22_commit_r7.jsonl", C7), ("Qwen3-4B (90)", "confirm_v22_commit_q4.jsonl", Q4),
            ("R1-Distill-Llama-8B (29)", "confirm_v25_commit_l8.jsonl", "#ff7f0e")]
    x = np.arange(len(grp)); w = 0.26
    for i, (lab, f, c) in enumerate(sets):
        p = piv(f, "rid", "close_within_512"); ms = [mci(p[cs].mean(axis=1)) for _, cs in grp]
        ax.bar(x + (i - 1) * w, [m[0] for m in ms], w, yerr=[[m[1] for m in ms], [m[2] for m in ms]], color=c, capsize=2, label=lab)
    ax.set_xticks(x, [g for g, _ in grp], fontsize=8); ax.set_ylabel("closure within 512 steps", fontsize=8); ax.legend(fontsize=7, frameon=False)
    ax.set_title("Graded commitment, same answer (v22, v25)", fontsize=9)
    ax = axs[1]; tag(ax, "b")
    W = [("R1-1.5B", "confirm_v4_15_L13-14.jsonl", C15), ("R1-7B", "confirm_v4_7_L13-14.jsonl", C7), ("Qwen3-4B", "confirm_v15_A_q4.jsonl", Q4),
         ("Qwen3-8B", "confirm_v26_A_q8.jsonl", Q8), ("R1-Llama-8B", "confirm_v29_A_l8.jsonl", "#ff7f0e")]
    for i, (lab, f, c) in enumerate(W):
        p = piv(f); m0, m1 = mci(p.M0), mci(p.M1)
        ax.errorbar([i - 0.15], [m0[0]], yerr=[[m0[1]], [m0[2]]], fmt="o", color="grey", ms=5, capsize=2)
        ax.errorbar([i + 0.15], [m1[0]], yerr=[[m1[1]], [m1[2]]], fmt="o", color=c, ms=6, capsize=2)
        ax.plot([i - 0.15, i + 0.15], [m0[0], m1[0]], color=c, lw=1)
    ax.set_xticks(range(len(W)), [f"{l}\n(n={len(piv(f))})" for l, f, _ in W], fontsize=7.5); ax.set_ylim(0, 1)
    ax.set_ylabel("closure within 256 steps", fontsize=8); ax.set_title("Persistent write, three model groups (grey: no write)", fontsize=9)
    ax = axs[2]; tag(ax, "c")
    d = [(f"Qwen3-{m[1]}B", piv(f"confirm_v24_maskall_gpqa_q{m[1]}.jsonl", "traj"), c) for m, c in (("q4", Q4), ("q8", Q8))]
    panel(ax, d, ["N0", "MAall", "MCall"], ["no mask", "all answers\nhidden", "control\nhidden"], "GPQA-Diamond (v24)", ymax=0.6)
    ax = axs[3]; tag(ax, "d")
    for m, c in (("q4", Q4), ("q8", Q8)):
        V = pd.DataFrame([json.loads(l) for l in open(I / f"confirm_v18_self_{m}.jsonl")])
        Lg = {r["tid"]: r for r in map(json.loads, open(I / f"confirm_v23_long_{m}.jsonl"))}
        def nat(b):
            out = []
            for v in V.itertuples():
                if not v.truncated:
                    out.append(float(v.natural_correct))
                else:
                    e = Lg.get(v.tid); out.append(float(bool(e and e["close_pos"] is not None and e["close_pos"] < b and e["correct_after_close"])))
            return np.mean(out)
        ax.plot([4096, 8192, 16384], [V.natural_correct.astype(float).mean(), nat(8192), nat(16384)], "o-", color=c, label=f"natural, Qwen3-{m[1]}B")
        ax.scatter([4096], [V.commit_correct.apply(np.mean).mean()], marker="*", s=140, color=c, edgecolor="black", zorder=3,
                   label=f"self-commit, Qwen3-{m[1]}B")
    ax.set_xscale("log", base=2); ax.set_xticks([4096, 8192, 16384], ["4k", "8k", "16k"]); ax.set_ylim(0.4, 1)
    ax.set_xlabel("token budget", fontsize=8); ax.set_ylabel("accuracy (MATH, Confirm-F)", fontsize=8); ax.legend(fontsize=6.5, frameon=False)
    ax.set_title("Budget sensitivity (v23)", fontsize=9)
    fig.tight_layout(); save(fig, "fig_m7_revision.png")


if __name__ == "__main__":
    import sys
    want = sys.argv[1:] or ["persistence", "route", "answer", "post", "overview"]
    for name in want:
        {"persistence": fig_persistence, "route": fig_route, "answer": fig_answer, "post": fig_post, "overview": fig_overview,
         "revision": fig_revision}[name]()
