#!/usr/bin/env python
from __future__ import annotations
"""E-O5: in natural trajectories, how much do later tokens attend to the model's own first answer statement, per layer and
query head, and does it grow as the natural close approaches?

One teacher-forced forward per trajectory with eager attention; hooks keep, for the chosen layers, the attention of query
positions after the statement to (a) the answer span [m-8, m+24) and (b) an equally long control span 200 tokens earlier.
Mass = summed attention weight over the span (not normalised by length; both spans have the same length).
Trajectories: correct, completed; first marker at m >= 300 and t_stop - m >= 64 (same rule as 84).
Output per (trajectory, layer, head, query bin by distance to close) rows -> CSV; summary printed.
"""
import argparse

import numpy as np
import pandas as pd
import torch

from llm_mech.config import load_config
from llm_mech.generation import find_subsequence
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import read_jsonl
from llm_mech.v3 import assert_on_gpu

MARKERS = ["\\boxed{", "final answer", "Final Answer", "Therefore,"]
BINS = [(0, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 10**6)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--layers", default="15,18")
    ap.add_argument("--max-n", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    assert_on_gpu(model)
    try:
        model.set_attn_implementation("eager")
    except Exception:
        model.config._attn_implementation = "eager"
    layers = [int(x) for x in a.layers.split(",")]
    n_kv = model.config.num_key_value_heads; n_q = model.config.num_attention_heads
    subs = [tok.encode(m, add_special_tokens=False) for m in MARKERS]
    cap, idx = {}, {}

    def mk(l):


        def hook(mod, inp, out):
            w = out[1] if isinstance(out, tuple) and len(out) > 1 else None
            if w is not None:
                wq = w[0][:, idx["q"]]
                cap[l] = (wq[:, :, idx["ans"]].float().sum(-1).cpu().numpy(), wq[:, :, idx["ctl"]].float().sum(-1).cpu().numpy(),
                          wq[:, :, idx["ctl2"]].float().sum(-1).cpu().numpy())
        return hook
    hs = [model.model.layers[l].self_attn.register_forward_hook(mk(l)) for l in layers]
    rows, seen, n = [], set(), 0
    for t in read_jsonl(a.trajectories):
        if not t.get("is_correct") or t.get("is_truncated") or t["problem_id"] in seen:
            continue
        end = int(t["reasoning_end"]); seq = t["output_token_ids"][:end]
        pos = [i for s in subs for i in [find_subsequence(seq, s)] if i is not None]
        if not pos:
            continue
        m = min(pos)
        if m < 300 or end - m < 224 or m - 208 < 50:
            continue
        seen.add(t["problem_id"]); n += 1
        if n > a.max_n:
            break
        npr = len(t["prompt_token_ids"])
        ids = torch.tensor([t["prompt_token_ids"] + seq], device=next(model.parameters()).device)
        cap.clear()
        ans = torch.arange(npr + m - 8, npr + m + 24, device=ids.device)
        ctl = ans - 200
        ctl2 = ans + 132
        qpos = torch.arange(npr + m + 160, npr + end, device=ids.device)
        if len(qpos) == 0:
            continue
        idx.update(q=qpos, ans=ans, ctl=ctl, ctl2=ctl2)
        with torch.inference_mode():
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
        dist = (npr + end - qpos).cpu().numpy()
        for l in layers:
            if l not in cap:
                raise RuntimeError("attention weights not returned; eager attention not active")
            ma, mc, mc2 = cap[l]
            for lo, hi in BINS:
                sel = (dist > lo) & (dist <= hi)
                if sel.sum() == 0:
                    continue
                for h in range(n_q):
                    rows.append(dict(traj=f"{t['problem_id']}__s{t['seed']}", layer=l, head=h, kv_head=h // (n_q // n_kv),
                                     bin=f"{lo}-{hi}", n_q=int(sel.sum()), mass_ans=float(ma[h, sel].mean()), mass_ctl=float(mc[h, sel].mean()),
                                     mass_ctl_later=float(mc2[h, sel].mean())))
        torch.cuda.empty_cache()
        print(t["problem_id"], "done", flush=True)
    for h_ in hs:
        h_.remove()
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    g = df.groupby(["layer", "kv_head", "bin"]).agg(ans=("mass_ans", "mean"), ctl=("mass_ctl", "mean")).reset_index()
    g["ratio"] = g.ans / g.ctl.clip(lower=1e-6)
    print(g.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
