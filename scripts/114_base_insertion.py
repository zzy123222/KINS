#!/usr/bin/env python
from __future__ import annotations
"""Plan v20: does the answer-statement effect exist before reasoning post-training? The same Qwen3-4B (thinking) trajectories
and recipients as plan v13 (insertion at sufficiency onset, Confirm-C) are teacher-forced into a given model (Qwen3-4B or
Qwen3-4B-Base; same tokenizer and </think> token). Conditions N / A / W / U as in plan v9. Endpoints: relative closing logit
of </think> at the first free step and averaged over the first 16 steps (gate), and closure within 128/256/512 steps."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from llm_mech.config import load_config
from llm_mech.continuation import forced_continuation, summarize_rows
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.utils import append_jsonl, read_jsonl, write_sidecar_metadata
from llm_mech.v3 import assert_on_gpu, select_recipients, stable_seed


def as_int(s):
    try:
        v = float(str(s).replace(",", "").strip()); return int(v) if v == int(v) else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="model to test (thinking or base)")
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--prefix-atlas", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--free-steps", type=int, default=512)
    ap.add_argument("--max-n", type=int, default=150)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    assert_on_gpu(model)
    close_id = int(tok.encode("</think>", add_special_tokens=False)[0])
    trajs = list(read_jsonl(a.trajectories)); trs = {(t["problem_id"], int(t["seed"])): t for t in trajs}
    atlas = pd.DataFrame(read_jsonl(a.prefix_atlas))
    if "cue" in atlas:
        atlas = atlas[atlas.cue == "native"]
    recips = select_recipients(trajs, atlas, width=32, max_n=a.max_n, one_per_problem=True)
    done = {(r["rid"], r["condition"]) for r in read_jsonl(a.out)} if a.resume and Path(a.out).exists() else set()
    for r in recips:
        t = trs[(r["problem_id"], int(r["seed"]))]; ts = int(r["t_s"])
        row = atlas[(atlas.problem_id == r["problem_id"]) & (atlas.seed.astype(int) == int(r["seed"])) & (atlas.checkpoint.astype(int) == ts)]
        ans = [x for x in row.iloc[0]["answers"] if x] if not row.empty else []
        if not ans:
            continue
        X = Counter(ans).most_common(1)[0][0]
        texts = {"N": None, "A": f"\n\nSo the final answer is \\boxed{{{X}}}.\n\n", "U": "\n\nOkay, let me continue with the next step.\n\n"}
        if as_int(X) is not None:
            texts["W"] = f"\n\nSo the final answer is \\boxed{{{as_int(X) + 7}}}.\n\n"
        for c, txt in texts.items():
            if (r["rid"], c) in done:
                continue
            forced = t["output_token_ids"][:ts] + ([] if txt is None else tok.encode(txt, add_special_tokens=False))
            res = forced_continuation(model, t["prompt_token_ids"], forced, prefill_upto=len(forced) - 1, k=a.k, seed=stable_seed(r["rid"]),
                                      close_id=close_id, eos_id=tok.eos_token_id, max_total=len(forced) + a.free_steps,
                                      temperature=cfg.generation.temperature, top_p=cfg.generation.top_p, top_k=cfg.generation.top_k,
                                      min_p=cfg.generation.min_p, do_sample=True, log_gate_steps=17, stop_on_close=True)
            s = summarize_rows(res, horizons=(128, 256, 512))
            with np.errstate(all="ignore"):
                g16 = float(np.nanmean(res.gate_rel[:, :16])) if res.gate_rel.size else None
            eos = sum(1 for seq in (res.output_ids or []) if seq and seq[-1] == tok.eos_token_id) if getattr(res, "output_ids", None) else None
            append_jsonl({"rid": r["rid"], "problem_id": r["problem_id"], "condition": c, "t_s": ts, "inserted_answer": X, "k": a.k,
                          "g_rel_first16": g16, "eos_count": eos, **s}, a.out)
        print(r["rid"], "done", flush=True)
    write_sidecar_metadata(a.out, experiment="base_vs_thinking_insertion", model_id=cfg.model.model_id, k=a.k)


if __name__ == "__main__":
    main()
