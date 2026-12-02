#!/usr/bin/env python
from __future__ import annotations
"""Batched natural traces (plan v4 amendment 1): several problems x all seeds per HF generate call (left padding).

Same prompts, chat template, sampling parameters and output schema as 02_generate_natural_traces.py. Difference: the
random stream is shared within a batch (torch seed = base_seed + batch index), so a row's 'seed' field is a label
(the config seed in the same position) rather than the exact RNG seed; 'sampling' records this.
"""
import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from llm_mech.config import load_config
from llm_mech.data import build_standard_prompt, load_problems
from llm_mech.generation import infer_reasoning_end
from llm_mech.modeling import build_chat_prompt_ids, load_model_and_tokenizer
from llm_mech.utils import append_jsonl, seed_everything, stable_id, write_sidecar_metadata
from llm_mech.verifier import verify_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--problems-per-batch", type=int, default=4)
    ap.add_argument("--base-seed", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    device = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    problems = load_problems(a.problems)
    seeds = list(cfg.generation.seeds)
    done = set()
    if a.resume and Path(a.out).exists():
        done = {json.loads(l)["problem_id"] for l in open(a.out) if l.strip()}
    todo = [p for p in problems if p.problem_id not in done]
    batches = [todo[i:i + a.problems_per_batch] for i in range(0, len(todo), a.problems_per_batch)]
    g = cfg.generation
    for bi, batch in enumerate(tqdm(batches, desc="batched traces")):
        prompts = []
        for p in batch:
            ids = build_chat_prompt_ids(tok, build_standard_prompt(p), enable_thinking=cfg.model.enable_thinking,
                                        force_think_prefix=cfg.model.force_think_prefix, think_prefix=cfg.model.think_prefix)
            prompts += [(p, s, ids) for s in seeds]
        L = max(len(x[2]) for x in prompts)
        input_ids = torch.tensor([[pad] * (L - len(x[2])) + x[2] for x in prompts], device=device)
        attn = torch.tensor([[0] * (L - len(x[2])) + [1] * len(x[2]) for x in prompts], device=device)
        rng_seed = a.base_seed + bi + len(done)
        seed_everything(rng_seed)
        with torch.inference_mode():
            out = model.generate(input_ids=input_ids, attention_mask=attn, max_new_tokens=g.max_new_tokens, do_sample=True,
                                 temperature=g.temperature, top_p=g.top_p, top_k=g.top_k if g.top_k and g.top_k > 0 else None,
                                 pad_token_id=pad, eos_token_id=tok.eos_token_id)
        gen = out[:, L:].tolist()
        for (p, s, ids), seq in zip(prompts, gen):
            if tok.eos_token_id in seq:
                seq = seq[: seq.index(tok.eos_token_id) + 1]
                finish = "eos"
            else:
                seq = [t for t in seq if t != pad] if pad != tok.eos_token_id else seq
                finish = "length"
            text = tok.decode(seq, skip_special_tokens=False)
            ok, pred = verify_answer(text, p.gold, p.answer_type)
            rend = infer_reasoning_end(tok, seq)
            append_jsonl({
                "trajectory_id": stable_id(cfg.model.model_id, p.problem_id, s), "problem_id": p.problem_id, "dataset": p.dataset,
                "seed": s, "model_id": cfg.model.model_id, "prompt_text": build_standard_prompt(p), "prompt_token_ids": ids,
                "output_token_ids": seq, "output_text": text, "reasoning_start": 0, "reasoning_end": rend, "reasoning_tokens": rend,
                "final_answer_pred": pred, "gold": p.gold, "answer_type": p.answer_type, "is_correct": bool(ok),
                "finish_reason": finish, "is_truncated": finish == "length",
                "generation": {"temperature": g.temperature, "top_p": g.top_p, "top_k": g.top_k, "max_new_tokens": g.max_new_tokens},
                "sampling": {"mode": "batched", "torch_seed": rng_seed, "batch_rows": len(prompts)},
            }, a.out)
    write_sidecar_metadata(a.out, experiment=cfg.experiment, model_id=cfg.model.model_id, n_problems=len(problems), seeds=seeds,
                           sampling="batched (plan v4 amendment 1)")


if __name__ == "__main__":
    main()
