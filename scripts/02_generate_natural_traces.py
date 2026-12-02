#!/usr/bin/env python
from __future__ import annotations
import argparse
import json
from pathlib import Path

from tqdm import tqdm

from llm_mech.config import load_config
from llm_mech.data import load_problems, build_standard_prompt
from llm_mech.modeling import load_model_and_tokenizer, build_chat_prompt_ids
from llm_mech.generation import generate_hf, infer_reasoning_end
from llm_mech.verifier import verify_answer
from llm_mech.utils import append_jsonl, stable_id, write_sidecar_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--out", default="results/behavioral/trajectories.jsonl")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    problems = load_problems(args.problems)

    done = set()
    outp = Path(args.out)
    if args.resume and outp.exists():
        for line in outp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line); done.add((r["problem_id"], int(r["seed"])))

    for p in tqdm(problems, desc="natural traces"):
        user_text = build_standard_prompt(p)
        prompt_ids = build_chat_prompt_ids(
            tok, user_text,
            enable_thinking=cfg.model.enable_thinking,
            force_think_prefix=cfg.model.force_think_prefix,
            think_prefix=cfg.model.think_prefix,
        )
        for seed in cfg.generation.seeds:
            if (p.problem_id, seed) in done:
                continue
            res = generate_hf(
                model, tok, prompt_ids, seed=seed,
                temperature=cfg.generation.temperature, top_p=cfg.generation.top_p,
                top_k=cfg.generation.top_k, max_new_tokens=cfg.generation.max_new_tokens,
                do_sample=cfg.generation.do_sample,
            )
            ok, pred = verify_answer(res.text, p.gold, p.answer_type)
            reasoning_end = infer_reasoning_end(tok, res.output_ids)
            row = {
                "trajectory_id": stable_id(cfg.model.model_id, p.problem_id, seed),
                "problem_id": p.problem_id, "dataset": p.dataset, "seed": seed,
                "model_id": cfg.model.model_id, "prompt_text": user_text,
                "prompt_token_ids": prompt_ids, "output_token_ids": res.output_ids,
                "output_text": res.text, "reasoning_start": 0,
                "reasoning_end": reasoning_end, "reasoning_tokens": reasoning_end,
                "final_answer_pred": pred, "gold": p.gold, "answer_type": p.answer_type,
                "is_correct": bool(ok), "finish_reason": res.finish_reason, "is_truncated": res.finish_reason == "length",
                "generation": {
                    "temperature": cfg.generation.temperature, "top_p": cfg.generation.top_p,
                    "top_k": cfg.generation.top_k, "max_new_tokens": cfg.generation.max_new_tokens,
                },
            }
            append_jsonl(row, args.out)
    write_sidecar_metadata(args.out, experiment=cfg.experiment, model_id=cfg.model.model_id,
                           n_problems=len(problems), seeds=list(cfg.generation.seeds))
    print(f"Done -> {args.out}")

if __name__ == "__main__":
    main()
