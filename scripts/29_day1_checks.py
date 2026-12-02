#!/usr/bin/env python
from __future__ import annotations
"""Day-1 verification: run BEFORE trusting any pipeline output (doc2 ch.2, ch.5.3).

Checks (tokenizer-only unless --with-model):
  1. Chat template tail: does the rendered prompt already end with <think>?
     -> if yes, configs must set force_think_prefix: false (a duplicated <think> tag
        silently creates an off-distribution prompt).
  2. </think> encoding: single special token vs multi-token split (the whole
     reasoning-end/forced-stop machinery depends on this).
  3. Close-cue tokenization under all three presets (native / nl / hybrid).
With --with-model (GPU):
  4. t=0 forced-answer sanity on 2 toy problems under each cue preset.
  5. generate_manual vs model.generate equivalence on the same seed (report the token
     match fraction of the first 64 tokens; alpha=0 rows are the within-script control,
     but you still want to know how far the manual engine drifts from HF generate).
"""
import argparse
import sys

from llm_mech.modeling import load_model_and_tokenizer, build_chat_prompt_ids
from llm_mech.generation import generate_hf, generate_manual
from llm_mech.prefix import CUE_PRESETS

TOY = [
    {"problem": "What is 17 * 23? Reason briefly and give the final answer in \\boxed{...}.",
     "gold": "391", "answer_type": "number"},
    {"problem": "Compute the sum of the first 10 positive integers. Final answer in \\boxed{...}.",
     "gold": "55", "answer_type": "number"},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--with-model", action="store_true", help="also run GPU checks 4-5")
    args = ap.parse_args()
    from llm_mech.config import load_config
    cfg = load_config(args.config)

    loaded = load_model_and_tokenizer(cfg.model, cache_dir=cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    ok = True


    msgs = [{"role": "user", "content": "PING"}]
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    tail = rendered[-120:]
    already_think = rendered.rstrip().endswith("<think>") or rendered.rstrip().endswith("<think>\n")
    print("[1] chat template tail:", repr(tail))
    if already_think and cfg.model.force_think_prefix:
        print("    !! template ALREADY ends with <think> and config force_think_prefix=true")
        print("    -> set force_think_prefix: false in the config to avoid duplicating the tag")
        ok = False
    elif already_think:
        print("    OK: template ends with <think>, config force_think_prefix=false")
    else:
        print("    note: template does NOT append <think>; force_think_prefix="
              f"{cfg.model.force_think_prefix} (true is correct here per DeepSeek guidance)")


    close_ids = tok.encode("</think>", add_special_tokens=False)
    print("[2] encode('</think>') =", close_ids)
    if len(close_ids) == 1:
        print(f"    OK: single token id {close_ids[0]} (special-token form)")
    else:
        print("    !! multi-token encoding; infer_reasoning_end still matches the subsequence,")
        print("       but verify token boundaries on real outputs")
    vocab_strs = [t for t in [tok.decode([i]) for i in close_ids]]
    print("    decoded pieces:", vocab_strs)


    for name, cue in CUE_PRESETS.items():
        ids = tok.encode(cue, add_special_tokens=False)
        native = tok.encode("\n</think>\n", add_special_tokens=False)
        contains_native_close = any(
            all(native[k] == ids[i + k] for k in range(len(native)))
            for i in range(len(ids) - len(native) + 1)
        ) if len(native) <= len(ids) else False
        print(f"[3] cue={name:7s} tokens={len(ids):3d} contains native </think>: {contains_native_close}")

    if not args.with_model:
        print("\nTokenizer-only checks done. Re-run with --with-model for cue sanity and engine equivalence.")
        sys.exit(0 if ok else 1)

    import torch

    print("\n[4] t=0 forced-answer sanity (model must produce a short, parseable answer):")
    for toy in TOY:
        prompt_ids = build_chat_prompt_ids(
            tok, toy["problem"],
            enable_thinking=cfg.model.enable_thinking,
            force_think_prefix=cfg.model.force_think_prefix,
            think_prefix=cfg.model.think_prefix,
        )
        for name, cue in CUE_PRESETS.items():
            cue_ids = tok.encode(cue, add_special_tokens=False)
            from llm_mech.prefix import evaluate_checkpoint
            pt = evaluate_checkpoint(
                model, tok, prompt_ids, [], cue_ids,
                problem_id="day1", seed=11, gold=toy["gold"], answer_type=toy["answer_type"],
                checkpoint=0, k=2,
                generation_kwargs=dict(temperature=0.6, top_p=0.95, max_new_tokens=256, do_sample=True),
                cue_name=name,
            )
            print(f"    {toy['gold']:>4s} | cue={name:7s} q={pt.q_mean:.2f} answers={pt.answers}")


    print("\n[5] engine equivalence (first 64 tokens, same seed):")
    prompt_ids = build_chat_prompt_ids(tok, TOY[0]["problem"], force_think_prefix=cfg.model.force_think_prefix)
    a = generate_hf(model, tok, prompt_ids, seed=101, temperature=0.6, top_p=0.95, max_new_tokens=64)
    b = generate_manual(model, tok, prompt_ids, seed=101, temperature=0.6, top_p=0.95, max_new_tokens=64)
    n = min(len(a.output_ids), len(b.output_ids))
    match = sum(x == y for x, y in zip(a.output_ids[:n], b.output_ids[:n]))
    frac = match / max(n, 1)
    print(f"    token match fraction: {frac:.2f} ({match}/{n})")
    if frac < 0.95:
        print("    note: engines diverge -> always use alpha=0 / control rows generated by the")
        print("    SAME script as the intervention rows (07/09 already do this). Do NOT compare")
        print("    intervention lengths against natural traces from 02 across engines.")

    print("\nDay-1 checks complete.")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
