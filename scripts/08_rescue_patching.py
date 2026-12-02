#!/usr/bin/env python
from __future__ import annotations
"""Same-problem donor rescue patching (doc2 §9.2–§9.4).

Two modes:
  static (original): one donor vector (donor's activation at its checkpoint) replaces the
    recipient's layer hidden at every step in the window.
  window (doc2 appendix A5, preferred): a single donor forward caches the donor's
    per-position activations across [anchor-width, anchor+width]; at recipient generation
    step s the donor vector at the aligned relative position s-patch_step is patched in.
    Steps outside the cached window are left untouched.
"""
import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm

from llm_mech.config import load_config
from llm_mech.modeling import load_model_and_tokenizer
from llm_mech.activations import load_activation_npz, cache_donor_window
from llm_mech.interventions import Intervention, RuntimeState, intervention_hooks
from llm_mech.generation import generate_manual, infer_reasoning_end
from llm_mech.verifier import verify_answer
from llm_mech.utils import read_jsonl, append_jsonl, write_sidecar_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--pairs", required=True,
                    help="JSONL: recipient_problem_id,recipient_seed,donor_*; for window mode donor_seed is used to rebuild the donor prefix")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--mode", choices=["static", "window"], default="window")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=32, help="patch +/- width in generation steps (window) or flat window (static)")
    ap.add_argument("--answer-basis", default=None,
                    help="answer-identity nuisance basis npz (31_answer_subspace.py); donor vectors are "
                         "residualized (h - Q Q^T h) before patching to rule out answer leakage (KNS 3.3)")
    ap.add_argument("--out", default="results/interventions/rescue.jsonl")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
    model, tok = loaded.model, loaded.tokenizer
    trs = {(x["problem_id"], int(x["seed"])): x for x in read_jsonl(args.trajectories)}
    pairs = read_jsonl(args.pairs)

    Q_ans = None
    if args.answer_basis:
        Q_ans = np.load(args.answer_basis)["basis"].astype(np.float64)

    def ans_residual(vec):

        return (vec - Q_ans @ (Q_ans.T @ vec)).astype(np.float32) if Q_ans is not None else vec

    done = set()
    if args.resume and Path(args.out).exists():
        for r in read_jsonl(args.out):
            done.add((r["recipient_problem_id"], int(r["recipient_seed"]), r["mode"], float(r["alpha"])))

    for pr in tqdm(pairs, desc="rescue"):
        if (pr["recipient_problem_id"], int(pr["recipient_seed"]), args.mode, args.alpha) in done:
            continue
        tr = trs[(pr["recipient_problem_id"], int(pr["recipient_seed"]))]
        step = int(pr["patch_step"])
        state = RuntimeState(0)

        if args.mode == "static":
            donor = load_activation_npz(pr["donor_activation_path"])
            try:
                li = donor.layers.index(args.layer)
            except ValueError:
                raise ValueError(f"Layer {args.layer} not in donor activation")
            vec = ans_residual(donor.hidden[li])
            iv = Intervention(layer=args.layer, kind="patch", patch_vector=vec, alpha=args.alpha,
                              start_step=max(0, step - args.width), end_step=step + args.width)
        else:
            dtr = trs[(pr["donor_problem_id"], int(pr["donor_seed"]))]
            anchor = int(pr["donor_checkpoint"])
            cache = cache_donor_window(
                model, dtr["prompt_token_ids"], dtr["output_token_ids"], anchor, args.layer, args.width,
            )
            cache = {k: ans_residual(v) for k, v in cache.items()}
            def patch_fn(s, _cache=cache):
                return _cache.get(s - step)
            iv = Intervention(layer=args.layer, kind="patch", patch_fn=patch_fn, alpha=args.alpha,
                              start_step=max(0, step - args.width), end_step=step + args.width)

        def cb(s): state.step = s
        with intervention_hooks(model, [iv], state):
            res = generate_manual(model, tok, tr["prompt_token_ids"], seed=int(tr["seed"]),
                                  temperature=cfg.generation.temperature, top_p=cfg.generation.top_p,
                                  top_k=cfg.generation.top_k, min_p=cfg.generation.min_p,
                                  max_new_tokens=cfg.generation.max_new_tokens, do_sample=cfg.generation.do_sample,
                                  step_callback=cb)
        ok, pred = verify_answer(res.text, tr["gold"], tr["answer_type"])
        append_jsonl({**{k: v for k, v in pr.items() if k != "note"}, "note": pr.get("note", ""),
                      "layer": args.layer, "alpha": args.alpha, "mode": args.mode, "width": args.width,
                      "reasoning_tokens": infer_reasoning_end(tok, res.output_ids),
                      "is_correct": bool(ok), "pred": pred, "output_text": res.text}, args.out)
    write_sidecar_metadata(args.out, experiment=cfg.experiment, model_id=cfg.model.model_id,
                           layer=args.layer, mode=args.mode, alpha=args.alpha, width=args.width,
                           n_pairs=len(pairs))
    print(f"Done -> {args.out}")

if __name__ == "__main__":
    main()
