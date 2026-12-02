#!/usr/bin/env python
from __future__ import annotations
"""Build the answer-identity nuisance subspace and residualize directions (KNS §3.3, §6.4).

The concern: a donor/recipient or a probe direction may carry the ANSWER CONTENT itself;
patching or steering it would then move behavior through answer leakage rather than a
stop-control signal. Minimum viable control: the subspace spanned by input embeddings of
answer-bearing tokens (gold answers across the dataset); residualization removes it.

Usage:
  1) build basis:
     python scripts/31_answer_subspace.py --config <cfg> --problems <problems.jsonl> \
        --out artifacts/answer_basis.npz
  2) residualize a probe/donor direction (output is a drop-in npz with direction/projection_std):
     python scripts/31_answer_subspace.py --config <cfg> --basis artifacts/answer_basis.npz \
        --residualize-direction results/probes/sufficiency/layer_020.npz \
        --out-dir results/probes/sufficiency_residualized/
"""
import argparse
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--problems", help="problems.jsonl with gold answers (basis building)")
    ap.add_argument("--max-tokens-per-answer", type=int, default=4)
    ap.add_argument("--max-rank", type=int, default=16)
    ap.add_argument("--basis", help="existing basis npz (residualization mode)")
    ap.add_argument("--residualize-direction", help="direction npz to residualize")
    ap.add_argument("--out", default="artifacts/answer_basis.npz")
    ap.add_argument("--out-dir", help="output dir for residualized directions")
    args = ap.parse_args()

    from llm_mech.config import load_config
    from llm_mech.modeling import load_model_and_tokenizer
    from llm_mech.utils import read_jsonl, write_sidecar_metadata
    from llm_mech.nuisance import answer_subspace_from_embeddings, residualize_vector

    cfg = load_config(args.config)

    if args.basis is None:
        assert args.problems, "--problems required to build the basis"
        loaded = load_model_and_tokenizer(cfg.model, cfg.cache_dir)
        model, tok = loaded.model, loaded.tokenizer
        problems = read_jsonl(args.problems)
        token_ids = []
        for p in problems:
            ids = tok.encode(str(p["gold"]), add_special_tokens=False)[: args.max_tokens_per_answer]
            token_ids.extend(ids)
        E = model.get_input_embeddings().weight.detach().float().cpu().numpy()
        Q = answer_subspace_from_embeddings(E, token_ids, max_rank=args.max_rank)
        out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, basis=Q.astype(np.float32), n_answer_tokens=len(token_ids))
        write_sidecar_metadata(out, model_id=cfg.model.model_id, n_problems=len(problems),
                               n_answer_tokens=len(token_ids), rank=Q.shape[1])
        print(f"answer basis: rank={Q.shape[1]} from {len(token_ids)} tokens -> {out}")
    else:
        assert args.residualize_direction, "--residualize-direction required with --basis"
        from llm_mech.probes import load_direction
        Q = np.load(args.basis)["basis"].astype(np.float32)
        v, scale = load_direction(args.residualize_direction)
        v_res = residualize_vector(v, Q)
        out_dir = Path(args.out_dir or str(Path(args.residualize_direction).parent) + "_ansres")
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / Path(args.residualize_direction).name
        np.savez_compressed(out, direction=v_res.astype(np.float32), projection_std=scale)
        overlap = float(np.dot(v, Q @ (Q.T @ v)) / (np.linalg.norm(v) ** 2 + 1e-12))
        write_sidecar_metadata(out, source=args.residualize_direction, basis=args.basis,
                               removed_component_fraction=overlap)
        print(f"residualized direction -> {out} (removed answer-subspace fraction {overlap:.3f})")

if __name__ == "__main__":
    main()
