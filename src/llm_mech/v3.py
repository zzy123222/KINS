from __future__ import annotations
"""Shared helpers for intervention protocol v3 (positive controls and the v3 matrix)."""
import hashlib

import numpy as np
import pandas as pd
import torch

from .behavior import add_sufficiency_onset
from .modeling import get_decoder_layers


def stable_seed(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def assert_on_gpu(model) -> None:
    bad = {str(p.device) for p in model.parameters() if p.device.type != "cuda"}
    if bad:
        raise SystemExit(f"model not fully on GPU (found {sorted(bad)}); free GPU memory and retry")


@torch.inference_mode()
def gather_positions(model, prompt_ids: list[int], output_ids: list[int], layers: list[int],
                     positions: list[int]) -> dict[int, dict[int, np.ndarray]]:
    positions = sorted({int(p) for p in positions if 0 <= int(p) < len(output_ids)})
    if not positions:
        return {l: {} for l in layers}
    hi = positions[-1] + 1
    n_prompt = len(prompt_ids)
    idx = torch.tensor([n_prompt + p for p in positions])
    store: dict[int, np.ndarray] = {}
    blocks = get_decoder_layers(model)
    handles = []
    for l in layers:
        def hook(_m, _i, out, l=l):
            h = out[0] if isinstance(out, tuple) else out
            store[l] = h[0, idx.to(h.device)].float().cpu().numpy()
        handles.append(blocks[l].register_forward_hook(hook))
    try:
        device = next(model.parameters()).device
        x = torch.tensor([list(prompt_ids) + list(output_ids[:hi])], dtype=torch.long, device=device)
        model(input_ids=x, use_cache=False, return_dict=True)
    finally:
        for h in handles:
            h.remove()
    return {l: {p: store[l][i] for i, p in enumerate(positions)} for l in layers}


def window_cache(gathered: dict[int, np.ndarray], anchor: int, width: int) -> dict[int, np.ndarray]:
    return {r: gathered[anchor + r] for r in range(-width, width + 1) if anchor + r in gathered}


def select_recipients(trajectories: list[dict], atlas: pd.DataFrame, *, min_ts: int = 64, min_ogap: int = 384,
                      width: int = 32, max_n: int = 24, one_per_problem: bool = True,
                      exclude_problems: set[str] | None = None) -> list[dict]:
    ts = add_sufficiency_onset(atlas, threshold=0.8, stability_points=2)
    tmap = {(r.problem_id, int(r.seed)): r.t_s for r in ts.itertuples()}
    rows = []
    for t in trajectories:
        key = (t["problem_id"], int(t["seed"]))
        t_s = tmap.get(key)
        if not t.get("is_correct") or t.get("is_truncated") or t_s is None or pd.isna(t_s):
            continue
        if exclude_problems and t["problem_id"] in exclude_problems:
            continue
        end = int(t["reasoning_end"])
        t_s = int(t_s)
        if t_s < min_ts or end - t_s < min_ogap:
            continue
        anchor = t_s + (end - t_s) // 2
        rows.append({"problem_id": t["problem_id"], "seed": int(t["seed"]), "t_s": t_s, "t_stop": end,
                     "anchor": anchor, "first_free": anchor + width + 1,
                     "natural_latency": end - (anchor + width + 1),
                     "rid": f"{t['problem_id']}__s{int(t['seed'])}"})
    rows.sort(key=lambda r: stable_seed(r["rid"]))
    if one_per_problem:
        seen, keep = set(), []
        for r in rows:
            if r["problem_id"] not in seen:
                seen.add(r["problem_id"])
                keep.append(r)
        rows = keep
    return rows[:max_n]


def unembedding_direction(model, token_id: int) -> np.ndarray:
    with torch.no_grad():
        w = model.get_output_embeddings().weight.detach().float()
        d = w[token_id] - w.mean(dim=0)
        norm = getattr(getattr(model, "model", model), "norm", None)
        if norm is not None and getattr(norm, "weight", None) is not None:
            d = d * norm.weight.detach().float()
        d = d / d.norm()
    return d.cpu().numpy().astype(np.float32)


def preclose_direction(model, trajectories: list[dict], layers: list[int], *, n_pre: int = 32,
                       n_mid: int = 32, min_len: int = 512, max_traj: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    pool = [t for t in trajectories if t.get("is_correct") and not t.get("is_truncated")
            and int(t["reasoning_end"]) >= min_len]
    rng.shuffle(pool)
    pool = pool[:max_traj]
    pre = {l: [] for l in layers}
    mid = {l: [] for l in layers}
    for t in pool:
        end = int(t["reasoning_end"])
        p_pre = list(range(end - n_pre, end))
        p_mid = sorted(rng.choice(np.arange(int(0.3 * end), int(0.7 * end)), size=n_mid, replace=False).tolist())
        g = gather_positions(model, t["prompt_token_ids"], t["output_token_ids"], layers, p_pre + p_mid)
        for l in layers:
            pre[l].append(np.mean([g[l][p] for p in p_pre], axis=0))
            mid[l].append(np.mean([g[l][p] for p in p_mid], axis=0))
    out = {}
    for l in layers:
        a, b = np.stack(pre[l]), np.stack(mid[l])
        d = a.mean(0) - b.mean(0)
        out[l] = {"direction": (d / np.linalg.norm(d)).astype(np.float32),
                  "raw_norm": float(np.linalg.norm(d)),
                  "resid_norm": float(np.linalg.norm(b, axis=1).mean()),
                  "n_traj": len(pool)}
    return out
