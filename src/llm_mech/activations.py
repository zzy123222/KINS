from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


@dataclass
class ActivationRecord:
    problem_id: str
    seed: int
    checkpoint: int
    layers: list[int]
    hidden: np.ndarray


def extract_residual_last_token(model, input_ids: list[int], layers: list[int] | None = None) -> tuple[list[int], np.ndarray]:
    device = next(model.parameters()).device
    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(x)
    with torch.inference_mode():
        out = model(input_ids=x, attention_mask=attn, output_hidden_states=True, use_cache=False, return_dict=True)

    hs = out.hidden_states[1:]
    if layers is None:
        layers = list(range(len(hs)))
    arr = torch.stack([hs[l][0, -1].detach().float().cpu() for l in layers], dim=0).numpy()
    return layers, arr


def extract_residual_at_positions(model, input_ids: list[int], positions: list[int],
                                  layers: list[int] | None = None) -> tuple[list[int], np.ndarray]:
    device = next(model.parameters()).device
    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(x)
    with torch.inference_mode():
        out = model(input_ids=x, attention_mask=attn, output_hidden_states=True, use_cache=False, return_dict=True)
    hs = out.hidden_states[1:]
    if layers is None:
        layers = list(range(len(hs)))
    pos = torch.tensor(positions, dtype=torch.long, device=device)

    arr = torch.stack([hs[l][0, pos].detach().float().cpu() for l in layers], dim=0).numpy()
    return layers, arr


def save_activation_npz(record: ActivationRecord, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        problem_id=np.array(record.problem_id),
        seed=np.array(record.seed),
        checkpoint=np.array(record.checkpoint),
        layers=np.asarray(record.layers, dtype=np.int32),
        hidden=record.hidden.astype(np.float16),
    )


def load_activation_npz(path: str | Path) -> ActivationRecord:
    d = np.load(path, allow_pickle=False)
    return ActivationRecord(
        problem_id=str(d["problem_id"].item()),
        seed=int(d["seed"].item()),
        checkpoint=int(d["checkpoint"].item()),
        layers=d["layers"].astype(int).tolist(),
        hidden=d["hidden"].astype(np.float32),
    )


def stack_activation_files(paths: Iterable[str | Path]) -> tuple[np.ndarray, list[dict]]:
    xs = []
    meta = []
    for p in paths:
        r = load_activation_npz(p)
        xs.append(r.hidden)
        meta.append({"problem_id": r.problem_id, "seed": r.seed, "checkpoint": r.checkpoint, "path": str(p)})
    if not xs:
        raise ValueError("No activation files")
    return np.stack(xs, axis=0), meta


def cache_donor_window(model, prompt_ids: list[int], generated_ids: list[int],
                       anchor: int, layer: int, width: int) -> dict[int, np.ndarray]:
    lo = max(0, anchor - width)
    hi = min(len(generated_ids), anchor + width + 1)
    if hi <= lo:
        return {}
    input_ids = list(prompt_ids) + list(generated_ids[:hi])
    device = next(model.parameters()).device
    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(x)
    with torch.inference_mode():
        out = model(input_ids=x, attention_mask=attn, output_hidden_states=True, use_cache=False, return_dict=True)
    hs = out.hidden_states

    h = hs[layer + 1][0].detach().float().cpu().numpy()
    n_prompt = len(prompt_ids)
    cache: dict[int, np.ndarray] = {}
    for pos in range(lo, hi):
        rel = pos - anchor
        cache[rel] = h[n_prompt + pos]
    return cache
