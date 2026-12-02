from __future__ import annotations
"""Protocol v3: interventions on the measured trajectory itself (memo 6, N2).

``forced_continuation`` teacher-forces a recipient's natural output tokens up to (and
through) the intervention window, then samples ``k`` continuations in one batch with a
shared seed. Step semantics match ``generate_manual``: at decode step ``s`` the model
predicts output index ``s``; the forward of step ``s`` processes output token ``s-1`` (the
last prompt token when ``s == 0``), and hooks that touch ``x[:, -1, :]`` therefore modify the
hidden state of output position ``s-1``.

Positions ``[0, prefill_upto)`` are processed in one prefill forward whose last position is
``prefill_upto-1``; every later forced token is fed one step at a time, so hooks act on each
window position exactly once. Sampling starts at ``len(forced_ids)``.
"""
from dataclasses import dataclass, field

import numpy as np
import torch

from .generation import sample_token
from .utils import seed_everything


@dataclass
class ContinuationResult:
    close_step: list[int | None]
    eos_step: list[int | None]
    n_total: list[int]
    gate_rel: np.ndarray
    gate_logit: np.ndarray
    first_free_step: int
    targets: dict[str, list[float | None]] = field(default_factory=dict)
    output_ids: list[list[int]] | None = None


def _gate_stats(logits: torch.Tensor, close_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    z = logits.float()
    ct = z[:, close_id]
    others = torch.cat([z[:, :close_id], z[:, close_id + 1:]], dim=1)
    return ct, ct - torch.logsumexp(others, dim=1)


def forced_continuation(model, prompt_ids: list[int], forced_ids: list[int], *, prefill_upto: int,
                        k: int, seed: int, close_id: int, eos_id: int | None, max_total: int,
                        temperature: float = 0.6, top_p: float = 0.95, top_k: int = 0, min_p: float = 0.0,
                        do_sample: bool = True, step_callback=None, log_gate_steps: int = 256,
                        target_steps: dict[str, int] | None = None, stop_on_close: bool = True,
                        keep_ids: bool = False, cache_hook=None, mask_positions: list[int] | None = None,
                        mask_from_step: int | None = None) -> ContinuationResult:
    if not 0 < prefill_upto <= len(forced_ids):
        raise ValueError("prefill_upto must be in (0, len(forced_ids)]")
    seed_everything(seed)
    device = next(model.parameters()).device
    first_free = len(forced_ids)
    target_steps = dict(target_steps or {})
    targets = {name: [None] * k for name in target_steps}
    close_step: list[int | None] = [None] * k
    eos_step: list[int | None] = [None] * k
    done = torch.zeros(k, dtype=torch.bool, device=device)
    gate_rel = np.full((k, log_gate_steps), np.nan, dtype=np.float32)
    gate_logit = np.full((k, log_gate_steps), np.nan, dtype=np.float32)
    seqs = [list(forced_ids[:prefill_upto]) for _ in range(k)] if keep_ids else None
    n_total = [prefill_upto] * k

    ids = torch.tensor([list(prompt_ids) + list(forced_ids[:prefill_upto])] * k, dtype=torch.long, device=device)
    attn = torch.ones_like(ids)
    past = None
    step = prefill_upto
    with torch.inference_mode():
        while step < max_total and not bool(done.all()):
            if step_callback is not None:
                step_callback(step)
            if cache_hook is not None and past is not None:
                past = cache_hook(step, past)
            if mask_positions and mask_from_step is not None and step >= mask_from_step:
                attn[:, mask_positions] = 0
            try:
                out = model(input_ids=ids, attention_mask=attn, past_key_values=past, use_cache=True,
                            return_dict=True, logits_to_keep=1)
            except TypeError:
                out = model(input_ids=ids, attention_mask=attn, past_key_values=past, use_cache=True,
                            return_dict=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            if step >= first_free:
                ct, rel = _gate_stats(logits, close_id)
                j = step - first_free
                if j < log_gate_steps:
                    live = (~done).cpu().numpy()
                    gate_rel[live, j] = rel[~done].cpu().numpy()
                    gate_logit[live, j] = ct[~done].cpu().numpy()
                for name, t in target_steps.items():
                    if step == t:
                        vals = rel.cpu().tolist()
                        for r in range(k):
                            if not bool(done[r]):
                                targets[name][r] = vals[r]
                nxt = sample_token(logits, temperature, top_p, top_k, min_p, do_sample)
            else:
                nxt = torch.full((k,), int(forced_ids[step]), dtype=torch.long, device=device)
            tokens = nxt.tolist()
            for r, tkn in enumerate(tokens):
                if bool(done[r]):
                    continue
                n_total[r] = step + 1
                if keep_ids:
                    seqs[r].append(int(tkn))
                if step >= first_free and tkn == close_id and close_step[r] is None:
                    close_step[r] = step
                    if stop_on_close:
                        done[r] = True
                if eos_id is not None and tkn == eos_id and step >= first_free:
                    eos_step[r] = step
                    done[r] = True
            ids = nxt.view(k, 1)
            attn = torch.cat([attn, torch.ones((k, 1), dtype=attn.dtype, device=device)], dim=1)
            step += 1
    return ContinuationResult(close_step=close_step, eos_step=eos_step, n_total=n_total, gate_rel=gate_rel,
                              gate_logit=gate_logit, first_free_step=first_free, targets=targets,
                              output_ids=seqs)


def cache_positions(past, positions: list[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    idx = torch.tensor(positions, device=past.layers[0].keys.device)
    return [(L.keys[:1, :, idx, :].clone(), L.values[:1, :, idx, :].clone()) for L in past.layers]


def write_cache_positions(past, positions: list[int], saved, layers=None, parts: str = "kv", heads=None) -> None:
    idx = torch.tensor(positions, device=past.layers[0].keys.device)
    for li, (L, (k, v)) in enumerate(zip(past.layers, saved)):
        if layers is not None and li not in layers:
            continue
        hs = list(range(L.keys.shape[1])) if heads is None else list(heads)
        for h in hs:
            if "k" in parts:
                L.keys[:, h, idx, :] = k[:, h].to(L.keys.dtype).expand(L.keys.shape[0], -1, -1)
            if "v" in parts:
                L.values[:, h, idx, :] = v[:, h].to(L.values.dtype).expand(L.values.shape[0], -1, -1)


def window_patch_fn(cache: dict[int, np.ndarray], anchor: int):
    def fn(step: int):
        return cache.get(step - 1 - anchor)
    return fn


def window_steps(anchor: int, width: int) -> tuple[int, int]:
    return anchor - width + 1, anchor + width + 1


def delta_cache(donor: dict[int, np.ndarray], recipient: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    return {r: (donor[r] - recipient[r]).astype(np.float32) for r in donor if r in recipient}


def summarize_rows(res: ContinuationResult, horizons=(64, 128, 256)) -> dict:
    ff = res.first_free_step
    lat = [None if c is None else c - ff for c in res.close_step]
    out = {f"close_within_{h}": float(np.mean([l is not None and l < h for l in lat])) for h in horizons}
    out["close_latency"] = lat
    with np.errstate(all="ignore"):
        for j in (0, 16, 32, 64, 128):
            if j < res.gate_rel.shape[1]:
                col = res.gate_rel[:, j]
                out[f"g_rel_mean_at_{j}"] = None if np.all(np.isnan(col)) else float(np.nanmean(col))
    return out
