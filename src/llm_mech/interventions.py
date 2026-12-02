from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable
import contextlib

import numpy as np
import torch

from .modeling import get_decoder_layers, get_attention_module, get_mlp_module
from .generation import GateLogitRecorder


class GateRecorder(GateLogitRecorder):
    def __init__(self, close_token_id: int, targets: dict[str, int]):
        super().__init__(close_token_id, targets)
        self.ct_id = self.token_id
        self.max_step_seen = -1

    def observe(self, step: int, logits):
        self.max_step_seen = int(step)
        super().observe(step, logits)

    def to_dict(self) -> dict:
        out = {}
        for name, target_step in self.targets.items():
            r = self.records.get(name)
            if r is not None:
                out.update({f"{name}_{k}": r[k] for k in ("logit", "rel", "rank", "prob")})
                out[f"{name}_closed_before"] = False
                out[f"{name}_observed"] = True
            else:
                out[f"{name}_observed"] = False
                out[f"{name}_closed_before"] = self.max_step_seen < target_step
        return out


@dataclass
class RuntimeState:
    step: int = 0


    fired_steps: dict = None
    def __post_init__(self):
        if self.fired_steps is None:
            self.fired_steps = {}
    def note_fire(self, iv_id: str):
        self.fired_steps[iv_id] = self.fired_steps.get(iv_id, 0) + 1


@dataclass
class Intervention:
    layer: int
    kind: str
    direction: np.ndarray | torch.Tensor | None = None
    alpha: float = 1.0
    scale: float = 1.0
    start_step: int = 0
    end_step: int = 10**9
    patch_vector: np.ndarray | torch.Tensor | None = None


    patch_fn: object = None
    component: str = "resid"

    def active(self, step: int) -> bool:
        return self.start_step <= step <= self.end_step


def random_orthogonal_direction(target: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=target.shape)
    t = np.asarray(target, dtype=float)
    t = t / (np.linalg.norm(t) + 1e-12)
    v = v - np.dot(v, t) * t
    return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)


def _replace_hidden(output, new_hidden):
    if isinstance(output, tuple):
        return (new_hidden,) + output[1:]
    if hasattr(output, "last_hidden_state"):
        output.last_hidden_state = new_hidden
        return output
    return new_hidden


def _apply_to_hidden(h: torch.Tensor, iv: Intervention, step: int | None = None) -> torch.Tensor:
    x = h.clone()
    vec = None
    if iv.direction is not None:
        vec = torch.as_tensor(iv.direction, device=x.device, dtype=x.dtype)
        vec = vec / (vec.norm() + 1e-12)
    if iv.kind == "steer":
        x[:, -1, :] = x[:, -1, :] + iv.alpha * iv.scale * vec
    elif iv.kind == "ablate":
        z = x[:, -1, :]
        proj = (z * vec).sum(dim=-1, keepdim=True) * vec
        x[:, -1, :] = z - iv.alpha * proj
    elif iv.kind == "patch":
        p = iv.patch_vector
        if iv.patch_fn is not None and step is not None:
            pv = iv.patch_fn(step)
            if pv is None:
                return x
            p = pv
        p = torch.as_tensor(p, device=x.device, dtype=x.dtype)
        x[:, -1, :] = (1.0 - iv.alpha) * x[:, -1, :] + iv.alpha * p
    elif iv.kind == "add":


        if iv.patch_fn is not None and step is not None:
            dv = iv.patch_fn(step)
            if dv is None:
                return x
            d = torch.as_tensor(dv, device=x.device, dtype=x.dtype)
            x[:, -1, :] = x[:, -1, :] + iv.alpha * d
        elif iv.patch_vector is not None:
            d = torch.as_tensor(iv.patch_vector, device=x.device, dtype=x.dtype)
            x[:, -1, :] = x[:, -1, :] + iv.alpha * d
    elif iv.kind == "zero_module":
        x[:, -1, :] = 0
    else:
        raise ValueError(f"Unknown intervention kind: {iv.kind}")
    return x


@contextlib.contextmanager
def intervention_hooks(model, interventions: list[Intervention], state: RuntimeState):
    layers = get_decoder_layers(model)
    handles = []
    grouped = {}
    for iv in interventions:
        grouped.setdefault((iv.layer, iv.component), []).append(iv)

    for (layer_idx, component), ivs in grouped.items():
        layer = layers[layer_idx]
        module = layer
        if component == "attn":
            module = get_attention_module(layer)
        elif component == "mlp":
            module = get_mlp_module(layer)

        def make_hook(ivs_local):
            def hook(_module, _inputs, output):
                if isinstance(output, tuple):
                    hidden = output[0]
                elif torch.is_tensor(output):
                    hidden = output
                elif hasattr(output, "last_hidden_state"):
                    hidden = output.last_hidden_state
                else:
                    return output
                changed = hidden
                for iv_id, iv in enumerate(ivs_local):
                    if iv.active(state.step):
                        if iv.kind in ("patch", "add") and iv.patch_fn is not None                            and iv.patch_fn(state.step) is None:
                            continue
                        state.note_fire(f"L{iv.layer}_{iv.kind}_{iv_id}")
                        changed = _apply_to_hidden(changed, iv, step=state.step)
                return _replace_hidden(output, changed)
            return hook
        handles.append(module.register_forward_hook(make_hook(ivs)))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def head_ablation_hook(model, layer_idx: int, head_idx: int, state: RuntimeState, start_step: int = 0, end_step: int = 10**9):
    layer = get_decoder_layers(model)[layer_idx]
    attn = get_attention_module(layer)
    o_proj = getattr(attn, "o_proj", None)
    if o_proj is None:
        raise AttributeError("Attention module has no o_proj; add an architecture adapter.")
    num_heads = int(getattr(model.config, "num_attention_heads"))
    hidden_size = int(getattr(model.config, "hidden_size"))
    head_dim = hidden_size // num_heads
    lo, hi = head_idx * head_dim, (head_idx + 1) * head_dim

    def pre_hook(_module, inputs):
        if not (start_step <= state.step <= end_step):
            return inputs
        x = inputs[0].clone()
        x[:, -1, lo:hi] = 0
        return (x,) + tuple(inputs[1:])

    handle = o_proj.register_forward_pre_hook(pre_hook)
    try:
        yield
    finally:
        handle.remove()
