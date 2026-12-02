from types import SimpleNamespace

import numpy as np
import torch

from llm_mech.continuation import forced_continuation, window_patch_fn, window_steps, summarize_rows
from llm_mech.interventions import Intervention, RuntimeState, intervention_hooks

CLOSE, EOS = 3, 4


class _Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity()])


class _LM(torch.nn.Module):

    def __init__(self, close_from: int = 10**9, n_prompt: int = 2):
        super().__init__()
        self.model = _Backbone()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.close_from = close_from
        self.n_prompt = n_prompt
        self.fed = []

    def forward(self, input_ids=None, attention_mask=None, past_key_values=None, use_cache=True,
                return_dict=True, **kwargs):
        past = 0 if past_key_values is None else int(past_key_values)
        b, t = input_ids.shape
        self.fed.append(input_ids[0].tolist())
        hidden = self.model.layers[0](torch.zeros(b, t, 4, device=input_ids.device))
        step = past + t - self.n_prompt
        logits = torch.zeros(b, t, 6, device=input_ids.device)
        logits[..., 0] = 50.0
        logits[..., CLOSE] = float(step) + hidden[..., 1]
        if step >= self.close_from:
            logits[..., CLOSE] = 100.0
        return SimpleNamespace(logits=logits, past_key_values=past + t)


def _run(model, forced, prefill, k=2, iv=None, max_total=20, **kw):
    state = RuntimeState(0)

    def cb(s):
        state.step = s

    args = dict(prefill_upto=prefill, k=k, seed=0, close_id=CLOSE, eos_id=EOS, max_total=max_total,
                do_sample=False, step_callback=cb, keep_ids=True, **kw)
    if iv is None:
        return forced_continuation(model, [1, 2], forced, **args), state
    with intervention_hooks(model, [iv], state):
        return forced_continuation(model, [1, 2], forced, **args), state


def test_forced_tokens_are_reproduced_and_fed_one_by_one():
    forced = [5, 5, 1, 2, 5, 1]
    model = _LM()
    res, _ = _run(model, forced, prefill=3, max_total=9)
    for seq in res.output_ids:
        assert seq[:len(forced)] == forced
        assert len(seq) == 9
    assert model.fed[0] == [1, 2] + forced[:3]

    assert [f[0] for f in model.fed[1:4]] == forced[3:6]
    assert res.first_free_step == len(forced)


def test_hooks_fire_exactly_on_window_positions():
    anchor, width = 6, 2
    forced = [5] * (anchor + width + 1)
    lo, hi = window_steps(anchor, width)
    iv = Intervention(layer=0, kind="steer", direction=np.array([0, 1, 0, 0], dtype=np.float32),
                      alpha=1.0, start_step=lo, end_step=hi)
    res, state = _run(_LM(), forced, prefill=anchor - width, iv=iv, k=1, max_total=12)
    assert sum(state.fired_steps.values()) == 2 * width + 1


def test_window_patch_fn_maps_step_to_relative_position():
    cache = {r: np.full(4, r, dtype=np.float32) for r in range(-2, 3)}
    fn = window_patch_fn(cache, anchor=10)
    lo, hi = window_steps(10, 2)
    assert fn(lo)[0] == -2 and fn(hi)[0] == 2 and fn(hi + 1) is None


def test_gate_logged_from_first_free_step_and_close_detected():
    forced = [5, 5, 5, 5]
    res, _ = _run(_LM(close_from=7), forced, prefill=2, max_total=20)
    assert res.gate_rel[0, 0] < res.gate_rel[0, 2]
    assert res.close_step == [7, 7]
    s = summarize_rows(res, horizons=(2, 4))
    assert s["close_within_2"] == 0.0 and s["close_within_4"] == 1.0
    assert s["close_latency"] == [3, 3]


def test_steering_shifts_gate_by_alpha_in_free_window():
    forced = [5, 5, 5, 5]
    base, _ = _run(_LM(), forced, prefill=2, k=1, max_total=8)
    iv = Intervention(layer=0, kind="steer", direction=np.array([0, 1, 0, 0], dtype=np.float32),
                      alpha=3.0, start_step=4, end_step=8)
    treated, _ = _run(_LM(), forced, prefill=2, k=1, iv=iv, max_total=8)
    assert np.allclose(treated.gate_logit[0, :4] - base.gate_logit[0, :4], 3.0)
