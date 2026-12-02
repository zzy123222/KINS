from types import SimpleNamespace

import numpy as np
import torch

from llm_mech.generation import GateLogitRecorder, generate_manual, normalize_gate_fields
from llm_mech.interventions import GateRecorder, Intervention, RuntimeState, intervention_hooks


class _Tokenizer:
    eos_token_id = 4

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(map(str, ids))

    def encode(self, text, add_special_tokens=False):
        return [3] if text == "</think>" else [0]


class _Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity()])


class _StepLogitLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Backbone()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids=None, attention_mask=None, past_key_values=None,
                use_cache=True, return_dict=True, **kwargs):
        step = 0 if past_key_values is None else int(past_key_values)
        b, t = input_ids.shape
        hidden = torch.zeros(b, t, 4, device=input_ids.device)
        hidden = self.model.layers[0](hidden)
        logits = torch.zeros(b, t, 5, device=input_ids.device)
        logits[..., 0] = 100.0
        logits[..., 3] = float(step) + hidden[..., 1]
        return SimpleNamespace(logits=logits, past_key_values=step + 1)


def _run(recorder=None, intervention=None):
    model = _StepLogitLM()
    tok = _Tokenizer()
    state = RuntimeState(0)

    def step_callback(step):
        state.step = step

    kwargs = dict(seed=1, temperature=0, top_p=1, do_sample=False,
                  max_new_tokens=6, step_callback=step_callback,
                  logits_callback=None if recorder is None else recorder.observe)
    if intervention is None:
        result = generate_manual(model, tok, [1, 2], **kwargs)
    else:
        with intervention_hooks(model, [intervention], state):
            result = generate_manual(model, tok, [1, 2], **kwargs)
    return result, state


def test_gate_targets_record_distinct_exact_steps():
    recorder = GateLogitRecorder(3, {"32": 2, "64": 4})
    result, _ = _run(recorder)
    fields = recorder.to_fields(reasoning_end=len(result.output_ids))
    assert fields["g_at_32"] == 2.0
    assert fields["g_at_64"] == 4.0
    assert fields["g_at_32_target_step"] == 2
    assert fields["g_at_64_target_step"] == 4
    assert fields["g_at_32_observed"] and fields["g_at_64_observed"]


def test_gate_target_is_censored_after_thinking_closed():
    recorder = GateLogitRecorder(3, {"32": 2})
    recorder.observe(2, torch.tensor([[0.0, 0.0, 0.0, 5.0, 0.0]]))
    fields = recorder.to_fields(reasoning_end=1)
    assert fields["closed_before_32"]
    assert not fields["g_at_32_observed"]
    assert fields["g_at_32"] is None


def test_read_only_observer_does_not_change_tokens():
    plain, _ = _run()
    recorder = GateLogitRecorder(3, {"32": 2, "64": 4})
    observed, _ = _run(recorder)
    assert plain.output_ids == observed.output_ids


def test_hook_changes_logit_at_the_target_step():
    control = GateLogitRecorder(3, {"32": 2})
    _run(control)
    treated = GateLogitRecorder(3, {"32": 2})
    iv = Intervention(layer=0, kind="steer", direction=np.array([0, 1, 0, 0], dtype=np.float32),
                      alpha=5.0, scale=1.0, start_step=2, end_step=2)
    _, state = _run(treated, iv)
    assert treated.records["32"]["logit"] == control.records["32"]["logit"] + 5.0
    assert sum(state.fired_steps.values()) == 1


def test_legacy_recorder_shares_implementation_and_normalizes():
    legacy = GateRecorder(close_token_id=3, targets={"g32": 2, "g64": 4})
    canonical = GateLogitRecorder(3, {"32": 2, "64": 4})
    _run(legacy)
    _run(canonical)
    row = normalize_gate_fields(legacy.to_dict())
    fields = canonical.to_fields(reasoning_end=10)
    for key in ("g_at_32", "g_rel_at_32", "g_rank_at_64", "g_prob_at_64", "g_at_64_observed"):
        assert row[key] == fields[key]
    assert row["closed_before_32"] is False
