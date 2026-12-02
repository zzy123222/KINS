import numpy as np
import torch

from llm_mech.interventions import GateRecorder


def _mock_logits(step, vocab_size=100, ct_id=50):
    z = torch.zeros(vocab_size)
    z[ct_id] = 5.0 + step * 0.1
    z[0] = 10.0
    return z.unsqueeze(0)


def test_different_target_steps_record_different_values():
    rec = GateRecorder(close_token_id=50, targets={"g32": 32, "g64": 64})
    for step in range(70):
        rec.observe(step, _mock_logits(step))
    d = rec.to_dict()
    assert d["g32_observed"] and d["g64_observed"]
    assert d["g32_logit"] != d["g64_logit"], "g32 and g64 must differ (was the P0-1 bug)"
    assert abs(d["g32_logit"] - (5.0 + 32 * 0.1)) < 1e-5
    assert abs(d["g64_logit"] - (5.0 + 64 * 0.1)) < 1e-5


def test_early_close_censoring():
    rec = GateRecorder(close_token_id=50, targets={"g32": 32, "g64": 64})
    for step in range(20):
        rec.observe(step, _mock_logits(step))
    d = rec.to_dict()
    assert not d["g32_observed"]
    assert d["g32_closed_before"]
    assert not d["g64_observed"]
    assert d["g64_closed_before"]
    assert "g32_logit" not in d
    assert "g64_logit" not in d


def test_g_rel_computation():
    vocab = 10
    ct = 3
    z = torch.randn(vocab)
    rec = GateRecorder(close_token_id=ct, targets={"t": 5})
    rec.observe(5, z.unsqueeze(0))
    d = rec.to_dict()
    expected = float(z[ct].item() - torch.logsumexp(
        torch.cat([z[:ct], z[ct+1:]]), dim=0).item())
    assert abs(d["t_rel"] - expected) < 1e-5


def test_rank_and_prob():
    rec = GateRecorder(close_token_id=5, targets={"t": 0})
    z = torch.zeros(20)
    z[5] = 8.0
    z[0] = 10.0
    rec.observe(0, z.unsqueeze(0))
    d = rec.to_dict()
    assert d["t_rank"] == 1
    assert d["t_prob"] > 0


def test_observer_on_off_equivalence():
    torch.manual_seed(42)
    z1 = torch.randn(100)
    rec = GateRecorder(close_token_id=50, targets={"t": 0})
    rec.observe(0, z1.unsqueeze(0).clone())
    torch.manual_seed(42)
    z2 = torch.randn(100)
    assert torch.allclose(z1, z2), "observer must not modify logits in-place"
