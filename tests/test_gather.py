import numpy as np
import torch

from llm_mech.activations import extract_residual_at_positions


class _MockCausalLM(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self._dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids=None, attention_mask=None, use_cache=False,
                output_hidden_states=True, return_dict=True, **kw):
        B, T = input_ids.shape
        hs = [torch.zeros(B, T, 4)]
        for l in range(3):
            layer_out = torch.full((B, T, 4), float(l + 1))
            layer_out[..., 3] = input_ids.float()
            hs.append(layer_out)
        class _Out:
            pass
        o = _Out()
        o.hidden_states = hs
        return o


def test_gather_axis_convention_and_values():
    model = _MockCausalLM()
    input_ids = [5, 6, 7, 8, 9, 10]
    positions = [1, 3, 5]
    layers, arr = extract_residual_at_positions(model, input_ids, positions)
    assert layers == [0, 1, 2]
    assert arr.shape == (3, 3, 4), f"expected [L,P,D], got {arr.shape}"
    for li, l in enumerate(layers):
        for pi, p in enumerate(positions):

            assert arr[li, pi, 0] == float(l + 1)
            assert arr[li, pi, 3] == float(input_ids[p])


def test_gather_matches_truncated_forward():

    model = _MockCausalLM()
    full = [5, 6, 7, 8, 9, 10]
    _, arr_full = extract_residual_at_positions(model, full, [2, 4])
    _, arr_trunc = extract_residual_at_positions(model, full[:5], [2, 4])
    np.testing.assert_allclose(arr_full, arr_trunc)
