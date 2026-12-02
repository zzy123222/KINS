import pandas as pd
from llm_mech.behavior import (
    add_sufficiency_onset, classify_transition, interpolate_within_support,
)


def test_sufficiency_onset_requires_stability():
    p = pd.DataFrame([
        {"problem_id": "a", "seed": 1, "checkpoint": 0, "q_mean": .2},
        {"problem_id": "a", "seed": 1, "checkpoint": 64, "q_mean": .9},
        {"problem_id": "a", "seed": 1, "checkpoint": 128, "q_mean": .9},
    ])
    ts = add_sufficiency_onset(p, .8, 2)
    assert int(ts.iloc[0].t_s) == 64


def test_strict_c2w_requires_stable_high_and_real_drop():
    p = pd.DataFrame([
        {"problem_id": "a", "seed": 1, "checkpoint": 0, "q_mean": .2},
        {"problem_id": "a", "seed": 1, "checkpoint": 64, "q_mean": .9},
        {"problem_id": "a", "seed": 1, "checkpoint": 128, "q_mean": .9},
        {"problem_id": "a", "seed": 1, "checkpoint": 192, "q_mean": .3},
        {"problem_id": "a", "seed": 1, "checkpoint": 256, "q_mean": .3},
    ])
    t = pd.DataFrame([{"problem_id": "a", "seed": 1, "is_correct": False,
                       "is_truncated": False, "reasoning_tokens": 300, "dataset": "MATH500"}])
    c = classify_transition(p, t)
    assert c.iloc[0].transition == "C2W"
    assert int(c.iloc[0].t_high) == 64
    assert int(c.iloc[0].t_drop) == 192


def test_final_wrong_without_stable_drop_is_not_c2w():
    p = pd.DataFrame([
        {"problem_id": "a", "seed": 1, "checkpoint": 0, "q_mean": .2},
        {"problem_id": "a", "seed": 1, "checkpoint": 64, "q_mean": .9},
        {"problem_id": "a", "seed": 1, "checkpoint": 128, "q_mean": .9},
        {"problem_id": "a", "seed": 1, "checkpoint": 192, "q_mean": .6},
    ])
    t = pd.DataFrame([{"problem_id": "a", "seed": 1, "is_correct": False}])
    assert classify_transition(p, t).iloc[0].transition == "HIGH_FINAL_W"
    assert classify_transition(p, t, strict_c2w=False).iloc[0].transition == "C2W"


def test_interpolation_never_extrapolates():
    assert interpolate_within_support([0, 64, 128], [0., 1., 2.], -1) is None
    assert interpolate_within_support([0, 64, 128], [0., 1., 2.], 129) is None
    assert interpolate_within_support([0, 64, 128], [0., 1., 2.], 32) == .5
