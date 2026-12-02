import numpy as np
from llm_mech.statistics import mcnemar_exact, paired_rescue_fraction, benjamini_hochberg


def test_mcnemar_no_discordant():
    r = mcnemar_exact([1, 0, 1], [1, 0, 1])
    assert r["p_two_sided"] == 1.0 and r["b"] == 0 and r["c"] == 0


def test_mcnemar_symmetric():

    r = mcnemar_exact([0]*6 + [1], [1]*6 + [1])
    assert r["b"] == 6 and r["c"] == 0
    assert abs(r["p_two_sided"] - 2 * 0.5**6) < 1e-12
    assert r["p_two_sided"] < 0.05


def test_paired_rescue_fraction():
    ctl = np.array([100, 100, 100, 100])
    ko = np.array([300, 300, 105, 300])
    full = np.array([100, 200, 100, 250])
    r = paired_rescue_fraction(ctl, ko, full, min_denominator=16)

    assert r["n_eligible"] == 3
    assert abs(r["mean_rescue_fraction"] - (1.0 + 0.5 + 0.25) / 3) < 1e-9
    assert r["ci_low"] <= r["mean_rescue_fraction"] <= r["ci_high"]


def test_paired_rescue_none_eligible():
    r = paired_rescue_fraction([100, 100], [102, 103], [100, 100], min_denominator=16)
    assert r["n_eligible"] == 0


def test_bh_monotone():
    q = benjamini_hochberg([0.01, 0.02, 0.5])
    assert (q >= np.array([0.01, 0.02, 0.5]) - 1e-12).all()
    assert (q <= 1).all()
