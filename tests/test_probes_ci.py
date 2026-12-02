import numpy as np
from llm_mech.probes import bootstrap_auroc_by_group


def test_bootstrap_auroc_ci_brackets_point_estimate():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(50), 4)
    score = rng.normal(size=200)
    y = (score + rng.normal(scale=0.5, size=200) > 0).astype(int)
    lo, hi = bootstrap_auroc_by_group(y, score, groups, reps=200, seed=1)
    point = roc_auc_score(y, score)
    assert lo <= point <= hi
    assert 0.5 <= lo and hi <= 1.0


def test_bootstrap_auroc_degenerate_label():
    y = np.zeros(20, dtype=int)
    lo, hi = bootstrap_auroc_by_group(y, np.arange(20.0), np.repeat(np.arange(5), 4), reps=10)
    assert np.isnan(lo) and np.isnan(hi)
