from __future__ import annotations

import numpy as np
from scipy.stats import norm


def cohens_d_paired(x, y) -> float:
    d = np.asarray(x, float) - np.asarray(y, float)
    return float(d.mean() / (d.std(ddof=1) + 1e-12))


def bootstrap_paired_difference(x, y, reps: int = 2000, seed: int = 17, statistic=np.mean):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) != len(y):
        raise ValueError("paired arrays must have same length")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, len(x), size=len(x))
        vals.append(statistic(x[idx] - y[idx]))
    vals = np.asarray(vals)
    return {
        "estimate": float(statistic(x - y)),
        "ci_low": float(np.quantile(vals, 0.025)),
        "ci_high": float(np.quantile(vals, 0.975)),
        "p_two_sided": float(2 * min(np.mean(vals <= 0), np.mean(vals >= 0))),
    }


def benjamini_hochberg(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty_like(q)
    out[order] = q
    return out


def mcnemar_exact(y_control, y_experiment):
    y_control = np.asarray(y_control).astype(int)
    y_experiment = np.asarray(y_experiment).astype(int)
    if len(y_control) != len(y_experiment):
        raise ValueError("paired arrays must have same length")
    b = int(np.sum((y_control == 0) & (y_experiment == 1)))
    c = int(np.sum((y_control == 1) & (y_experiment == 0)))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_two_sided": 1.0}
    from scipy.stats import binomtest
    p = float(binomtest(min(b, c), n, 0.5).pvalue)
    return {"b": b, "c": c, "p_two_sided": p}


def paired_rescue_fraction(len_control, len_ko, len_rescue, min_denominator: float = 16.0, reps: int = 2000, seed: int = 17):
    len_control = np.asarray(len_control, float)
    len_ko = np.asarray(len_ko, float)
    len_rescue = np.asarray(len_rescue, float)
    n = min(len(len_control), len(len_ko), len(len_rescue))
    len_control, len_ko, len_rescue = len_control[:n], len_ko[:n], len_rescue[:n]
    denom = len_ko - len_control
    mask = denom >= min_denominator
    if mask.sum() == 0:
        return {"n_eligible": 0, "mean_rescue_fraction": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan")}
    fr = (len_ko[mask] - len_rescue[mask]) / denom[mask]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, len(fr), len(fr))
        vals.append(fr[idx].mean())
    return {
        "n_eligible": int(mask.sum()),
        "mean_rescue_fraction": float(fr.mean()),
        "ci_low": float(np.quantile(vals, 0.025)),
        "ci_high": float(np.quantile(vals, 0.975)),
    }


def mediation_linear(z, mediator, outcome, reps: int = 1000, seed: int = 17):
    import numpy.linalg as la
    z = np.asarray(z, float)
    m = np.asarray(mediator, float)
    y = np.asarray(outcome, float)

    def fit(vz, vm, vy):
        Xa = np.c_[np.ones(len(vz)), vz]
        a = la.lstsq(Xa, vm, rcond=None)[0][1]
        Xb = np.c_[np.ones(len(vz)), vz, vm]
        co = la.lstsq(Xb, vy, rcond=None)[0]
        b = co[2]
        direct = co[1]
        return a, b, direct, a * b

    a, b, direct, indirect = fit(z, m, y)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, len(z), len(z))
        vals.append(fit(z[idx], m[idx], y[idx])[-1])
    return {
        "a": float(a), "b": float(b), "direct": float(direct), "indirect": float(indirect),
        "indirect_ci_low": float(np.quantile(vals, 0.025)),
        "indirect_ci_high": float(np.quantile(vals, 0.975)),
    }
