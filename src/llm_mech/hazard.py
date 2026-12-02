from __future__ import annotations

import numpy as np
import pandas as pd


def fit_discrete_hazard(df: pd.DataFrame, horizon: int = 64):
    import statsmodels.api as sm

    x = df.copy()
    x["remaining"] = x["reasoning_tokens"].astype(float) - x["checkpoint"].astype(float)
    x["event"] = (x["remaining"] <= horizon).astype(int)
    x["position_fraction"] = x["checkpoint"] / np.maximum(x["reasoning_tokens"], 1)
    cols = ["q_mean", "position_fraction"]
    for c in ["answer_stability", "answer_entropy"]:
        if c in x.columns:
            cols.append(c)
    X = sm.add_constant(x[cols].astype(float), has_constant="add")
    y = x["event"].astype(int)
    model = sm.GLM(y, X, family=sm.families.Binomial())
    res = model.fit(cov_type="cluster", cov_kwds={"groups": x["problem_id"].astype(str)})
    table = pd.DataFrame({
        "term": res.params.index,
        "coef": res.params.values,
        "se": res.bse.values,
        "z": res.tvalues.values,
        "p": res.pvalues.values,
    })
    return res, table
