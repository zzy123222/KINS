from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr


@dataclass
class ProbeResult:
    layer: int
    c: float
    val_auc: float
    test_auc: float
    test_accuracy: float
    ece: float
    direction_norm: float


def expected_calibration_error(y_true, prob, bins: int = 10) -> float:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        mask = (prob >= a) & (prob < b if b < 1 else prob <= b)
        if not mask.any():
            continue
        conf = prob[mask].mean()
        acc = y_true[mask].mean()
        ece += mask.mean() * abs(conf - acc)
    return float(ece)


def group_train_val_test(groups, val_fraction=0.2, test_fraction=0.2, random_state=17, allow_degenerate=False):
    groups = np.asarray(groups)
    idx = np.arange(len(groups))
    n_groups = len(np.unique(groups))
    if n_groups < 3:
        if not allow_degenerate:
            raise ValueError(
                f"Only {n_groups} unique problem group(s) — grouped split impossible. "
                "Add more problems, or pass --allow-degenerate-split for smoke tests only."
            )
        from sklearn.model_selection import ShuffleSplit
        first = ShuffleSplit(n_splits=1, test_size=test_fraction, random_state=random_state)
        trainval_idx, test_idx = next(first.split(idx))
        second = ShuffleSplit(n_splits=1, test_size=val_fraction / (1 - test_fraction),
                              random_state=random_state + 1)
        tr_rel, va_rel = next(second.split(trainval_idx))
        return trainval_idx[tr_rel], trainval_idx[va_rel], test_idx
    first = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=random_state)
    trainval_idx, test_idx = next(first.split(idx, groups=groups))
    relative_val = val_fraction / (1.0 - test_fraction)
    second = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=random_state + 1)
    tr_rel, va_rel = next(second.split(trainval_idx, groups=groups[trainval_idx]))
    return trainval_idx[tr_rel], trainval_idx[va_rel], test_idx


def fit_logistic_layer(X, y, groups, c_grid=(0.01, 0.1, 1, 10), val_fraction=0.2, test_fraction=0.2, random_state=17, allow_degenerate=False):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    if len(np.unique(y)) < 2:
        raise ValueError("Single-class labels: probe training needs both classes present "
                         "(degenerate subset — check the atlas / label threshold).")
    tr, va, te = group_train_val_test(groups, val_fraction, test_fraction, random_state, allow_degenerate)

    scaler = StandardScaler().fit(X[tr])
    Xtr, Xva, Xte = scaler.transform(X[tr]), scaler.transform(X[va]), scaler.transform(X[te])
    best = None
    for c in c_grid:
        clf = LogisticRegression(C=float(c), max_iter=5000, class_weight="balanced", solver="liblinear")
        clf.fit(Xtr, y[tr])
        pv = clf.predict_proba(Xva)[:, 1]
        auc = roc_auc_score(y[va], pv) if len(np.unique(y[va])) > 1 else float("nan")
        if best is None or (np.isfinite(auc) and auc > best[0]):
            best = (auc, float(c), clf)
    if best is None:
        raise RuntimeError("Could not fit probe")
    _, c, clf = best

    tv = np.concatenate([tr, va])
    scaler = StandardScaler().fit(X[tv])
    clf = LogisticRegression(C=c, max_iter=5000, class_weight="balanced", solver="liblinear")
    clf.fit(scaler.transform(X[tv]), y[tv])
    pt = clf.predict_proba(scaler.transform(X[te]))[:, 1]
    auc = roc_auc_score(y[te], pt) if len(np.unique(y[te])) > 1 else float("nan")
    acc = accuracy_score(y[te], pt >= 0.5)
    ece = expected_calibration_error(y[te], pt)


    w_scaled = clf.coef_[0].astype(np.float64)
    w_raw = w_scaled / np.maximum(scaler.scale_, 1e-12)
    norm = np.linalg.norm(w_raw)
    direction = w_raw / max(norm, 1e-12)
    projection_std = float(np.std(X[tv] @ direction))

    return {
        "c": c,
        "val_auc": float(best[0]),
        "test_auc": float(auc),
        "test_accuracy": float(acc),
        "ece": float(ece),
        "direction": direction.astype(np.float32),
        "projection_std": projection_std,
        "coef_scaled": clf.coef_[0].astype(np.float32),
        "intercept": float(clf.intercept_[0]),
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "test_indices": te,
        "test_prob": pt.astype(np.float32),
    }


def save_probe(probe: dict, path: str | Path, metadata: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        direction=probe["direction"],
        projection_std=np.array(probe["projection_std"]),
        coef_scaled=probe["coef_scaled"],
        intercept=np.array(probe["intercept"]),
        scaler_mean=probe["scaler_mean"],
        scaler_scale=probe["scaler_scale"],
    )
    meta = {k: v for k, v in probe.items() if k not in {"direction", "coef_scaled", "scaler_mean", "scaler_scale", "test_indices", "test_prob"}}
    if metadata:
        meta.update(metadata)
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_direction(path: str | Path) -> tuple[np.ndarray, float]:
    d = np.load(path)
    return d["direction"].astype(np.float32), float(d["projection_std"].item())


def cosine(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def fit_ridge_probe(X, y, groups, alpha_grid=(0.1, 1.0, 10.0, 100.0), val_fraction=0.2, test_fraction=0.2, random_state=17, allow_degenerate=False):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    tr, va, te = group_train_val_test(groups, val_fraction, test_fraction, random_state, allow_degenerate)
    scaler = StandardScaler().fit(X[tr])
    Xtr, Xva = scaler.transform(X[tr]), scaler.transform(X[va])
    best = None
    for alpha in alpha_grid:
        reg = Ridge(alpha=alpha).fit(Xtr, y[tr])
        pred = reg.predict(Xva)
        score = spearmanr(y[va], pred).statistic
        if best is None or score > best[0]:
            best = (score, alpha)
    tv = np.concatenate([tr, va])
    scaler = StandardScaler().fit(X[tv])
    reg = Ridge(alpha=best[1]).fit(scaler.transform(X[tv]), y[tv])
    pred = reg.predict(scaler.transform(X[te]))
    w_raw = reg.coef_ / np.maximum(scaler.scale_, 1e-12)
    direction = w_raw / (np.linalg.norm(w_raw) + 1e-12)
    return {
        "alpha": float(best[1]),
        "val_spearman": float(best[0]),
        "test_spearman": float(spearmanr(y[te], pred).statistic),
        "test_r2": float(r2_score(y[te], pred)),
        "direction": direction.astype(np.float32),
        "projection_std": float(np.std(X[tv] @ direction)),
    }


def fit_position_baseline(checkpoint, reasoning_tokens, y, groups, val_fraction=0.2, test_fraction=0.2, random_state=17, allow_degenerate=False):
    checkpoint = np.asarray(checkpoint, float)
    reasoning_tokens = np.asarray(reasoning_tokens, float)
    frac = checkpoint / np.maximum(reasoning_tokens, 1.0)
    remaining_frac = (reasoning_tokens - checkpoint) / np.maximum(reasoning_tokens, 1.0)
    X = np.c_[checkpoint, reasoning_tokens, frac, remaining_frac]
    p = fit_logistic_layer(X, y, groups, c_grid=(0.01, 0.1, 1.0, 10.0),
                           val_fraction=val_fraction, test_fraction=test_fraction,
                           random_state=random_state, allow_degenerate=allow_degenerate)
    return p


def bootstrap_auroc_by_group(y_true, score, groups, reps: int = 1000, seed: int = 17):
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    groups = np.asarray(groups)
    unique = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in unique}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        pick = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(roc_auc_score(y_true[idx], score[idx]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))
