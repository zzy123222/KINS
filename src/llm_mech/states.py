from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def reduce_pca(X: np.ndarray, n_components: int = 64, random_state: int = 17):
    from sklearn.decomposition import PCA
    n = min(n_components, X.shape[1], max(1, X.shape[0] - 1))
    pca = PCA(n_components=n, random_state=random_state)
    return pca.fit_transform(X), pca


def detect_changepoints(Z: np.ndarray, penalty: float = 10.0, model: str = "rbf") -> list[int]:
    import ruptures as rpt
    algo = rpt.Pelt(model=model).fit(np.asarray(Z, dtype=np.float64))
    return algo.predict(pen=penalty)


def fit_gaussian_hmm(Z: np.ndarray, lengths: list[int], n_states: int = 6, seed: int = 17):
    from hmmlearn.hmm import GaussianHMM
    hmm = GaussianHMM(
        n_components=n_states, covariance_type="diag", n_iter=300,
        random_state=seed, verbose=False,
    )
    hmm.fit(Z, lengths)
    states = hmm.predict(Z, lengths)
    return hmm, states


def state_dwell_times(states: np.ndarray) -> dict[int, list[int]]:
    states = np.asarray(states, int)
    out: dict[int, list[int]] = {}
    if len(states) == 0:
        return out
    cur = int(states[0]); run = 1
    for s in states[1:]:
        s = int(s)
        if s == cur:
            run += 1
        else:
            out.setdefault(cur, []).append(run)
            cur, run = s, 1
    out.setdefault(cur, []).append(run)
    return out


def transition_matrix(states: np.ndarray, n_states: int | None = None) -> np.ndarray:
    states = np.asarray(states, int)
    if n_states is None:
        n_states = int(states.max()) + 1 if len(states) else 0
    M = np.zeros((n_states, n_states), dtype=float)
    for a, b in zip(states[:-1], states[1:]):
        M[a, b] += 1
    row = M.sum(axis=1, keepdims=True)
    return np.divide(M, row, out=np.zeros_like(M), where=row > 0)


def transition_entropy(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, float)
    return -np.sum(np.where(M > 0, M * np.log(M + 1e-12), 0.0), axis=1)


def recurrence_scores(Z: np.ndarray, exclusion: int = 3) -> np.ndarray:
    Z = np.asarray(Z, float)
    zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    out = np.zeros(len(Z), dtype=float)
    for t in range(len(Z)):
        hi = max(0, t - exclusion)
        if hi <= 0:
            out[t] = np.nan
            continue
        out[t] = np.max(zn[:hi] @ zn[t])
    return out


def velocity_scores(Z: np.ndarray, delta: int = 1) -> np.ndarray:
    Z = np.asarray(Z, float)
    v = np.full(len(Z), np.nan, dtype=float)
    for t in range(delta, len(Z)):
        v[t] = np.linalg.norm(Z[t] - Z[t - delta])
    return v


def progress_scores(q: np.ndarray, delta: int = 1) -> np.ndarray:
    q = np.asarray(q, float)
    p = np.full(len(q), np.nan, dtype=float)
    for t in range(delta, len(q)):
        p[t] = q[t] - q[t - delta]
    return p


def trap_score(Z: np.ndarray, q: np.ndarray, exclusion: int = 3) -> np.ndarray:
    rec = recurrence_scores(Z, exclusion=exclusion)
    vel = velocity_scores(Z)
    prog = np.abs(progress_scores(q))

    def rank01(x, invert=False):
        x = np.asarray(x, float)
        valid = np.isfinite(x)
        out = np.full_like(x, np.nan)
        if valid.sum() > 1:
            vals = x[valid]
            order = vals.argsort().argsort() / (len(vals) - 1)
            out[valid] = 1 - order if invert else order
        return out
    return np.nanmean(np.vstack([rank01(rec), rank01(vel, invert=True), rank01(prog, invert=True)]), axis=0)
