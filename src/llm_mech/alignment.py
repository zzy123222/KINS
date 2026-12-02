from __future__ import annotations

import numpy as np


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    hsic = np.linalg.norm(X.T @ Y, "fro") ** 2
    xx = np.linalg.norm(X.T @ X, "fro")
    yy = np.linalg.norm(Y.T @ Y, "fro")
    return float(hsic / (xx * yy + 1e-12))


def orthogonal_procrustes_map(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    return U @ Vt


def principal_angles(A: np.ndarray, B: np.ndarray, k: int | None = None) -> np.ndarray:
    A = np.asarray(A, float); B = np.asarray(B, float)
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    s = np.clip(s, -1, 1)
    ang = np.arccos(s)
    if k is not None:
        ang = ang[:k]
    return ang
