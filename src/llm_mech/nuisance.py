from __future__ import annotations
import numpy as np


def orthonormal_basis(V: np.ndarray, rank: int | None = None) -> np.ndarray:
    V = np.atleast_2d(np.asarray(V, float))
    U, s, _ = np.linalg.svd(V.T, full_matrices=False)
    if rank is None:
        rank = int(np.sum(s > max(s[0] if len(s) else 0, 1.0) * 1e-8))
    return U[:, :rank]


def remove_subspace(X: np.ndarray, basis_vectors: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    Q = orthonormal_basis(basis_vectors)
    return X - (X @ Q) @ Q.T


def residualize_vector(v: np.ndarray, Q: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    out = v - Q @ (Q.T @ v)
    n = np.linalg.norm(out)
    return out / n if n > 1e-12 else out


def answer_subspace_from_embeddings(embedding_matrix: np.ndarray, token_ids: list[int],
                                    max_rank: int = 16) -> np.ndarray:
    E = np.asarray(embedding_matrix, float)
    ids = sorted({int(i) for i in token_ids if 0 <= int(i) < E.shape[0]})
    if not ids:
        raise ValueError("no valid token ids for answer subspace")
    V = E[ids]
    Q = orthonormal_basis(V)
    if Q.shape[1] > max_rank:
        Q = Q[:, :max_rank]
    return Q
