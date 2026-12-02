import numpy as np
from llm_mech.nuisance import answer_subspace_from_embeddings, residualize_vector, remove_subspace


def test_answer_subspace_spans_answer_embeddings():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(50, 8))
    ids = [3, 7, 11]
    Q = answer_subspace_from_embeddings(E, ids)
    assert Q.shape[0] == 8 and Q.shape[1] <= 3

    np.testing.assert_allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-10)

    for i in ids:
        v = E[i]
        resid = np.linalg.norm(v - Q @ (Q.T @ v))
        assert resid < 1e-8


def test_residualize_vector_removes_component():
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.normal(size=(6, 2)))
    v = rng.normal(size=6)
    v_res = residualize_vector(v, Q)
    np.testing.assert_allclose(Q.T @ v_res, np.zeros(2), atol=1e-10)
    assert abs(np.linalg.norm(v_res) - 1.0) < 1e-9


def test_residualize_direction_removed_fraction():
    Q = np.zeros((4, 1)); Q[0, 0] = 1.0
    v = np.array([3.0, 4.0, 0.0, 0.0])
    v_res = residualize_vector(v, Q)
    assert abs(np.linalg.norm(v_res) - 1.0) < 1e-9
    assert abs(v_res[0]) < 1e-9


def test_remove_subspace_matrix():
    rng = np.random.default_rng(2)
    Q, _ = np.linalg.qr(rng.normal(size=(5, 2)))
    X = rng.normal(size=(20, 5))
    Xr = remove_subspace(X, Q.T)
    np.testing.assert_allclose(Xr @ Q, np.zeros((20, 2)), atol=1e-10)
