import numpy as np
from llm_mech.alignment import linear_cka, orthogonal_procrustes_map

def test_cka_identical():
    rng=np.random.default_rng(0); X=rng.normal(size=(50,8))
    assert linear_cka(X,X) > .999

def test_procrustes():
    rng=np.random.default_rng(1); X=rng.normal(size=(100,5)); Q,_=np.linalg.qr(rng.normal(size=(5,5))); Y=X@Q
    R=orthogonal_procrustes_map(X,Y)
    assert np.mean((X@R-Y)**2)<1e-8
