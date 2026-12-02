import numpy as np
from llm_mech.states import state_dwell_times, transition_matrix, recurrence_scores, velocity_scores

def test_dwell_and_transition():
    s=np.array([0,0,1,1,1,0])
    d=state_dwell_times(s)
    assert d[0]==[2,1] and d[1]==[3]
    M=transition_matrix(s,2)
    assert M.shape==(2,2)

def test_scores_shapes():
    Z=np.eye(6)
    assert recurrence_scores(Z).shape==(6,)
    assert velocity_scores(Z).shape==(6,)
