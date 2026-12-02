from llm_mech.prefix import (
    PrefixPoint, beta_posterior, stable_sufficiency_onset, detect_nonmonotonic,
    find_event_intervals, resolve_cue, CUE_PRESETS, PRIOR_PARAMS,
)

def P(t,q):
    return PrefixPoint('p',1,t,4,3,q,0,1,1,0,[])

def test_beta():
    m,lo,hi=beta_posterior(3,4)
    assert 0 < lo < m < hi < 1

def test_beta_jeffreys_shifts_small_k():
    m_u,_ ,_ = beta_posterior(0, 2, *PRIOR_PARAMS["uniform"])
    m_j,_ ,_ = beta_posterior(0, 2, *PRIOR_PARAMS["jeffreys"])
    assert 0 < m_j < m_u

def test_onset():
    pts=[P(0,.2),P(64,.85),P(128,.9)]
    assert stable_sufficiency_onset(pts,.8,2)==64

def test_nonmono():
    assert detect_nonmonotonic([P(0,.2),P(64,.9),P(128,.3)])

def test_find_event_intervals_rise_and_drop():
    pts=[P(0,.2),P(64,.85),P(128,.9),P(192,.3),P(256,.4)]
    ev=find_event_intervals(pts,rise=.8,drop=.5)
    kinds={e[2] for e in ev}
    assert kinds=={"rise","drop"}
    drop=[e for e in ev if e[2]=="drop"][0]
    assert drop[0]==128 and drop[1]==192
    rise=[e for e in ev if e[2]=="rise"][0]
    assert rise[0]==0 and rise[1]==64

def test_find_event_intervals_cap_prefers_drops():
    pts=[P(0,.2),P(64,.85),P(128,.9),P(192,.3),P(256,.9),P(320,.2),P(384,.9),P(448,.2)]
    ev=find_event_intervals(pts,rise=.8,drop=.5,max_events=1)
    assert len(ev)==2
    assert any(e[2]=="drop" for e in ev) and any(e[2]=="rise" for e in ev)

def test_resolve_cue():
    name,text=resolve_cue("native")
    assert name=="native" and "</think>" in text
    name,text=resolve_cue("some custom cue")
    assert name=="custom" and text=="some custom cue"
    assert set(CUE_PRESETS)=={"native","nl","hybrid"}

def Pk(t, q, k):
    return PrefixPoint('p', 1, t, k, round(q*(k+2)-1), q, 0, 1, 1, 0, [])

def test_find_events_k2_coarse_rise_fires():

    pts = [Pk(0, .25, 2), Pk(128, .25, 2), Pk(256, .75, 2), Pk(384, .75, 2)]
    ev = find_event_intervals(pts, rise=.8, drop=.5)
    assert any(e[2] == "rise" for e in ev), "K=2 coarse rise must trigger refinement"

def test_find_events_k2_drop_fires():
    pts = [Pk(0, .25, 2), Pk(128, .75, 2), Pk(256, .25, 2)]
    ev = find_event_intervals(pts, rise=.8, drop=.5)
    assert any(e[2] == "drop" for e in ev)

def test_find_events_k8_uses_nominal_threshold():
    pts = [Pk(0, .5, 8), Pk(128, .75, 8), Pk(256, .85, 8)]
    ev = find_event_intervals(pts, rise=.8, drop=.5)
    rise_ev = [e for e in ev if e[2] == "rise"]
    assert rise_ev and rise_ev[0][:2] == (128, 256)

def test_high_start_gets_opening_refinement():


    pts = [Pk(0, .75, 2), Pk(128, .75, 2), Pk(256, .75, 2)]
    ev = find_event_intervals(pts, rise=.8, drop=.5)
    assert any(e[2] == "rise" and e[0] == 0 for e in ev)
