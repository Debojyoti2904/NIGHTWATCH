import numpy as np
from nightwatch.perception import Association, Track


def state(missed=0):
    s=Track(1,[100,60,140,170],0.,np.array([1.,0.]),confirmed=True,missed=missed)
    s.velocity=np.array([40.,0.])
    return s


def test_consecutive_motion_can_survive_appearance_change():
    s=state(); a=Association()
    d=dict(bbox=[134,60,174,170],sig=np.array([-1.,0.]),confidence=.83)
    assert a.cost(s,d,1/3,(240,426,3)) < .72
    d['confidence']=.4
    assert a.cost(s,d,1/3,(240,426,3)) > .72


def test_consecutive_motion_can_survive_width_change():
    s=state();a=Association()
    d=dict(bbox=[91,60,176,170],sig=np.array([1.,0.]),confidence=.8)
    assert a.cost(s,d,1/3,(240,426,3)) < .72
    d['bbox']=[85,60,181,170]
    assert a.cost(s,d,1/3,(240,426,3)) > .72


def test_gap_does_not_override_appearance_or_size():
    s=state(1);a=Association()
    d=dict(bbox=[115,60,155,170],sig=np.array([-1.,0.]),confidence=.9)
    assert a.cost(s,d,2/3,(240,426,3)) > .72
    d=dict(bbox=[103,60,188,170],sig=np.array([1.,0.]),confidence=.9)
    assert a.cost(s,d,2/3,(240,426,3)) > .72
