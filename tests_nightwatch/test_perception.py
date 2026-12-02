import cv2
import numpy as np
from nightwatch.perception import Association


def frame():
    return cv2.cvtColor(np.random.default_rng(3).integers(20,220,(240,426),dtype=np.uint8),cv2.COLOR_GRAY2BGR)


def det(box, conf=.8, views=('raw','tile0')):
    return dict(bbox=box, confidence=conf, views=set(views), origin='raw', motion=0)


def establish(a, im, b, start=0):
    for i in range(3):
        out=a.update(start+i/3,im,[det(b)])
    return out[0][0]


def test_tentative_never_consumes_public_id():
    a=Association(); im=frame(); b=[50,50,65,90]
    assert a.update(0,im,[det(b,.30,('raw',))])==[]
    assert a.assignments[0]==(1,None,'unconfirmed')
    assert establish(a,im,[150,50,165,90],start=2)==1
    assert a.assignments[0]==(2,1,'accepted')


def test_public_id_survives_short_gap():
    a=Association(); im=frame(); b=[50,50,65,90]
    pid=establish(a,im,b)
    assert a.update(1,im,[])==[]
    assert a.update(4/3,im,[det(b)])[0][0]==pid
    assert a.links[0][1]==pid


def test_long_stationary_gap_requires_strong_evidence():
    a=Association(); im=frame(); b=[50,50,65,90]; pid=establish(a,im,b)
    for i in range(3,10): assert a.update(i/3,im,[])==[]
    assert a.update(10/3,im,[det(b)])[0][0]==pid


def test_long_gap_weak_candidate_cannot_inherit():
    a=Association(); im=frame(); b=[50,50,65,90]; establish(a,im,b)
    for i in range(3,10): a.update(i/3,im,[])
    assert a.update(10/3,im,[det(b,.3)])==[]


def test_expiration_never_recycles_public_id():
    a=Association(); im=frame(); b=[50,50,65,90]; assert establish(a,im,b)==1
    assert establish(a,im,b,start=5)==2


def test_global_change_no_evidence_no_id_reuse():
    a=Association(); im=frame(); b=[50,50,65,90]; assert establish(a,im,b)==1
    assert a.update(1,im,[det(b)],blocked=True)==[]
    assert establish(a,im,b,start=2)==2


def test_duplicate_candidate_cannot_spawn_second_id():
    a=Association(); im=frame(); b=[50,50,65,90]; establish(a,im,b)
    out=a.update(1,im,[det(b),det([51,50,66,90],.3)])
    # Ambiguous assignment can withhold, but neither creates a second identity.
    assert len(a.states)==1 and a.next_public_id==2 and len(out)<=1
