import numpy as np
import cv2
from nightwatch.perception import Association, map_tile, merge_candidates, tiles


def frame():
    rng=np.random.default_rng(12)
    g=rng.integers(20,220,(240,426),dtype=np.uint8)
    return cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)


def d(box, confidence=.72, views=('raw','tile0'),motion=0):
    return dict(bbox=box,confidence=confidence,views=set(views),origin='raw',motion=motion)


def establish(a,im,boxes):
    for t in (0,1/3,2/3):
        out=a.update(t,im,[d(b) for b in boxes])
    return out


def test_stationary_confirmation_no_motion():
    a=Association(); im=frame(); out=establish(a,im,[[50,50,65,90],[80,50,95,90]])
    assert len(out)==2 and len(set(x[0] for x in out))==2


def test_low_confidence_single_view_does_not_confirm():
    a=Association(); im=frame()
    for i in range(12):out=a.update(i/3,im,[d([50,50,65,90],.3,('raw',))])
    assert out==[]


def test_gap_preserves_identity_without_prediction():
    a=Association(); im=frame(); b=[50,50,65,90]; ident=establish(a,im,[b])[0][0]
    assert a.update(1.,im,[])==[]
    assert a.update(4/3,im,[d(b)])[0][0]==ident
    assert len(a.links)==1




def test_ambiguous_overlap_not_merged():
    a=Association(); im=frame(); establish(a,im,[[50,50,65,90],[80,50,95,90]])
    # A large jump into the gap cannot immediately confirm a new person.
    assert a.update(1.,im,[d([65,50,80,90])])==[]


def test_tile_mapping_edges():
    assert map_tile([5,6,20,40],(100,20,200,120),426,240)==[105,26,120,60]
    assert map_tile([0,6,20,40],(100,20,200,120),426,240) is None
    assert map_tile([0,6,20,40],(0,0,200,120),426,240) is not None
    assert len(tiles(426,240))==4


def test_merge_keeps_real_box_and_distinct_people():
    a=dict(bbox=[10,10,20,40],confidence=.8,origin='raw')
    b=dict(bbox=[11,10,21,40],confidence=.7,origin='tile0')
    c=dict(bbox=[23,10,33,40],confidence=.65,origin='tile0')
    out=merge_candidates([a,b,c]); assert len(out)==2
    assert out[0]['bbox']==a['bbox'] and out[0]['views']=={'raw','tile0'}


def test_scene_failure_never_emits():
    a=Association();im=frame();b=[50,50,65,90];establish(a,im,[b])
    assert a.update(1.,im,[d(b)],blocked=True)==[] and not a.states


def test_order_independent_assignment():
    a=Association();im=frame();b=[50,50,65,90];c=[80,50,95,90]
    old=establish(a,im,[b,c]);new=a.update(1.,im,[d(c),d(b)])
    assert {tuple(x[1]):x[0] for x in old}=={tuple(x[1]):x[0] for x in new}
