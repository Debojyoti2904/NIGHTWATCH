from datetime import datetime
import cv2
import numpy as np
from nightwatch.security_engine import SecurityEngine
from nightwatch.security_policy import PolicyZone
from nightwatch.presentation import (track_annotation, CONFIRMED_BGR, PENDING_BGR,
                                      BUFFER_BGR, RESTRICTED_BGR, ALERT_BGR)
from nightwatch.run import draw


def engine(hour=23, typ='restricted', dwell=180):
    zone=PolicyZone('z','Server room',[[.2,.2],[.8,.2],[.8,.8],[.2,.8]],typ)
    return SecurityEngine([zone],datetime.fromisoformat(f'2026-12-02T{hour:02d}:00:00+05:30'),dwell=dwell)


def step(e,i,x):
    t=i/3
    events,_=e.step(t,[] if x is None else [(1,(x,.5),.9)])
    return events,track_annotation(e,1,t)


def test_daytime_crossing_and_exit():
    e=engine(12)
    assert step(e,0,.15)[1][1:]==(CONFIRMED_BGR,('#1 OUTSIDE',))
    events,a=step(e,1,.22); assert not events and a[1]==PENDING_BGR and a[2][0]=='#1 RESTRICTED?'
    events,a=step(e,2,.24); assert not events and a[1]==RESTRICTED_BGR and a[2][0]=='#1 RESTRICTED'
    assert 'After-Hours Entry' not in a[2]
    assert step(e,3,.15)[1][1:]==(CONFIRMED_BGR,('#1 OUTSIDE',))


def test_after_hours_and_loitering_both_display_then_clear():
    e=engine(dwell=1)
    step(e,0,.15);step(e,1,.22)
    events,a=step(e,2,.24); assert [x['event'] for x in events]==['After-Hours Entry']
    assert a[1]==ALERT_BGR and 'After-Hours Entry' in a[2]
    step(e,3,.24);events,a=step(e,4,.24)
    assert [x['event'] for x in events]==['Loitering']
    assert 'After-Hours Entry' in a[2] and 'Loitering' in a[2]
    # Margin hold outside: never display an active alert on an outside observation.
    assert step(e,5,.197)[1][1]==CONFIRMED_BGR
    # Missing track: no stale label if the helper is asked about it.
    assert step(e,6,None)[1][1]==CONFIRMED_BGR


def test_first_seen_inside_and_buffer_not_entry():
    e=engine();step(e,0,.5);events,a=step(e,1,.5)
    assert not events and a[1]==RESTRICTED_BGR
    e=engine(typ='buffer');step(e,0,.15);step(e,1,.22);events,a=step(e,2,.24)
    assert not events and a[1]==BUFFER_BGR and a[2][0]=='#1 BUFFER'


def test_real_pacing_engine_label():
    e=engine(typ='buffer');path=[.3+.035*i for i in range(10)]; events=[]
    for i,x in enumerate(path+path[::-1]+path+path[::-1]+path):
        ev,a=step(e,i,x);events+=ev
    assert [x['event'] for x in events]==['Backtracking']
    assert a[1]==ALERT_BGR and 'Backtracking' in a[2]
    assert 'After-Hours Entry' not in a[2]


def test_draw_240p_full_event_text(monkeypatch):
    e=engine(dwell=1);step(e,0,.15);step(e,1,.22)
    for i in range(2,5):step(e,i,.24)
    texts=[];original=cv2.putText
    def record(im,text,org,*args,**kwargs):
        texts.append(text)
        return original(im,text,org,*args,**kwargs)
    monkeypatch.setattr(cv2,'putText',record)
    frame=np.zeros((240,426,3),np.uint8)
    out=draw(frame,e.zones,[(1,(80,30,120,120),.9)],e,4/3,{'saturated_pct':0})
    assert out.shape==(282,426,3) and not frame.any()
    assert '#1 RESTRICTED' in texts and 'After-Hours Entry' in texts and 'Loitering' in texts
