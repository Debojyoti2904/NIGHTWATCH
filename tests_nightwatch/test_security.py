from datetime import datetime
import json
import pytest
from nightwatch.security_engine import SecurityEngine
from nightwatch.security_policy import PolicyZone,load_policy

START=datetime.fromisoformat('2026-12-01T23:00:00+05:30')
POLY=[[.2,.2],[.8,.2],[.8,.8],[.2,.8]]

def eng(typ='restricted',start=START,**kw):
    return SecurityEngine([PolicyZone('z','Simulated asset',POLY,typ)],start,**kw)
def feed(e,points):
    events=[]
    for i,p in enumerate(points):
        events+=e.step(i/3,[] if p is None else [(1,p,.8)])[0]
    return events

def kinds(events):return [x['event'] for x in events]

def test_three_minute_rule():
    e=eng(); assert 'Loitering' not in kinds(feed(e,[(.5,.5)]*540))
    ev=e.step(180,[(1,(.5,.5),.8)])[0]; assert kinds(ev)==['Loitering']; assert ev[0]['dwell_sec']==180
    assert not e.step(181/1,[(1,(.5,.5),.8)])[0]

def test_gap_does_not_accumulate_dwell_or_turn():
    e=eng(); feed(e,[(.5,.5),(.5,.5),None,None,(.52,.5),(.52,.5)])
    v=e.visits[(1,'z')]; assert v.dwell==pytest.approx(2/3); assert v.uncertain==pytest.approx(1); assert not v.reversals

def test_outside_to_inside():
    e=eng(); events=feed(e,[(.15,.5),(.22,.5),(.23,.5)]); assert kinds(events)==['After-Hours Entry']; assert events[0]['simulation']

def test_start_inside_no_entry():
    assert not feed(eng(),[(.5,.5)]*8)

def test_gap_no_entry():
    assert not feed(eng(),[(.15,.5),None,(.22,.5),(.23,.5)])

def test_day_no_entry():
    assert not feed(eng(start=START.replace(hour=12)),[(.15,.5),(.22,.5),(.23,.5)])

def test_buffer_no_entry():
    assert not feed(eng('buffer'),[(.15,.5),(.22,.5),(.23,.5)])

def test_outside_no_alerts():
    assert not feed(eng(dwell=1),[(.1,.1)]*30)

def test_jitter_not_backtracking():
    e=eng(); feed(e,[(.5+(.01 if i%2 else -.01),.5) for i in range(300)]); assert not e.visits[(1,'z')].reversals

def test_pacing():
    e=eng(turn_distance=.025); path=[(.3+.035*i,.5) for i in range(10)]; ev=feed(e,path+path[::-1]+path+path[::-1]+path); assert kinds(ev).count('Backtracking')==1

def test_one_turn_not_backtracking():
    e=eng(); path=[(.3+.035*i,.5) for i in range(10)]; assert 'Backtracking' not in kinds(feed(e,path+path[::-1])); assert len(e.visits[(1,'z')].reversals)==1

def test_boundary_jitter_does_not_count_outside():
    e=eng(); feed(e,[(.21,.5),(.21,.5),(.197,.5),(.21,.5),(.21,.5)]); assert e.visits[(1,'z')].dwell==pytest.approx(2/3)

def test_policy_mismatch_and_overlap(tmp_path):
    p=tmp_path/'p.json'; z=dict(zone_id='a',name='a',zone_type='buffer',polygon=POLY); p.write_text(json.dumps(dict(camera_id='A',simulation=True,zones=[z,dict(z,zone_id='b')])));
    with pytest.raises(ValueError,match='camera_id'):load_policy(p,'B')
    with pytest.raises(ValueError,match='overlap'):load_policy(p,'A')
