from datetime import datetime,timedelta
import sqlite3
from nightwatch.engine import Engine,Zone,night_overlap
from nightwatch.store import Store
from nightwatch.query import sample_filters,search,SAMPLE

START=datetime.fromisoformat('2026-12-01T23:00:00+05:30')
ZONE=Zone('server_room','Server Room',[[.1,.1],[.9,.1],[.9,.9],[.1,.9]])

def engine(**kw): return Engine([ZONE],START,**kw)
def step(e,t,x=.5): return e.step(t,[(1,(x,.5),.9)])

def test_dwell_once():
    e=engine(dwell=3); events=[]
    for i in range(20): events+=step(e,i/3)[0]
    assert [x['event'] for x in events].count('Loitering')==1
    assert [x['event'] for x in events].count('After-Hours Entry')==1

def test_gap_no_phantom_dwell():
    e=engine(dwell=1); step(e,0);step(e,.333)
    e.step(.666,[]); step(e,1)
    assert e.visits[(1,'server_room')].dwell<.34
    assert e.step(3,[])[1][0].status=='Resolved'

def test_backtracking():
    e=engine(); events=[]
    for i,x in enumerate([.3,.4,.5,.6,.5,.4,.3,.4,.5,.6,.5,.4,.3]):
        events+=step(e,i/2,x)[0]
    assert sum(x['event']=='Backtracking' for x in events)==1

def test_jitter_not_turns():
    e=engine()
    for i in range(100): step(e,i/3,.5+(.002 if i%2 else 0))
    assert not e.visits[(1,'server_room')].reversals

def test_jump_rejected():
    e=engine();step(e,0,.2);step(e,.333,.21)
    events,closed=step(e,.666,.8)
    assert closed[0].rejected==1 and not closed[0].reversals

def test_night_boundary():
    a=START.replace(hour=21,minute=59,second=59)
    assert night_overlap(a,a+timedelta(seconds=2))==1
    b=START.replace(hour=4,minute=59,second=59)+timedelta(days=1)
    assert night_overlap(b,b+timedelta(seconds=2))==1
    assert night_overlap(START,START+timedelta(hours=7))==6*3600

def test_query_strict_180_and_run_scope(tmp_path):
    e=engine(); s=Store(tmp_path/'events.sqlite')
    for i in range(544): step(e,i/3)
    v=e.visits[(1,'server_room')]; s.visit(v,e,'run-a','staged');s.commit()
    f=sample_filters(SAMPLE)
    assert len(search(s.conn,f,'run-a'))==1
    assert not search(s.conn,f,'run-b')
    v.night_dwell=180;s.visit(v,e,'run-a','staged');s.commit()
    assert not search(s.conn,f)
    s.close()

def test_day_not_after_hours():
    e=Engine([ZONE],START.replace(hour=12));step(e,0,.01);step(e,.333,.2)
    assert not step(e,.666,.21)[0]

def test_entry_confirm_and_alert_storage(tmp_path):
    e=engine();step(e,0,.01);step(e,.333,.2)
    events,_=step(e,.666,.21); assert len(events)==1
    assert events[0]['reason']=='observed entry'
    s=Store(tmp_path/'e.db');s.alert(events[0],'run','snapshot.jpg');s.commit()
    assert s.conn.execute('SELECT event FROM alerts').fetchone()[0]=='After-Hours Entry'
    s.close()

def test_no_people():
    e=engine(); assert e.step(0,[]) == ([],[])

def test_evaluation_counts():
    from nightwatch.evaluate import evaluate
    truth=[{'event':'Loitering','zone_id':'server_room','offset_sec':180}]
    predicted=[dict(truth[0],offset_sec=182),dict(truth[0],offset_sec=183)]
    r=evaluate(truth,predicted,5)
    assert (r['tp'],r['fp'],r['fn'])==(1,1,0)
