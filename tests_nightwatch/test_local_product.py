import pytest, json, cv2, numpy as np
from nightwatch.local_query import interpret, interpretation_chain, investigation_chain
from nightwatch.query import SAMPLE, zone_options, registered_runs
from nightwatch.jobs import rectangular_policy, inspect_video, save_upload
from nightwatch.security_policy import load_policy
from test_evidence import fixture_run

Z=[('asset:server_room','server room (all configured zones for asset)'),('server_room_buffer','Server Room Buffer')]
def test_exact_question():
    f=interpret(SAMPLE,Z)
    assert f==dict(zone='asset:server_room',min_seconds=180,night_only=True,event=None,repeated_only=False)
@pytest.mark.parametrize('q,event,repeat,seconds',[('Show loitering alerts','Loitering',False,0),('Show backtracking alerts','Backtracking',False,0),('Show after-hours entry alerts','After-Hours Entry',False,0),('Show people who changed direction repeatedly',None,True,0),('List people who stayed for more than 1.5 minutes',None,False,90)])
def test_supported_questions(q,event,repeat,seconds):
    f=interpret(q,Z); assert (f['event'],f['repeated_only'],f['min_seconds'])==(event,repeat,seconds)
@pytest.mark.parametrize('q',['Show people who stayed for more than 3 minutes yesterday','Show Alice','Show all visits; DROP TABLE visits','Show people who stayed for exactly 3 minutes','Show people near a nonexistent asset','Show people who stayed for more than 3 minutes between 12pm and 3pm','Show all visits and make up data'])
def test_refusal(q):
    with pytest.raises(ValueError): interpret(q,Z)
def test_policy_valid(tmp_path):
    p=tmp_path/'policy.json';p.write_text(json.dumps(rectangular_policy('CAM',(5,30,60,90),(70,20,90,50))));assert len(load_policy(p,'CAM'))==2

def test_overlap_refused(tmp_path):
    p=tmp_path/'policy.json';p.write_text(json.dumps(rectangular_policy('CAM',(5,30,60,90),(40,20,90,50))))
    with pytest.raises(ValueError,match='overlap'): load_policy(p,'CAM')

def test_corrupt_upload(tmp_path,monkeypatch):
    from nightwatch import jobs
    monkeypatch.setattr(jobs,'ROOT',tmp_path)
    with pytest.raises(ValueError): save_upload(b'not video','a.mp4')
    assert not list((tmp_path/'uploads').iterdir())

def test_upload_decode(tmp_path,monkeypatch):
    from nightwatch import jobs
    monkeypatch.setattr(jobs,'ROOT',tmp_path/'output'); p=tmp_path/'fixture.avi'
    w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'MJPG'),3,(64,64)); assert w.isOpened()
    for _ in range(5): w.write(np.full((64,64,3),90,np.uint8))
    w.release(); dest=save_upload(p.read_bytes(),'../test.avi'); f,fps,n=inspect_video(dest); assert n==5 and fps==3 and dest.is_relative_to(jobs.ROOT)

def test_real_langchain_replay(tmp_path):
    pytest.importorskip('langchain_core')
    store,_=fixture_run(tmp_path,[(.5,.5)]*544)
    try:
        z=zone_options(registered_runs(store.conn)); f=interpretation_chain(z).invoke(SAMPLE); rows,blocked=investigation_chain(store.conn,'r',z).invoke(f)
        assert not blocked and rows[0]['matched_dwell_sec']==181
    finally: store.close()


def test_drawn_policy_valid(tmp_path):
    from nightwatch.jobs import drawn_policy
    p=drawn_policy('CAM',dict(buffer=[.1,.2,.5,.8],restricted=[.6,.2,.9,.5]))
    assert p['zones'][0]['polygon'][0]==[.1,.2]
    path=tmp_path/'p.json'; path.write_text(json.dumps(p)); assert len(load_policy(path,'CAM'))==2

@pytest.mark.parametrize('boxes',[None,dict(buffer=None,restricted=[.5,.2,.8,.5]),dict(buffer=[.1,.2,.7,.8],restricted=[.5,.2,.8,.5]),dict(buffer=[.1,.2,.101,.8],restricted=[.5,.2,.8,.5]),dict(buffer=[.1,.2,float('nan'),.8],restricted=[.5,.2,.8,.5]),dict(buffer=[-.1,.2,.4,.8],restricted=[.5,.2,.8,.5])])
def test_drawn_policy_rejects(boxes):
    from nightwatch.jobs import drawn_policy
    with pytest.raises(ValueError): drawn_policy('CAM',boxes)

def test_reference_frame(tmp_path):
    from nightwatch.jobs import reference_frame
    p=tmp_path/'fixture.avi'; w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'MJPG'),3,(64,64)); assert w.isOpened()
    for intensity in [20,90,180]: w.write(np.full((64,64,3),intensity,np.uint8))
    w.release(); assert abs(reference_frame(p,1).mean()-90)<3
    with pytest.raises(ValueError): reference_frame(p,3)
    with pytest.raises(ValueError): reference_frame(p,-1)
