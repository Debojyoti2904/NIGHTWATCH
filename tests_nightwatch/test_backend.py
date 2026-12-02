from pathlib import Path
import json
import sqlite3
import cv2
import numpy as np
import pytest
from nightwatch.backend import Backend
from nightwatch import jobs
from test_evidence import fixture_run, START
from nightwatch.query import SAMPLE


def video(tmp_path):
    p=tmp_path/'test.avi'
    w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'MJPG'),3,(426,240))
    assert w.isOpened()
    for i in range(3): w.write(np.full((240,426,3),90,np.uint8))
    w.release(); return p


def test_inspect(tmp_path):
    b=Backend(tmp_path/'output'); m=b.inspect(video(tmp_path))
    assert (m['width'],m['height'],m['fps'],m['frames'],m['nominal_duration_sec'])==(426,240,3,3,1)


def test_no_matches_distinct_from_failed(tmp_path):
    s,_=fixture_run(tmp_path,[None]*5); s.close()
    b=Backend(tmp_path)
    r=b.report('r'); assert r['status']=='verified_no_matches' and r['counts']['matching_visits']==0 and r['counts']['frames']==5
    with sqlite3.connect(b.db) as conn: conn.execute('DELETE FROM frame_inventory')
    r=b.report('r'); assert r['status']=='withheld' and r['counts'] is None and not r['results']


@pytest.mark.parametrize('state',['processing','archive_incomplete','frame_limit','operator_stopped','interrupted','failed','stream_ended'])
def test_incomplete_withheld(tmp_path,state):
    s,_=fixture_run(tmp_path,[(.5,.5)]*8,dwell=1)
    s.conn.execute('UPDATE security_runs SET status=?',(state,));s.commit();s.close()
    r=Backend(tmp_path).report('r'); assert r['status']=='withheld' and r['counts'] is None


def test_verified_report_and_crop_corruption(tmp_path):
    s,root=fixture_run(tmp_path,[(.5,.5)]*544); s.close()
    b=Backend(tmp_path); r=b.report('r')
    assert r['counts']['events']['Loitering']==1 and r['counts']['observations']==544
    assert r['results'][0]['observed_dwell_sec']==181
    assert 'observation_history' not in r['results'][0]
    assert len(b.report('r',full=True)['results'][0]['observation_history'])==544
    (root/'crops/000000004_1.jpg').unlink()
    assert b.report('r')['status']=='withheld'


def test_unknown_run(tmp_path):
    s,_=fixture_run(tmp_path,[None]*5); s.close()
    with pytest.raises(ValueError,match='Unknown'): Backend(tmp_path).report('not-a-run')


def test_no_source_upsampling(tmp_path):
    p=video(tmp_path); b=Backend(tmp_path/'output'); policy=jobs.rectangular_policy('CAM',[1,1,40,80],[60,1,80,80])
    with pytest.raises(ValueError,match='Target FPS'): b.analyse(p,policy,START.isoformat(),fps=5)
    with pytest.raises(ValueError,match='Target height'): b.analyse(p,policy,START.isoformat(),height=480)
    with pytest.raises(ValueError,match='UTC offset'): b.analyse(p,policy,'2026-12-01T23:00:00')
    assert not b.root.exists()


def test_job_isolated_and_verified(tmp_path,monkeypatch):
    p=video(tmp_path); b=Backend(tmp_path/'output'); policy=jobs.rectangular_policy('CAM',[1,1,40,80],[60,1,80,80]); original=p.read_bytes()
    def fake_job(source,policy,start,*args,root,anchor):
        assert source.is_relative_to(root) and source.read_bytes()==original and anchor=='foot'
        s,_=fixture_run(root,[None]*3);s.close()
        return dict(run_id='r',db=str(root/'events.sqlite'))
    monkeypatch.setattr(jobs,'run_job',fake_job)
    r=b.analyse(p,policy,START.isoformat()); assert r['status']=='verified_no_matches' and p.read_bytes()==original
    task=b.root/'backend_jobs'/r['job_id']
    assert json.loads((task/'status.json').read_text())['state']=='verified'
    assert json.loads((task/'report.json').read_text())['run_id']=='r'


def test_failed_job_not_reported(tmp_path,monkeypatch):
    p=video(tmp_path); b=Backend(tmp_path/'output'); policy=jobs.rectangular_policy('CAM',[1,1,40,80],[60,1,80,80])
    def fail(*a,**kw): raise RuntimeError('decoder failed')
    monkeypatch.setattr(jobs,'run_job',fail)
    with pytest.raises(RuntimeError,match='decoder failed'): b.analyse(p,policy,START.isoformat())
    task=next((b.root/'backend_jobs').iterdir())
    assert json.loads((task/'status.json').read_text())['state']=='failed'
    assert not (task/'report.json').exists() and b.runs()==[]


def test_langchain_exact_query(tmp_path):
    pytest.importorskip('langchain_core')
    s,_=fixture_run(tmp_path,[(.5,.5)]*544);s.close()
    b=Backend(tmp_path); r=b.ask('r',SAMPLE)
    assert r['status']=='verified_matches' and r['results'][0]['matched_dwell_sec']==181
    with pytest.raises(ValueError): b.ask('r','Invent an event')


def test_archive_pipeline_with_real_ffmpeg_stub_perception(tmp_path,monkeypatch):
    """Actual normalization, decode, ledger, report and browser encoding; no neural inference."""
    import subprocess, shutil, sys, types
    from nightwatch import run
    if not shutil.which('ffmpeg'): pytest.skip('FFmpeg unavailable')
    p=video(tmp_path); b=Backend(tmp_path/'output'); policy=jobs.rectangular_policy('CAM',[1,1,55,90],[60,1,90,90])
    class Stub:
        def __init__(self,*args,**kw):
            self.audit=[]; self.gate=types.SimpleNamespace(links=[],tentative=[],routes={1:'test'},next_id=2,next_public_id=2)
            self.stats=dict(global_change=False,recovery_candidates=0,tracker_observations=1,tentative=0,stationary_checks=0,stationary_check_passes=0)
        def update(self,frame,t): return [(1,[100.,70.,120.,120.],.9)],1
    monkeypatch.setitem(sys.modules,'ultralytics',types.SimpleNamespace(YOLO=lambda _:None))
    monkeypatch.setattr(run,'Perception',Stub)
    real_run=subprocess.run
    def bridge(args,**kw):
        if args[1:3]==['-m','nightwatch.run']:
            monkeypatch.setattr(sys,'argv',args[2:]); run.main(); return subprocess.CompletedProcess(args,0)
        return real_run(args,**kw)
    monkeypatch.setattr(jobs.subprocess,'run',bridge)
    monkeypatch.chdir(tmp_path); (tmp_path/'yolov8n.pt').write_bytes(b'test stub only')
    r=b.analyse(p,policy,START.isoformat()); assert r['status']=='verified_matches'
    assert r['counts']['frames']==3 and r['counts']['observations']==3
    assert r['counts']['events']=={'Loitering':0,'Backtracking':0,'After-Hours Entry':0}
    assert Path(r['artifacts']['annotated']).is_file() and Path(r['artifacts']['preview']).is_file()
