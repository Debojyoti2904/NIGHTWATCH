import json, sys, subprocess, types, shutil
from datetime import datetime, timedelta
from pathlib import Path
import cv2
import numpy as np
import pytest
from nightwatch import jobs, run
from nightwatch.backend import Backend
from test_evidence import START

@pytest.mark.parametrize('start,end',[(0,0),(2,1),(-1,2),(0,11),(float('nan'),2)])
def test_invalid_interval(start,end):
    with pytest.raises(ValueError): jobs.validate_interval(10,start,end)

def test_progress_real_subprocess(tmp_path):
    log=tmp_path/'progress.log';log.touch(); updates=[]
    code='import json,time; print("NW_PROGRESS "+json.dumps(dict(frames=1,total=3,rate=2.5)),flush=True); time.sleep(.6); print("NW_PROGRESS "+json.dumps(dict(frames=3,total=3,rate=3.0)),flush=True)'
    assert jobs._run_stage([sys.executable,'-c',code],log,'tracking',3,updates.append)==0
    assert updates[-1]['done']==3 and updates[-1]['total']==3
    assert any(u['done']==1 for u in updates)
    assert 'NW_PROGRESS' in log.read_text()

@pytest.mark.parametrize('simulate',[False,True])
def test_trim_and_timestamp_real_ffmpeg(tmp_path,monkeypatch,simulate):
    if not shutil.which('ffmpeg'):pytest.skip('FFmpeg unavailable')
    p=tmp_path/'source.avi'; w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'MJPG'),3,(426,240));assert w.isOpened()
    for i in range(15):w.write(np.full((240,426,3),80+i*5,np.uint8))
    w.release(); b=Backend(tmp_path/'out'); policy=jobs.rectangular_policy('CAM',[1,1,55,90],[60,1,90,90]); updates=[]
    class Stub:
        def __init__(self,*a,**kw):
            self.audit=[];self.gate=types.SimpleNamespace(links=[],tentative=[],routes={1:'test'},next_id=2,next_public_id=2)
            self.stats=dict(global_change=False,recovery_candidates=0,tracker_observations=1,tentative=0,stationary_checks=0,stationary_check_passes=0)
        def update(self,frame,t):return [(1,[100.,70.,120.,120.],.9)],1
    monkeypatch.setitem(sys.modules,'ultralytics',types.SimpleNamespace(YOLO=lambda _:None));monkeypatch.setattr(run,'Perception',Stub)
    actual=jobs._run_stage
    def bridge(args,log,stage,total,progress):
        if stage=='tracking':
            monkeypatch.setattr(sys,'argv',args[2:]);run.main();jobs._notify(progress,'tracking',total,total);return 0
        return actual(args,log,stage,total,progress)
    monkeypatch.setattr(jobs,'_run_stage',bridge);monkeypatch.chdir(tmp_path);(tmp_path/'yolov8n.pt').write_bytes(b'test stub')
    r=b.analyse(p,policy,START.isoformat(),start_sec=1,end_sec=3,simulate=simulate,progress=updates.append)
    assert r['status']=='verified_matches' and r['counts']['frames']==6
    assert r['source_interval_sec']==[1,3]
    assert datetime.fromisoformat(r['recording_start'])==START+timedelta(seconds=1)
    assert r['artifacts']['normalized_frames']==6
    assert {'copying input','preprocessing','tracking','playback encoding','verifying evidence','complete'}<={u['stage'] for u in updates}
    assert jobs.inspect_video(p)[2]==15
