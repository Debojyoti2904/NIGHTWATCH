import json, shutil, sys, types
from pathlib import Path
import cv2
import numpy as np
import pytest
from nightwatch import jobs, run
from nightwatch.backend import Backend
from nightwatch.prepared_video import prepare, save_raw, digest
from test_evidence import START


def clip(tmp_path):
    p=tmp_path/'source.avi'; w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'MJPG'),5,(426,240));assert w.isOpened()
    for i in range(25):w.write(np.full((240,426,3),80+i,np.uint8))
    w.release();return p

@pytest.mark.parametrize('simulate',[False,True])
def test_prepare_saved_and_reusable(tmp_path,monkeypatch,simulate):
    if not shutil.which('ffmpeg'):pytest.skip('FFmpeg unavailable')
    original=clip(tmp_path);raw=save_raw(original.read_bytes(),'source.avi',tmp_path/'data/raw')
    source_hash=digest(raw);out=tmp_path/'data/degraded';updates=[]
    p=prepare(raw,root=out,fps=3,height=240,simulate=simulate,start_sec=1,end_sec=3,progress=updates.append)
    assert p.parent==out and jobs.inspect_video(p)[2]==6 and digest(raw)==source_hash
    m=json.loads(p.with_suffix('.json').read_text());assert m['settings']['source_start_sec']==1 and m['prepared_sha256']==digest(p)
    assert updates[-1]['stage']=='preparation complete'
    def forbidden(*a,**kw):raise AssertionError('Should reuse instead of running FFmpeg')
    monkeypatch.setattr(jobs,'_run_stage',forbidden)
    assert prepare(raw,root=out,fps=3,height=240,simulate=simulate,start_sec=1,end_sec=3)==p

def test_prepared_analysis_skips_normalization_and_preserves_input(tmp_path,monkeypatch):
    if not shutil.which('ffmpeg'):pytest.skip('FFmpeg unavailable')
    p=prepare(clip(tmp_path),root=tmp_path/'data/degraded',fps=3,height=240,start_sec=1,end_sec=4)
    sha=digest(p); b=Backend(tmp_path/'out');policy=jobs.rectangular_policy('CAM',[1,1,55,90],[60,1,90,90]);stages=[]
    class Stub:
        def __init__(self,*a,**kw):
            self.audit=[];self.gate=types.SimpleNamespace(links=[],tentative=[],routes={1:'test'},next_id=2,next_public_id=2)
            self.stats=dict(global_change=False,recovery_candidates=0,tracker_observations=1,tentative=0,stationary_checks=0,stationary_check_passes=0)
        def update(self,frame,t):return [(1,[100.,70.,120.,120.],.9)],1
    monkeypatch.setitem(sys.modules,'ultralytics',types.SimpleNamespace(YOLO=lambda _:None));monkeypatch.setattr(run,'Perception',Stub)
    real=jobs._run_stage
    def bridge(args,log,stage,total,progress):
        stages.append(stage)
        assert stage!='preprocessing'
        if stage=='tracking':
            assert digest(Path(args[args.index('--source')+1]))==sha
            monkeypatch.setattr(sys,'argv',args[2:]);run.main();jobs._notify(progress,'tracking',total,total);return 0
        return real(args,log,stage,total,progress)
    monkeypatch.setattr(jobs,'_run_stage',bridge);monkeypatch.chdir(tmp_path);(tmp_path/'yolov8n.pt').write_bytes(b'stub')
    r=b.analyse_prepared(p,policy,START.isoformat(),dwell=1)
    assert r['status']=='verified_matches' and r['counts']['frames']==9
    assert r['counts']['events']['Loitering']==1 and r['dwell_threshold_sec']==1
    assert r['recording_start']==START.isoformat() and r['prepared_input']==str(p)
    assert stages==['tracking','playback encoding'] and digest(p)==sha
    with pytest.raises(ValueError,match='unchanged'):b.analyse(p,policy,START.isoformat(),prepared=True,start_sec=1)
