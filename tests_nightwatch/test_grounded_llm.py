import json
from pathlib import Path
import numpy as np
import pytest
from nightwatch.backend import Backend
from nightwatch import grounded_llm as llm
from nightwatch.query import SAMPLE
from test_evidence import fixture_run

ZONES=[('asset:server_room','server room')]
GOOD=dict(supported=True,zone='asset:server_room',min_seconds=180,night_only=True,event=None,repeated_only=False)

def test_plan_schema_accepts_and_rejects():
    assert llm.check_plan(GOOD,ZONES)['min_seconds']==180
    for bad in [dict(GOOD,sql='DELETE FROM visits'),dict(GOOD,zone='unknown'),dict(GOOD,min_seconds=float('nan')),dict(GOOD,night_only='true'),dict(GOOD,supported=False),dict(GOOD,event='theft')]:
        with pytest.raises(ValueError): llm.check_plan(bad,ZONES)

def test_local_model_prompt():
    req=llm.model_request(SAMPLE,ZONES)
    assert llm.MODEL=='google/flan-t5-small'
    assert 'UNSUPPORTED' in req and json.dumps(SAMPLE) in req

def test_summary_command():
    assert llm.parse_command('Summarize the security activity in this recording',ZONES)['zone'] is None

def test_rule_only_path(tmp_path):
    s,_=fixture_run(tmp_path,[(.5,.5)]*12);s.close()
    p=llm.plan(Backend(tmp_path),'r',SAMPLE,mode='rules')
    assert p['route']=='rules_only' and p['filters']['min_seconds']==180
    with pytest.raises(ValueError):llm.plan(Backend(tmp_path),'r','Identify this person',mode='rules')

def test_verified_filters_and_render(tmp_path):
    s,root=fixture_run(tmp_path,[(.5,.5)]*544);s.close()
    b=Backend(tmp_path);r=b.search_filters('r',llm.check_plan(GOOD,ZONES))
    assert r['status']=='verified_matches' and '181.000s' in llm.render(r)
    assert '[Camera: CAM_TEST, Time:' in llm.render(r) and 'Crop:' in llm.render(r)
    assert r['counts']['events']['Loitering']==1
    (root/'crops/000000004_1.jpg').unlink()
    r=b.search_filters('r',llm.check_plan(GOOD,ZONES));assert r['status']=='withheld' and 'withheld' in llm.render(r)

def test_short_recording_no_match(tmp_path):
    s,_=fixture_run(tmp_path,[(.5,.5)]*12);s.close()
    r=Backend(tmp_path).search_filters('r',llm.check_plan(GOOD,ZONES))
    assert r['status']=='verified_no_matches' and 'does not prove absence' in llm.render(r)

def test_reject_unapproved():
    with pytest.raises(ValueError,match='approval'): llm.execute(None,{},approved=False)

def test_descriptor_table(tmp_path):
    s,_=fixture_run(tmp_path,[(.5,.5)]*3)
    rows=s.conn.execute('SELECT dimensions,algorithm,vector FROM visual_descriptors').fetchall()
    assert len(rows)==3 and all(r[0]==192 and r[1]=='gray_8x24_l2_v1' and r[2] is None for r in rows)
    s.close()

def test_nonconstant_descriptor(tmp_path):
    from nightwatch.evidence import Ledger
    from nightwatch.store import Store
    from datetime import datetime
    s=Store(tmp_path/'events.sqlite');l=Ledger(s.conn,tmp_path/'r',dict(run_id='r',frame_size=[100,100]))
    frame=np.tile(np.arange(100,dtype=np.uint8)[:,None,None]*2,(1,100,3))
    l.record(0,0,frame,[(1,[20,20,40,60],.9)],lambda t:datetime.now())
    r=s.conn.execute('SELECT vector FROM visual_descriptors').fetchone()[0]
    v=np.frombuffer(r,dtype='<f4');assert v.shape==(192,) and np.linalg.norm(v)==pytest.approx(1)
    s.close()

def test_chain_plan_and_execute(tmp_path,monkeypatch):
    pytest.importorskip('langchain_core')
    s,_=fixture_run(tmp_path,[(.5,.5)]*544);s.close();b=Backend(tmp_path)
    monkeypatch.setattr(llm,'call_local',lambda q,z:GOOD)
    p=llm.plan(b,'r',SAMPLE);assert p['grammar_cross_checked']
    r=llm.execute(b,p,approved=True);assert r['status']=='verified_matches' and '181.000s' in r['answer']
    monkeypatch.setattr(llm,'call_local',lambda q,z:dict(GOOD,min_seconds=3))
    p=llm.plan(b,'r',SAMPLE); assert p['route']=='rules_after_model_disagreement' and p['filters']['min_seconds']==180

def test_generation_adapter_only_accepts_canonical_commands(monkeypatch):
    import torch
    class Tokenizer:
        def __init__(self): self.output='Show loitering alerts'
        def __call__(self,prompt,**kw):
            assert 'Configured zones' in prompt
            return {'input_ids':torch.tensor([[1,2]])}
        def decode(self,tokens,**kw): return self.output
    class Model:
        def generate(self,**kw):
            assert not kw['do_sample'] and kw['max_new_tokens']==100
            assert torch.is_inference_mode_enabled()
            return torch.tensor([[3,4]])
    tok=Tokenizer();monkeypatch.setattr(llm,'load_model',lambda:(tok,Model()))
    assert llm.call_local('Any loitering?',ZONES)['event']=='Loitering'
    tok.output='There are 10 criminals in the video.'
    assert llm.call_local('Who is there?',ZONES)['supported'] is False

def test_backend_prepare_rules(tmp_path):
    s,_=fixture_run(tmp_path,[(.5,.5)]*12);s.close()
    p=Backend(tmp_path).prepare_question('r','Summarize the security activity in this recording',mode='rules')
    assert p['route']=='rules_only' and p['filters']['event'] is None
