import io,json,zipfile
import pytest
from nightwatch.backend import Backend
from nightwatch.analytics import segments,diagnostic_zip,processing_metrics
from test_evidence import fixture_run


def test_verified_analytics_include_public_tracks_and_gaps(tmp_path):
    s,_=fixture_run(tmp_path,[(.1,.5),(.5,.5),(.5,.5),None,(.5,.5),(.5,.5)])
    s.close(); r=Backend(tmp_path).report('r'); a=r['analytics']
    assert a['frames']==6 and a['track_histories']==1 and a['peak_confirmed']==1
    assert a['tracks'][0]['observations']==5 and a['tracks'][0]['missing_between']==1
    assert len(segments(a['tracks'][0]['points']))==2
    assert a['occupancy'][0]['zones']['server_room_buffer']==pytest.approx(2/3)
    assert a['occupancy'][1]['all_tracks']==pytest.approx(2/3)


def test_no_people_and_withheld(tmp_path):
    s,root=fixture_run(tmp_path,[None]*4);s.close();r=Backend(tmp_path).report('r')
    assert r['analytics']['track_histories']==0 and r['analytics']['peak_confirmed']==0
    import sqlite3
    with sqlite3.connect(tmp_path/'events.sqlite') as c:c.execute('DELETE FROM frame_inventory')
    assert 'analytics' not in Backend(tmp_path).report('r')


def test_diagnostic_export_and_timing(tmp_path):
    d=tmp_path/'r';d.mkdir();(d/'run.json').write_text('{"run_id":"r"}')
    (d/'events.jsonl').write_text('');(d/'frame_metrics.csv').write_text('frame,processing_ms\n0,100\n1,200\n')
    r=dict(run_id='r',artifacts={'annotated':str(d/'annotated.mp4')},counts={'frames':2})
    z=zipfile.ZipFile(io.BytesIO(diagnostic_zip(r,tmp_path)))
    assert 'events.jsonl' in z.namelist() and 'observations.csv' in json.loads(z.read('export_manifest.json'))['missing']
    m=processing_metrics(r,tmp_path);assert m['loop_fps']==pytest.approx(20/3) and m['p95_ms']==200
    r['run_id']='wrong'
    with pytest.raises(ValueError):diagnostic_zip(r,tmp_path)
