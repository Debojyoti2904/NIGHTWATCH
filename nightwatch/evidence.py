"""Evidence ledger and deterministic replay gate for the security runner.

Only actual detector observations are recorded. Image hashes detect accidental
corruption, not malicious tampering with both the database and files.
"""
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import cv2
import numpy as np
from .security_engine import SecurityEngine
from .security_policy import PolicyZone
from .engine import night

SCHEMA = '''
CREATE TABLE IF NOT EXISTS security_runs (
 run_id TEXT PRIMARY KEY, root TEXT NOT NULL, config TEXT NOT NULL,
 status TEXT NOT NULL DEFAULT 'processing');
CREATE TABLE IF NOT EXISTS security_frames (
 run_id TEXT NOT NULL, frame_index INTEGER NOT NULL, source_sec REAL NOT NULL,
 PRIMARY KEY(run_id,frame_index));
CREATE TABLE IF NOT EXISTS visual_observations (
 run_id TEXT NOT NULL, frame_index INTEGER NOT NULL, track_id INTEGER NOT NULL,
 bbox TEXT NOT NULL, crop_bbox TEXT NOT NULL, confidence REAL NOT NULL,
 timestamp TEXT NOT NULL, crop TEXT NOT NULL, sha256 TEXT NOT NULL,
 PRIMARY KEY(run_id,frame_index,track_id));
CREATE TABLE IF NOT EXISTS frame_inventory (
 run_id TEXT NOT NULL, frame_index INTEGER NOT NULL, observation_count INTEGER NOT NULL,
 PRIMARY KEY(run_id,frame_index));
CREATE TABLE IF NOT EXISTS run_inventory (
 run_id TEXT PRIMARY KEY, frame_count INTEGER NOT NULL, observation_count INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS visual_descriptors (
 run_id TEXT NOT NULL, frame_index INTEGER NOT NULL, track_id INTEGER NOT NULL,
 algorithm TEXT NOT NULL, dimensions INTEGER NOT NULL, vector BLOB,
 PRIMARY KEY(run_id,frame_index,track_id));
CREATE INDEX IF NOT EXISTS visual_track ON visual_observations(run_id,track_id,frame_index);
CREATE INDEX IF NOT EXISTS visits_run_zone ON visits(run_id,zone_id,track_id);
CREATE INDEX IF NOT EXISTS alerts_run_time ON alerts(run_id,timestamp);
'''

class EvidenceError(ValueError): pass

# Write source-frame inventory and detector observations independently of derived events.
class Ledger:
    def __init__(self,conn,root,config):
        self.conn=conn; self.root=Path(root).resolve(); self.config=config
        self.run=config['run_id']; self.root.mkdir(parents=True,exist_ok=True)
        (self.root/'crops').mkdir(exist_ok=True)
        conn.executescript(SCHEMA)
        conn.execute('INSERT INTO security_runs(run_id,root,config,status) VALUES(?,?,?,?)',
                     (self.run,str(self.root),json.dumps(config,allow_nan=False),'processing'))
        conn.commit()
    # Persist actual observed boxes and corresponding visual crops, not extrapolations.
    def record(self,n,t,frame,tracks,clock):
        h,w=frame.shape[:2]
        if [w,h]!=self.config['frame_size']: raise EvidenceError('Frame dimensions changed')
        rows=[]; descriptors=[]; seen=set()
        for tid,box,confidence in tracks:
            tid=int(tid); b=list(map(float,box)); confidence=float(confidence)
            if tid in seen or not _valid_box(b,w,h) or not math.isfinite(confidence) or not 0<=confidence<=1:
                raise EvidenceError('Invalid or duplicate observation')
            seen.add(tid)
            x1,y1,x2,y2=_crop_box(b,w,h)
            if x2<=x1 or y2<=y1: raise EvidenceError('Empty crop')
            ok,encoded=cv2.imencode('.jpg',frame[y1:y2,x1:x2],[cv2.IMWRITE_JPEG_QUALITY,90])
            if not ok: raise EvidenceError('Crop encoding failed')
            data=encoded.tobytes(); rel=f'crops/{n:09d}_{tid}.jpg'
            (self.root/rel).write_bytes(data)
            # Store the same low-dimensional grayscale appearance representation used
            # for local association, derived from the encoded evidence image.
            from .perception import appearance
            crop=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            sig=appearance(crop,[0,0,crop.shape[1],crop.shape[0]])
            descriptors.append((self.run,n,tid,'gray_8x24_l2_v1',192,None if sig is None else np.asarray(sig,dtype='<f4').tobytes()))
            rows.append((self.run,n,tid,json.dumps(b),json.dumps([x1,y1,x2,y2]),confidence,
                         clock(t).isoformat(),rel,hashlib.sha256(data).hexdigest()))
        self.conn.execute('INSERT INTO security_frames VALUES(?,?,?)',(self.run,n,t))
        self.conn.executemany('INSERT INTO visual_observations VALUES(?,?,?,?,?,?,?,?,?)',rows)
        self.conn.executemany('INSERT INTO visual_descriptors VALUES(?,?,?,?,?,?)',descriptors)
        self.conn.execute('INSERT INTO frame_inventory VALUES(?,?,?)',(self.run,n,len(rows)))
    # Seal run inventory with the actual completion status and recorded counts.
    def finish(self,status):
        counts=self.conn.execute('SELECT COUNT(*),COALESCE(SUM(observation_count),0) FROM frame_inventory WHERE run_id=?',(self.run,)).fetchone()
        self.conn.execute('INSERT INTO run_inventory VALUES(?,?,?)',(self.run,*counts))
        self.conn.execute('UPDATE security_runs SET status=? WHERE run_id=?',(status,self.run))


def _valid_box(b,w,h):
    # Detector output must be in original source coordinates. Tolerate tiny clipping error only.
    return len(b)==4 and all(math.isfinite(x) for x in b) and -1e-4<=b[0]<b[2]<=w+1e-4 and -1e-4<=b[1]<b[3]<=h+1e-4

def _crop_box(b,w,h):
    return [max(0,math.floor(b[0])),max(0,math.floor(b[1])),min(w,math.ceil(b[2])),min(h,math.ceil(b[3]))]

def _read_ref(row,root,cfg,t,engine):
    w,h=cfg['frame_size']; b=json.loads(row['bbox']); cb=json.loads(row['crop_bbox'])
    if not _valid_box(b,w,h) or cb!=_crop_box(b,w,h): raise EvidenceError('Invalid evidence bounding box')
    if row['timestamp']!=engine.clock(t).isoformat(): raise EvidenceError('Timestamp mismatch')
    expected=f"crops/{row['frame_index']:09d}_{row['track_id']}.jpg"
    if row['crop']!=expected: raise EvidenceError('Unexpected crop path')
    path=(root/expected).resolve()
    if not path.is_relative_to(root): raise EvidenceError('Crop outside evidence directory')
    try: data=path.read_bytes()
    except OSError as exc: raise EvidenceError(f'Missing crop: {expected}') from exc
    if hashlib.sha256(data).hexdigest()!=row['sha256']: raise EvidenceError(f'Crop hash mismatch: {expected}')
    im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if im is None or im.shape[:2]!=(cb[3]-cb[1],cb[2]-cb[0]): raise EvidenceError('Crop dimensions mismatch')
    c=float(row['confidence'])
    if not math.isfinite(c) or not 0<=c<=1: raise EvidenceError('Invalid confidence')
    anchor=((b[0]+b[2])/(2*w),((b[1]+b[3])/2 if cfg['anchor']=='center' else b[3])/h)
    ref=dict(camera_id=cfg['camera_id'],source=cfg['source'],frame_index=row['frame_index'],source_sec=t,
             timestamp=row['timestamp'],track_id=row['track_id'],bbox_xyxy=cb,detector_bbox_xyxy=b,frame_width=w,frame_height=h,crop_path=str(path),sha256=row['sha256'])
    return (row['track_id'],anchor,c),ref


# Rebuild temporal state from the ledger and verify the archived evidence inventory.
def replay(conn,run_id):
    """Recompute visits and alerts from verified observations, not LLM prose or old summary rows.
    Caller should use a read transaction for a consistent live snapshot.
    """
    row=conn.execute('SELECT * FROM security_runs WHERE run_id=?',(run_id,)).fetchone()
    if row is None: raise EvidenceError('Run predates the evidence ledger')
    if row['status'] not in ('processing','archive_ended','archive_incomplete','frame_limit','stream_ended','operator_stopped'):
        raise EvidenceError('Run failed or was interrupted; findings withheld')
    cfg=json.loads(row['config']); root=Path(row['root']).resolve()
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='frame_inventory'").fetchone():
        raise EvidenceError('Run predates inventory verification; reprocess original recording')
    inventory={r['frame_index']:r['observation_count'] for r in conn.execute('SELECT * FROM frame_inventory WHERE run_id=?',(run_id,))}
    if row['status']!='processing':
        seal=conn.execute('SELECT * FROM run_inventory WHERE run_id=?',(run_id,)).fetchone()
        if seal is None: raise EvidenceError('Missing final inventory; reprocess original recording')
        if seal['frame_count']!=len(inventory) or seal['observation_count']!=sum(inventory.values()): raise EvidenceError('Final inventory disagrees with recorded counts')
    if cfg['run_id']!=run_id: raise EvidenceError('Run metadata mismatch')
    zones=[PolicyZone(z['zone_id'],z['name'],z['polygon'],z['zone_type'],z['asset_type'],z['simulation']) for z in cfg['zones']]
    w,h=cfg['frame_size']; start=datetime.fromisoformat(cfg['start'])
    engine=SecurityEngine(zones,start,fps=cfg['fps'],live=cfg['live'],aspect=h/w,
                          dwell=cfg['dwell'],max_gap=cfg['max_gap'],turn_distance=cfg['turn_distance'],turn_count=cfg['turn_count'])
    refs=defaultdict(list); events=defaultdict(list); visits=[]; count=0
    observations=iter(conn.execute('SELECT * FROM visual_observations WHERE run_id=? ORDER BY frame_index,track_id',(run_id,)))
    current=next(observations,None)
    for f in conn.execute('SELECT * FROM security_frames WHERE run_id=? ORDER BY frame_index',(run_id,)):
        n=f['frame_index']; t=f['source_sec']
        if n!=count or not math.isfinite(t) or t<0 or (not cfg['live'] and abs(t-n/cfg['fps'])>1e-6):
            raise EvidenceError('Invalid or missing frame ledger record')
        if n not in inventory: raise EvidenceError('Missing frame inventory')
        count+=1; tracks=[]
        while current is not None and current['frame_index']==n:
            observation,ref=_read_ref(current,root,cfg,t,engine)
            tracks.append(observation); refs[observation[0]].append(ref)
            current=next(observations,None)
        if len(tracks)!=inventory[n]: raise EvidenceError('Observation inventory mismatch')
        if current is not None and current['frame_index']<n: raise EvidenceError('Orphan observation')
        new,closed=engine.step(t,tracks)
        for e in new: events[e['visit_id']].append(e)
        visits.extend(closed)
    if current is not None: raise EvidenceError('Orphan observation')
    if count!=len(inventory): raise EvidenceError('Frame inventory mismatch')
    if not count: raise EvidenceError('No committed frames to verify')
    if row['status']=='processing': visits.extend(engine.visits.values())
    else: visits.extend(engine.finish())
    return cfg,visits,events,refs,row['status']


# Choose supporting observations for a verified visit and its associated events.
def evidence_for(v,refs,cfg,events):
    track_refs=refs[v.track]
    inside=[r for r in track_refs if v.start-1e-7<=r['source_sec']<=v.last+1e-7]
    if not inside: raise EvidenceError('Visit has no visual evidence')
    preceding=[r for r in track_refs if r['source_sec']<v.start]
    chosen=[inside[0],inside[len(inside)//2],inside[-1]]
    if v.entry_kind=='observed_entry' and preceding: chosen.append(preceding[-1])
    for t in list(v.reversals)+[e['offset_sec'] for e in events]:
        chosen.append(min(inside,key=lambda r:abs(r['source_sec']-t)))
    unique={r['frame_index']:r for r in chosen}
    return [unique[k] for k in sorted(unique)],inside
