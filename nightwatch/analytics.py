"""Descriptive analytics over a successfully verified archive snapshot.
No identity inference, no interpolation of missing observations.
"""
from collections import defaultdict
from pathlib import Path
import csv
import io
import json
import math
import statistics
import zipfile
from .security_policy import PolicyZone


# Summarize verified observations and visits, not interpolated movement.
def build_analytics(conn, cfg, visits):
    """Call only after verified_search succeeds, in the same read transaction."""
    rid=cfg['run_id']; fps=float(cfg['fps']); w,h=cfg['frame_size']
    zones=[PolicyZone(z['zone_id'],z['name'],z['polygon'],z['zone_type'],z['asset_type'],z['simulation']) for z in cfg['zones']]
    frames=list(conn.execute('SELECT frame_index, source_sec FROM security_frames WHERE run_id=? ORDER BY frame_index',(rid,)))
    counts={r['frame_index']:{z.zone_id:0 for z in zones} for r in frames}
    people=defaultdict(list); totals=defaultdict(int)
    for r in conn.execute('SELECT frame_index,track_id,bbox,timestamp FROM visual_observations WHERE run_id=? ORDER BY frame_index,track_id',(rid,)):
        n=r['frame_index']; tid=r['track_id']; x1,y1,x2,y2=json.loads(r['bbox'])
        x=(x1+x2)/(2*w); y=((y1+y2)/2 if cfg['anchor']=='center' else y2)/h
        membership=[z.zone_id for z in zones if z.contains((x,y))]
        for zid in membership: counts[n][zid]+=1
        totals[n]+=1
        people[tid].append(dict(frame=n,source_sec=n/fps,x=x,y=y,zones=membership,timestamp=r['timestamp']))
    # Bounded display size; average over actual decoded frames including zero detections.
    bucket_sec=max(1,math.ceil(len(frames)/fps/300))
    buckets=defaultdict(list)
    for f in frames: buckets[int(f['source_sec']//bucket_sec)].append(f['frame_index'])
    occupancy=[]
    for k,ns in sorted(buckets.items()):
        occupancy.append(dict(source_sec=k*bucket_sec,frames=len(ns),all_tracks=sum(totals[n] for n in ns)/len(ns),zones={z.zone_id:sum(counts[n][z.zone_id] for n in ns)/len(ns) for z in zones}))
    tracks=[]
    for tid,points in sorted(people.items()):
        vs=[v for v in visits if v['track_id']==tid]
        tracks.append(dict(track_id=tid,observations=len(points),first_sec=points[0]['source_sec'],last_sec=points[-1]['source_sec'],missing_between=sum(b['frame']-a['frame']-1 for a,b in zip(points,points[1:])),max_visit_sec=max((v['observed_dwell_sec'] for v in vs),default=0),visits=len(vs),points=points))
    zone_stats=[dict(zone_id=z.zone_id,name=z.name,zone_type=z.zone_type,polygon=z.polygon,visits=sum(v['zone_id']==z.zone_id for v in visits),max_dwell_sec=max((v['observed_dwell_sec'] for v in visits if v['zone_id']==z.zone_id),default=0),peak_observed=max((c[z.zone_id] for c in counts.values()),default=0)) for z in zones]
    return dict(fps=fps,frame_size=[w,h],anchor=cfg['anchor'],dwell_threshold_sec=cfg['dwell'],turn_count=cfg['turn_count'],restricted_hours='22:00–05:00',frames=len(frames),track_histories=len(tracks),peak_confirmed=max(totals.values(),default=0),frames_with_confirmed=sum(totals[n]>0 for n in counts),max_dwell_sec=max((v['observed_dwell_sec'] for v in visits),default=0),max_reversals=max((v['matched_reversals'] for v in visits),default=0),zones=zone_stats,tracks=tracks,occupancy=occupancy,occupancy_bucket_sec=bucket_sec)


# Split plotted trajectories at discontinuities rather than drawing unsupported paths.
def segments(points):
    """Split path on ANY missing frame. Never draw a line across a gap."""
    out=[]
    for p in points:
        if not out or p['frame']!=out[-1][-1]['frame']+1: out.append([])
        out[-1].append(p)
    return out


DIAGNOSTICS=('run.json','events.jsonl','visit_observations.csv','observations.csv','frame_metrics.csv','detection_audit.csv','track_links.csv','identity_summary.json')


def diagnostic_directory(report,root):
    """Resolve a matching run's artifacts only, not arbitrary paths from a report."""
    path=report.get('artifacts',{}).get('annotated')
    if not path:return None
    directory=Path(path).resolve().parent; root=Path(root).resolve()
    if not directory.is_relative_to(root):raise ValueError('Artifact directory outside output root')
    manifest=json.loads((directory/'run.json').read_text(encoding='utf-8'))
    if manifest['run_id']!=report['run_id']:raise ValueError('Artifact run ID mismatch')
    return directory


def diagnostic_zip(report,root):
    directory=diagnostic_directory(report,root)
    if directory is None:raise ValueError('No diagnostic directory registered for this report')
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        missing=[]
        for name in DIAGNOSTICS:
            path=directory/name
            if path.is_file() and path.resolve().parent==directory:z.write(path,name)
            else:missing.append(name)
        z.writestr('export_manifest.json',json.dumps(dict(run_id=report['run_id'],missing=missing,notice='Diagnostics are separate from the verified evidence ledger.'),indent=2))
    return out.getvalue()


def processing_metrics(report,root):
    directory=diagnostic_directory(report,root)
    if directory is None:return None
    with (directory/'frame_metrics.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    if len(rows)!=report['counts']['frames'] or any(int(r['frame'])!=i for i,r in enumerate(rows)):raise ValueError('Timing CSV frame inventory mismatch')
    values=sorted(float(r['processing_ms']) for r in rows)
    if not values or any(not math.isfinite(v) or v<0 for v in values) or sum(values)<=0:raise ValueError('Invalid processing durations')
    return dict(frames=len(values),loop_seconds=sum(values)/1000,loop_fps=1000*len(values)/sum(values),median_ms=statistics.median(values),p95_ms=values[max(0,math.ceil(.95*len(values))-1)])
