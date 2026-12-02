import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from .engine import Engine as BaselineEngine, Zone
from .perception import Perception

class Engine(BaselineEngine):
    def emit(self, v, kind, t, reason):
        if kind == "After-Hours Entry" and v.entry_kind != "observed_entry":
            return
        super().emit(v, kind, t, reason)
from .preprocess import NightEnhancer
from .store import Store


def load_zones(path, width, height):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    zones = []
    for z in data['zones']:
        p = z['polygon']
        if max(max(x) for x in p) > 1:
            p = [[x/width,y/height] for x,y in p]
        if len(p)<3 or any(not 0<=v<=1 for point in p for v in point):
            raise ValueError(f'Invalid polygon for {z["zone_id"]}; use normalized points or matching video dimensions.')
        zones.append(Zone(z['zone_id'], z['name'], p))
    if not zones: raise ValueError('Configure at least one monitored zone.')
    return zones


def draw(frame, zones, tracks, engine, t, metrics):
    h,w=frame.shape[:2]
    out=frame.copy()
    for zone in zones:
        points=np.array([(int(x*w),int(y*h)) for x,y in zone.polygon],np.int32)
        cv2.polylines(out,[points],True,(0,210,255),1,cv2.LINE_AA)
    for tid, xyxy, conf in tracks:
        x1,y1,x2,y2=map(int,xyxy)
        v=max((v for v in engine.visits.values() if v.track==tid),key=lambda x:x.dwell,default=None)
        color=(0,100,255) if v and v.flags.intersection({'Loitering','Backtracking'}) else (60,220,80)
        if v:
            pts=np.array([(int(x*w),int(y*h)) for x,y in v.trajectory],np.int32)
            if len(pts)>1: cv2.polylines(out,[pts],False,color,1,cv2.LINE_AA)
        cv2.rectangle(out,(x1,y1),(x2,y2),color,1)
        label=f'#{tid}'
        tw,th=cv2.getTextSize(label,0,.4,1)[0]
        x=max(0,min(x1,w-tw-5)); y=max(th+4,min(h-3,y1-3))
        cv2.rectangle(out,(x,y-th-3),(min(w-1,x+tw+4),y+3),(20,20,20),-1)
        cv2.putText(out,label,(x+2,y),0,.4,color,1,cv2.LINE_AA)
    # Place header outside the evidence frame so no source pixels are hidden.
    header=np.full((42,w,3),22,np.uint8)
    cv2.putText(header,f'NIGHTWATCH | {engine.clock(t).strftime("%Y-%m-%d %H:%M:%S")}',(5,15),0,.39,(240,240,240),1,cv2.LINE_AA)
    cv2.putText(header,f'Tracks {len(tracks)} | glare pixels {metrics["saturated_pct"]:.1f}%',(5,33),0,.4,(0,210,255),1,cv2.LINE_AA)
    return np.vstack([header,out])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True,help='File, webcam index, or RTSP URL')
    p.add_argument('--live',action='store_true')
    p.add_argument('--start',help='Archive recording start, ISO 8601 with UTC offset')
    p.add_argument('--zones',default='nightwatch/zones.json')
    p.add_argument('--weights',default='yolov8n.pt')
    p.add_argument('--device',default='cpu')
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--conf',type=float,default=.15)
    p.add_argument('--camera-id',default='CAM_01')
    p.add_argument('--single-pass',action='store_true',help='Disable multiview inference and use raw full frame')
    p.add_argument('--anchor',choices=['center','foot'],default='center',help='Zone anchor: center for overhead, foot for upright views')
    p.add_argument('--dwell',type=float,default=180.)
    p.add_argument('--turn-count',type=int,default=3)
    p.add_argument('--turn-distance',type=float,default=.025)
    p.add_argument('--max-gap',type=float,default=3.0)
    
    p.add_argument('--preview',action='store_true')
    p.add_argument('--motion-only',action='store_true',help='Disable stationary corroboration route for comparison')
    p.add_argument('--no-rescue',action='store_true',help='Disable overlapping tile inference')
    p.add_argument('--db',default='nightwatch_output/events.sqlite')
    p.add_argument('--output',default='nightwatch_output')
    p.add_argument('--max-frames',type=int,default=0)
    a=p.parse_args()
    if not 0 < a.conf < 1: p.error('--conf must be between 0 and 1')
    if not a.live and not a.start: p.error('--start is required for archived recordings')
    if a.dwell<=0 or a.turn_count<1 or a.max_gap<=0 or a.turn_distance<=0: p.error('Thresholds must be positive')
    start=datetime.fromisoformat(a.start) if a.start else datetime.now().astimezone()
    if start.tzinfo is None: p.error('--start needs a timezone offset, e.g. 2026-12-01T23:00:00+05:30')
    from ultralytics import YOLO
    model=YOLO(a.weights)
    source=int(a.source) if a.live and a.source.isdigit() else a.source
    cap=cv2.VideoCapture(source)
    if not cap.isOpened(): raise RuntimeError('Cannot open source')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not 0<fps<300:
        if not a.live: raise RuntimeError('Unknown archive FPS; normalize with FFmpeg first')
        fps=5.
    run_id=uuid4().hex[:12]
    output=Path(a.output)/run_id; output.mkdir(parents=True)
    store=Store(a.db)
    enhancer=NightEnhancer(); engine=None; writer=None; perception=None
    n=0; wall=time.perf_counter(); live_origin=None; last_flush=-1; evidence={}
    perf= open(output/'frame_metrics.csv','w',newline='',encoding='utf-8')
    log=csv.writer(perf); log.writerow(['frame','source_sec','persons','saturated_pct','processing_ms','raw_detections','recovery_candidates','tracker_observations','tentative','global_change','stationary_checks','stationary_check_passes'])
    obs_file=open(output/'observations.csv','w',newline='',encoding='utf-8')
    obs_log=csv.writer(obs_file); obs_log.writerow(['frame','source_sec','state','track_id','x1','y1','x2','y2','confidence','reason'])
    link_file=open(output/'track_links.csv','w',newline='',encoding='utf-8')
    link_log=csv.writer(link_file); link_log.writerow(['source_sec','stable_id','previous_id','current_id','gap_sec','iou','appearance_similarity'])
    audit_file=open(output/'detection_audit.csv','w',newline='',encoding='utf-8')
    audit_log=csv.writer(audit_file); audit_log.writerow(['frame','source_sec','detection_index','x1','y1','x2','y2','confidence','angle','origin','association_id','stable_id','status','crop_confidence'])
    # Do not save RTSP credentials in the DB.
    source_label='live_camera' if a.live else str(Path(a.source).name)
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            tic=time.perf_counter()
            h,w=frame.shape[:2]
            if engine is not None and (h,w)!=frame_shape: raise RuntimeError('Source resolution changed; restart with matching camera configuration')
            if engine is None:
                frame_shape=(h,w)
                if a.live:
                    live_origin=tic
                    if not a.start: start=datetime.now().astimezone()
                zones=load_zones(a.zones,w,h)
                perception=Perception(model,fps,a.device,a.conf,a.imgsz,rotated=not a.single_pass,rescue=not a.no_rescue,stationary=not a.motion_only,gap=a.max_gap)
                engine=Engine(zones,start,dwell=a.dwell,turn_count=a.turn_count,turn_distance=a.turn_distance,max_gap=a.max_gap)
                writer=cv2.VideoWriter(str(output/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h+42))
                if not writer.isOpened(): raise RuntimeError('Unable to open video writer')
                (output/'run.json').write_text(json.dumps({'run_id':run_id,'source':source_label,'fps':fps,'start':start.isoformat(),'enhanced':not a.single_pass,'camera_id':a.camera_id,'anchor':a.anchor,'dwell':a.dwell,'turn_count':a.turn_count,'weights':a.weights,'tracker':'unified_v16','association_gap':a.max_gap,'conf':a.conf,'imgsz':a.imgsz,'regional_rescue':not a.no_rescue,'stationary_route':not a.motion_only,'perception':'raw_single' if a.single_pass else 'upright_multiview_tiles'},indent=2))
            t=(tic-live_origin) if a.live else n/fps
            # Archive assumes constant-frame-rate source; FFmpeg simulator guarantees it.
            _,metrics=enhancer.apply(frame,enabled=False)
            tracks,raw_count=perception.update(frame,t)
            for row in perception.audit: audit_log.writerow([n,round(t,4),*row])
            for link in perception.gate.links:
                link_log.writerow(link); print("Short-gap association:",link,flush=True)
            observations=[(tid,((b[0]+b[2])/(2*w), ((b[1]+b[3])/2 if a.anchor=='center' else b[3])/h),c) for tid,b,c in tracks]
            events,closed=engine.step(t,observations)
            out=draw(frame,zones,tracks,engine,t,metrics)
            # Candidate boxes remain visibly distinct and never enter the event engine.
            for b,c,reason in perception.gate.tentative:
                x1,y1,x2,y2=map(int,b)
                cv2.rectangle(out,(x1,y1+42),(x2,y2+42),(0,180,255),1)
            info=f'Confirmed {len(tracks)} | pending {len(perception.gate.tentative)}'
            if perception.stats['global_change']: info='Lighting change | observations withheld'
            cv2.rectangle(out,(0,19),(w,41),(22,22,22),-1)
            cv2.putText(out,info,(5,33),0,.37,(0,210,255),1,cv2.LINE_AA)
            for e in events:
                snap=output/(e['event_id']+'.jpg')
                if not cv2.imwrite(str(snap),out): raise RuntimeError('Evidence write failed')
                evidence[e['visit_id']]=str(snap.resolve())
                matched=next(((b,c) for tid,b,c in tracks if tid==e['track_id']),None)
                if matched:
                    b,c=matched
                    x1,y1=max(0,int(np.floor(b[0]))),max(0,int(np.floor(b[1])))
                    x2,y2=min(w,int(np.ceil(b[2]))),min(h,int(np.ceil(b[3])))
                    if x2>x1 and y2>y1:
                        crop=output/(e['event_id']+'_crop.jpg')
                        if not cv2.imwrite(str(crop),frame[y1:y2,x1:x2]): raise RuntimeError('Crop write failed')
                        meta=dict(event_id=e['event_id'],camera_id=a.camera_id,source=source_label,
                                  timestamp=e['timestamp'],frame_index=n,bbox_xyxy=[x1,y1,x2,y2],
                                  frame_width=w,frame_height=h,crop=crop.name,confidence=c)
                        (output/(e['event_id']+'_evidence.json')).write_text(json.dumps(meta,indent=2),encoding='utf-8')
                store.alert(e,run_id,evidence[e['visit_id']]); print(json.dumps(e),flush=True)
            for v in closed: store.visit(v,engine,run_id,source_label,evidence.get(v.visit_id))
            if events or closed or t-last_flush>=1:
                for v in engine.visits.values(): store.visit(v,engine,run_id,source_label,evidence.get(v.visit_id))
                store.commit(); last_flush=t
            writer.write(out)
            for tid,b,c in tracks: obs_log.writerow([n,round(t,4),'corroborated',tid,*[round(x,2) for x in b],round(c,4),perception.gate.routes.get(tid,'current detector observation')])
            for b,c,reason in perception.gate.tentative: obs_log.writerow([n,round(t,4),'unconfirmed','',*[round(x,2) for x in b],round(c,4),reason])
            log.writerow([n,round(t,4),len(tracks),round(metrics['saturated_pct'],3),round((time.perf_counter()-tic)*1000,2),raw_count,perception.stats['recovery_candidates'],perception.stats['tracker_observations'],perception.stats['tentative'],perception.stats['global_change'],perception.stats['stationary_checks'],perception.stats['stationary_check_passes']])
            n+=1
            if a.preview:
                cv2.imshow('Nightwatch - Q to stop',out)
                if cv2.waitKey(1)&255==ord('q'): break
            if a.max_frames and n>=a.max_frames: break
    except KeyboardInterrupt:
        print('Stopped by operator')
    finally:
        if engine:
            for v in engine.finish(): store.visit(v,engine,run_id,source_label,evidence.get(v.visit_id))
        store.commit(); store.close(); cap.release(); perf.close(); obs_file.close(); link_file.close(); audit_file.close()
        if perception is not None:
            internal=perception.gate.next_id-1
            confirmed=perception.gate.next_public_id-1
            (output/'identity_summary.json').write_text(json.dumps({
                'internal_ids_allocated':internal,
                'public_ids_allocated':confirmed,
                'internal_ids_never_confirmed':internal-confirmed,
                'frames_processed':n,
                'note':'Public IDs are session-local confirmed track histories, not distinct physical people.'
            },indent=2),encoding='utf-8')
        if writer: writer.release()
        if a.preview: cv2.destroyAllWindows()
    print(f'Run {run_id} | frames={n} | processing FPS={n/max(time.perf_counter()-wall,.001):.2f} | {output}')
    if not n: raise RuntimeError('No frames processed')

if __name__=='__main__': main()
