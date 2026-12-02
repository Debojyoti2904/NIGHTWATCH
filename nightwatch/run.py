import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from .security_engine import SecurityEngine as Engine
from .security_policy import load_policy
from .perception import Perception
from .preprocess import NightEnhancer
from .store import Store
from .evidence import Ledger
from .presentation import track_annotation, PENDING_BGR


# Try to keep multiline labels legible without changing detector coordinates.
def draw_label(out, box, lines, color, occupied):
    """Fit readable multiline labels into the frame; prefer free space by the box."""
    h,w=out.shape[:2]; x1,y1,x2,y2=box
    scale=.40
    while scale>.20 and max(cv2.getTextSize(line,0,scale,1)[0][0] for line in lines)+8>w:
        scale-=.05
    widths=[cv2.getTextSize(line,0,scale,1)[0][0] for line in lines]
    th,baseline=cv2.getTextSize('Ag',0,scale,1)[0][1],cv2.getTextSize('Ag',0,scale,1)[1]
    step=th+baseline+3; bw=min(w,max(widths)+8); bh=min(h,step*len(lines)+4)
    def clamp(x,y):
        x=max(0,min(w-bw,x)); y=max(0,min(h-bh,y)); return (x,y,x+bw,y+bh)
    def overlap(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    candidates=[clamp(x1,y1-bh-3),clamp(x1,y2+3),clamp(x2+3,y1),clamp(x1-bw-3,y1)]
    rect=min(candidates,key=lambda r:sum(overlap(r,b) for b in occupied))
    x,y,X,Y=rect; occupied.append(rect)
    cv2.rectangle(out,(x,y),(X-1,Y-1),(18,18,18),-1)
    cv2.line(out,(x,y),(x,Y-1),color,2)
    for i,line in enumerate(lines):
        cv2.putText(out,line,(x+4,y+th+2+i*step),0,scale,(245,245,245),1,cv2.LINE_AA)


# Render policy state after analysis; annotation never supplies evidence to the engine.
def draw(frame, zones, tracks, engine, t, metrics):
    h,w=frame.shape[:2]
    out=frame.copy()
    for zone in zones:
        points=np.array([(int(x*w),int(y*h)) for x,y in zone.polygon],np.int32)
        zone_color=(0,70,240) if zone.zone_type=='restricted' else (0,210,255)
        cv2.polylines(out,[points],True,zone_color,1,cv2.LINE_AA)
        label=('SIM ' if zone.simulation else '')+zone.zone_type.upper()
        x,y=points[0]; cv2.putText(out,label,(max(1,min(int(x),w-110)),max(12,int(y)-3)),0,.34,zone_color,1,cv2.LINE_AA)
    # Draw all boxes before text.
    annotations=[]
    occupied=[tuple(map(int,b)) for _,b,_ in tracks]
    for tid, xyxy, conf in tracks:
        x1,y1,x2,y2=map(int,xyxy)
        v,color,lines=track_annotation(engine,tid,t)
        if v:
            pts=np.array([(int(x*w),int(y*h)) for x,y in v.trajectory],np.int32)
            if len(pts)>1: cv2.polylines(out,[pts],False,color,1,cv2.LINE_AA)
        cv2.rectangle(out,(x1,y1),(x2,y2),color,2 if v and v.flags else 1)
        annotations.append((0 if v and v.flags else 1 if v else 2,(x1,y1,x2,y2),lines,color))
    # Lower-priority labels are placed first so alert labels remain on top if crowded.
    for _,box,lines,color in sorted(annotations,key=lambda a:-a[0]):
        draw_label(out,box,lines,color,occupied)
    # Place header outside the evidence frame so no source pixels are hidden.
    header=np.full((42,w,3),22,np.uint8)
    cv2.putText(header,f'NIGHTWATCH | {engine.clock(t).strftime("%Y-%m-%d %H:%M:%S")}',(5,15),0,.39,(240,240,240),1,cv2.LINE_AA)
    cv2.putText(header,f'Tracks {len(tracks)} | glare pixels {metrics["saturated_pct"]:.1f}%',(5,33),0,.4,(0,210,255),1,cv2.LINE_AA)
    return np.vstack([header,out])


# Archive runner entry point. Legacy live capture flags are outside the supported UI workflow.
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True,help='File, webcam index, or RTSP URL')
    p.add_argument('--live',action='store_true')
    p.add_argument('--start',help='Archive recording start, ISO 8601 with UTC offset')
    p.add_argument('--zones',required=True,help='Camera-specific policy JSON')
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
    print("Loading YOLO model",flush=True)
    model=YOLO(a.weights)
    source=int(a.source) if a.live and a.source.isdigit() else a.source
    cap=cv2.VideoCapture(source)
    if not cap.isOpened(): raise RuntimeError('Cannot open source')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not 0<fps<300:
        if not a.live: raise RuntimeError('Unknown archive FPS; normalize with FFmpeg first')
        fps=5.
    expected_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if not a.live else 0
    run_id=uuid4().hex[:12]
    output=Path(a.output)/run_id; output.mkdir(parents=True)
    store=Store(a.db)
    enhancer=NightEnhancer(); engine=None; writer=None; perception=None
    last_progress=0.0
    n=0; wall=time.perf_counter(); live_origin=None; last_flush=-1; evidence={}; ledger=None; status="interrupted"
    perf= open(output/'frame_metrics.csv','w',newline='',encoding='utf-8')
    log=csv.writer(perf); log.writerow(['frame','source_sec','persons','saturated_pct','processing_ms','raw_detections','recovery_candidates','tracker_observations','tentative','global_change','stationary_checks','stationary_check_passes'])
    obs_file=open(output/'observations.csv','w',newline='',encoding='utf-8')
    obs_log=csv.writer(obs_file); obs_log.writerow(['frame','source_sec','state','track_id','x1','y1','x2','y2','confidence','reason'])
    link_file=open(output/'track_links.csv','w',newline='',encoding='utf-8')
    link_log=csv.writer(link_file); link_log.writerow(['source_sec','stable_id','previous_id','current_id','gap_sec','iou','appearance_similarity'])
    audit_file=open(output/'detection_audit.csv','w',newline='',encoding='utf-8')
    audit_log=csv.writer(audit_file); audit_log.writerow(['frame','source_sec','detection_index','x1','y1','x2','y2','confidence','angle','origin','association_id','stable_id','status','crop_confidence'])
    visit_file=open(output/'visit_observations.csv','w',newline='',encoding='utf-8')
    visit_log=csv.writer(visit_file); visit_log.writerow(['frame','source_sec','visit_id','track_id','zone_id','supported_dwell_sec','uncertain_sec','reversals'])
    event_file=open(output/'events.jsonl','w',encoding='utf-8')
    # Do not save RTSP credentials in the DB.
    source_label='live_camera' if a.live else str(Path(a.source).name)
    try:
        while True:
            ok,frame=cap.read()
            if not ok:
                status="stream_ended" if a.live else ("archive_incomplete" if expected_frames>0 and n<expected_frames else "archive_ended")
                break
            tic=time.perf_counter()
            h,w=frame.shape[:2]
            if engine is not None and (h,w)!=frame_shape: raise RuntimeError('Source resolution changed; restart with matching camera configuration')
            if engine is None:
                frame_shape=(h,w)
                if a.live:
                    live_origin=tic
                    if not a.start: start=datetime.now().astimezone()
                zones=load_policy(a.zones,a.camera_id)
                perception=Perception(model,fps,a.device,a.conf,a.imgsz,rotated=not a.single_pass,rescue=not a.no_rescue,stationary=not a.motion_only,gap=a.max_gap)
                engine=Engine(zones,start,fps=fps,live=a.live,aspect=h/w,dwell=a.dwell,turn_count=a.turn_count,turn_distance=a.turn_distance,max_gap=a.max_gap)
                ledger=Ledger(store.conn,output,dict(run_id=run_id,source=source_label,camera_id=a.camera_id,
                    fps=fps,start=start.isoformat(),live=a.live,frame_size=[w,h],anchor=a.anchor,
                    dwell=a.dwell,max_gap=a.max_gap,turn_distance=a.turn_distance,turn_count=a.turn_count,
                    zones=[dict(zone_id=z.zone_id,name=z.name,polygon=z.polygon,zone_type=z.zone_type,
                                asset_type=z.asset_type,simulation=z.simulation) for z in zones]))
                writer=cv2.VideoWriter(str(output/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h+42))
                if not writer.isOpened(): raise RuntimeError('Unable to open video writer')
                (output/'run.json').write_text(json.dumps({'run_id':run_id,'source':source_label,'fps':fps,'start':start.isoformat(),'enhanced':not a.single_pass,'camera_id':a.camera_id,'anchor':a.anchor,'dwell':a.dwell,'turn_count':a.turn_count,'weights':a.weights,'tracker':'unified_v16','security_engine':'v21','policy':json.loads(Path(a.zones).read_text(encoding='utf-8')),'association_gap':a.max_gap,'conf':a.conf,'imgsz':a.imgsz,'regional_rescue':not a.no_rescue,'stationary_route':not a.motion_only,'perception':'raw_single' if a.single_pass else 'upright_multiview_tiles'},indent=2))
            t=(tic-live_origin) if a.live else n/fps
            # Archive assumes constant-frame-rate source; FFmpeg simulator guarantees it.
            _,metrics=enhancer.apply(frame,enabled=False)
            tracks,raw_count=perception.update(frame,t)
            for row in perception.audit: audit_log.writerow([n,round(t,4),*row])
            for link in perception.gate.links:
                link_log.writerow(link); print("Short-gap association:",link,flush=True)
            # Use the selected anchor in normalized image coordinates; only confirmed tracks reach policy logic.
            observations=[(tid,((b[0]+b[2])/(2*w), ((b[1]+b[3])/2 if a.anchor=='center' else b[3])/h),c) for tid,b,c in tracks]
            # Persist the actual observations before evaluating temporal events.
            ledger.record(n,t,frame,tracks,engine.clock)
            events,closed=engine.step(t,observations)
            for row in engine.visit_log: visit_log.writerow([n,round(t,4),*row])
            out=draw(frame,zones,tracks,engine,t,metrics)
            # Candidate boxes remain visibly distinct and never enter the event engine.
            for b,c,reason in perception.gate.tentative:
                x1,y1,x2,y2=map(int,b)
                cv2.rectangle(out,(x1,y1+42),(x2,y2+42),PENDING_BGR,1)
                cv2.putText(out,'?',(max(0,x1),max(51,y1+39)),0,.35,PENDING_BGR,1,cv2.LINE_AA)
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
                                  zone_id=e['zone_id'],track_id=e['track_id'],visit_id=e['visit_id'],event=e['event'],simulation=e['simulation'],zone_type=e['zone_type'],
                                  frame_width=w,frame_height=h,crop=crop.name,confidence=c)
                        (output/(e['event_id']+'_evidence.json')).write_text(json.dumps(meta,indent=2),encoding='utf-8')
                store.alert(e,run_id,evidence[e['visit_id']]); event_file.write(json.dumps(dict(e,camera_id=a.camera_id,source=source_label,frame_index=n))+'\n'); event_file.flush(); print(json.dumps(e),flush=True)
            for v in closed: store.visit(v,engine,run_id,source_label,evidence.get(v.visit_id))
            if events or closed or t-last_flush>=1:
                for v in engine.visits.values(): store.visit(v,engine,run_id,source_label,evidence.get(v.visit_id))
                store.commit(); last_flush=t
            writer.write(out)
            for tid,b,c in tracks: obs_log.writerow([n,round(t,4),'corroborated',tid,*[round(x,2) for x in b],round(c,4),perception.gate.routes.get(tid,'current detector observation')])
            for b,c,reason in perception.gate.tentative: obs_log.writerow([n,round(t,4),'unconfirmed','',*[round(x,2) for x in b],round(c,4),reason])
            log.writerow([n,round(t,4),len(tracks),round(metrics['saturated_pct'],3),round((time.perf_counter()-tic)*1000,2),raw_count,perception.stats['recovery_candidates'],perception.stats['tracker_observations'],perception.stats['tentative'],perception.stats['global_change'],perception.stats['stationary_checks'],perception.stats['stationary_check_passes']])
            n+=1
            now=time.perf_counter()
            if n==1 or now-last_progress>=1 or n==expected_frames:
                perf.flush()
                print('NW_PROGRESS '+json.dumps(dict(frames=n,total=expected_frames,rate=n/max(now-wall,.001))),flush=True)
                last_progress=now
            if a.preview:
                cv2.imshow('Nightwatch - Q to stop',out)
                if cv2.waitKey(1)&255==ord('q'):
                    status='operator_stopped'
                    break
            if a.max_frames and n>=a.max_frames:
                status='frame_limit'
                break
    except KeyboardInterrupt:
        status='interrupted'
        print('Stopped by operator; incomplete transaction withheld')
    except Exception:
        status='failed'
        raise
    finally:
        if status in ('failed','interrupted'):
            store.conn.rollback()
            if ledger: ledger.finish(status)
        else:
            if engine:
                for v in engine.finish(): store.visit(v,engine,run_id,source_label,evidence.get(v.visit_id))
            if ledger: ledger.finish(status)
        store.commit(); store.close(); cap.release(); perf.close(); obs_file.close(); link_file.close(); audit_file.close(); visit_file.close(); event_file.close()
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
