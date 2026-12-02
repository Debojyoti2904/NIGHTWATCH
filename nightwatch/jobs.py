"""Local upload job runner. Unique working dirs, no shell, isolated outputs."""
from pathlib import Path
import json, subprocess, sys, shutil, uuid, sqlite3, re, hashlib, time, math
from datetime import timedelta
from datetime import datetime
import cv2
from .security_policy import load_policy

ROOT=Path('nightwatch_output').resolve()

def save_upload(data,name):
    if not data or len(data)>200*1024*1024: raise ValueError('Upload must contain video data, at most 200 MB.')
    suffix=Path(name).suffix.lower()
    if suffix not in ('.mp4','.avi','.mov','.mkv'): raise ValueError('Unsupported video extension.')
    job=ROOT/'uploads'/uuid.uuid4().hex; job.mkdir(parents=True)
    stem=re.sub(r'[^a-zA-Z0-9_-]+','_',Path(name).stem)[:80] or 'input'
    p=job/(stem+suffix); p.write_bytes(data)
    try: inspect_video(p)
    except Exception:
        shutil.rmtree(job); raise
    return p

# Read nominal source metadata and a decoded frame before configuring preparation.
def inspect_video(path):
    cap=cv2.VideoCapture(str(path))
    try:
        ok,frame=cap.read(); fps=cap.get(cv2.CAP_PROP_FPS); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not ok or not 0<fps<300 or count<=0: raise ValueError('Cannot decode video or determine its duration.')
        return frame,fps,count
    finally: cap.release()

def rectangular_policy(camera,buffer,restricted,simulation=True,asset='server_room'):
    def polygon(r):
        x1,y1,x2,y2=r
        if not (0<=x1<x2<=100 and 0<=y1<y2<=100): raise ValueError('Zone needs positive width and height.')
        return [[x1/100,y1/100],[x2/100,y1/100],[x2/100,y2/100],[x1/100,y2/100]]
    return dict(camera_id=camera,simulation=simulation,zones=[dict(zone_id=asset+'_buffer',name=asset.replace('_',' ').title()+' Buffer',polygon=polygon(buffer),zone_type='buffer',asset_type=asset),dict(zone_id=asset+'_entrance',name=asset.replace('_',' ').title()+' Restricted Entrance',polygon=polygon(restricted),zone_type='restricted',asset_type=asset)])

# Validate a continuous interval; do not alter time to manufacture dwell.
def validate_interval(duration, start_sec=0, end_sec=None):
    """Half-open source interval, measured against nominal archive duration."""
    end_sec=duration if end_sec is None else end_sec
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in (duration,start_sec,end_sec)) or not 0<=start_sec<end_sec<=duration+1e-6:
        raise ValueError('Analysis interval must be inside the recording, with end after start.')
    return float(start_sec),min(float(end_sec),float(duration))


def _notify(progress, stage, done=0, total=0, detail='', elapsed=0, idle=0):
    if progress is not None:
        progress(dict(stage=stage,done=done,total=total,detail=detail,elapsed=elapsed,idle=idle))


# Run a subprocess with progress reporting and capture diagnostics without a shell.
def _run_stage(args, log, stage, total, progress=None):
    # Keep a durable log; poll it without blocking on a silent subprocess.
    if progress is None:
        with log.open('a',encoding='utf-8') as f:
            return subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,check=False).returncode
    start=time.monotonic(); last=start; done=0; detail='Starting process'; pending=b''
    with log.open('ab',buffering=0) as output, log.open('rb') as reader:
        reader.seek(0,2)
        proc=subprocess.Popen(args,stdout=output,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        try:
            while True:
                rc=proc.poll()
                data=reader.read()
                if data:
                    last=time.monotonic();pending+=data
                    lines=pending.split(b'\n');pending=lines.pop()
                    for raw in lines:
                        line=raw.decode('utf-8',errors='replace').strip()
                        if line.startswith('NW_PROGRESS '):
                            try:
                                obj=json.loads(line[len('NW_PROGRESS '):]);done=int(obj['frames']);total=int(obj['total']) or total
                                detail=f"{obj['rate']:.2f} processing FPS"
                            except (ValueError,KeyError,TypeError): pass
                        elif line.startswith('out_time_us='):
                            try: done=max(done,int(line.split('=',1)[1])/1e6);detail='Encoding video'
                            except ValueError: pass
                now=time.monotonic()
                _notify(progress,stage,done,total,detail,now-start,now-last)
                if rc is not None: return rc
                time.sleep(.5)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired: proc.kill();proc.wait()


# Isolate each archive job and preserve prepared input without repeating conversion.
def run_job(source,policy,start,device='0',fps=3,height=240,simulate=False,time_kind='Simulated demonstration time',*,root=None,anchor='foot',start_sec=0,end_sec=None,progress=None,prepared=False,dwell=180):
    source=Path(source).resolve(); dt=datetime.fromisoformat(start)
    _, source_fps, source_frames=inspect_video(source)
    begin,end=validate_interval(source_frames/source_fps,start_sec,end_sec)
    if not isinstance(dwell,(int,float)) or isinstance(dwell,bool) or not math.isfinite(dwell) or dwell<=0: raise ValueError('Invalid dwell threshold.')
    if prepared and (begin!=0 or end_sec is not None or simulate or abs(source_fps-fps)>.01): raise ValueError('Prepared analysis must use the complete saved clip without conversion.')
    duration=end-begin; analysis_start=(dt+timedelta(seconds=begin)).isoformat()
    if time_kind not in ('Simulated demonstration time','Known recording time'): raise ValueError('Unknown time provenance.')
    if dt.utcoffset() is None: raise ValueError('Recording time requires timezone offset.')
    if fps not in (3,5,8) or height not in (240,360,480): raise ValueError('Invalid legacy video settings.')
    if device not in ('0','cpu'): raise ValueError('Invalid device.')
    if anchor not in ('foot','center'): raise ValueError('Invalid zone anchor.')
    root=Path(root).resolve() if root is not None else ROOT
    job=source.parent/uuid.uuid4().hex; job.mkdir()
    policy_path=job/'policy.json'; policy_path.write_text(json.dumps(policy),encoding='utf-8'); load_policy(policy_path,policy['camera_id'])
    if not shutil.which('ffmpeg'): raise RuntimeError('FFmpeg is required on PATH.')
    weights=Path('yolov8n.pt').resolve()
    if not weights.is_file(): raise FileNotFoundError('Place yolov8n.pt in the project root.')
    normalized=source if prepared else job/(source.stem+'_analysis.mp4'); output=job/'runs'; output.mkdir()
    digest=hashlib.sha256()
    with source.open('rb') as original:
        for chunk in iter(lambda: original.read(1024*1024),b''): digest.update(chunk)
    (job/'input_manifest.json').write_text(json.dumps(dict(original_file=str(source),original_sha256=digest.hexdigest(),analysis_file=str(normalized),recording_start=start,analysis_start=analysis_start,source_start_sec=begin,source_end_sec=end,time_kind=time_kind,simulated_policy=policy['simulation'],simulated_image=None if prepared else simulate,target_fps=fps,target_height=height,prepared_input=prepared),indent=2),encoding='utf-8')
    log=job/'processing.log'; db=root/'events.sqlite'; root.mkdir(parents=True,exist_ok=True)
    # Resize before the expensive per-pixel IR simulation; preserve field of view.
    filt=f'fps={fps},scale=-2:{height}'
    if simulate:
        filt+=",format=gray,geq=lum='clip(0.62*p(X,Y)+155*exp(-((X-W/2)*(X-W/2)/(0.055*W*W)+(Y-H/2)*(Y-H/2)/(0.055*H*H))),0,255)',noise=alls=18:allf=t+u,format=yuv420p"
    prep=['ffmpeg','-nostdin','-y','-nostats','-progress','pipe:1','-ss',str(begin),'-i',str(source),'-t',str(duration),'-an','-vf',filt,'-c:v','libx264','-crf','35','-pix_fmt','yuv420p',str(normalized)]
    cmd=[sys.executable,'-m','nightwatch.run','--source',str(normalized),'--start',analysis_start,'--camera-id',policy['camera_id'],'--zones',str(policy_path),'--weights',str(weights),'--device',device,'--anchor',anchor,'--dwell',str(dwell),'--db',str(db),'--output',str(output)]
    log.touch()
    if not prepared and _run_stage(prep,log,'preprocessing',duration,progress): raise RuntimeError('Preprocessing failed. See '+str(log))
    _, normalized_fps, normalized_frames=inspect_video(normalized)
    if abs(normalized_frames/normalized_fps-duration)>1/fps+1/source_fps+1e-6:
        raise RuntimeError('Normalized clip duration differs from selected interval. See '+str(log))
    if _run_stage(cmd,log,'tracking',normalized_frames,progress): raise RuntimeError('Tracking failed. See '+str(log))
    runs=list(output.glob('*/run.json'))
    if len(runs)!=1: raise RuntimeError('Expected exactly one completed run; see '+str(log))
    rid=json.loads(runs[0].read_text())['run_id']
    with sqlite3.connect(db) as conn:
        r=conn.execute('SELECT status FROM security_runs WHERE run_id=?',(rid,)).fetchone()
        if not r or r[0]!='archive_ended': raise RuntimeError('Run incomplete; evidence withheld. See '+str(log))
    annotated=runs[0].parent/'annotated.mp4'; preview=job/'preview.mp4'
    rc=_run_stage(['ffmpeg','-nostdin','-y','-nostats','-progress','pipe:1','-i',str(annotated),'-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart','-an',str(preview)],log,'playback encoding',normalized_frames/normalized_fps,progress)
    result=dict(run_id=rid,preview=str(preview) if rc==0 else None,annotated=str(annotated),db=str(db),log=str(log),source_start_sec=begin,source_end_sec=end,analysis_start=analysis_start,normalized_frames=normalized_frames)
    (job/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def reference_frame(path,index):
    """Decode a selected frame for commissioning, without changing recording time."""
    if type(index) is not int or index<0: raise ValueError('Invalid reference frame index.')
    cap=cv2.VideoCapture(str(path))
    try:
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if index>=count: raise ValueError('Reference frame is outside the recording.')
        if index and not cap.set(cv2.CAP_PROP_POS_FRAMES,index): raise ValueError('Cannot seek in this video.')
        ok,frame=cap.read()
        if not ok: raise ValueError('Cannot decode selected reference frame.')
        return frame
    finally: cap.release()


def drawn_policy(camera,boxes,simulation=True,asset='server_room'):
    """Convert browser-normalized rectangles to the policy format, fail before inference."""
    import math
    if not isinstance(camera,str) or not camera.strip(): raise ValueError('Camera ID is required.')
    if asset not in ('server_room','power_infrastructure','chemical_storage'): raise ValueError('Unknown asset type.')
    if not isinstance(boxes,dict) or set(boxes)!={'buffer','restricted'}: raise ValueError('Draw both rectangles.')
    def coords(z):
        b=boxes[z]
        if not isinstance(b,(tuple,list)) or len(b)!=4 or any(type(x) not in (float,int) or not math.isfinite(x) or not 0<=x<=1 for x in b): raise ValueError('Draw both rectangles.')
        if b[2]-b[0]<=.01 or b[3]-b[1]<=.01: raise ValueError('Zone rectangle is too small or invalid.')
        return b
    b,r=coords('buffer'),coords('restricted')
    if min(b[2],r[2])>max(b[0],r[0]) and min(b[3],r[3])>max(b[1],r[1]): raise ValueError('Zones overlap. Draw separate, adjacent rectangles.')
    return rectangular_policy(camera.strip(),[x*100 for x in b],[x*100 for x in r],simulation,asset)
