"""Independent archive preparation. No inference or security policy required."""
import hashlib, json, re, shutil, uuid
from pathlib import Path
from . import jobs

EXTENSIONS={'.mp4','.avi','.mov','.mkv'}

# Content hashes identify files independently of their upload names.
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

# Validate uploads before publishing the original file to the raw directory.
def save_raw(data,name,root='data/raw'):
    suffix=Path(name).suffix.lower()
    if suffix not in EXTENSIONS or not data or len(data)>200*1024*1024:
        raise ValueError('Upload a supported video of at most 200 MB.')
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    stem=re.sub(r'[^a-zA-Z0-9_-]+','_',Path(name).stem)[:65] or 'video'
    h=hashlib.sha256(data).hexdigest()
    dest=root/(stem+'_'+h[:16]+suffix)
    if dest.is_file() and digest(dest)==h:
        jobs.inspect_video(dest);return dest
    tmp=root/(uuid.uuid4().hex+suffix)
    try:
        tmp.write_bytes(data);jobs.inspect_video(tmp);tmp.replace(dest)
    finally:tmp.unlink(missing_ok=True)
    return dest

def list_videos(root='data/degraded'):
    root=Path(root)
    return sorted((p.resolve() for p in root.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS),key=lambda p:p.name.lower()) if root.is_dir() else []

# Reuse matching preparation artifacts; publish only after metadata and hash checks.
def prepare(source,*,root='data/degraded',fps=3,height=240,simulate=False,start_sec=0,end_sec=None,progress=None):
    source=Path(source).resolve(strict=True)
    if not source.is_file():raise ValueError('Source must be a video file.')
    frame,rate,count=jobs.inspect_video(source)
    if type(fps) is not int or fps not in (3,5,8) or height not in (240,360,480) or type(simulate) is not bool:
        raise ValueError('Invalid preparation settings.')
    if fps>rate+.01 or height>frame.shape[0]:raise ValueError('Cannot upscale the source or manufacture observations.')
    begin,end=jobs.validate_interval(count/rate,start_sec,end_sec)
    duration=end-begin
    spec=dict(version=1,source_sha256=digest(source),fps=fps,height=height,simulate=simulate,source_start_sec=begin,source_end_sec=end,crf=35)
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:20]
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    stem=re.sub(r'[^a-zA-Z0-9_-]+','_',source.stem)[:60] or 'video'
    dest=root/f'{stem}_{height}p_{fps}fps_{key}.mp4'; manifest=dest.with_suffix('.json')
    if dest.is_file() and manifest.is_file():
        try:
            old=json.loads(manifest.read_text(encoding='utf-8'))
            if old['settings']==spec and old['prepared_sha256']==digest(dest):
                jobs.inspect_video(dest);jobs._notify(progress,'preparation complete',1,1,'Reused saved video');return dest
        except (OSError,ValueError,KeyError):pass
    if not shutil.which('ffmpeg'):raise RuntimeError('FFmpeg is required on PATH.')
    tmp=root/(uuid.uuid4().hex+'.tmp.mp4'); log=dest.with_suffix('.log');log.touch()
    filt=f'fps={fps},scale=-2:{height}'
    if simulate:
        filt+=",format=gray,geq=lum='clip(0.62*p(X,Y)+155*exp(-((X-W/2)*(X-W/2)/(0.055*W*W)+(Y-H/2)*(Y-H/2)/(0.055*H*H))),0,255)',noise=alls=18:allf=t+u,format=yuv420p"
    cmd=['ffmpeg','-nostdin','-y','-nostats','-progress','pipe:1','-ss',str(begin),'-i',str(source),'-t',str(duration),'-an','-vf',filt,'-c:v','libx264','-crf','35','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    try:
        if jobs._run_stage(cmd,log,'preprocessing',duration,progress):raise RuntimeError('Preparation failed. See '+str(log))
        f,r,n=jobs.inspect_video(tmp)
        if abs(r-fps)>.01 or f.shape[0]!=height or abs(n/r-duration)>1/fps+1/rate+1e-6:raise RuntimeError('Prepared video metadata does not match requested settings.')
        meta=dict(settings=spec,source=str(source),prepared=str(dest),prepared_sha256=digest(tmp),frames=n,fps=r,height=f.shape[0],width=f.shape[1],duration=n/r)
        tmp.replace(dest)
        mf=manifest.with_name(manifest.name+'.'+uuid.uuid4().hex+'.tmp')
        try:mf.write_text(json.dumps(meta,indent=2),encoding='utf-8');mf.replace(manifest)
        finally:mf.unlink(missing_ok=True)
    finally:tmp.unlink(missing_ok=True)
    jobs._notify(progress,'preparation complete',1,1,'Saved prepared video')
    return dest
