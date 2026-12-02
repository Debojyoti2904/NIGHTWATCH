"""V1.6: public IDs only on confirmation; conservative longer stationary recovery.
Prediction is used only for assignment, never as an emitted observation.
Scores are heuristics, not calibrated confidence or proof of identity.
"""
from dataclasses import dataclass, field
from collections import deque
import math
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from .vision_utils import iou, normalize_illumination, MotionMap, usable_crop


def center(b):
    return np.asarray([(b[0]+b[2])/2,(b[1]+b[3])/2],dtype=float)


def size(b):
    return np.maximum(np.asarray(b[2:])-np.asarray(b[:2]),1.)


# A compact crop descriptor supports association, not identity recognition.
def appearance(frame,b):
    h,w=frame.shape[:2]
    x1,y1=max(0,math.floor(b[0])),max(0,math.floor(b[1]))
    x2,y2=min(w,math.ceil(b[2])),min(h,math.ceil(b[3]))
    if x2-x1<4 or y2-y1<8:return None
    gray=cv2.cvtColor(frame[y1:y2,x1:x2],cv2.COLOR_BGR2GRAY)
    if gray.std()<5:return None
    g=cv2.resize(gray,(8,24),interpolation=cv2.INTER_LINEAR).astype(np.float32)
    g-=g.mean(); norm=np.linalg.norm(g)
    return g/norm if norm>1e-5 else None


def similarity(a,b):
    return None if a is None or b is None else float(np.clip(np.sum(a*b),-1,1))


def tiles(w,h, fraction=.65):
    tw,th=math.ceil(w*fraction),math.ceil(h*fraction)
    return [(x,y,x+tw,y+th) for y in (0,h-th) for x in (0,w-tw)]


def map_tile(box, rect, w,h, margin=2):
    """Reject boxes truncated by artificial tile boundaries; retain scene-edge boxes."""
    x,y,X,Y=rect; a,b,c,d=box
    if (x>0 and a<=margin) or (y>0 and b<=margin) or (X<w and c>=X-x-margin) or (Y<h and d>=Y-y-margin):return None
    out=[float(np.clip(a+x,0,w)),float(np.clip(b+y,0,h)),float(np.clip(c+x,0,w)),float(np.clip(d+y,0,h))]
    return out if out[2]>out[0] and out[3]>out[1] else None


def merge_candidates(candidates, threshold=.50):
    """Keep the highest-score real detector box; count distinct view support.
    Never average boxes or chain clusters across neighboring people.
    """
    groups=[]
    for d in sorted(candidates,key=lambda d:d['confidence'],reverse=True):
        hits=[(iou(d['bbox'],g['bbox']),g) for g in groups]
        best=max(hits,key=lambda v:v[0],default=(0,None))
        if best[0]>=threshold:
            best[1]['views'].add(d['origin'])
        else:
            groups.append(dict(d,views={d['origin']}))
    return groups


@dataclass
# Internal association state is separate from the public, confirmed track ID.
class Track:
    tid:int
    box:list
    last:float
    sig:object
    confirmed:bool=False
    velocity:np.ndarray=field(default_factory=lambda:np.zeros(2))
    hits:deque=field(default_factory=lambda:deque(maxlen=32))
    route:str='tentative'
    missed:int=0
    public_id:int|None=None


# Maintain one camera-local history per confirmed track; never emit predicted boxes.
class Association:
    def __init__(self, gap=3., conf=.15, fps=3., stationary=True):
        self.gap=gap; self.conf=conf; self.fps=fps; self.stationary=stationary
        self.states={}; self.next_id=1; self.next_public_id=1; self.last_t=None; self.routes={}; self.tentative=[]; self.links=[]; self.assignments={}

    # Reject implausible matches before computing the weighted Hungarian cost.
    def cost(self,s,d,t,shape):
        dt=t-s.last
        if dt<=0 or dt>self.gap+1e-6:return 1e6
        b=d['bbox']; old=np.asarray(s.box); dims=size(old); new=size(b)
        ratio=new/dims
        shift=center(b)-center(old); scale=max(8.,dims[1],new[1]); h,w=shape[:2]
        if np.linalg.norm(shift)>max(12.,scale*(.65+2.1*dt)) or np.hypot(shift[0]/w,shift[1]/h)>.75*dt:return 1e6
        # Extend the short motion prediction horizon, not the emitted evidence.
        predshift=s.velocity*min(dt, 1.2)
        pred=old+np.tile(predshift,2)
        dist=np.linalg.norm(center(b)-center(pred))/scale
        overlap=iou(pred,b)
        sim=similarity(s.sig,d['sig'])
        # Permit mild box-width fluctuations or appearance changes only on
        # consecutive, high-confidence observations with strong motion support.
        continuous = (s.confirmed and s.missed == 0 and dt <= 1.1/self.fps
                      and d['confidence'] >= .55 and dist <= .20 and overlap >= .25
                      and .65 <= ratio[1] <= 1.55 and .44 <= ratio[0] <= 2.25)
        if (np.any(ratio<.5) or np.any(ratio>2.)) and not continuous:return 1e6
        if dist>.65+min(.65,dt*.6) and overlap<.08:return 1e6
        # Beyond two seconds only reconnect a near-stationary confirmed track
        # with strong agreement to its last observed box and appearance.
        if dt>2.+1e-6:
            if not s.confirmed or np.linalg.norm(s.velocity)>0.30*scale or iou(old,b)<.65 or sim is None or sim<.78 or d['confidence']<.35:
                return 1e6
        # More conservative after actual observation gaps than in consecutive frames.
        gap=s.missed>0
        if gap and (sim is None or sim<.35 or (dist>.65 and overlap<.1)):return 1e6
        if sim is not None and sim<-.05 and overlap<.35 and not continuous:return 1e6
        app=.5 if sim is None else (1-sim)/2
        return .40*min(dist,1.5)+.28*(1-overlap)+.22*app+.10*min(1.,float(np.abs(np.log(ratio)).mean()))

    # Accept only fresh, usable observations; confirmation gates downstream evidence.
    def update(self,t,frame,detections,blocked=False):
        if self.last_t is not None and t<=self.last_t:raise ValueError('Non-increasing source timestamp')
        self.last_t=t; self.routes={}; self.tentative=[]; self.links=[]; self.assignments={}
        for k,s in list(self.states.items()):
            ttl=self.gap if s.confirmed else min(self.gap,max(1.,2.1/self.fps))
            if t-s.last>ttl+1e-6:del self.states[k]
        if blocked:
            # Retain no association through a scene-wide lighting failure.
            self.states.clear()
            self.tentative=[(d['bbox'],d['confidence'],'visibility uncertain') for d in detections]
            return []
        ds=[]; inds=[]
        for j,d in enumerate(detections):
            if d['confidence']<self.conf or not usable_crop(frame,d['bbox']):
                if d['confidence']>=self.conf:self.tentative.append((d['bbox'],d['confidence'],'visibility uncertain'))
                continue
            ds.append(dict(d,sig=appearance(frame,d['bbox']))); inds.append(j)
        states=list(self.states.values()); assignments={}; used=set(); ambiguous=set()
        # One global one-to-one assignment; confirmed tracks get priority over tentative ones.
        for confirmed in (True,False):
            rr=[i for i,s in enumerate(states) if s.confirmed==confirmed]
            cc=[j for j in range(len(ds)) if j not in used and j not in ambiguous]
            if not rr or not cc:continue
            cost=np.asarray([[self.cost(states[i],ds[j],t,frame.shape) for j in cc] for i in rr])
            r,c=linear_sum_assignment(cost)
            for a,b in zip(r,c):
                i,j=rr[a],cc[b]; s=states[i]; val=cost[a,b]
                if val>.72:continue
                # Do not merge competing people after a gap. Reject near-ties in both directions.
                row=np.delete(cost[a],b); col=np.delete(cost[:,b],a)
                margin=.10 if s.missed else .045
                if (len(row) and row.min()-val<margin) or (len(col) and col.min()-val<margin):
                    ambiguous.add(j); continue
                assignments[j]=s; used.add(j)
        active={s.tid for s in assignments.values()}
        for s in states:
            if s.tid not in active:s.missed+=1
        out=[]
        for j,d in enumerate(ds):
            b=d['bbox']; c=d['confidence']; s=assignments.get(j)
            if s is None:
                # An ambiguous detection must not create another identity on top of a live track.
                if j in ambiguous or any(self.cost(q,d,t,frame.shape)<.65 for q in states if q.tid not in active):
                    self.tentative.append((b,c,'ambiguous association')); self.assignments[inds[j]]=(None,None,'ambiguous');continue
                # Near-identical duplicate of a currently assigned observation:
                # retain a review candidate but do not spawn a second identity.
                if any(iou(b,ds[k]['bbox'])>=.70 for k in used):
                    self.tentative.append((b,c,'overlapping assigned candidate')); self.assignments[inds[j]]=(None,None,'ambiguous');continue
                # No single weak candidate may initialize a track.
                if c<.25 and len(d['views'])<2:
                    self.tentative.append((b,c,'weak new candidate')); self.assignments[inds[j]]=(None,None,'unconfirmed');continue
                s=Track(self.next_id,list(b),t,d['sig']); self.next_id+=1; self.states[s.tid]=s
            else:
                dt=t-s.last
                if s.missed and s.confirmed:self.links.append((t,s.public_id,s.tid,s.tid,dt,iou(s.box,b),similarity(s.sig,d['sig'])))
                v=(center(b)-center(s.box))/dt
                s.velocity=.60*s.velocity+.40*v
                if d['sig'] is not None and c>=.35:
                    if s.sig is None:s.sig=d['sig']
                    else:
                        mix=.80*s.sig+.20*d['sig']; s.sig=mix/max(np.linalg.norm(mix),1e-6)
                if not s.confirmed and dt>max(.8,2.1/self.fps):s.hits.clear()
                s.box=list(b); s.last=t; s.missed=0
            s.hits.append((t,c,len(d['views']),center(b),float(d.get('motion',0))))
            while s.hits and t-s.hits[0][0]>3.:s.hits.popleft()
            hits=list(s.hits)
            if not s.confirmed and len(hits)>=3 and t-hits[0][0]>=.5:
                motion=sum(v[4]>=.07 for v in hits)>=2 and max(np.linalg.norm(v[3]-hits[0][3]) for v in hits)>.20*size(b)[1]
                consensus=sum(v[2]>=2 and v[1]>=.35 for v in hits)>=2
                strong=sum(v[1]>=.60 for v in hits)>=3
                if motion and sum(v[1]>=.30 for v in hits)>=2:
                    s.confirmed=True;s.route='motion_supported'
                elif self.stationary and (consensus or strong):
                    s.confirmed=True;s.route='multiview_supported' if consensus else 'sustained_semantic'
            if s.confirmed:
                if s.public_id is None:
                    s.public_id=self.next_public_id; self.next_public_id+=1
                out.append((s.public_id,list(b),c));self.routes[s.public_id]=s.route;self.assignments[inds[j]]=(s.tid,s.public_id,'accepted')
            else:
                self.tentative.append((b,c,'awaiting corroboration'));self.assignments[inds[j]]=(s.tid,None,'unconfirmed')
        return out


# Reuse one detector across raw, enhanced and overlapping tiled views.
class Perception:
    def __init__(self,model,fps,device,confidence,imgsz,rotated=True,rescue=True,stationary=True,gap=3.):
        self.model=model;self.fps=fps;self.device=device;self.confidence=confidence;self.imgsz=imgsz
        self.multiview=rotated;self.rescue=rescue;self.gate=Association(gap,confidence,fps,stationary);self.motion=MotionMap();self.audit=[];self.stats={}

    # Project every detection into full-frame coordinates before cross-view fusion.
    def update(self,raw,t):
        self.motion.update(raw);h,w=raw.shape[:2]
        enhanced=normalize_illumination(raw) if self.multiview else raw
        full=(0,0,w,h)
        views=[('raw',raw,full)]
        if self.multiview:
            views.append(('enhanced',enhanced,full))
            if self.rescue:
                for k,rect in enumerate(tiles(w,h)):
                    x,y,X,Y=rect;views.append((f'tile{k}',enhanced[y:Y,x:X],rect))
        candidates=[]
        for origin,img,rect in views:
            result=self.model.predict(img,classes=[0],conf=min(.10,self.confidence),imgsz=self.imgsz,device=self.device,verbose=False)[0]
            for box,score in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist()):
                b=map_tile(box,rect,w,h)
                if b is not None:candidates.append(dict(bbox=b,confidence=float(score),origin=origin))
        dets=merge_candidates(candidates)
        for d in dets:d['motion']=self.motion.fraction(d['bbox'])
        out=self.gate.update(t,raw,dets,self.motion.global_change)
        self.audit=[]
        for j,d in enumerate(dets):
            tid,pid,status=self.gate.assignments.get(j,(None,None,'below_threshold' if d['confidence']<self.confidence else 'withheld'))
            self.audit.append([j,*d['bbox'],d['confidence'],0,'+'.join(sorted(d['views'])),tid,pid,status,''])
        self.stats={'raw_detections':len(dets),'recovery_candidates':sum(d['origin'].startswith('tile') for d in dets),'tracker_observations':len(self.gate.assignments),'tentative':len(self.gate.tentative),'confirmed':len(out),'global_change':int(self.motion.global_change),'stationary_checks':0,'stationary_check_passes':0}
        return out,len(dets)
