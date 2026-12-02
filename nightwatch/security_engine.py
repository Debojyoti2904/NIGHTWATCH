"""Zone-specific temporal rules on fresh, corroborated V1.6 observations only.
No metric distance calibration; movement thresholds are in image-width units.
"""
from dataclasses import dataclass, field
from collections import deque
from math import hypot, cos, radians
import numpy as np
from .engine import Engine, Visit, night, night_overlap
from .security_policy import RULES

@dataclass
# Per-visit temporal state; uncertain time is tracked separately from supported dwell.
class SecurityVisit(Visit):
    uncertain: float = 0.
    motion_points: deque = field(default_factory=lambda: deque(maxlen=3))
    motion_anchor: tuple | None = None
    heading: tuple | None = None
    opposite: tuple | None = None
    opposite_count: int = 0

# Apply asset-specific rules only to confirmed, observed track positions.
class SecurityEngine(Engine):
    def __init__(self,zones,start,*,fps=3.,live=False,aspect=1.,dwell=180.,max_gap=3.,turn_distance=.025,turn_count=3,turn_window=60.,boundary_margin=.008):
        super().__init__(zones,start,dwell=dwell,max_gap=max_gap,turn_distance=turn_distance,turn_count=turn_count,turn_window=turn_window,boundary_margin=boundary_margin)
        self.observation_gap=max(1.5/fps,.5) if live else 1.5/fps
        self.aspect=aspect # height/width, so x and y distances have same units
        self.last_step=None
        self.visit_log=[]

    def metric(self,p): return (p[0],p[1]*self.aspect)
    def distance(self,a,b):
        a,b=self.metric(a),self.metric(b)
        return hypot(a[0]-b[0],a[1]-b[1])

    def emit(self,v,kind,t,reason):
        if kind not in RULES[v.zone.zone_type]: return
        if kind=='After-Hours Entry' and v.entry_kind!='observed_entry': return
        n=len(self.events)
        super().emit(v,kind,t,reason)
        if len(self.events)>n:
            self.events[-1].update(zone_type=v.zone.zone_type,asset_type=v.zone.asset_type,simulation=v.zone.simulation,uncertain_sec=round(v.uncertain,3),first_observed_inside_sec=v.start)

    def reset_motion(self,v):
        v.motion_points.clear(); v.motion_anchor=None; v.heading=None; v.opposite=None; v.opposite_count=0

    # Median smoothing plus sustained opposite movement rejects isolated direction jitter.
    def motion(self,v,p,t):
        v.motion_points.append(self.metric(p))
        if len(v.motion_points)<3: return
        p=tuple(np.median(np.array(v.motion_points),axis=0))
        if v.motion_anchor is None: v.motion_anchor=p; return
        dx,dy=p[0]-v.motion_anchor[0],p[1]-v.motion_anchor[1]
        length=hypot(dx,dy)
        if length<self.turn_distance: return
        direction=(dx/length,dy/length); v.motion_anchor=p
        if v.heading is None: v.heading=direction; return
        dot=sum(a*b for a,b in zip(v.heading,direction))
        if dot<=self.turn_cos:
            if v.opposite is not None and sum(a*b for a,b in zip(v.opposite,direction))>=cos(radians(45)):
                v.opposite_count+=1
            else: v.opposite=direction; v.opposite_count=1
            if v.opposite_count>=2:
                if t-v.last_alert_turn>=1.0:
                    v.reversals.append(t); v.last_alert_turn=t
                    if night(self.clock(t)): v.night_reversals.append(t)
                v.heading=direction; v.opposite=None; v.opposite_count=0
        else:
            # A single opposite segment cannot count as a reversal.
            v.heading=direction; v.opposite=None; v.opposite_count=0

    # Confirm spatial transitions, accumulate supported time and emit policy events.
    def step(self,t,tracks):
        if self.last_step is not None and t<=self.last_step: raise ValueError('Observation time must increase')
        self.last_step=t; self.events=[]; self.visit_log=[]; closed=[]; seen=set()
        for tid,point,conf in tracks:
            if tid in seen: raise ValueError('Duplicate track ID in frame')
            seen.add(tid)
            for zone in self.zones:
                key=(tid,zone.zone_id); v=self.visits.get(key); old=self.previous.get(key)
                strict=zone.contains(point)
                if v and t-v.last>self.max_gap:
                    closed.append(self.close(key)); v=None
                if not strict:
                    self.confirm.pop(key,None)
                    if v:
                        if not zone.contains(point,self.margin): closed.append(self.close(key)); v=None
                        else:
                            # Keep the visit through boundary jitter, but do not credit outside observations.
                            v.last_inside=False; self.reset_motion(v)
                    self.previous[key]=(False,t,point)
                    continue
                if v is None:
                    pending=self.confirm.pop(key,None)
                    if pending is None or not (0<t-pending[0]<=self.observation_gap) or self.distance(point,pending[1])>self.max_speed*(t-pending[0]):
                        entry=bool(old and not old[0] and 0<t-old[1]<=self.observation_gap and self.distance(point,old[2])<=self.max_speed*(t-old[1]))
                        self.confirm[key]=(t,point,'observed_entry' if entry else 'first_observed_inside',conf)
                        self.previous[key]=(True,t,point)
                        continue
                    first,fp,kind,fc=pending
                    v=SecurityVisit(tid,zone,first,first,fp,entry_kind=kind)
                    v.last_point=fp; v.confidence_sum=fc; v.samples=1; v.trajectory.append(fp)
                    self.motion(v,fp,first); self.visits[key]=v
                    if kind=='observed_entry' and night(self.clock(first)):
                        self.emit(v,'After-Hours Entry',t,'Observed outside-to-inside transition; confirmed on next observation')
                dt=t-v.last
                if self.distance(point,v.last_point)>self.max_speed*dt:
                    v.rejected+=1; closed.append(self.close(key)); self.confirm[key]=(t,point,'first_observed_inside',conf)
                    self.previous[key]=(True,t,point); continue
                contiguous=v.last_inside and 0<dt<=self.observation_gap
                if contiguous:
                    v.dwell+=dt; v.night_dwell+=night_overlap(self.clock(v.last),self.clock(t))
                else:
                    v.uncertain+=max(0.,dt); self.reset_motion(v)
                v.last_inside=True; v.last=t; v.last_point=point; v.samples+=1; v.confidence_sum+=conf; v.trajectory.append(point)
                self.motion(v,point,t)
                if v.dwell+1e-9>=self.threshold:
                    self.emit(v,'Loitering',t,f'Supported in-zone dwell >= {self.threshold:g}s; missing intervals excluded')
                recent=sum(x>=t-self.turn_window for x in v.reversals)
                if recent>=self.turn_count:
                    self.emit(v,'Backtracking',t,f'{recent} sustained reversals in {self.turn_window:g}s')
                self.previous[key]=(True,t,point)
                self.visit_log.append((v.visit_id,tid,zone.zone_id,round(v.dwell,4),round(v.uncertain,4),len(v.reversals)))
        for key,v in list(self.visits.items()):
            if key[0] not in seen:
                v.last_inside=False; self.reset_motion(v)
                if t-v.last>self.max_gap: closed.append(self.close(key))
        for key,pending in list(self.confirm.items()):
            if key[0] not in seen or t-pending[0]>self.observation_gap: self.confirm.pop(key,None)
        for key,old in list(self.previous.items()):
            if key[0] not in seen or t-old[1]>self.observation_gap: self.previous.pop(key,None)
        return self.events,closed
