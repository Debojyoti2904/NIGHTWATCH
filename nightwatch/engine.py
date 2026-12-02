from dataclasses import dataclass, field
from datetime import datetime, timedelta
from math import hypot, cos, radians
from collections import deque
from uuid import uuid4
import cv2
import numpy as np


# The fixed overnight policy uses the operator-supplied local recording clock.
def night(t):
    return t.hour >= 22 or t.hour < 5


# Measure only the part of a supported interval that overlaps restricted hours.
def night_overlap(a, b):
    """Seconds overlapping daily 22:00–05:00 in the supplied local timezone."""
    seconds = 0.0
    d = a.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    while d < b:
        start = d + timedelta(hours=22)
        end = d + timedelta(days=1, hours=5)
        seconds += max(0., (min(b, end) - max(a, start)).total_seconds())
        d += timedelta(days=1)
    return seconds


@dataclass
class Zone:
    zone_id: str
    name: str
    polygon: list  # normalized coordinates
    def contains(self, point, margin=0.):
        contour = np.asarray(self.polygon, np.float32)
        return cv2.pointPolygonTest(contour, tuple(map(float, point)), True) >= -margin


@dataclass
class Visit:
    track: int
    zone: Zone
    start: float
    last: float
    anchor: tuple
    visit_id: str = field(default_factory=lambda: uuid4().hex)
    dwell: float = 0.
    night_dwell: float = 0.
    confidence_sum: float = 0.
    samples: int = 0
    previous_vector: tuple | None = None
    reversals: list = field(default_factory=list)
    night_reversals: list = field(default_factory=list)
    flags: set = field(default_factory=set)
    trajectory: deque = field(default_factory=lambda: deque(maxlen=120))
    last_point: tuple | None = None
    last_inside: bool = True
    last_alert_turn: float = -1000.
    status: str = 'Active'
    entry_kind: str = 'first_observed_inside'
    rejected: int = 0


# Shared zone/visit primitives; the supported archive runner uses SecurityEngine.
class Engine:
    def __init__(self, zones, start, dwell=180., max_gap=1.5, turn_distance=.025,
                 turn_angle=135., turn_count=3, turn_window=60., max_speed=.75,
                 boundary_margin=.008):
        self.zones = zones
        self.start = start
        self.threshold = dwell
        self.max_gap = max_gap
        self.turn_distance = turn_distance
        self.turn_cos = cos(radians(turn_angle))
        self.turn_count = turn_count
        self.turn_window = turn_window
        self.max_speed = max_speed
        self.margin = boundary_margin
        self.visits = {}
        self.previous = {}
        self.confirm = {}
        self.events = []

    def clock(self, sec):
        return self.start + timedelta(seconds=sec)

    def emit(self, v, kind, t, reason):
        if kind in v.flags:
            return
        v.flags.add(kind)
        self.events.append(dict(event_id=uuid4().hex, visit_id=v.visit_id,
                                timestamp=self.clock(t).isoformat(), offset_sec=t,
                                zone_id=v.zone.zone_id, track_id=v.track, event=kind,
                                reason=reason, dwell_sec=round(v.dwell, 3),
                                reversals=len(v.reversals)))

    def close(self, key):
        v = self.visits.pop(key)
        v.status = 'Resolved'
        return v

    def step(self, t, tracks):
        """tracks: iterable of (integer ID, normalized footpoint, confidence).
        Returns new events and closed visits. No credit for unobserved intervals.
        """
        self.events = []
        closed = []
        seen = set()
        for tid, point, conf in tracks:
            seen.add(tid)
            for zone in self.zones:
                key = (tid, zone.zone_id)
                v = self.visits.get(key)
                strict_inside = zone.contains(point)
                inside = zone.contains(point, self.margin if v else 0.)
                old = self.previous.get(key)
                if v and t - v.last > self.max_gap:
                    closed.append(self.close(key)); v = None
                    inside = strict_inside
                if not inside:
                    self.confirm.pop(key, None)
                    if v:
                        closed.append(self.close(key))
                    self.previous[key] = (False, t)
                    continue
                if not v:
                    # Require two nearby observations before trusting entry.
                    pending = self.confirm.get(key)
                    if not pending or t - pending[0] > self.max_gap or t <= pending[0] or hypot(point[0]-pending[1][0], point[1]-pending[1][1]) > self.max_speed*(t-pending[0]):
                        kind = 'observed_entry' if old and not old[0] and t-old[1] <= self.max_gap else 'first_observed_inside'
                        self.confirm[key] = (t, point, kind, conf)
                        continue
                    first, first_point, kind, first_conf = self.confirm.pop(key)
                    v = Visit(tid, zone, first, first, first_point, entry_kind=kind)
                    v.last_point = first_point
                    v.confidence_sum = first_conf; v.samples = 1
                    v.trajectory.append(first_point)
                    self.visits[key] = v
                    if night(self.clock(first)):
                        self.emit(v, 'After-Hours Entry', t, kind.replace('_', ' '))
                dt = t - v.last
                dx, dy = point[0]-v.last_point[0], point[1]-v.last_point[1]
                # Reject physically implausible jumps; never treat reacquisition as a turn.
                if dt > 0 and hypot(dx, dy) > self.max_speed*dt:
                    v.rejected += 1
                    closed.append(self.close(key))
                    self.confirm[key] = (t, point, 'first_observed_inside', conf)
                    self.previous[key] = (True, t)
                    continue
                if 0 < dt <= self.max_gap and v.last_inside:
                    v.dwell += dt
                    v.night_dwell += night_overlap(self.clock(v.last), self.clock(t))
                elif not v.last_inside:
                    v.anchor = point; v.previous_vector = None
                v.last_inside = True
                v.last = t; v.last_point = point
                v.samples += 1; v.confidence_sum += conf
                v.trajectory.append(point)
                dx, dy = point[0]-v.anchor[0], point[1]-v.anchor[1]
                mag = hypot(dx, dy)
                if mag >= self.turn_distance:
                    direction = (dx/mag, dy/mag)
                    if v.previous_vector is not None:
                        dot = sum(a*b for a,b in zip(direction,v.previous_vector))
                        if dot <= self.turn_cos and t-v.last_alert_turn >= 1.0:
                            v.reversals.append(t); v.last_alert_turn = t
                            if night(self.clock(t)):
                                v.night_reversals.append(t)
                    v.previous_vector = direction; v.anchor = point
                if v.dwell >= self.threshold:
                    self.emit(v, 'Loitering', t, f'Observed dwell >= {self.threshold:g} seconds')
                recent = sum(x >= t-self.turn_window for x in v.reversals)
                if recent >= self.turn_count:
                    self.emit(v, 'Backtracking', t, f'{recent} qualifying reversals in {self.turn_window:g}s')
                self.previous[key] = (True, t)
        for key, v in list(self.visits.items()):
            if key[0] not in seen:
                v.last_inside = False
                if t-v.last > self.max_gap:
                    closed.append(self.close(key))
        for key, pending in list(self.confirm.items()):
            if t-pending[0] > self.max_gap or key[0] not in seen:
                self.confirm.pop(key, None)
        for key, old in list(self.previous.items()):
            if t-old[1] > self.max_gap*2:
                self.previous.pop(key, None)
        return self.events, closed

    def finish(self):
        return [self.close(k) for k in list(self.visits)]
