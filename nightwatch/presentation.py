"""Display-only helpers. No changes to security policy or evidence calculations."""
from datetime import datetime, timedelta
import re
from .engine import night

CONFIRMED_BGR = (60, 220, 80)
ALERT_BGR = (30, 30, 255)
PENDING_BGR = (0, 230, 255)


# Validate the recording clock and its explicit UTC offset.
def recording_clock(day, clock, offset, fps, frames):
    offset = offset.strip()
    if not re.fullmatch(r'[+-](?:0\d|1[0-4]):[0-5]\d', offset) or (offset[1:3]=='14' and offset[4:]!='00'):
        raise ValueError('UTC offset must look like +05:30 or +00:00 (maximum ±14:00).')
    if fps <= 0 or frames < 1:
        raise ValueError('Invalid video timing.')
    start = datetime.fromisoformat(datetime.combine(day, clock).isoformat(timespec='seconds') + offset)
    end = start + timedelta(seconds=(frames-1)/fps)
    return start, end, night(start)


def track_display(visits, tid):
    active = [v for v in visits if v.track == tid and v.last_inside]
    flagged = [v for v in active if v.flags]
    v = max(flagged or active, key=lambda v: v.dwell, default=None)
    return v, ALERT_BGR if flagged else CONFIRMED_BGR, f'#{tid}' + ('!' if flagged else '')


# Presence is not an anomaly. Pending zone entry is distinct from a candidate track.
BUFFER_BGR = (255, 205, 80)
RESTRICTED_BGR = (0, 155, 255)
EVENT_ORDER = ('After-Hours Entry', 'Loitering', 'Backtracking')


# Display confirmed presence and named active events without manufacturing alerts.
def track_annotation(engine, tid, t):
    """Current-frame display only; never create events or infer missing observations.

    Event flags are latched by the engine for the current visit, not for the
    person's entire track. A boundary-margin hold is not inside evidence.
    """
    active = [v for v in engine.visits.values()
              if v.track == tid and v.last_inside and v.last == t]
    v, _, _ = track_display(active, tid)
    if v is not None:
        flags = set().union(*(a.flags for a in active))
        color = ALERT_BGR if flags else (RESTRICTED_BGR if v.zone.zone_type == 'restricted' else BUFFER_BGR)
        lines = [f'#{tid} {v.zone.zone_type.upper()}']
        lines.extend(kind for kind in EVENT_ORDER if kind in flags)
        # Report the state even during a normal daytime visit.
        lines.append(f'{v.dwell:.1f}s | turns {len(v.reversals)}')
        return v, color, tuple(lines)
    pending = [z for z in engine.zones
               if (tid, z.zone_id) in engine.confirm and engine.confirm[(tid, z.zone_id)][0] == t]
    if pending:
        z = sorted(pending, key=lambda z: (z.zone_type != 'restricted', z.zone_id))[0]
        return None, PENDING_BGR, (f'#{tid} {z.zone_type.upper()}?', 'Zone pending')
    return None, CONFIRMED_BGR, (f'#{tid} OUTSIDE',)
