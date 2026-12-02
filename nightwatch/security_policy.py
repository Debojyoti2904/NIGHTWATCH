"""Operator-defined policy, never inferred from the appearance of a building."""
import json
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from .engine import Zone


RULES = {
    'buffer': frozenset({'Loitering', 'Backtracking'}),
    'restricted': frozenset({'After-Hours Entry', 'Loitering', 'Backtracking'}),
    'public': frozenset(),
}

@dataclass
class PolicyZone(Zone):
    zone_type: str = 'buffer'
    asset_type: str = 'server_room'
    simulation: bool = True


def load_policy(path, camera_id):
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    if obj.get('camera_id') != camera_id:
        raise ValueError('Policy camera_id must match --camera-id')
    if type(obj.get('simulation')) is not bool:
        raise ValueError('Specify simulation as true or false')
    zones = []
    used = set()
    for z in obj['zones']:
        zid = z['zone_id']; typ = z['zone_type']
        if not isinstance(zid, str) or not zid or zid in used:
            raise ValueError('Zone IDs must be unique nonempty strings')
        used.add(zid)
        if typ not in RULES: raise ValueError(f'Invalid zone type: {typ}')
        poly = np.asarray(z['polygon'], dtype=np.float32)
        if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3 or not np.isfinite(poly).all() or not ((poly >= 0) & (poly <= 1)).all() or cv2.contourArea(poly) <= 1e-6:
            raise ValueError(f'Invalid normalized polygon: {zid}')
        if typ != 'public':
            zones.append(PolicyZone(zid, z['name'], poly.tolist(), typ, z.get('asset_type','unspecified'), obj['simulation']))
    if not zones: raise ValueError('Configure at least one buffer or restricted zone')
    # Nested/overlapping sensitive polygons would cause duplicate visits; require separate interiors.
    # Rasterized check at a fixed normalized resolution; shared boundaries are permitted.
    masks=[]
    for z in zones:
        m=np.zeros((1024,1024),np.uint8)
        cv2.fillPoly(m,[np.rint(np.asarray(z.polygon)*1023).astype(np.int32)],1)
        m=cv2.erode(m,np.ones((3,3),np.uint8))
        if any(np.any(m & prev) for prev in masks):
            raise ValueError('Sensitive zone interiors overlap; draw adjacent, non-overlapping polygons')
        masks.append(m)
    return zones

