"""Translate confirmed polygon vertices to the existing security policy contract."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from .security_policy import load_policy


def validate_polygon(vertices, label):
    if not isinstance(vertices, (list, tuple)) or len(vertices) < 3:
        raise ValueError(f'Finish the {label} polygon (at least 3 points).')
    if len(vertices) > 100:
        raise ValueError(f'{label}: use at most 100 vertices.')
    points = []
    for p in vertices:
        if not isinstance(p, (list, tuple)) or len(p) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in p):
            raise ValueError(f'{label}: invalid polygon coordinates.')
        points.append(tuple(map(float, p)))
    if len(set(points)) != len(points):
        raise ValueError(f'{label}: duplicate vertices. Undo or redraw.')
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def on(a,b,c):
        return abs(cross(a,b,c)) <= 1e-10 and all(min(a[i],b[i])-1e-10 <= c[i] <= max(a[i],b[i])+1e-10 for i in range(2))
    def intersects(a,b,c,d):
        x,y,z,w = cross(a,b,c),cross(a,b,d),cross(c,d,a),cross(c,d,b)
        return (x*y < 0 and z*w < 0) or on(a,b,c) or on(a,b,d) or on(c,d,a) or on(c,d,b)
    n=len(points)
    for i in range(n):
        a,b=points[i],points[(i+1)%n]
        for j in range(i+1,n):
            if j==i+1 or (i==0 and j==n-1): continue
            if intersects(a,b,points[j],points[(j+1)%n]):
                raise ValueError(f'{label}: edges cross or touch. Redraw without crossing edges.')
    area=abs(sum(points[i][0]*points[(i+1)%n][1]-points[(i+1)%n][0]*points[i][1] for i in range(n)))/2
    if area <= 1e-6: raise ValueError(f'{label}: polygon has no usable area.')
    return [list(p) for p in points]


def polygon_policy(camera, polygons, simulation=True, asset='server_room'):
    if not isinstance(camera,str) or not camera.strip(): raise ValueError('Camera ID is required.')
    if asset not in ('server_room','power_infrastructure','chemical_storage'): raise ValueError('Unknown asset type.')
    if type(simulation) is not bool: raise ValueError('Invalid simulation setting.')
    if not isinstance(polygons,dict): raise ValueError('Finish both polygons.')
    zones=[]
    for typ, suffix, label in [('buffer','buffer','Monitoring buffer'),('restricted','entrance','Restricted entrance')]:
        pts=validate_polygon(polygons.get(typ), label)
        zones.append(dict(zone_id=asset+'_'+suffix,name=asset.replace('_',' ').title()+' '+label,polygon=pts,zone_type=typ,asset_type=asset))
    policy=dict(camera_id=camera.strip(),simulation=simulation,zones=zones)
    with TemporaryDirectory() as tmp:
        p=Path(tmp)/'policy.json';p.write_text(json.dumps(policy),encoding='utf-8');load_policy(p,policy['camera_id'])
    return policy
