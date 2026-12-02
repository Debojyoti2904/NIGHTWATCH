"""Convert manually drawn polygons into an explicitly simulated policy."""
import argparse,json
from pathlib import Path
from .security_policy import load_policy

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True); p.add_argument('--camera-id',required=True); a=p.parse_args()
    obj=json.loads(Path(a.input).read_text(encoding='utf-8'))
    mapping={'server_room_buffer':'buffer','server_room_entrance':'restricted'}
    if len(obj['zones'])!=2 or {z['zone_id'] for z in obj['zones']}!=set(mapping): p.error('Draw exactly server_room_buffer and server_room_entrance')
    zones=[dict(z,zone_type=mapping[z['zone_id']],asset_type='server_room') for z in obj['zones']]
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): p.error('Output already exists; choose a new path or remove the old policy explicitly')
    out.write_text(json.dumps({'camera_id':a.camera_id,'simulation':True,'zones':zones},indent=2),encoding='utf-8')
    try: load_policy(out,a.camera_id)
    except Exception: out.unlink(); raise
    print('Saved simulated policy:',out)
if __name__=='__main__': main()
