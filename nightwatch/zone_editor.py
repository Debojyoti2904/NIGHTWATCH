"""Simple polygon editor for one zone. Re-run with a different ID to add more."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('video');p.add_argument('--id',default='server_room');p.add_argument('--name',default='Server Room');p.add_argument('--output',default='nightwatch/zones.json');a=p.parse_args()
    cap=cv2.VideoCapture(a.video);ok,frame=cap.read();cap.release()
    if not ok: raise RuntimeError('Cannot load first frame')
    h,w=frame.shape[:2]; scale=min(1,1200/w,750/h);frame=cv2.resize(frame,(int(w*scale),int(h*scale)));h,w=frame.shape[:2]
    points=[];win='Draw zone: click vertices | R reset | S save | Q quit'
    def click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN: points.append((x,y))
    cv2.namedWindow(win);cv2.setMouseCallback(win,click)
    try:
        while True:
            view=frame.copy()
            if points:
                cv2.polylines(view,[np.array(points,np.int32)],len(points)>=3,(0,255,255),2)
                for point in points: cv2.circle(view,point,4,(0,255,255),-1)
            cv2.imshow(win,view); k=cv2.waitKey(30)&255
            if k==ord('q') or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1: break
            if k==ord('r'): points.clear()
            if k==ord('s') and len(points)>=3:
                dest=Path(a.output); dest.parent.mkdir(parents=True,exist_ok=True)
                obj=json.loads(dest.read_text(encoding='utf-8')) if dest.exists() else {'zones':[]}
                obj['zones']=[z for z in obj['zones'] if z['zone_id']!=a.id]
                obj['zones'].append({'zone_id':a.id,'name':a.name,'polygon':[[x/w,y/h] for x,y in points]})
                dest.write_text(json.dumps(obj,indent=2),encoding='utf-8');print(f'Saved {a.id} to {dest}');break
    finally: cv2.destroyAllWindows()
if __name__=='__main__': main()
