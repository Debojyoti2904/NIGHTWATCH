import argparse
import subprocess
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('input'); p.add_argument('output')
    p.add_argument('--fps',type=int,choices=range(3,9),default=3)
    p.add_argument('--height',type=int,choices=[240,360,480],default=None)
    p.add_argument('--crf',type=int,default=20)
    p.add_argument('--noise',type=int,default=18)
    p.add_argument('--glare',type=int,default=155)
    a=p.parse_args()
    if not 0<=a.noise<=100 or not 0<=a.glare<=255: p.error('noise 0-100; glare 0-255')
    if not 0<=a.crf<=51: p.error('CRF 0–51')
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    filt=(f"fps={a.fps},format=gray,geq=lum='clip(0.62*p(X,Y)+{a.glare}*exp(-((X-W/2)*(X-W/2)/(0.055*W*W)+(Y-H/2)*(Y-H/2)/(0.055*H*H))),0,255)',noise=alls={a.noise}:allf=t+u,format=yuv420p")
    if a.height: filt+=f',scale=-2:{a.height}'
    subprocess.run(['ffmpeg','-y','-i',a.input,'-an','-vf',filt,'-c:v','libx264','-crf',str(a.crf),a.output],check=True)
if __name__=='__main__': main()
