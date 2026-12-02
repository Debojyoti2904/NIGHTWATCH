"""Shared visual helpers extracted unchanged from earlier perception versions."""
import cv2
import numpy as np

def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    inter=x*y
    union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-inter
    return inter/union if union else 0.0

def normalize_illumination(frame):
    """Suppress smooth illumination variation; cannot recover clipped pixels."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clean = cv2.medianBlur(gray, 3)
    f = clean.astype(np.float32)
    sigma = max(8.0, min(gray.shape) * 0.12)
    background = cv2.GaussianBlur(f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    corrected = np.clip(f - background + 112.0, 0, 255).astype(np.uint8)
    local = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(corrected)
    blended = cv2.addWeighted(corrected, 0.4, local, 0.6, 0)
    return cv2.cvtColor(blended, cv2.COLOR_GRAY2BGR)

class MotionMap:
    """Frame-to-frame local change, with conservative global-lighting rejection.
    Not a person detector or a background-subtraction-based identity proof.
    """
    def __init__(self):
        self.previous=None
        self.mask=None
        self.global_change=False

    def update(self, frame):
        g=cv2.GaussianBlur(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(5,5),0).astype(np.float32)
        self.mask=np.zeros(g.shape,np.uint8); self.global_change=False
        if self.previous is not None and self.previous.shape==g.shape:
            signed=g-self.previous
            shift=float(np.median(signed)); delta=np.abs(signed-shift)
            med=float(np.median(delta)); mad=float(np.median(np.abs(delta-med)))
            changed=delta>max(12.,med+4.*mad)
            # Check absolute widespread change before adapting the local threshold.
            self.global_change=abs(shift)>25. or float(np.mean(delta>18.))>.35
            if not self.global_change:
                self.mask=cv2.morphologyEx(changed.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        elif self.previous is not None:
            self.global_change=True
        self.previous=g

    def fraction(self, box):
        if self.mask is None: return 0.
        h,w=self.mask.shape; x1,y1,x2,y2=clip_box(box,w,h)
        a=self.mask[y1:y2,x1:x2]
        return float(a.mean()) if a.size else 0.

def clip_box(box,w,h):
    return (max(0,min(w,int(np.floor(box[0])))),max(0,min(h,int(np.floor(box[1])))),
            max(0,min(w,int(np.ceil(box[2])))),max(0,min(h,int(np.ceil(box[3])))))

def usable_crop(raw, box):
    h,w=raw.shape[:2]; x1,y1,x2,y2=clip_box(box,w,h)
    if x2-x1<3 or y2-y1<3: return False
    g=cv2.cvtColor(raw[y1:y2,x1:x2],cv2.COLOR_BGR2GRAY)
    # Only reject extreme clipping/flatness; not a general visibility guarantee.
    return float(g.std())>=4. and float(np.mean((g<=3)|(g>=252)))<.85
