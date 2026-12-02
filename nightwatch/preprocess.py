import cv2
import numpy as np

class NightEnhancer:
    def __init__(self):
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    def apply(self, frame, enabled=True):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        metrics = {'saturated_pct': float(np.mean(gray >= 250)*100),
                   'mean_luma': float(gray.mean())}
        if not enabled:
            return frame, metrics
        clean = cv2.medianBlur(gray, 3)
        # Local contrast, not recovery of information already clipped by glare.
        enhanced = self.clahe.apply(clean)
        blend = cv2.addWeighted(clean, .35, enhanced, .65, 0)
        return cv2.cvtColor(blend, cv2.COLOR_GRAY2BGR), metrics
