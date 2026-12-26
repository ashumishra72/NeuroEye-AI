"""Classical eye-image heuristics; not a medical device or calibrated gaze."""
import cv2
import numpy as np

def segment_eye(bgr):
    """Return pupil/iris masks and ROI-relative displacement, or None on failure."""
    if bgr is None or bgr.size == 0: return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr.copy()
    h, w = gray.shape
    if min(h, w) < 16: return None
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    threshold = min(95, float(np.percentile(blur, 20)))
    dark = (blur <= threshold).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = [c for c in contours if 0.002*h*w <= cv2.contourArea(c) <= 0.22*h*w]
    if not candidates: return None
    c = max(candidates, key=cv2.contourArea)
    m = cv2.moments(c)
    if m["m00"] == 0: return None
    x, y = m["m10"]/m["m00"], m["m01"]/m["m00"]
    pupil = np.zeros((h, w), np.uint8)
    cv2.drawContours(pupil, [c], -1, 255, -1)
    radius = max(2, int(np.sqrt(cv2.contourArea(c)/np.pi)))
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, 1.2, min(h,w)//2, param1=80, param2=25, minRadius=radius+1, maxRadius=max(radius+2, min(h,w)//2))
    iris = np.zeros_like(pupil)
    if circles is not None:
        a, b, r = min(circles[0], key=lambda q: (q[0]-x)**2+(q[1]-y)**2)
        if (a-x)**2+(b-y)**2 <= r*r:
            cv2.circle(iris, (int(a), int(b)), int(r), 255, -1)
            iris[pupil > 0] = 0
    displacement = np.array([(x/w-.5)*2, (y/h-.5)*2], dtype=float)
    return {"pupil": pupil, "iris": iris, "center": (x, y), "gaze": displacement}

class BlinkDetector:
    """Detect brief eye-loss/reacquisition events; not a validated blink classifier."""
    def __init__(self, min_seconds=0.06, max_seconds=0.5):
        self.min_seconds, self.max_seconds = min_seconds, max_seconds
        self.missing = 0.0
        self.seen = False
        self.count = 0
    def update(self, eye_present, face_present=True, dt=1/30):
        if not face_present:
            self.missing = 0.0
            self.seen = False
            return False
        event = bool(eye_present and self.seen and self.min_seconds <= self.missing <= self.max_seconds)
        self.count += int(event)
        self.missing = 0.0 if eye_present else self.missing + float(np.clip(dt, 0.001, 0.2))
        self.seen = self.seen or bool(eye_present)
        return event
    