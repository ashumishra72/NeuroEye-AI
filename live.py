"""Live webcam heuristic demo. Press q to quit; no images are saved."""
import time
import cv2
from control import Kalman2D
from vision import segment_eye, BlinkDetector
from simulator import EyeSim

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): raise RuntimeError("Cannot open camera 0")
    face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    eye = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
    kalman, blink, sim = Kalman2D(), BlinkDetector(), EyeSim()
    last = time.monotonic()
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face.detectMultiScale(gray, 1.3, 5)
            measurement = None
            if len(faces):
                x, y, w, h = faces[0]
                roi_gray = gray[y:y+h, x:x+w]
                eyes = eye.detectMultiScale(roi_gray)
                if len(eyes):
                    ex, ey, ew, eh = eyes[0]
                    eye_frame = roi_gray[ey:ey+eh, ex:ex+ew]
                    segmented = segment_eye(eye_frame)
                    if segmented is not None:
                        measurement = segmented["gaze"]
            now = time.monotonic()
            dt = max(0.001, min(now - last, 0.1))
            last = now
            event = blink.update(measurement is not None, len(faces) > 0, dt)
            target = kalman.step(measurement, dt) * 0.4
            sim.step(target, 7)
            cv2.putText(frame, f"Possible blinks: {blink.count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, "Tracking" if measurement is not None else "Eye lost", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Live", frame)
            cv2.imshow("Twin", cv2.cvtColor(sim.render(), cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF == ord('q'): break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        sim.close()
if __name__ == "__main__":
    main()