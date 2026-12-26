"""Generate a labeled synthetic PID / MuJoCo demonstration."""
import cv2
import numpy as np
from simulator import EyeSim
fps = 20
sim = EyeSim()
writer = cv2.VideoWriter("results/demo.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (960, 540))
if not writer.isOpened():
    sim.close()
    raise RuntimeError("Could not open video writer")
try:
    for i in range(fps * 10):
        t = i / fps
        target = np.array([0.35 * np.sin(t * 1.2), 0.25 * np.sin(t * 0.8)])
        actual = sim.step(target, 10)
        frame = np.full((540, 960, 3), (30, 25, 20), np.uint8)
        frame[60:510, 20:620] = cv2.resize(cv2.cvtColor(sim.render(), cv2.COLOR_RGB2BGR), (600, 450))
        cv2.putText(frame, "NEUROEYE AI / SIMULATION DEMO", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 235, 240), 2)
        cv2.putText(frame, "SYNTHETIC TARGET", (645, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 210, 230), 2)
        cv2.putText(frame, "PID -> MuJoCo eye", (645, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 235, 240), 1)
        cv2.putText(frame, "Yaw / pitch (rad)", (645, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 210, 220), 1)
        cv2.putText(frame, f"Target: {target[0]:+.2f}  {target[1]:+.2f}", (645, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 210, 230), 1)
        cv2.putText(frame, f"Actual: {actual[0]:+.2f}  {actual[1]:+.2f}", (645, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 235, 240), 1)
        cv2.putText(frame, "Software-only research", (645, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 210, 220), 1)
        cv2.putText(frame, "No clinical claims", (645, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 210, 220), 1)
        writer.write(frame)
finally:
    writer.release()
    sim.close()