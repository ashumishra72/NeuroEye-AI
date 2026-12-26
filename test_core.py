"""Small deterministic smoke checks; run with python test_core.py."""
import cv2
import numpy as np
from control import Kalman2D, PID
from vision import segment_eye, BlinkDetector
from simulator import EyeSim
image = np.full((80, 120), 180, dtype=np.uint8)
cv2.circle(image, (65, 40), 9, 20, -1)
result = segment_eye(image)
assert result is not None and result["pupil"].shape == image.shape
assert abs(result["center"][0] - 65) < 3 and abs(result["center"][1] - 40) < 3
assert segment_eye(None) is None and segment_eye(np.zeros((4, 4), np.uint8)) is None
blink = BlinkDetector()
assert not blink.update(True, True, 0.03)
assert not blink.update(False, True, 0.1)
assert blink.update(True, True, 0.03) and blink.count == 1
assert not blink.update(False, False, 0.1)
assert not blink.update(True, True, 0.03) and blink.count == 1
assert not blink.update(False, True, 0.03)
assert not blink.update(True, True, 0.03)
assert not blink.update(False, True, 0.2)
assert not blink.update(False, True, 0.2)
assert not blink.update(False, True, 0.2)
assert not blink.update(True, True, 0.03) and blink.count == 1
k = Kalman2D()
assert np.allclose(k.step([0.2, -0.1], 0.03), [0.2, -0.1])
assert np.isfinite(k.step(None, 0.03)).all()
pid = PID(limit=2.0)
assert np.max(np.abs(pid.step([10, -10], [0, 0], 0.01))) <= 2.0
sim = EyeSim()
position = sim.step([0.25, -0.2], 300)
assert np.isfinite(position).all() and np.linalg.norm(position - [0.25, -0.2]) < 0.08
sim.close()
print("Core smoke checks passed")
