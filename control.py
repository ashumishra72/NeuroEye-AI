"""Filtering and control for the software-only eye twin."""
import numpy as np
class Kalman2D:
    """Constant-velocity 2-D filter with missing-measurement support."""
    def __init__(self, q=0.001, r=0.02):
        self.x = np.zeros(4); self.P = np.eye(4)
        self.q, self.r, self.initialized = q, r, False
    def step(self, measurement, dt):
        dt = float(np.clip(dt, 0.001, 0.2))
        F = np.eye(4); F[0, 2] = dt; F[1, 3] = dt
        H = np.eye(4)[:2]
        self.x = F @ self.x; self.P = F @ self.P @ F.T + self.q * np.eye(4)
        if measurement is not None:
            z = np.asarray(measurement, dtype=float).reshape(2)
            if not self.initialized:
                self.x[:2] = z; self.initialized = True
            S = H @ self.P @ H.T + self.r * np.eye(2)
            K = np.linalg.solve(S, H @ self.P).T
            self.x += K @ (z - H @ self.x)
            self.P = (np.eye(4) - K @ H) @ self.P
        return self.x[:2].copy()
class PID:
    """Two-axis bounded PID for simulation only."""
    def __init__(self, kp=5.0, ki=0.2, kd=0.6, limit=2.0):
        self.kp, self.ki, self.kd, self.limit = kp, ki, kd, limit
        self.i = np.zeros(2); self.prev = None
    def step(self, target, position, dt):
        dt = max(float(dt), 0.001)
        e = np.asarray(target) - np.asarray(position)
        d = np.zeros(2) if self.prev is None else (e - self.prev) / dt
        candidate = np.clip(self.i + e * dt, -self.limit, self.limit)
        u = self.kp * e + self.ki * candidate + self.kd * d
        self.i = np.where(np.abs(u) <= self.limit, candidate, self.i)
        self.prev = e.copy()
        return np.clip(u, -self.limit, self.limit)
