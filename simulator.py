"""Two-axis MuJoCo prosthetic-eye toy, driven by PID; simulation only."""
import mujoco
import numpy as np
from control import PID

XML = """
<mujoco model="neuroeye">
<compiler angle="radian"/>
<option timestep=".005" gravity="0 0 0"/>
<worldbody>
<light pos="0 -2 2" dir="0 1 -1"/>
<camera name="front" pos="0 -1.3 .1" xyaxes="1 0 0 0 0 1"/>
<body name="yaw">
<joint name="yaw" type="hinge" axis="0 0 1" range="-.6 .6" damping=".25"/>
<inertial pos="0 0 0" mass=".01" diaginertia=".0001 .0001 .0001"/>
<body name="eye">
<joint name="pitch" type="hinge" axis="1 0 0" range="-.6 .6" damping=".25"/>
<geom type="sphere" size=".25" mass=".1" rgba=".92 .94 .96 1"/>
<geom type="cylinder" size=".09 .007" pos="0 -.248 0" quat=".7071 .7071 0 0" rgba=".08 .38 .55 1"/>
<geom type="cylinder" size=".04 .008" pos="0 -.258 0" quat=".7071 .7071 0 0" rgba=".01 .01 .02 1"/>
</body></body></worldbody>
<actuator>
<motor joint="yaw" ctrllimited="true" ctrlrange="-2 2"/>
<motor joint="pitch" ctrllimited="true" ctrlrange="-2 2"/>
</actuator></mujoco>
"""

class EyeSim:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self.pid = PID()
        self.renderer = None
    def step(self, target, steps=1):
        target = np.clip(np.asarray(target, dtype=float), -.6, .6)
        for _ in range(steps):
            self.data.ctrl[:] = self.pid.step(target, self.data.qpos[:2], self.model.opt.timestep)
            mujoco.mj_step(self.model, self.data)
        return self.data.qpos[:2].copy()
    def render(self):
        if self.renderer is None: self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.renderer.update_scene(self.data, camera="front")
        return self.renderer.render().copy()
    def close(self):
        if self.renderer is not None: self.renderer.close()