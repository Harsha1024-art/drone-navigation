"""Vehicle models that turn a commanded velocity into forces on the 1 kg MuJoCo body.

PointForce is the original pilot model. Quadrotor adds what matters most for closed-loop
behaviour: thrust acts only along the body axis, so the vehicle must tilt to accelerate, and
four rotors have limited thrust and a response lag. All constants are chosen, plausible
values for a 1 kg airframe. They are not identified from any real vehicle.
"""
from __future__ import annotations
import math
import numpy as np

GRAVITY = 9.81
VELOCITY_GAIN = 3.2


class PointForce:
    name = 'point_force'

    def __init__(self, mass): self.mass = mass

    def reset(self): pass

    def apply(self, data, body, target_vel, dt):
        data.xfrc_applied[body, :3] = VELOCITY_GAIN*(target_vel-data.qvel[:3])+np.array([0, 0, GRAVITY*self.mass])


class Quadrotor:
    """X-configuration quadrotor: attitude PD, mixer, thrust limits, motor lag, linear drag."""
    name = 'quadrotor'
    ARM = .12                 # rotor offset along body x and y (m)
    YAW_COEFF = .016          # rotor drag torque per newton of thrust (m)
    THRUST_TO_WEIGHT = 2.
    MOTOR_TAU = .04           # first-order motor response (s)
    MAX_TILT = math.radians(30)
    KP, KD = 120., 18.        # attitude stiffness and damping (1/s^2, 1/s)
    DRAG = .25                # linear drag (N per m/s)
    INERTIA = np.array([.02, .02, .04])

    def __init__(self, mass):
        self.mass = mass; a, c = self.ARM, self.YAW_COEFF
        # Rows: total thrust, roll, pitch, yaw torque from the four rotor thrusts.
        self.mix = np.array([[1, 1, 1, 1], [a, a, -a, -a], [-a, a, a, -a], [c, -c, c, -c]], float)
        self.unmix = np.linalg.inv(self.mix); self.max_rotor = self.THRUST_TO_WEIGHT*mass*GRAVITY/4; self.reset()

    def reset(self):
        self.rotors = np.full(4, self.mass*GRAVITY/4); self.saturated_steps = 0; self.max_tilt_seen = 0.

    def apply(self, data, body, target_vel, dt):
        R = data.xmat[body].reshape(3, 3).copy(); v = data.qvel[:3]; omega = data.qvel[3:6]
        force = VELOCITY_GAIN*(target_vel-v)+np.array([0, 0, GRAVITY*self.mass])
        force[2] = max(force[2], .2*self.mass*GRAVITY)
        side = np.linalg.norm(force[:2]); limit = math.tan(self.MAX_TILT)*force[2]
        if side > limit: force[:2] *= limit/side
        zb = force/np.linalg.norm(force); yb = np.cross(zb, [1., 0, 0]); yb /= np.linalg.norm(yb)
        Rd = np.column_stack([np.cross(yb, zb), yb, zb]); E = Rd.T@R-R.T@Rd
        error = .5*np.array([E[2, 1], E[0, 2], E[1, 0]])
        torque = self.INERTIA*(-self.KP*error-self.KD*omega)+np.cross(omega, self.INERTIA*omega)
        wanted = self.unmix@np.r_[force@R[:, 2], torque]; command = np.clip(wanted, 0, self.max_rotor)
        self.saturated_steps += bool(np.any(np.abs(wanted-command) > 1e-9))
        self.rotors += (command-self.rotors)*(1-math.exp(-dt/self.MOTOR_TAU))
        wrench = self.mix@self.rotors
        data.xfrc_applied[body, :3] = R[:, 2]*wrench[0]-self.DRAG*v
        data.xfrc_applied[body, 3:] = R@wrench[1:]
        self.max_tilt_seen = max(self.max_tilt_seen, math.degrees(math.acos(np.clip(R[2, 2], -1, 1))))


VEHICLES = {c.name: c for c in (PointForce, Quadrotor)}
