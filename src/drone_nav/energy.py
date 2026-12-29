"""Electrical power estimate from rotor thrust, and a battery. Modeled, not measured on hardware.

P = sum over rotors of T^1.5/sqrt(2 rho A) / figure_of_merit  (momentum theory at hover)
    + total thrust times climb speed when climbing
    + constant avionics power.
Left out: the drop in induced power in forward flight, blade drag at speed, battery voltage sag,
wind and temperature. At the 1-2 m/s flown here, hovering dominates all of these.
"""
from __future__ import annotations
import math
import numpy as np

AIR_DENSITY, ROTOR_RADIUS, FIGURE_OF_MERIT, AVIONICS_W = 1.225, .10, .60, 8.
_K = 1/(FIGURE_OF_MERIT*math.sqrt(2*AIR_DENSITY*math.pi*ROTOR_RADIUS**2))
BATTERY_J = 14.4*3600*.8     # usable 80% of a 14.4 Wh (3S 1300 mAh) pack


def power(rotor_thrusts, climb_speed=0.):
    t = np.maximum(rotor_thrusts, 0.); return float(_K*(t*np.sqrt(t)).sum()+max(climb_speed, 0.)*t.sum()/FIGURE_OF_MERIT+AVIONICS_W)


HOVER_W = power(np.full(4, 9.81/4))


class Battery:
    def __init__(self, joules=BATTERY_J): self.capacity = joules; self.used = 0.
    def draw(self, watts, dt): self.used += watts*dt
    @property
    def left(self): return self.capacity-self.used
    @property
    def empty(self): return self.used >= self.capacity
