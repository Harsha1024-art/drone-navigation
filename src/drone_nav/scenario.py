"""Seeded dynamic-obstacle paths for reproducible scenario families."""
import math


def moving_obstacle_position(time_s: float, seed: int, index: int = 0, family: int = 0):
    """Return a moving obstacle center for one of three trajectory families.

    Family 0 preserves the original two-obstacle pilot. Families 1 and 2 change
    axes, amplitudes, and speeds while keeping bodies inside the flight volume.
    """
    seed = int(seed)
    family = int(family)
    if family == 0:
        if index == 0:
            phase=(seed*0.37)%(2*math.pi)
            return (0.15+1.25*math.sin(0.42*time_s+phase),0.55+1.35*math.cos(0.31*time_s+phase),1.65+0.18*math.sin(0.23*time_s+0.5*phase))
        phase=(seed*0.53+1.2)%(2*math.pi)
        return (1.45+1.05*math.cos(0.28*time_s+phase),-0.55+1.15*math.sin(0.37*time_s+phase),2.25+0.22*math.cos(0.25*time_s+0.4*phase))
    if family == 1:
        phase=(seed*0.41+index*1.7)%(2*math.pi)
        if index == 0:
            return (-0.2+2.0*math.sin(0.55*time_s+phase),0.1+0.75*math.cos(0.25*time_s+phase),1.35+0.2*math.sin(0.33*time_s+phase))
        return (1.0+0.65*math.sin(0.30*time_s+phase),-0.25+1.8*math.cos(0.51*time_s+phase),2.25+0.2*math.cos(0.29*time_s+phase))
    if family == 2:
        phase=(seed*0.29+index*2.1)%(2*math.pi)
        if index == 0:
            return (-1.0+1.7*math.cos(0.34*time_s+phase),-0.1+1.8*math.sin(0.47*time_s+phase),1.25+0.3*math.sin(0.27*time_s+phase))
        return (1.0+1.5*math.sin(0.46*time_s+phase),0.3+1.25*math.cos(0.32*time_s+phase),2.35+0.18*math.sin(0.38*time_s+phase))
    raise ValueError(f"unknown scenario family {family}; expected 0, 1, or 2")
