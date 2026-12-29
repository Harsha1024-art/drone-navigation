"""MuJoCo scenes for missions. Group 3: collision and LiDAR. Group 2: looks only. Group 4: own airframe."""
from __future__ import annotations
import numpy as np
from .city import MAGENTA, load_map

PHYSICS = 'group="3" rgba="0.6 0.6 0.6 1"'
LOOKS = 'group="2" contype="0" conaffinity="0"'
UAV = '''<body name="uav" pos="{} {} {}"><freejoint/><inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.04"/>
<geom name="uav_body" type="sphere" size="0.20" group="3" rgba="0.12 0.4 0.92 1"/>{}</body>'''


def airframe():
    """Looks only: hull, arms, motors and rotor discs of an X quadrotor."""
    g = 'group="4" contype="0" conaffinity="0"'; parts = [f'<geom type="ellipsoid" size=".13 .09 .045" rgba=".93 .94 .96 1" {g}/>', f'<geom type="box" pos=".02 0 .035" size=".06 .04 .018" rgba=".12 .13 .16 1" {g}/>', f'<geom type="sphere" pos=".12 0 -.03" size=".03" rgba=".05 .05 .06 1" {g}/>',
             f'<geom type="cylinder" pos="0 0 .075" size=".032 .022" rgba=".15 .16 .2 1" {g}/>']
    for sx in (1, -1):
        for sy in (1, -1):
            x, y = .17*sx, .17*sy; tint = '.1 .45 .95 1' if sx > 0 else '.95 .45 .1 1'
            parts += [f'<geom type="capsule" fromto="0 0 0 {x} {y} .015" size=".011" rgba=".2 .21 .25 1" {g}/>', f'<geom type="cylinder" pos="{x} {y} .03" size=".018 .02" rgba="{tint}" {g}/>', f'<geom type="cylinder" pos="{x} {y} .055" size=".1 .002" rgba=".25 .28 .33 .35" {g}/>']
        parts.append(f'<geom type="capsule" fromto="-.09 {.08*sx} -.1 .09 {.08*sx} -.1" size=".006" rgba=".2 .21 .25 1" {g}/>')
    return ''.join(parts)


def _movers(mission):
    out = []
    for i, m in enumerate(mission.movers):
        out.append(f'<body name="mover_{i}" mocap="true" pos="0 0 -20"><geom name="mover_geom_{i}" type="sphere" size="{m.radius}" {PHYSICS}/><geom type="sphere" size="{m.radius}" rgba="{MAGENTA}" {LOOKS}/></body>')
    return ''.join(out)


def _walls(city, bounds):
    """One thin box per facade whose outer face lies on the mapped footprint."""
    out = []; b = np.asarray(bounds)[:2]; lo, hi = b[:, 0]-14, b[:, 1]+14; k = 0
    for rings, h in city.buildings:
        if (np.vstack(rings).max(axis=0) < lo).any() or (np.vstack(rings).min(axis=0) > hi).any(): continue
        for r in rings:
            for p, q in zip(r, np.roll(r, -1, axis=0)):
                if (np.maximum(p, q) < lo).any() or (np.minimum(p, q) > hi).any(): continue
                d = q-p; n = np.linalg.norm(d); d = d/n; normal = np.array([d[1], -d[0]]); c = (p+q)/2
                if city.building_distance(np.r_[c+.3*normal, .5]) > city.building_distance(np.r_[c-.3*normal, .5]): normal = -normal
                c = c+.1*normal; out.append(f'<geom name="wall_{k}" type="box" pos="{c[0]:.3f} {c[1]:.3f} {h/2:.3f}" size="{n/2:.3f} .1 {h/2:.3f}" euler="0 0 {np.degrees(np.arctan2(d[1], d[0])):.3f}" {PHYSICS}/>'); k += 1
        if h < 10:  # a lid, so that low roofs can be hit and sensed
            r = rings[0]; lo2, hi2 = r.min(axis=0), r.max(axis=0); area = .5*abs(np.dot(r[:, 0], np.roll(r[:, 1], 1))-np.dot(r[:, 1], np.roll(r[:, 0], 1)))
            if len(r) == 4 and area > 0:
                d = r[1]-r[0]; e = r[2]-r[1]; c = r.mean(axis=0); out.append(f'<geom name="roof_{k}" type="box" pos="{c[0]:.3f} {c[1]:.3f} {h-.1:.3f}" size="{np.linalg.norm(d)/2:.3f} {np.linalg.norm(e)/2:.3f} .1" euler="0 0 {np.degrees(np.arctan2(d[1], d[0])):.3f}" {PHYSICS}/>')
    return ''.join(out)


def mission_xml(mission, looks=None):
    """looks: optional (assets, geoms) strings from looks.py. Without it, plain shapes are drawn."""
    assets = geoms = ''; b = np.asarray(mission.bounds); c = b[:2].mean(axis=1)
    if mission.kind == 'arena':
        body = ''.join(f'<geom name="pillar_{i}" type="cylinder" pos="{p.center[0]} {p.center[1]} {p.center[2]}" size="{p.radius} {p.z_half}" {PHYSICS}/><geom type="cylinder" pos="{p.center[0]} {p.center[1]} {p.center[2]}" size="{p.radius} {p.z_half}" rgba=".78 .42 .28 1" {LOOKS}/>' for i, p in enumerate(mission.pillars))
        for i, (x, y, sx, sy) in enumerate(((6, 0, .1, 6), (-6, 0, .1, 6), (0, 6, 6, .1), (0, -6, 6, .1))): body += f'<geom name="wall_{i}" type="box" pos="{x} {y} 3" size="{sx} {sy} 3" {PHYSICS}/><geom type="box" pos="{x} {y} 3" size="{sx} {sy} 3" rgba=".55 .6 .66 1" {LOOKS}/>'
        size = 12
    else:
        city = load_map(mission.map_name); body = _walls(city, mission.bounds); size = 90
        for i, o in enumerate(mission._obstacles()):
            x, y, z = o.center; body += f'<geom name="tree_{i}" type="{"sphere" if o.z_half is None else "cylinder"}" pos="{x:.3f} {y:.3f} {z:.3f}" size="{o.radius:.3f} {o.z_half or 0:.3f}" {PHYSICS}/>'
    if looks: assets, geoms = looks[:2]
    elif mission.kind == 'city':
        geoms = body.replace(PHYSICS, 'rgba=".72 .66 .58 1" '+LOOKS).replace(' name="', ' class="" name="v_').replace(' class=""', '')
    ground = f'<geom name="ground" type="plane" pos="{c[0]} {c[1]} 0" size="{size} {size} .1" {PHYSICS}/>'+('' if looks else f'<geom type="plane" pos="{c[0]} {c[1]} 0" size="{size} {size} .1" rgba=".62 .66 .62 1" {LOOKS}/>')
    return f'''<mujoco model="mission"><compiler angle="degree"/><option timestep="0.01" integrator="RK4" gravity="0 0 -9.81"/>
<visual><global offwidth="1920" offheight="1080" fovy="70"/><map znear="0.0008" zfar="2" shadowclip="1"/><quality shadowsize="4096"/><headlight ambient=".45 .45 .45" diffuse=".35 .35 .35" specular="0 0 0"/></visual><statistic extent="100" center="{c[0]} {c[1]} 3"/>
<asset>{assets}</asset><worldbody><light pos="{c[0]-30} {c[1]-40} 60" dir=".45 .55 -1" directional="true" diffuse=".65 .62 .55" castshadow="true"/>{ground}{body}{geoms}{_movers(mission)}{UAV.format(*mission.start, airframe())}</worldbody></mujoco>'''
