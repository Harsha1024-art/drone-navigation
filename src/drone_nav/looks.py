"""Appearance of the scenes: facades, roofs, streets, trees and parked cars. No physics.

Everything here is in geom group 2 with contacts off. The LiDAR and the collision checks cannot
see it. The onboard camera does see it. Footprints, heights, road lines and tree positions come
from the map. Facade patterns, colours, road widths, tree shapes and parked cars are invented.
"""
from __future__ import annotations
from functools import lru_cache
import io, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from .city import load_map
from .scene import LOOKS

PLASTER = [(222, 205, 176), (206, 190, 170), (232, 224, 208), (196, 164, 134), (214, 184, 150), (186, 196, 190), (170, 108, 84)]
WIDTHS = {'primary': 13., 'secondary': 11., 'tertiary': 9., 'residential': 8., 'unclassified': 7., 'living_street': 6.5, 'service': 4., 'pedestrian': 5., 'cycleway': 2.2, 'footway': 2., 'path': 1.6, 'steps': 1.6}
DRIVE = ('primary', 'secondary', 'tertiary', 'residential', 'unclassified', 'living_street', 'service')
SKY = '<texture name="sky" type="skybox" builtin="gradient" rgb1=".42 .62 .86" rgb2=".86 .91 .96" width="256" height="1536"/>'


def _png(im): b = io.BytesIO(); im.save(b, 'PNG'); return b.getvalue()


@lru_cache(maxsize=1)
def _facades():
    """One storey by two window bays per tile, for upper floors and for the ground floor."""
    out = {}
    for i, c in enumerate(PLASTER):
        rng = np.random.default_rng(i)
        for kind in ('up', 'base'):
            im = Image.new('RGB', (256, 128), c if kind == 'up' else tuple(int(.82*x) for x in c)); d = ImageDraw.Draw(im); trim = tuple(min(255, int(1.12*x)) for x in c); dark = tuple(int(.72*x) for x in c)
            for k in range(2):
                x = 128*k
                if kind == 'up': d.rectangle((x+36, 24, x+92, 104), fill=trim); d.rectangle((x+42, 30, x+86, 98), fill=(74+12*k, 92+8*k, 108)); d.rectangle((x+62, 30, x+66, 98), fill=(236, 236, 230)); d.rectangle((x+42, 52, x+86, 55), fill=(236, 236, 230)); d.rectangle((x+32, 102, x+96, 109), fill=dark); d.polygon([(x+42, 98), (x+42, 70), (x+60, 98)], fill=(118, 138, 152))
                elif (i+k) % 3 == 0: d.rectangle((x+44, 34, x+88, 127), fill=(78, 56, 44)); d.rectangle((x+50, 42, x+82, 70), fill=(120, 134, 140))
                else: d.rectangle((x+16, 34, x+112, 112), fill=trim); d.rectangle((x+22, 40, x+106, 106), fill=(66, 82, 94)); d.polygon([(x+22, 106), (x+22, 64), (x+62, 106)], fill=(104, 124, 138))
            d.rectangle((0, 0, 255, 5 if kind == 'up' else 12), fill=dark if kind == 'up' else trim); a = np.asarray(im).astype(int)+rng.normal(0, 4, (128, 256, 1)).astype(int); out[f'{kind}{i}.png'] = _png(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))
    leaf = np.random.default_rng(3); a = np.zeros((128, 128, 3), np.uint8)
    for k, c in enumerate(((74, 112, 48), (58, 94, 40), (98, 132, 58))): a[leaf.random((128, 128)) < (1., .45, .22)[k]] = c
    out['leaf.png'] = _png(Image.fromarray(a).resize((256, 256)).filter(ImageFilter.GaussianBlur(1.1))); return out


def _ears(p):
    """Triangulate a simple polygon by ear clipping."""
    n = len(p); area = np.dot(p[:, 0], np.roll(p[:, 1], -1))-np.dot(p[:, 1], np.roll(p[:, 0], -1)); idx = list(range(n)) if area > 0 else list(range(n))[::-1]; out = []; cross = lambda a, b, c: (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]); guard = 0
    while len(idx) > 3 and guard < 5000:
        for k in range(len(idx)):
            guard += 1; i, j, l = idx[k-1], idx[k], idx[(k+1) % len(idx)]; a, b, c = p[i], p[j], p[l]
            if cross(a, b, c) <= 1e-9: continue
            if any(cross(a, b, p[q]) >= 0 and cross(b, c, p[q]) >= 0 and cross(c, a, p[q]) >= 0 for q in idx if q not in (i, j, l)): continue
            out.append((i, j, l)); idx.pop(k); break
        else: break
    return out+[tuple(idx)] if len(idx) == 3 else out


def _mesh(name, v, t, f): j = lambda a: ' '.join(f'{x:.4g}' for x in np.ravel(a)); return f'<mesh name="{name}" inertia="shell" vertex="{" ".join(f"{x:.3f}" for x in np.ravel(v))}" texcoord="{j(t)}" face="{" ".join(map(str, np.ravel(f)))}"/>'


def _buildings(city, lo, hi):
    assets, geoms = [], []
    for n, (rings, h) in enumerate(city.buildings):
        allp = np.vstack(rings)
        if (allp.max(axis=0) < lo).any() or (allp.min(axis=0) > hi).any(): continue
        style = (n*7+3) % len(PLASTER); c = allp.mean(axis=0); base = min(3.6, h)
        for part, z0, z1 in (('base', 0., base), ('up', base, h)):
            if z1-z0 < .3: continue
            V, T, F = [], [], []
            for r in rings:
                for a, b in zip(r, np.roll(r, -1, axis=0)):
                    w = max(1, round(np.linalg.norm(b-a)/6.))*1. if np.linalg.norm(b-a) > 3 else np.linalg.norm(b-a)/6; rows = max(1, round((z1-z0)/3.2)) if part == 'up' else 1; k = len(V)
                    V += [(*(a-c), z0), (*(b-c), z0), (*(b-c), z1), (*(a-c), z1)]; T += [(0, rows), (w, rows), (w, 0), (0, 0)]; F += [(k, k+1, k+2), (k, k+2, k+3), (k, k+2, k+1), (k, k+3, k+2)]
            assets.append(_mesh(f'b{n}{part}', V, T, F)); geoms.append(('mesh', f'b{n}{part}', c, f'm{part}{style}'))
        tri = _ears(rings[0]) if len(rings) == 1 else []
        if tri: r = rings[0]-c; V = np.column_stack([r, np.full(len(r), h)]); assets.append(_mesh(f'b{n}roof', V, np.zeros((len(V), 2)), tri+[t[::-1] for t in tri])); geoms.append(('mesh', f'b{n}roof', c, 'roof'))
    return assets, geoms


def _street(city, lo, hi):
    """A top-down painting of the ground: yards, pavements, carriageways and markings."""
    size = 2048; span = float(max(hi-lo)); s = size/span; px = lambda p: [tuple(q) for q in np.column_stack([(p[:, 0]-lo[0])*s, (lo[1]+span-p[:, 1])*s])]; im = Image.new('RGB', (size, size), (128, 142, 98)); d = ImageDraw.Draw(im); lines = [(p, k) for p, k in city.roads if (p.max(axis=0) > lo-9).all() and (p.min(axis=0) < lo+span+9).all()]
    def stroke(p, width, color):
        q = px(p); w = max(1, round(width*s)); d.line(q, fill=color, width=w, joint='curve')
        for x, y in (q[0], q[-1]): d.ellipse((x-w/2, y-w/2, x+w/2, y+w/2), fill=color)
    for rings, _ in city.buildings:
        for r in rings:
            q = px(r)
            if max(x for x, _ in q) > 0 and min(x for x, _ in q) < size: d.line(q+q[:1], fill=(158, 154, 146), width=round(5*s))
    for p, k in lines:
        if k in DRIVE: stroke(p, WIDTHS[k]+(6. if k != 'service' else 1.), (172, 168, 160))
    for p, k in lines:
        if k not in DRIVE: stroke(p, WIDTHS.get(k, 2.), (182, 172, 156))
    for p, k in lines:
        if k in DRIVE: stroke(p, WIDTHS[k]+.3, (120, 118, 114))
    for p, k in lines:
        if k in DRIVE: stroke(p, WIDTHS[k], (84, 86, 90))
    for p, k in lines:
        if k not in DRIVE or k == 'service': continue
        for a, b in zip(p, p[1:]):
            n = np.linalg.norm(b-a)
            for t in np.arange(1.5, n-3, 5.): q = a+(b-a)*np.array([[t/n], [(t+2)/n]]); d.line(px(q), fill=(214, 214, 208), width=max(1, round(.14*s)))
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(.6))).astype(int); a = a+np.random.default_rng(1).normal(0, 5, (size, size, 1)).astype(int); return _png(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))), span


def _sphere(n=9, m=14): 
    th = np.linspace(0, math.pi, n); ph = np.linspace(0, 2*math.pi, m, endpoint=False); v = [(0, 0, 1)]+[(math.sin(t)*math.cos(p), math.sin(t)*math.sin(p), math.cos(t)) for t in th[1:-1] for p in ph]+[(0, 0, -1)]; f = []
    for j in range(m): f.append((0, 1+j, 1+(j+1) % m)); q = 1+(n-3)*m; f.append((len(v)-1, q+(j+1) % m, q+j))
    for i in range(n-3):
        for j in range(m): a, b = 1+i*m+j, 1+i*m+(j+1) % m; f += [(a, a+m, b), (b, a+m, b+m)]
    return np.array(v), f


def _trees(mission):
    v, f = _sphere(); assets, geoms, body = [], [], []
    for i, o in enumerate(mission._obstacles()):
        x, y, z = o.center
        if o.z_half is not None: body.append(f'<geom type="cylinder" pos="{x:.3f} {y:.3f} {z:.3f}" size="{o.radius:.3f} {z:.3f}" rgba=".36 .28 .22 1" {LOOKS}/>'); continue
        rng = np.random.default_rng(int(abs(x*1000))+i); k = rng.normal(0, 1, (7, 3)); k /= np.linalg.norm(k, axis=1, keepdims=True); bump = np.exp(4.5*(v@k.T-1)).max(axis=1); q = v*(o.radius*(.76+.24*np.minimum(1, bump*1.05)))[:, None]
        assets.append(_mesh(f't{i}', q, np.column_stack([q[:, 0]+q[:, 1], q[:, 2]+.5*q[:, 1]])*.55, f)); geoms.append((f't{i}', (x, y, z)))
    return assets, geoms, body


def _cars(city, lo, hi, seed):
    rng = np.random.default_rng([seed, 12]); out = []; placed = []; paint = ('.75 .76 .78', '.16 .18 .22', '.55 .12 .12', '.16 .28 .46', '.86 .86 .84', '.32 .36 .34')
    for p, k in city.roads:
        if k not in ('residential', 'tertiary', 'secondary', 'unclassified', 'living_street'): continue
        for a, b in zip(p, p[1:]):
            n = np.linalg.norm(b-a)
            if n < 12: continue
            d = (b-a)/n; side = np.array([-d[1], d[0]]); yaw = math.degrees(math.atan2(d[1], d[0]))
            for sign in (1, -1):
                for t in np.arange(8, n-8, 5.6):
                    c = a+d*(t+rng.uniform(-.3, .3))+sign*side*(WIDTHS[k]/2-1.05)
                    if rng.random() > .62 or (c < lo).any() or (c > hi).any() or city.building_distance(np.r_[c, .7]) < 1.3 or any(np.linalg.norm(c-q) < 4.8 for q in placed): continue
                    if len(city.trees) and np.linalg.norm(city.trees[:, :2]-c, axis=1).min() < 1.3: continue
                    placed.append(c); col = paint[rng.integers(len(paint))]; g = f'{LOOKS}'
                    out.append(f'<body pos="{c[0]:.2f} {c[1]:.2f} 0" euler="0 0 {yaw+(180 if sign < 0 else 0):.1f}"><geom type="box" pos="0 0 .62" size="2.1 .86 .3" rgba="{col} 1" {g}/><geom type="ellipsoid" pos="-.15 0 .9" size="1.35 .78 .52" rgba=".13 .16 .2 1" {g}/><geom type="box" pos="-.15 0 1.36" size=".75 .62 .04" rgba="{col} 1" {g}/>'+''.join(f'<geom type="cylinder" pos="{x} {y} .32" size=".32 .1" euler="90 0 0" rgba=".07 .07 .08 1" {g}/>' for x in (1.3, -1.3) for y in (.8, -.8))+f'<geom type="box" pos="2.09 0 .66" size=".03 .7 .07" rgba=".95 .95 .85 1" {g}/><geom type="box" pos="-2.09 0 .7" size=".03 .7 .06" rgba=".7 .08 .08 1" {g}/></body>')
    return out


@lru_cache(maxsize=4)
def mission_looks(mission):
    """(asset xml, geom xml, {file name: bytes}) for scene.mission_xml."""
    if mission.kind == 'arena':
        tile = '<texture name="floor" type="2d" builtin="checker" rgb1=".70 .72 .74" rgb2=".64 .66 .69" width="256" height="256"/><material name="floor" texture="floor" texrepeat="12 12" texuniform="false"/>'
        return SKY+tile, f'<geom type="plane" size="6 6 .1" pos="0 0 .002" material="floor" {LOOKS}/>', {}
    city = load_map(mission.map_name); b = np.asarray(mission.bounds)[:2]; lo, hi = b[:, 0]-34, b[:, 1]+34; files = dict(_facades()); files['street.png'], span = _street(city, lo, hi)
    mats = ''.join(f'<texture name="{k}{i}" type="2d" file="{k}{i}.png"/><material name="m{k}{i}" texture="{k}{i}" specular="0"/>' for k in ('up', 'base') for i in range(len(PLASTER)))
    mats += '<texture name="leaf" type="2d" file="leaf.png"/><material name="leaf" texture="leaf" specular="0"/><texture name="street" type="2d" file="street.png"/><material name="street" texture="street" specular="0"/><material name="roof" rgba=".50 .27 .20 1" specular="0"/>'
    ba, bg = _buildings(city, lo, hi); ta, tg, body = _trees(mission); mid = (b[:, 0]+b[:, 1])/2
    ground = _mesh('street', [(0, 0, 0), (span, 0, 0), (span, span, 0), (0, span, 0)], [(0, 1), (1, 1), (1, 0), (0, 0)], [(0, 1, 2), (0, 2, 3), (0, 2, 1), (0, 3, 2)])
    geoms = ''.join(f'<geom type="mesh" mesh="{m}" pos="{c[0]:.3f} {c[1]:.3f} 0" material="{mat}" {LOOKS}/>' for _, m, c, mat in bg)+''.join(f'<geom type="mesh" mesh="{m}" pos="{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}" material="leaf" {LOOKS}/>' for m, c in tg)
    geoms += ''.join(body)+f'<geom type="mesh" mesh="street" pos="{lo[0]} {lo[1]} .01" material="street" {LOOKS}/>'+''.join(_cars(city, lo+8, hi-8, mission.seed))
    return SKY+mats+''.join(ba+ta)+ground, geoms, files
