#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Luca T
"""
Reads the sculpting sessions saved in record/ (a PNG with the recording in a private chunk, see
src/renderer/src/session.ts) and turns their strokes into the agent tools' millimetres.

  python3 scripts/sessions.py summary
  python3 scripts/sessions.py decode record/session-X.png --strokes 52 > moves.json
  python3 scripts/sessions.py follow record/session-X.png 1 400 --port 48766 [--shots DIR]

A recording keeps the pointer in pixels and the camera, not the point the brush hit. The hit is found
on a CPU copy of the mesh: the starting sphere of 1014 quads, changed by every Move stroke. Other
brushes don't change that copy, so later hits drift by a few mm; `follow` reports how far.

`follow` sends the strokes to a running Prassitele with the agent server on (PRASSITELE_AGENT=1 and
PRASSITELE_AGENT_PORT). Use a separate instance: it sculpts on the active mesh. It cannot repeat
gizmo transforms or lasso mask selections, and says so.

Needs numpy.
"""

import argparse
import glob
import json
import math
import os
import re
import struct
import sys
import time
import urllib.request
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MM = 100  # mm per world unit, as in src/shared/agentTools.ts
TAN = math.tan(math.radians(22) / 2)  # half the camera's vertical field of view (camera.ts)
START_N = 13  # the starting sphere: createQuadSphere(13), 1014 quads

KIND = {0: 'Clay Build', 1: 'Clay', 2: 'Clay Strips', 3: 'Standard', 4: 'Nudge', 5: 'Smooth', 6: 'Mask',
        7: 'DamStandard', 8: 'Polish', 9: 'Move', 10: 'Inflate'}
SHORT = {0: 'CB', 1: 'Cl', 2: 'CS', 3: 'St', 4: 'Nu', 5: 'Sm', 6: 'Mk', 7: 'Dm', 8: 'Po', 9: 'Mv', 10: 'In'}
# The brushes' own intensity (brushes.ts): `stroke` scales it by `strength`.
DEFAULT_INTENSITY = {0: .25, 1: .25, 2: .3, 3: .25, 4: .25, 5: 1, 6: 1, 7: .25, 8: .35, 10: .25}
VIEWS = {'front': [0, 0, 1], 'back': [0, 0, -1], 'right': [1, 0, 0], 'left': [-1, 0, 0], 'top': [0, 1, 0], 'bottom': [0, -1, 0]}


# ---------------------------------------------------------------- the file

def load(path):
    """The recording inside a session PNG: {'version', 'startQuads', 'events'}."""
    b = open(path, 'rb').read()
    at = 8
    while at + 12 <= len(b):
        n = struct.unpack('>I', b[at:at + 4])[0]
        kind = b[at + 4:at + 8]
        if kind == b'prSs':
            return json.loads(zlib.decompress(b[at + 8:at + 8 + n]))
        if kind == b'IEND':
            break
        at += 12 + n
    raise ValueError(f'{path}: not a session PNG')


# ---------------------------------------------------------------- the mesh copy

def sphere():
    """createQuadSphere(13) from src/renderer/src/mesh.ts: vertex positions and triangles."""
    src = open(os.path.join(ROOT, 'src/renderer/src/mesh.ts')).read()
    block = re.search(r'CUBE_FACES[^=]*=\s*\[(.*?)\n\]', src, re.S).group(1)
    faces = [[json.loads(a) for a in re.findall(r'\[[^\[\]]*\]', line)] for line in block.split('\n')]
    faces = [f for f in faces if len(f) == 3]
    assert len(faces) == 6, 'CUBE_FACES changed shape in mesh.ts'
    n, index, pos, quads = START_N, {}, [], []

    def vertex(cx, cy, cz):
        key = (cx, cy, cz)
        if key not in index:
            index[key] = len(pos)
            x, y, z = cx / n, cy / n, cz / n
            x2, y2, z2 = x * x, y * y, z * z
            pos.append([x * math.sqrt(max(0, 1 - y2 / 2 - z2 / 2 + y2 * z2 / 3)),
                        y * math.sqrt(max(0, 1 - z2 / 2 - x2 / 2 + z2 * x2 / 3)),
                        z * math.sqrt(max(0, 1 - x2 / 2 - y2 / 2 + x2 * y2 / 3))])
        return index[key]

    for nrm, u, v in faces:
        grid = {}
        for j in range(n + 1):
            for i in range(n + 1):
                a, b = 2 * i - n, 2 * j - n
                grid[i, j] = vertex(*[nrm[c] * n + u[c] * a + v[c] * b for c in range(3)])
        for j in range(n):
            for i in range(n):
                quads.append([grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]])
    quads = np.array(quads)
    return np.array(pos), np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


P0, TRIS = sphere()


def ray_hit(origin, direction, pos):
    """Distance along the ray to the nearest triangle, or None."""
    a = pos[TRIS[:, 0]]
    e1, e2 = pos[TRIS[:, 1]] - a, pos[TRIS[:, 2]] - a
    p = np.cross(direction, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = origin - a
    u = (s * p).sum(1) * inv
    q = np.cross(s, e1)
    v = (q * direction).sum(1) * inv
    t = (e2 * q).sum(1) * inv
    good = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return float(t[good].min()) if good.any() else None


def falloff(d):
    """Move's cosine bell (moveFalloff in shaders.ts, falloff 0)."""
    return np.maximum(0.5 + 0.5 * np.cos(np.pi * np.clip(d, 0, 1)), 0)


def apply_move(pos, center, radius, delta, sym):
    """moveApply in shaders.ts: with symmetry the mirrored sphere adds its own share, so on x = 0 the move counts twice."""
    out = pos.copy()
    for c, d, on in ((center, delta, True), (center * [-1, 1, 1], delta * [-1, 1, 1], sym)):
        if not on:
            continue
        dist = np.linalg.norm(pos - c, axis=1)
        out += np.outer(falloff(dist / radius) * (dist < radius), d)
    return out


# ---------------------------------------------------------------- the camera

def rotate(q, v):
    u, s, v = np.array(q[:3]), q[3], np.array(v, float)
    return 2 * np.dot(u, v) * u + (s * s - np.dot(u, u)) * v + 2 * s * np.cross(u, v)


class Shot:
    """The camera of a stroke's setup, with the viewport in CSS pixels (camera.ts)."""

    def __init__(self, setup):
        c = setup['camera']
        self.w, self.h = setup['viewport']
        self.distance = c['distance']
        self.ortho = c.get('ortho', False)
        q = c['orientation']
        self.right, self.up, self.back = rotate(q, [1, 0, 0]), rotate(q, [0, 1, 0]), rotate(q, [0, 0, 1])
        self.forward = -self.back
        self.position = np.array(c['target'], float) + self.back * self.distance

    def per_px(self, depth):
        return 2 * (self.distance if self.ortho else depth) * TAN / self.h

    def ray(self, x, y):
        s = self.per_px(self.distance)
        on_plane = self.position + self.forward * self.distance + self.right * ((x - self.w / 2) * s) - self.up * ((y - self.h / 2) * s)
        if self.ortho:
            return on_plane - self.forward * self.distance * 5, self.forward
        d = on_plane - self.position
        return self.position, d / np.linalg.norm(d)

    def view(self):
        """The nearest of the agent's fixed views."""
        return max(VIEWS, key=lambda a: float(np.dot(VIEWS[a], self.back)))


def surface_point(shot, x, y, pos):
    """Where a press lands; a press off the mesh takes the vertex nearest the ray."""
    o, d = shot.ray(x, y)
    t = ray_hit(o, d, pos)
    if t is not None:
        return o + d * t, True
    v = pos - o
    along = (v * d).sum(1)
    return pos[np.linalg.norm(v - np.outer(along, d), axis=1).argmin()], False


# ---------------------------------------------------------------- strokes

def strokes(events):
    """(index, down event, samples, up index) per stroke, and the other events, in order."""
    i = 0
    while i < len(events):
        e = events[i]
        if e.get('type') == 'down':
            j, samples = i, [(e['x'], e['y'], e['p'])]
            while j + 1 < len(events) and events[j].get('type') != 'up':
                j += 1
                if events[j].get('type') == 'move':
                    samples.append((events[j]['x'], events[j]['y'], events[j]['p']))
            yield 'stroke', e, samples
            i = j + 1
        else:
            if e.get('type') not in ('move', 'up'):
                yield 'action', e, None
            i += 1


def move_of(e, samples, pos):
    """A Move stroke in world units: center, radius, delta, symmetry."""
    s = e['setup']
    shot = Shot(s)
    center, hit = surface_point(shot, e['x'], e['y'], pos)
    depth = float(np.dot(center - shot.position, shot.forward))
    per_px = shot.per_px(depth)
    radius = s.get('brushSize', s.get('drawSize')) * per_px
    dx, dy = samples[-1][0] - e['x'], samples[-1][1] - e['y']
    if e['mods'].get('alt'):
        # Along the normal at the grab point, by the horizontal drag; the copy has no normals, so the radial direction.
        delta = center / np.linalg.norm(center) * dx * per_px
    else:
        delta = (shot.right * dx - shot.up * dy) * per_px
    return center, radius, delta, s['sym'], hit, shot


def lazy_path(setup, samples):
    """The brush positions the stabilizer's string gives (stroke.ts): it trails the cursor by `radius` px."""
    lz = setup.get('stabilizer') or setup['lazy']
    if not lz['enabled']:
        return samples
    bx, by, p = samples[0]
    out = [(bx, by, p)]
    for x, y, p in samples[1:]:
        dx, dy = x - bx, y - by
        d = math.hypot(dx, dy)
        if d > lz['radius']:
            bx, by = x - dx / d * lz['radius'], y - dy / d * lz['radius']
            out.append((bx, by, p))
    return out


def mm(v):
    return [round(float(a) * MM, 1) for a in v]


# ---------------------------------------------------------------- commands

def cmd_summary(args):
    for path in sorted(glob.glob(os.path.join(ROOT, 'record', '*.png'))):
        rec = load(path)
        ev = rec['events']
        brushes, actions = {}, {}
        for kind, e, _ in strokes(ev):
            if kind == 'stroke':
                k = SHORT.get(e['setup']['kind'], '?')
                brushes[k] = brushes.get(k, 0) + 1
            else:
                actions[e['type']] = actions.get(e['type'], 0) + 1
        n = sum(brushes.values())
        dur = ev[-1]['t'] / 1000 if ev else 0
        print(f"{os.path.basename(path)}  {n} strokes  {dur / 60:.1f} min  start {rec.get('startQuads')} quads")
        print('   ', dict(sorted(brushes.items(), key=lambda a: -a[1])), actions or '')


def cmd_decode(args):
    """The Move strokes, in mm, until the first stroke of another brush or --strokes."""
    rec = load(args.file)
    if rec.get('startQuads') != 1014:
        sys.exit(f"this session starts from {rec.get('startQuads')} quads, not the 1014-quad sphere the copy assumes")
    pos, out, n = P0.copy(), [], 0
    for kind, e, samples in strokes(rec['events']):
        if kind == 'action':
            if e['type'] not in ('subdivide', 'unsubdivide', 'level'):
                print(f"stopping before {e['type']}", file=sys.stderr)
                break
            continue
        if e['setup']['kind'] != 9 or n >= args.strokes:
            break
        n += 1
        center, radius, delta, sym, hit, shot = move_of(e, samples, pos)
        pos = apply_move(pos, center, radius, delta, sym)
        out.append(dict(n=n, t=round(e['t'] / 1000, 1), view=shot.view(), radius_mm=round(radius * MM, 1), center_mm=mm(center),
                        delta_mm=mm(delta), symmetric=sym, on_midline=bool(sym and abs(center[0]) < radius * .1), hit=hit,
                        size_mm=[round(float(b - a) * MM, 1) for a, b in zip(pos.min(0), pos.max(0))]))
    json.dump(out, sys.stdout, indent=1)
    print()


def call(port, name, args, retries=1):
    body = json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': name, 'arguments': args}}).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}/mcp', body, {'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream'})
    res = json.load(urllib.request.urlopen(req, timeout=120))['result']
    texts = [c['text'] for c in res['content'] if c['type'] == 'text']
    images = [c['data'] for c in res['content'] if c['type'] == 'image']
    if res.get('isError'):
        return None, texts[0] if texts else 'error', images
    try:
        return json.loads(texts[0]), None, images
    except (ValueError, IndexError):
        return texts, None, images


def cmd_follow(args):
    rec = load(args.file)
    if rec.get('startQuads') != 1014:
        sys.exit(f"this session starts from {rec.get('startQuads')} quads, not the 1014-quad sphere the copy assumes")
    port = args.port
    scene, err, _ = call(port, 'get_scene', {})
    if err:
        sys.exit(f'no agent server on port {port}: {err}')
    sub = scene['meshes'][[s['active'] for s in scene['meshes']].index(True)]
    if args.start == 1 and (sub['quads'] != 1014 or sub['levels'] != 1 or scene['undo_steps']):
        sys.exit('from stroke 1 the active mesh must be the untouched 1014-quad sphere of a new scene')
    if args.start > 1:
        print(f'continuing at stroke {args.start}: the scene must be where an earlier follow up to stroke {args.start - 1} left it', file=sys.stderr)
    if args.shots:
        os.makedirs(args.shots, exist_ok=True)
    pos, n, level, t0 = P0.copy(), 0, 1, time.time()
    stats = dict(moves=0, strokes=0, undone=0, missed=0, not_repeated=[])
    offsets = []

    def act(name, a):
        return call(port, name, a) if args.start <= n <= args.end else (None, None, None)

    for kind, e, samples in strokes(rec['events']):
        if kind == 'action':
            t = e['type']
            if t == 'subdivide':
                level += 1
                act('subdivide', {})
            elif t == 'unsubdivide':
                level -= 1
                act('set_level', {'level': level})
            elif t == 'level':
                level = e['level'] + 1
                act('set_level', {'level': level})
            elif t == 'undo':
                act('undo', {})
            elif t in ('maskInvert', 'maskClear', 'maskBlur'):
                act('mask_op', {'op': {'maskInvert': 'invert', 'maskClear': 'clear', 'maskBlur': 'blur'}[t]})
            elif args.start <= n <= args.end:
                stats['not_repeated'].append([n, t])
            continue
        n += 1
        if n > args.end:
            break
        s = e['setup']
        k = s['kind']
        if k == 9:
            center, radius, delta, sym, _, _ = move_of(e, samples, pos)
            pos = apply_move(pos, center, radius, delta, sym)
            if n < args.start:
                continue
            c, d = mm(center), mm(delta)
            if sym and abs(center[0]) < radius * .1:
                # move_region puts a symmetric region on the midline once; the brush counts it twice there.
                a = {'center_mm': [0, c[1], c[2]], 'radius_mm': radius * MM, 'delta_mm': [0, d[1] * 2, d[2] * 2]}
            else:
                a = {'center_mm': c, 'radius_mm': radius * MM, 'delta_mm': d, 'symmetric': sym}
            _, err, _ = call(port, 'move_region', a)
            if err:
                print(f'{n}: move_region: {err}', file=sys.stderr)
            stats['moves'] += 1
        else:
            if n < args.start:
                continue
            if k not in KIND:
                stats['not_repeated'].append([n, f'brush {k}'])
                continue
            shot = Shot(s)
            path = lazy_path(s, samples)
            step = max(1, len(path) // 60)
            world = []
            for x, y, _ in path[::step]:
                o, dvec = shot.ray(x, y)
                t = ray_hit(o, dvec, pos)
                if t is not None:
                    world.append(mm(o + dvec * t))
            if not world:
                stats['missed'] += 1
                continue
            pressure = float(np.mean([p for _, _, p in path]))
            full = s.get('brushSize', s.get('drawSize')) * shot.per_px(shot.distance) * MM
            radius = full * (1 - s['sizePressure'] * (1 - pressure))
            # `stroke` has no pen: pressure goes into the radius and the strength. Deposits scale with the full-pressure size.
            strength = s['intensity'] / DEFAULT_INTENSITY[k] * pressure
            if k in (0, 1, 2, 3, 4, 7, 10):
                strength *= full / radius
            if k == 5:
                strength = min(1, s['intensity'] * pressure)
            if s['sym'] and k not in (5, 6, 8) and all(abs(p[0]) < radius * .1 for p in world):
                strength *= 2  # on the midline the brush lays both sides on the same spot
            a = {'brush': KIND[k], 'points_mm': world, 'radius_mm': round(radius, 2), 'strength': round(max(.02, min(4, strength)), 3),
                 'view': shot.view(), 'invert': bool(e['mods'].get('alt')) or not s.get('additive', True), 'symmetric': bool(s['sym'])}
            r, err, _ = call(port, 'stroke', a)
            if err:
                stats['missed'] += 1
                continue
            far = r.get('farthest_from_path_mm', 0)
            offsets.append(far)
            if far > max(2 * radius, 12):
                # It landed on another part than the sculptor's, so it is taken back rather than left to spread.
                call(port, 'undo', {})
                stats['undone'] += 1
            stats['strokes'] += 1
        if args.shots and n % args.every == 0:
            _, _, images = call(port, 'observe', {'views': ['three_quarter', 'front', 'right'], 'size': 512})
            import base64
            for view, data in zip(('three_quarter', 'front', 'right'), images):
                open(os.path.join(args.shots, f'{n:05d}-{view}.png'), 'wb').write(base64.b64decode(data))
            print(f'{n}  level {level}  {time.time() - t0:.0f} s', file=sys.stderr)
    if offsets:
        stats['median_offset_mm'] = round(float(np.median(offsets)), 1)
    print(json.dumps(stats))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('summary', help='every session in record/')
    d = sub.add_parser('decode', help='the opening Move strokes of a session, in mm')
    d.add_argument('file')
    d.add_argument('--strokes', type=int, default=10 ** 9)
    f = sub.add_parser('follow', help='repeat strokes of a session on a running instance')
    f.add_argument('file')
    f.add_argument('start', type=int)
    f.add_argument('end', type=int)
    f.add_argument('--port', type=int, default=48766)
    f.add_argument('--shots', help='folder for a three-view observe every --every strokes')
    f.add_argument('--every', type=int, default=50)
    args = ap.parse_args()
    {'summary': cmd_summary, 'decode': cmd_decode, 'follow': cmd_follow}[args.cmd](args)


if __name__ == '__main__':
    main()
